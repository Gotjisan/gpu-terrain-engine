package com.gotjisan.rustgpuaccel.nativebridge;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.util.concurrent.atomic.AtomicLong;

/**
 * Two-pass version of NoiseBasedChunkGenerator.doFill (see TwoPassFillMixin):
 *   pass 1 walks the cells exactly like vanilla (same NoiseChunk calls, so C2ME DFC and every
 *          interpolator behave as usual) but with the chunk's aquifer swapped for a recorder: it
 *          stores the final density of every block and the ore-vein result (the second block
 *          state rule, which runs whenever the aquifer rule returns null);
 *   pass 2 decides the aquifer for every block from the stored densities and writes the blocks,
 *          heightmaps and fluid post-processing in vanilla order.
 * Pass 2's aquifer decisions are what moves to the GPU in the next step. This class holds the
 * shared state and statistics; the loops live in the mixin (they need its shadowed members).
 *
 * On by default (verified block-identical to C2ME / vanilla on full Chunky runs); one chunk in
 * VERIFY_EVERY is still regenerated the vanilla way and compared, and any difference turns it off.
 * Turn off with -Drustgpuaccel.twoPass=false; also off with -Drustgpuaccel.disable=true.
 */
public final class TwoPassFill {
    private static final Logger LOGGER = LoggerFactory.getLogger("rust_gpu_accel");

    public static final boolean ENABLED = !Boolean.getBoolean("rustgpuaccel.disable")
            && !"false".equalsIgnoreCase(System.getProperty("rustgpuaccel.twoPass"));

    static {
        LOGGER.info("[RustGPU] Two-pass noise fill (aquifer on the GPU): {}", !ENABLED ? "off"
                : !NativeGpuBridge.isReady() ? "off (no GPU available, normal generation)"
                : "on (verifying 1 chunk in " + Math.max(1, Integer.getInteger("rustgpuaccel.twoPassVerifyEvery", 64)) + ")");
    }
    /** One chunk in this many is re-generated the vanilla way and compared block by block. */
    public static final int VERIFY_EVERY = Math.max(1, Integer.getInteger("rustgpuaccel.twoPassVerifyEvery", 64));

    private static volatile boolean disabled = false;
    private static final AtomicLong CHUNKS = new AtomicLong();
    private static final AtomicLong VERIFIED = new AtomicLong();
    private static final AtomicLong MISMATCHED_BLOCKS = new AtomicLong();
    private static final AtomicLong PASS1_NANOS = new AtomicLong();
    private static final AtomicLong PASS2_NANOS = new AtomicLong();
    private static final AtomicLong NEXT_LOG = new AtomicLong(System.nanoTime() + 30_000_000_000L);

    /** Per-thread scratch: densities and vein results of one chunk, in loop order. */
    public static final class Scratch {
        public double[] density = new double[0];
        public Object[] veins = new Object[0];
        public Object[] states = new Object[0];
        public boolean[] flags = new boolean[0];
        public int[] packed = new int[0];

        public void ensure(int n) {
            if (this.density.length < n) {
                this.density = new double[n];
                this.veins = new Object[n];
                this.states = new Object[n];
                this.flags = new boolean[n];
                this.packed = new int[2 * n];
            }
        }
    }

    public static final ThreadLocal<Scratch> SCRATCH = ThreadLocal.withInitial(Scratch::new);

    private TwoPassFill() {}

    /**
     * Only with the GPU: without it pass 2 falls back to a Java nearest-cell search that is slower
     * than C2ME's own aquifer, so the normal (one-pass) fill is kept.
     */
    /** Longest wait for a chunk's GPU aquifer search before deciding on the CPU instead. */
    private static final long SEARCH_TIMEOUT_MS = Math.max(100, Long.getLong("rustgpuaccel.aquiferTimeoutMs", 10_000L));
    private static volatile boolean timeoutWarned = false;

    /**
     * Waits for a chunk's GPU search; true when its results are complete. On a timeout (GPU hung
     * or lost) the late search may still write into this thread's scratch arrays, so the thread
     * gets fresh ones for its next chunks; this chunk is then decided on the CPU.
     */
    public static boolean await(java.util.concurrent.CompletableFuture<Boolean> search) {
        if (search == null) return false;
        try {
            return search.get(SEARCH_TIMEOUT_MS, java.util.concurrent.TimeUnit.MILLISECONDS);
        } catch (java.util.concurrent.TimeoutException e) {
            SCRATCH.set(new Scratch());
            if (!timeoutWarned) {
                timeoutWarned = true;
                LOGGER.warn("[RustGPU] Aquifer GPU search took over {} ms (GPU busy or hung); chunk decided on the CPU", SEARCH_TIMEOUT_MS);
            }
            return false;
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            SCRATCH.set(new Scratch());
            return false;
        } catch (java.util.concurrent.ExecutionException | java.util.concurrent.CancellationException e) {
            return false;
        }
    }

    public static boolean active() {
        return ENABLED && !disabled && NativeGpuBridge.isReady();
    }

    private static volatile boolean mixinsLogged = false;

    /**
     * Once: lists other mods' mixins on NoiseBasedChunkGenerator. The two-pass fill replaces doFill,
     * so an injection of theirs into doFill no longer runs (the self-check compares against vanilla
     * and cannot notice that). Optimisation-only mods (Noisium, C2ME) are fine; anything else is
     * worth knowing about when terrain looks different. Turn off with -Drustgpuaccel.twoPass=false.
     */
    public static void logOtherMixins(Class<?> generatorClass) {
        if (mixinsLogged) return;
        mixinsLogged = true;
        try {
            org.spongepowered.asm.mixin.transformer.ClassInfo info =
                    org.spongepowered.asm.mixin.transformer.ClassInfo.forName(generatorClass.getName().replace('.', '/'));
            if (info == null) return;
            java.util.List<String> others = new java.util.ArrayList<>();
            for (org.spongepowered.asm.mixin.extensibility.IMixinInfo m : info.getAppliedMixins()) {
                String name = m.getClassName();
                if (name.startsWith("com.gotjisan.rustgpuaccel.")) continue;
                others.add(name);
            }
            if (!others.isEmpty()) {
                LOGGER.info("[RustGPU] Two-pass fill replaces doFill; other mixins on the chunk generator (if one of them changes doFill, its change is skipped - disable with -Drustgpuaccel.twoPass=false): {}", others);
            }
        } catch (Throwable t) {
            // informational only
        }
    }

    /** True for the chunks that get a vanilla re-run for comparison. */
    public static boolean shouldVerify() {
        return (CHUNKS.incrementAndGet() - 1) % VERIFY_EVERY == 0;
    }

    public static void recordTimes(long pass1, long pass2) {
        PASS1_NANOS.addAndGet(pass1);
        PASS2_NANOS.addAndGet(pass2);
        long now = System.nanoTime();
        long due = NEXT_LOG.get();
        if (WorldgenProfiler.ENABLED && now >= due && NEXT_LOG.compareAndSet(due, now + 30_000_000_000L)) {
            long c = CHUNKS.get();
            LOGGER.info(String.format("[RustGPU] Two-pass fill: %d chunks, pass 1 (walk, or GPU-density setup) %.2f ms, pass 2 (aquifer + writes) %.2f ms per chunk | verified %d chunks, mismatched blocks %d%s",
                    c, PASS1_NANOS.get() / 1e6 / Math.max(1, c), PASS2_NANOS.get() / 1e6 / Math.max(1, c),
                    VERIFIED.get(), MISMATCHED_BLOCKS.get(), disabled ? " [DISABLED]" : ""));
            if (FastAquifer.ENABLED) LOGGER.info("[RustGPU]   " + FastAquifer.describe());
            if (BlockFill.ENABLED) LOGGER.info("[RustGPU]   " + BlockFill.describe());
            if (Prefetch.ENABLED) LOGGER.info("[RustGPU]   " + Prefetch.describe());
        }
    }

    /** The block state rule bypassed the aquifer somewhere: this setup can't be split in two. */
    public static void unsupported() {
        if (!disabled) {
            disabled = true;
            LOGGER.warn("[RustGPU] Two-pass fill: the block state rule does not go through the aquifer for every block (another mod changed it); two-pass fill disabled");
        }
    }

    /** Result of a vanilla re-run comparison; disables the two-pass fill on any difference. */
    public static void recordVerify(int mismatches, Object ours, Object vanilla, int x, int y, int z) {
        VERIFIED.incrementAndGet();
        if (mismatches == 0) return;
        MISMATCHED_BLOCKS.addAndGet(mismatches);
        LOGGER.warn("[RustGPU] Two-pass fill MISMATCH: {} blocks differ from vanilla, first at {} {} {}: ours={} vanilla={}",
                mismatches, x, y, z, ours, vanilla);
        if (!disabled) {
            disabled = true;
            LOGGER.warn("[RustGPU] Two-pass fill disabled for the rest of the session");
        }
    }
}
