package com.gotjisan.rustgpuaccel.nativebridge;

import net.minecraft.util.Mth;
import net.minecraft.world.level.ChunkPos;
import net.minecraft.world.level.chunk.ChunkAccess;
import net.minecraft.world.level.levelgen.NoiseChunk;
import net.minecraft.world.level.levelgen.NoiseGeneratorSettings;
import net.minecraft.world.level.levelgen.NoiseSettings;
import net.minecraft.world.level.levelgen.RandomState;

import java.lang.ref.Cleaner;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ConcurrentLinkedQueue;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicLong;

/**
 * Starts a chunk's GPU work (BlockFill densities and the aquifer nearest-cell search) when its
 * NoiseChunk is created - in the biomes step - instead of at the start of the noise step. By the
 * time doFill runs, the results are usually there, so the worldgen thread no longer waits for the
 * GPU. doFill takes the prefetch from the NoiseChunk; if anything does not match (other height
 * range, ...) it is dropped and doFill starts the work itself as before.
 *
 * At most {@link #MAX} prefetches are held at once (each keeps ~1.6 MB of result arrays until
 * its noise step; -Drustgpuaccel.prefetchMax=N). Off with -Drustgpuaccel.prefetch=false.
 */
public final class Prefetch {
    public static final boolean ENABLED = !"false".equalsIgnoreCase(System.getProperty("rustgpuaccel.prefetch"));
    /**
     * 64 measured best: a heap-scaled limit (194 with this test's heap) prefetched more chunks
     * but the whole run got slower (40 s instead of 31 s; every worldgen step slowed down).
     */
    static final int MAX = Math.max(1, Integer.getInteger("rustgpuaccel.prefetchMax", 64));

    private static final AtomicInteger IN_FLIGHT = new AtomicInteger();
    private static final Cleaner CLEANER = Cleaner.create();
    /** > 0 while doFill creates NoiseChunks of its own (verification): no prefetch for those. */
    private static final ThreadLocal<int[]> SUPPRESS = ThreadLocal.withInitial(() -> new int[1]);

    private static final AtomicLong STARTED = new AtomicLong();
    private static final AtomicLong USED = new AtomicLong();
    private static final AtomicLong MISMATCHED = new AtomicLong();
    private static final AtomicLong FULL = new AtomicLong();
    private static final AtomicLong ABANDONED = new AtomicLong();
    private static final AtomicLong READY_AT_USE = new AtomicLong();

    private static final ConcurrentLinkedQueue<double[]> DENSITY_POOL = new ConcurrentLinkedQueue<>();
    private static final ConcurrentLinkedQueue<int[]> PACKED_POOL = new ConcurrentLinkedQueue<>();

    public final int minX, minZ, minCellY;
    public final ChunkLayout layout;
    public final double[] density;
    public final int[] packed;
    public final BlockFill.Job job;
    public final FastAquifer fast;
    public final CompletableFuture<Boolean> search;
    private final Ticket ticket;

    private Prefetch(int minX, int minZ, int minCellY, ChunkLayout layout, double[] density, int[] packed,
                     BlockFill.Job job, FastAquifer fast, CompletableFuture<Boolean> search, Ticket ticket) {
        this.minX = minX;
        this.minZ = minZ;
        this.minCellY = minCellY;
        this.layout = layout;
        this.density = density;
        this.packed = packed;
        this.job = job;
        this.fast = fast;
        this.search = search;
        this.ticket = ticket;
    }

    /** Counts a prefetch out of IN_FLIGHT exactly once (used, dropped, or its NoiseChunk collected). */
    private static final class Ticket implements Runnable {
        final AtomicBoolean done = new AtomicBoolean();
        volatile boolean used;

        @Override
        public void run() {
            if (this.done.compareAndSet(false, true)) {
                IN_FLIGHT.decrementAndGet();
                if (!this.used) ABANDONED.incrementAndGet();
            }
        }
    }

    /** Duck interface on NoiseChunk (NoiseChunkMixin). */
    public interface Holder {
        Prefetch rustgpu$takePrefetch();

        void rustgpu$setPrefetch(Prefetch p);
    }

    /** For NoiseChunks doFill makes itself (verification): they must not start a prefetch. */
    public static void suppress(boolean on) {
        SUPPRESS.get()[0] += on ? 1 : -1;
    }

    /** Called when NoiseBasedChunkGenerator.createNoiseChunk returns. */
    public static void start(NoiseChunk noiseChunk, ChunkAccess chunk, RandomState randomState, NoiseGeneratorSettings settings) {
        if (!ENABLED || noiseChunk == null || SUPPRESS.get()[0] > 0 || !TwoPassFill.active()) return;
        if (!(((Object) noiseChunk) instanceof Holder holder)) return;
        // Same height range as fillFromNoise -> doFill(minCellY, cellCountY).
        NoiseSettings ns = settings.noiseSettings().clampToHeightAccessor(chunk.getHeightAccessorForGeneration());
        int cellW = ns.getCellWidth();
        int cellH = ns.getCellHeight();
        if (cellW <= 0 || cellH <= 0 || 16 % cellW != 0) return;
        int minCellY = Mth.floorDiv(ns.minY(), cellH);
        int cellCountY = Mth.floorDiv(ns.height(), cellH);
        if (cellCountY <= 0) return;
        if (IN_FLIGHT.incrementAndGet() > MAX) {
            IN_FLIGHT.decrementAndGet();
            FULL.incrementAndGet();
            return;
        }
        Ticket ticket = new Ticket();
        boolean registered = false;
        try {
            ChunkLayout layout = ChunkLayout.of(cellW, cellH, cellCountY);
            int total = layout.total;
            ChunkPos pos = chunk.getPos();
            int minX = pos.getMinBlockX();
            int minZ = pos.getMinBlockZ();
            int minY = minCellY * cellH;
            double[] density = takeDensity(total);
            int[] packed = takePacked(2 * total);

            BlockFill.Job job = null;
            if (BlockFill.active()) {
                BlockFill.Plan plan = BlockFill.plan(randomState, settings);
                if (plan != null) job = BlockFill.start(plan, noiseChunk, minX, minCellY, minZ, layout, density);
            }
            FastAquifer fast = FastAquifer.create(noiseChunk.aquifer(),
                    minX, minY, minZ, minX + 15, minY + cellCountY * cellH - 1, minZ + 15);
            CompletableFuture<Boolean> search = fast == null ? null
                    : fast.searchGpuAsync(layout, minX, minY, minZ, packed);
            if (job == null && search == null) return;
            holder.rustgpu$setPrefetch(new Prefetch(minX, minZ, minCellY, layout, density, packed, job, fast, search, ticket));
            CLEANER.register(noiseChunk, ticket);
            registered = true;
            STARTED.incrementAndGet();
        } catch (Throwable t) {
            // Prefetch is an optimisation only: doFill does the work itself.
        } finally {
            if (!registered) {
                ticket.used = true;
                ticket.run();
            }
        }
    }

    /**
     * doFill: the NoiseChunk's prefetch if it was made for exactly this fill, else null (a
     * mismatching one is dropped; it only ever writes into its own arrays).
     */
    public static Prefetch take(NoiseChunk noiseChunk, int minX, int minZ, int minCellY, int cellCountY, int cellW, int cellH) {
        if (!(((Object) noiseChunk) instanceof Holder holder)) return null;
        Prefetch p = holder.rustgpu$takePrefetch();
        if (p == null) return null;
        if (p.minX != minX || p.minZ != minZ || p.minCellY != minCellY || p.layout.cellCountY != cellCountY
                || p.layout.cellW != cellW || p.layout.cellH != cellH) {
            MISMATCHED.incrementAndGet();
            p.ticket.used = true;
            p.ticket.run();
            return null;
        }
        USED.incrementAndGet();
        if ((p.job == null || p.job.isDone()) && (p.search == null || p.search.isDone())) READY_AT_USE.incrementAndGet();
        return p;
    }

    /** doFill is done with it: arrays go back to the pool unless a GPU task might still write. */
    public static void finish(Prefetch p) {
        p.ticket.used = true;
        p.ticket.run();
        boolean quiet = (p.job == null || p.job.isDone()) && (p.search == null || p.search.isDone());
        if (quiet) {
            if (DENSITY_POOL.size() < MAX) DENSITY_POOL.offer(p.density);
            if (PACKED_POOL.size() < MAX) PACKED_POOL.offer(p.packed);
        }
    }

    private static double[] takeDensity(int n) {
        double[] a;
        while ((a = DENSITY_POOL.poll()) != null) {
            if (a.length == n) return a;
        }
        return new double[n];
    }

    private static int[] takePacked(int n) {
        int[] a;
        while ((a = PACKED_POOL.poll()) != null) {
            if (a.length == n) return a;
        }
        return new int[n];
    }

    public static String describe() {
        return String.format("Prefetch (GPU work started in the biomes step): %d started, %d used (%d already finished when the noise step came), %d mismatched, %d skipped (limit %d), %d never used, %d held now",
                STARTED.get(), USED.get(), READY_AT_USE.get(), MISMATCHED.get(), FULL.get(), MAX, ABANDONED.get(), IN_FLIGHT.get());
    }
}
