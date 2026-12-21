package com.gotjisan.rustgpuaccel.nativebridge;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import net.minecraft.world.level.levelgen.DensityFunction;

import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.ConcurrentLinkedQueue;
import java.util.concurrent.atomic.AtomicLong;

/**
 * Cell-corner values of one "corner program": a router program that sits inside an interpolated
 * marker and whose only inputs are flat_cache markers. Such a program depends on the seed and the
 * block position only, so the corners NoiseChunk interpolates between can be computed for a whole
 * group of chunks in ONE GPU batch - 3x3 chunks = 13 x 13 x 49 corners in the overworld, shared
 * edges counted once - instead of one round trip per chunk (or per slice).
 *
 * Works the same with and without C2ME DFC: whoever asks the program for corner points (NoiseChunk
 * interpolators, NoiseChunkMixin's grid precompute, or DFC's compiled code calling it as a
 * delegate node) is served from here. Values are exactly the program's (vanilla) values;
 * RouterVerifier spot-checks groups against the CPU.
 *
 * Disable with -Drustgpuaccel.cornerCache=false.
 */
final class CornerCache {
    private static final Logger LOGGER = LoggerFactory.getLogger("rust_gpu_accel");

    static final boolean ENABLED = !"false".equalsIgnoreCase(System.getProperty("rustgpuaccel.cornerCache"));
    /**
     * Without C2ME DFC the per-chunk path is faster (chunks already run their GPU batches in
     * parallel; grouping made 8 of 9 chunks wait - measured 107 vs ~200 chunks/s). So outside
     * DFC mode corner caches are only used with -Drustgpuaccel.cornerCache=true.
     */
    static final boolean FORCED = Boolean.getBoolean("rustgpuaccel.cornerCache");
    /** Chunks per group side. */
    static final int GROUP = Math.max(1, Integer.getInteger("rustgpuaccel.cornerGroup", 3));
    /** Groups kept (LRU-ish, oldest computed is dropped first). 128 groups ~ 8.5 MB in the overworld. */
    static final int MAX_GROUPS = Math.max(8, Integer.getInteger("rustgpuaccel.cornerGroups", 128));

    private final RouterProgram program;
    private final DensityFunction rawOriginal;
    /** The program's flat_cache inputs as installed (un-bound markers; compute = wrapped value). */
    private final DensityFunction[] rawInputs;
    private final int minY;
    private final int cellW;
    private final int cellH;
    private final int ny;       // corners along y
    private final int nxz;      // corners along x and z per group
    private final int points;   // nxz * nxz * ny

    private final ConcurrentHashMap<Long, CompletableFuture<double[]>> groups = new ConcurrentHashMap<>();
    private final ConcurrentLinkedQueue<Long> order = new ConcurrentLinkedQueue<>();

    final AtomicLong groupsComputed = new AtomicLong();
    final AtomicLong groupsOnCpu = new AtomicLong();
    final AtomicLong pointsServed = new AtomicLong();
    final AtomicLong batchesServed = new AtomicLong();
    final AtomicLong gpuNanos = new AtomicLong();
    final AtomicLong inputNanos = new AtomicLong();
    /** Threads that found their group still being computed by another thread and had to wait. */
    final AtomicLong waits = new AtomicLong();
    final AtomicLong waitNanos = new AtomicLong();

    private CornerCache(RouterProgram program, DensityFunction rawOriginal, DensityFunction[] rawInputs,
                        int minY, int height, int cellW, int cellH) {
        this.program = program;
        this.rawOriginal = rawOriginal;
        this.rawInputs = rawInputs;
        this.minY = minY;
        this.cellW = cellW;
        this.cellH = cellH;
        this.ny = height / cellH + 1;
        this.nxz = GROUP * 16 / cellW + 1;
        this.points = this.nxz * this.nxz * this.ny;
    }

    /** Null if the geometry does not allow it (or the batch would not fit the GPU buffers). */
    static CornerCache create(RouterProgram program, DensityFunction rawOriginal, DensityFunction[] rawInputs,
                              int minY, int height, int cellW, int cellH) {
        if (!ENABLED || cellW <= 0 || cellH <= 0 || 16 % cellW != 0 || height % cellH != 0) return null;
        CornerCache c = new CornerCache(program, rawOriginal, rawInputs, minY, height, cellW, cellH);
        if (c.points > NativeGpuBridge.MAX_BATCH_ELEMENTS) {
            LOGGER.info("[RustGPU] Corner cache off for {}: {} corners per group exceed the batch limit", program.summary, c.points);
            return null;
        }
        return c;
    }

    private static long key(int gx, int gz) {
        return ((long) gx << 32) ^ (gz & 0xFFFFFFFFL);
    }

    private boolean aligned(int x, int y, int z) {
        return Math.floorMod(x, this.cellW) == 0 && Math.floorMod(z, this.cellW) == 0
                && Math.floorMod(y - this.minY, this.cellH) == 0
                && y >= this.minY && (y - this.minY) / this.cellH < this.ny;
    }

    /**
     * Serves a whole fillArray from the cache if every point is a cell corner; computes the group
     * of the chunk the batch starts in if needed (one GPU batch for GROUP x GROUP chunks).
     * Returns false if this batch is not a corner batch (the caller evaluates it normally).
     */
    boolean tryFill(double[] out, DensityFunction.ContextProvider cp) {
        int len = out.length;
        if (len == 0) return false;
        int minX = Integer.MAX_VALUE;
        int minZ = Integer.MAX_VALUE;
        int[] xs = new int[len];
        int[] ys = new int[len];
        int[] zs = new int[len];
        for (int i = 0; i < len; i++) {
            DensityFunction.FunctionContext c = cp.forIndex(i);
            int x = c.blockX();
            int y = c.blockY();
            int z = c.blockZ();
            if (!this.aligned(x, y, z)) return false;
            xs[i] = x;
            ys[i] = y;
            zs[i] = z;
            if (x < minX) minX = x;
            if (z < minZ) minZ = z;
        }
        // The group of the chunk the batch starts in contains the whole chunk incl. its far edge.
        int gx = Math.floorDiv(Math.floorDiv(minX, 16), GROUP);
        int gz = Math.floorDiv(Math.floorDiv(minZ, 16), GROUP);
        int baseX = gx * GROUP * 16;
        int baseZ = gz * GROUP * 16;
        for (int i = 0; i < len; i++) {
            int ix = (xs[i] - baseX) / this.cellW;
            int iz = (zs[i] - baseZ) / this.cellW;
            if (ix < 0 || ix >= this.nxz || iz < 0 || iz >= this.nxz) return false; // spans groups
        }
        double[] grid = this.group(gx, gz);
        if (grid == null) return false;
        for (int i = 0; i < len; i++) {
            int ix = (xs[i] - baseX) / this.cellW;
            int iz = (zs[i] - baseZ) / this.cellW;
            int iy = (ys[i] - this.minY) / this.cellH;
            out[i] = grid[(ix * this.nxz + iz) * this.ny + iy];
        }
        this.pointsServed.addAndGet(len);
        this.batchesServed.incrementAndGet();
        return true;
    }

    /** Single point: served only if its group is already computed (never starts a GPU batch). */
    double lookup(int x, int y, int z) {
        if (!this.aligned(x, y, z)) return Double.NaN;
        int cx = Math.floorDiv(x, 16);
        int cz = Math.floorDiv(z, 16);
        for (int dgx = 0; dgx <= 1; dgx++) {
            for (int dgz = 0; dgz <= 1; dgz++) {
                // A corner on a group's far edge also belongs to the previous group.
                int gx = Math.floorDiv(cx, GROUP) - dgx;
                int gz = Math.floorDiv(cz, GROUP) - dgz;
                CompletableFuture<double[]> f = this.groups.get(key(gx, gz));
                if (f == null || !f.isDone() || f.isCompletedExceptionally()) continue;
                double[] grid = f.getNow(null);
                if (grid == null) continue;
                int ix = (x - gx * GROUP * 16) / this.cellW;
                int iz = (z - gz * GROUP * 16) / this.cellW;
                if (ix < 0 || ix >= this.nxz || iz < 0 || iz >= this.nxz) continue;
                return grid[(ix * this.nxz + iz) * this.ny + (y - this.minY) / this.cellH];
            }
        }
        return Double.NaN;
    }

    /**
     * Single point: from any computed group; if none has it yet and it is a corner, computes the
     * group of its chunk (C2ME's DFC may ask its delegate nodes point by point).
     */
    double get(int x, int y, int z) {
        double v = this.lookup(x, y, z);
        if (!Double.isNaN(v) || !this.aligned(x, y, z)) return v;
        int gx = Math.floorDiv(Math.floorDiv(x, 16), GROUP);
        int gz = Math.floorDiv(Math.floorDiv(z, 16), GROUP);
        double[] grid = this.group(gx, gz);
        if (grid == null) return Double.NaN;
        int ix = (x - gx * GROUP * 16) / this.cellW;
        int iz = (z - gz * GROUP * 16) / this.cellW;
        this.pointsServed.incrementAndGet();
        return grid[(ix * this.nxz + iz) * this.ny + (y - this.minY) / this.cellH];
    }

    /**
     * The corners of one chunk (BlockFill): {@code nxzChunk x nxzChunk x nyChunk} values starting at
     * block (chunkMinX, minYBlock, chunkMinZ), copied into dst[off..] as [x][z][y]. Computes the
     * chunk's group if needed. False if the chunk's corners are not all inside one group.
     */
    boolean chunkCorners(int chunkMinX, int minYBlock, int chunkMinZ, int nxzChunk, int nyChunk, double[] dst, int off) {
        if (Math.floorMod(minYBlock - this.minY, this.cellH) != 0 || minYBlock < this.minY) return false;
        int oy = (minYBlock - this.minY) / this.cellH;
        if (oy + nyChunk > this.ny) return false;
        int gx = Math.floorDiv(Math.floorDiv(chunkMinX, 16), GROUP);
        int gz = Math.floorDiv(Math.floorDiv(chunkMinZ, 16), GROUP);
        int ox = (chunkMinX - gx * GROUP * 16) / this.cellW;
        int oz = (chunkMinZ - gz * GROUP * 16) / this.cellW;
        if (ox + nxzChunk > this.nxz || oz + nxzChunk > this.nxz) return false;
        double[] grid = this.group(gx, gz);
        if (grid == null) return false;
        for (int ix = 0; ix < nxzChunk; ix++) {
            for (int iz = 0; iz < nxzChunk; iz++) {
                System.arraycopy(grid, ((ox + ix) * this.nxz + (oz + iz)) * this.ny + oy,
                        dst, off + (ix * nxzChunk + iz) * nyChunk, nyChunk);
            }
        }
        this.pointsServed.addAndGet((long) nxzChunk * nxzChunk * nyChunk);
        this.batchesServed.incrementAndGet();
        return true;
    }

    private double[] group(int gx, int gz) {
        long k = key(gx, gz);
        CompletableFuture<double[]> f = this.groups.get(k);
        if (f == null) {
            CompletableFuture<double[]> mine = new CompletableFuture<>();
            f = this.groups.putIfAbsent(k, mine);
            if (f == null) {
                f = mine;
                this.order.add(k);
                this.evict();
                try {
                    mine.complete(this.compute(gx, gz));
                } catch (Throwable t) {
                    LOGGER.warn("[RustGPU] Corner group {} {} failed: {}", gx, gz, t.toString());
                    this.groups.remove(k, mine);
                    mine.complete(null);
                }
            }
        }
        try {
            if (!f.isDone()) {
                long t0 = System.nanoTime();
                double[] r = f.join();
                this.waits.incrementAndGet();
                this.waitNanos.addAndGet(System.nanoTime() - t0);
                return r;
            }
            return f.join();
        } catch (Throwable t) {
            return null;
        }
    }

    private void evict() {
        while (this.groups.size() > MAX_GROUPS) {
            Long old = this.order.poll();
            if (old == null) return;
            this.groups.remove(old);
        }
    }

    private record Pt(int blockX, int blockY, int blockZ) implements DensityFunction.FunctionContext {}

    /** All corners of a group: flat_cache inputs per column on the CPU, the program on the GPU. */
    private double[] compute(int gx, int gz) {
        int baseX = gx * GROUP * 16;
        int baseZ = gz * GROUP * 16;
        int stride = this.rawInputs.length;
        int n = this.nxz;

        // Inputs are flat_cache markers: value at (x, 0, z) of the column (NoiseChunk.FlatCache).
        long tIn = System.nanoTime();
        double[] colInputs = new double[n * n * stride];
        for (int ix = 0; ix < n; ix++) {
            for (int iz = 0; iz < n; iz++) {
                Pt col = new Pt(baseX + ix * this.cellW, 0, baseZ + iz * this.cellW);
                for (int c = 0; c < stride; c++) {
                    DensityFunction in = this.rawInputs[c];
                    DensityFunction f = in instanceof MarkerInfo m ? m.rustgpu$markerWrapped() : in;
                    colInputs[(ix * n + iz) * stride + c] = f.compute(col);
                }
            }
        }

        this.inputNanos.addAndGet(System.nanoTime() - tIn);
        double[] out = new double[this.points];
        long t0 = System.nanoTime();
        boolean ok = RustGpuDensityFunction.runCornerBatch(this.program, baseX, this.minY, baseZ,
                n, this.ny, this.cellW, this.cellH, colInputs, out);
        if (ok) {
            this.gpuNanos.addAndGet(System.nanoTime() - t0);
            this.groupsComputed.incrementAndGet();
            this.verify(baseX, baseZ, out);
        } else {
            // GPU unavailable: exact CPU values (slow path, keeps the cache semantics).
            for (int ix = 0; ix < n; ix++) {
                for (int iz = 0; iz < n; iz++) {
                    for (int iy = 0; iy < this.ny; iy++) {
                        out[(ix * n + iz) * this.ny + iy] = this.rawOriginal.compute(
                                new Pt(baseX + ix * this.cellW, this.minY + iy * this.cellH, baseZ + iz * this.cellW));
                    }
                }
            }
            this.groupsOnCpu.incrementAndGet();
        }
        return out;
    }

    /** Cross-checks a sample of a computed group against the CPU (RouterVerifier policy). */
    private void verify(int baseX, int baseZ, double[] out) {
        RouterVerifier v = this.program.verifier;
        if (!v.shouldCheck()) return;
        int samples = 64;
        double[] gpu = new double[samples];
        double[] cpu = new double[samples];
        int n = this.nxz;
        for (int s = 0; s < samples; s++) {
            int idx = (int) ((long) s * (this.points - 1) / (samples - 1));
            int iy = idx % this.ny;
            int iz = (idx / this.ny) % n;
            int ix = idx / this.ny / n;
            gpu[s] = out[idx];
            cpu[s] = this.rawOriginal.compute(new Pt(baseX + ix * this.cellW, this.minY + iy * this.cellH, baseZ + iz * this.cellW));
        }
        if (!v.compare(gpu, cpu, samples, baseX, this.minY, baseZ)) {
            // Never hand out a group that disagrees with vanilla: recompute it exactly on the CPU.
            for (int ix = 0; ix < n; ix++) {
                for (int iz = 0; iz < n; iz++) {
                    for (int iy = 0; iy < this.ny; iy++) {
                        out[(ix * n + iz) * this.ny + iy] = this.rawOriginal.compute(
                                new Pt(baseX + ix * this.cellW, this.minY + iy * this.cellH, baseZ + iz * this.cellW));
                    }
                }
            }
        }
    }

    String describe() {
        long g = this.groupsComputed.get();
        long w = this.waits.get();
        long all = g + this.groupsOnCpu.get();
        return String.format(" | corner groups %d (cpu %d): inputs %.1f ms + gpu %.1f ms per group, waits %d (%.1f ms avg), served %d batches / %d pts",
                g, this.groupsOnCpu.get(),
                all == 0 ? 0.0 : this.inputNanos.get() / 1e6 / all,
                g == 0 ? 0.0 : this.gpuNanos.get() / 1e6 / g,
                w, w == 0 ? 0.0 : this.waitNanos.get() / 1e6 / w,
                this.batchesServed.get(), this.pointsServed.get());
    }
}
