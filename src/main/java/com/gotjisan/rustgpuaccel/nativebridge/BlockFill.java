package com.gotjisan.rustgpuaccel.nativebridge;

import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.levelgen.Beardifier;
import net.minecraft.world.level.levelgen.DensityFunction;
import net.minecraft.world.level.levelgen.DensityFunctions;
import net.minecraft.world.level.levelgen.NoiseChunk;
import net.minecraft.world.level.levelgen.NoiseGeneratorSettings;
import net.minecraft.world.level.levelgen.NoiseRouter;
import net.minecraft.world.level.levelgen.NoiseSettings;
import net.minecraft.world.level.levelgen.OreVeinifier;
import net.minecraft.world.level.levelgen.RandomState;
import net.minecraft.world.level.levelgen.blending.Blender;
import net.minecraft.world.level.levelgen.PositionalRandomFactory;
import net.minecraft.util.KeyDispatchDataCodec;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.lang.ref.WeakReference;
import java.lang.reflect.Field;
import java.lang.reflect.Method;
import java.lang.reflect.Modifier;
import java.nio.ByteBuffer;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.RejectedExecutionException;
import java.util.concurrent.atomic.AtomicLong;

/**
 * Final density of every block of a chunk on the GPU, replacing pass 1 of the two-pass fill (the
 * CPU walk over the NoiseChunk).
 *
 * Vanilla computes each block's final density by interpolating cell-corner values of the
 * "interpolated" markers (trilinear, Mth.lerp3 while it fills cache_all_in_cell) and combining
 * them with a little arithmetic (squeeze, min with the noodle caves, ...), then adds the
 * beardifier (structure terrain adaptation). Here:
 *   - the corner grids of every interpolated marker are made per chunk: the big terrain program
 *     from its CornerCache (already on the GPU, groups of 3x3 chunks), the small ones (noodle
 *     caves, ore veins) on the CPU from the same functions vanilla uses;
 *   - one block program (RouterCompiler.compileBlock: the per-block part of final_density, every
 *     interpolated marker = op 22) runs for all blocks of the chunk on the GPU, in vanilla's
 *     interpolation order, in double precision;
 *   - the beardifier is added on the CPU (only when structures are near), and the ore veins are
 *     decided by vanilla's own OreVeinifier code, fed with the same interpolated values (plain
 *     Java, exact) - only for the blocks the aquifer leaves to it, as in vanilla.
 *
 * Chunks it cannot do exactly (blending with old terrain, unusual geometry) and routers it cannot
 * compile simply use pass 1. Checks: the first chunks compare every block's density and vein
 * with a vanilla pass-1 walk; the two-pass fill's block-by-block verification keeps running, and
 * any block difference turns this path off for the session.
 *
 * Off with -Drustgpuaccel.gpuDensity=false.
 */
public final class BlockFill {
    private static final Logger LOGGER = LoggerFactory.getLogger("rust_gpu_accel");

    public static final boolean ENABLED = !"false".equalsIgnoreCase(System.getProperty("rustgpuaccel.gpuDensity"));
    /** Interpolation order of the final density: 0 = Mth.lerp3 (vanilla's cell fill), 1 = updateForY/X/Z. */
    static final int FINAL_MODE = "axis".equalsIgnoreCase(System.getProperty("rustgpuaccel.gpuDensityInterp")) ? 1 : 0;
    /** The first chunks whose densities and veins are compared with a vanilla pass-1 walk. */
    /**
     * Small corner programs (noodle caves, ore veins) on the GPU too. Off by default: measured
     * slower (35 s instead of 31-32 s for 16k chunks on an RTX 5070, whose f64 rate is low and
     * which also renders the game) - the GPU, not the CPU, is the tighter resource there.
     * -Drustgpuaccel.gpuSmallCorners=true to try on GPUs with fast f64.
     */
    static final boolean GPU_SMALL_CORNERS = Boolean.getBoolean("rustgpuaccel.gpuSmallCorners");
    static final int CHECK_CHUNKS = Math.max(0, Integer.getInteger("rustgpuaccel.gpuDensityCheckChunks", 32));

    private static volatile boolean disabled = false;

    private static final ExecutorService POOL = Executors.newFixedThreadPool(
            Math.max(2, Integer.getInteger("rustgpuaccel.densityThreads", 16)), r -> {
                Thread t = new Thread(r, "RustGPU-density");
                t.setDaemon(true);
                return t;
            });

    // ---- stats ----
    private static final AtomicLong JOBS = new AtomicLong();
    private static final AtomicLong SKIP_BLENDED = new AtomicLong();
    private static final AtomicLong SKIP_GEOMETRY = new AtomicLong();
    private static final AtomicLong SKIP_CORNERS = new AtomicLong();
    private static final AtomicLong GPU_FAILED = new AtomicLong();
    private static final AtomicLong CORNER_NANOS = new AtomicLong();
    private static final AtomicLong GPU_NANOS = new AtomicLong();
    private static final AtomicLong BATCHES = new AtomicLong();
    private static final AtomicLong BEARD_CHUNKS = new AtomicLong();
    private static final AtomicLong BEARD_UNBOUNDED = new AtomicLong();
    private static final AtomicLong CHECKED = new AtomicLong();
    private static final AtomicLong CHECK_BLOCKS = new AtomicLong();
    private static final AtomicLong CHECK_DENSITY_DIFF = new AtomicLong();
    private static final AtomicLong CHECK_VEIN_DIFF = new AtomicLong();
    private static volatile double checkMaxDiff = 0.0;

    private BlockFill() {}

    public static boolean active() {
        return ENABLED && !disabled && NativeGpuBridge.routerReady();
    }

    /** Turns the GPU densities off for the rest of the session (pass 1 is used again). */
    static void disable(String why) {
        if (!disabled) {
            disabled = true;
            LOGGER.warn("[RustGPU] GPU block densities disabled for the rest of the session: {}", why);
        }
    }

    // =============================================================================================
    // Plan: per RandomState (dimension + seed)
    // =============================================================================================

    /** Where the corner grid of one interpolated marker comes from. */
    private interface Source {
        /** Fills nxz * nxz * ny corners of the chunk at dst[off..] ([x][z][y]); false = not possible. */
        boolean fill(Plan p, int minX, int minY, int minZ, double[] dst, int off);

        String describe();
    }

    /** A corner program with a CornerCache (the terrain): copied from its group. */
    private record CacheSource(CornerCache cache) implements Source {
        @Override
        public boolean fill(Plan p, int minX, int minY, int minZ, double[] dst, int off) {
            return this.cache.chunkCorners(minX, minY, minZ, p.nxz, p.ny, dst, off);
        }

        @Override
        public String describe() {
            return "gpu-corners";
        }
    }

    /** A plain function without markers (noodle caves, veins): evaluated at the corners like vanilla's slices. */
    private record CpuSource(DensityFunction function) implements Source {
        @Override
        public boolean fill(Plan p, int minX, int minY, int minZ, double[] dst, int off) {
            Pos ctx = new Pos();
            int i = off;
            for (int ix = 0; ix < p.nxz; ix++) {
                ctx.x = minX + ix * p.cellW;
                for (int iz = 0; iz < p.nxz; iz++) {
                    ctx.z = minZ + iz * p.cellW;
                    for (int iy = 0; iy < p.ny; iy++) {
                        ctx.y = minY + iy * p.cellH;
                        dst[i++] = this.function.compute(ctx);
                    }
                }
            }
            return true;
        }

        @Override
        public String describe() {
            return "cpu-corners";
        }
    }

    /** Mutable block position (blender: empty - BlendFill only runs for unblended chunks). */
    private static final class Pos implements DensityFunction.FunctionContext {
        int x, y, z;

        @Override
        public int blockX() {
            return this.x;
        }

        @Override
        public int blockY() {
            return this.y;
        }

        @Override
        public int blockZ() {
            return this.z;
        }
    }

    public static final class Plan {
        final int cellW, cellH, nxz, ny, noiseMinY, gridSize;
        RouterProgram program;
        Source[] sources;     // final density grids first, then vein toggle, vein ridged
        int finalGrids;
        boolean veins;
        NoiseChunk.BlockStateFiller veinFiller;
        /** Outside [veinMinY, veinMaxY] vanilla's vein rule always returns null (no vein type reaches there). */
        int veinMinY = Integer.MIN_VALUE, veinMaxY = Integer.MAX_VALUE;
        /** Vein grid that is vein_toggle itself (vanilla: a plain interpolated marker); -1: an expression. */
        int toggleGrid = -1;
        String failure;

        Plan(NoiseSettings ns) {
            this.cellW = ns.getCellWidth();
            this.cellH = ns.getCellHeight();
            this.nxz = this.cellW > 0 ? 16 / this.cellW + 1 : 0;
            this.ny = this.cellH > 0 ? ns.height() / this.cellH + 1 : 0;
            this.noiseMinY = ns.minY();
            this.gridSize = this.nxz * this.nxz * this.ny;
        }
    }

    private record PlanEntry(WeakReference<NoiseRouter> router, Plan plan) {}

    private static final List<PlanEntry> PLANS = new ArrayList<>();
    /** Most recently used plan (most chunks come from one dimension): skips the lock. */
    private static volatile PlanEntry lastPlan;

    /** The plan for this RandomState, built on first use; null if this router can't use the GPU path. */
    public static Plan plan(RandomState randomState, NoiseGeneratorSettings settings) {
        NoiseRouter router = ((Object) randomState) instanceof GpuRouterHolder h ? h.rustgpu$gpuRouter() : null;
        if (router == null) return null;
        PlanEntry last = lastPlan;
        if (last != null && last.router().get() == router) return last.plan().failure == null ? last.plan() : null;
        synchronized (PLANS) {
            PLANS.removeIf(e -> e.router().get() == null);
            for (PlanEntry e : PLANS) {
                if (e.router().get() == router) {
                    lastPlan = e;
                    return e.plan().failure == null ? e.plan() : null;
                }
            }
            Plan p;
            try {
                p = build(router, randomState, settings);
            } catch (Throwable t) {
                p = new Plan(settings.noiseSettings());
                p.failure = "exception: " + t;
            }
            PlanEntry entry = new PlanEntry(new WeakReference<>(router), p);
            PLANS.add(entry);
            lastPlan = entry;
            if (p.failure == null) {
                StringBuilder src = new StringBuilder();
                for (Source s : p.sources) src.append(src.length() == 0 ? "" : ", ").append(s.describe());
                LOGGER.info("[RustGPU] GPU block densities: on for this dimension | block program {} | corner grids: {}{}",
                        p.program.summary, src, p.veins ? " (after the first " + p.finalGrids + ": ore veins, y " + p.veinMinY + ".." + p.veinMaxY + ")" : "");
            } else {
                LOGGER.info("[RustGPU] GPU block densities: not used for this dimension ({}); normal pass 1", p.failure);
            }
            return p.failure == null ? p : null;
        }
    }

    private static Plan build(NoiseRouter router, RandomState randomState, NoiseGeneratorSettings settings) {
        NoiseSettings ns = settings.noiseSettings();
        Plan p = new Plan(ns);
        if (p.cellW <= 0 || p.cellH <= 0 || 16 % p.cellW != 0 || ns.height() % p.cellH != 0) {
            p.failure = "unusual cell geometry";
            return p;
        }
        RouterCompiler.BlockResult br = RouterCompiler.compileBlock(router.finalDensity(),
                p.cellW, p.cellH, p.nxz, p.ny, FINAL_MODE);
        if (br == null) {
            p.failure = "final density: " + RouterCompiler.lastReason();
            return p;
        }
        List<Source> sources = new ArrayList<>();
        for (DensityFunction marker : br.interps()) {
            Source s = source(marker, ns, p);
            if (s == null) return p;
            sources.add(s);
        }
        p.finalGrids = sources.size();

        if (settings.oreVeinsEnabled()) {
            // vein_toggle / vein_ridged are small expressions over interpolated markers (vanilla:
            // ridged = -0.08 + max(|interp A|, |interp B|)). They stay vanilla's own functions;
            // only their interpolated markers become grid lookups (GridFn), interpolated in plain
            // Java exactly like NoiseChunk's interpolators.
            List<DensityFunction> veinMarkers = new ArrayList<>();
            DensityFunction toggle = replaceInterpolated(router.veinToggle(), veinMarkers);
            DensityFunction ridged = replaceInterpolated(router.veinRidged(), veinMarkers);
            String why = impurity(toggle);
            if (why == null) why = impurity(ridged);
            if (why != null) {
                p.failure = "ore vein functions: " + why;
                return p;
            }
            DensityFunction gap = router.veinGap();
            why = impurity(gap);
            if (why != null) {
                p.failure = "vein gap: " + why;
                return p;
            }
            for (DensityFunction m : veinMarkers) {
                Source vs = source(m, ns, p);
                if (vs == null) return p;
                sources.add(vs);
            }
            NoiseChunk.BlockStateFiller filler = createVeinifier(toggle, ridged, gap, randomState.oreRandom());
            if (filler == null) {
                p.failure = "OreVeinifier.create not found";
                return p;
            }
            p.veins = true;
            p.veinFiller = filler;
            if (unholder(toggle) instanceof GridFn g) p.toggleGrid = g.which;
            int[] range = veinRange();
            if (range != null) {
                p.veinMinY = range[0];
                p.veinMaxY = range[1];
            }
        }
        if ((long) sources.size() * p.gridSize * 8 > (long) NativeGpuBridge.MAX_BATCH_ELEMENTS * NativeGpuBridge.MAX_SPLINE_COORDS * 4) {
            p.failure = "corner grids too big";
            return p;
        }
        if (BEARDIFIER_FIELD == null) {
            p.failure = "NoiseChunk.beardifier not found";
            return p;
        }
        p.program = br.program();
        p.sources = sources.toArray(new Source[0]);
        return p;
    }

    private static DensityFunction unholder(DensityFunction f) {
        while (f instanceof DensityFunctions.HolderHolder hh && hh.function().isBound()) f = hh.function().value();
        return f;
    }

    /**
     * A copy of {@code f} with every interpolated marker replaced by a GridFn reading vein grid
     * k (k = its index in {@code markers}, where the marker is added).
     */
    private static DensityFunction replaceInterpolated(DensityFunction f, List<DensityFunction> markers) {
        return f.mapAll(g -> {
            if (g instanceof MarkerInfo m && m.rustgpu$markerKind() == MarkerInfo.INTERPOLATED) {
                int k = markers.size();
                markers.add(g);
                return new GridFn(k, g.minValue(), g.maxValue());
            }
            return g;
        });
    }

    private static Source source(DensityFunction marker, NoiseSettings ns, Plan p) {
        DensityFunction child = unholder(((MarkerInfo) marker).rustgpu$markerWrapped());
        // blend_density passes the value through unchanged with an empty blender (blended chunks
        // are not done here, see start).
        if (BLEND_DENSITY != null && BLEND_DENSITY.isInstance(child)) {
            DensityFunction in = blendInput(child);
            if (in == null) {
                p.failure = "blend_density input not readable";
                return null;
            }
            child = unholder(in);
        }
        if (child instanceof RustGpuDensityFunction w) {
            RouterProgram prog = w.program();
            CornerCache cc = prog.corners;
            if (cc == null && allFlatCache(w.inputs())) {
                cc = CornerCache.create(prog, w.original(), w.inputs(), ns.minY(), ns.height(), p.cellW, p.cellH);
            }
            if (cc != null) return new CacheSource(cc);
        }
        String why = impurity(child);
        if (why != null) {
            p.failure = "interpolated marker over " + RouterCompiler.name(child) + ": " + why;
            return null;
        }
        if (GPU_SMALL_CORNERS) {
            // No markers inside: its corners depend on the position only, so it can be a corner
            // program of its own (one GPU batch per 3x3 chunks, spot-checked against the CPU).
            RouterProgram prog = RouterCompiler.compileStandalone(child);
            if (prog != null) {
                CornerCache cc = CornerCache.create(prog, child, new DensityFunction[0], ns.minY(), ns.height(), p.cellW, p.cellH);
                if (cc != null) return new CacheSource(cc);
            }
        }
        return new CpuSource(child);
    }

    private static boolean allFlatCache(DensityFunction[] inputs) {
        for (DensityFunction in : inputs) {
            if (!(in instanceof MarkerInfo m) || m.rustgpu$markerKind() != MarkerInfo.FLAT_CACHE) return false;
        }
        return true;
    }

    /**
     * Null if {@code f} gives vanilla's per-chunk values when computed directly at a position (no
     * cache or interpolation markers - NoiseChunk would bind those per chunk - and no beardifier);
     * else the reason. Looks inside our GPU wrappers too.
     */
    private static String impurity(DensityFunction f) {
        String[] why = new String[1];
        scan(f, why, 0);
        return why[0];
    }

    private static void scan(DensityFunction f, String[] why, int depth) {
        if (why[0] != null) return;
        if (depth > 8) {
            why[0] = "too deeply nested";
            return;
        }
        f.mapAll(g -> {
            if (why[0] != null) return g;
            if (g instanceof MarkerInfo m) {
                if (m.rustgpu$markerKind() != MarkerInfo.CACHE_ONCE) why[0] = "contains a cache marker (kind " + m.rustgpu$markerKind() + ")";
            } else if (g instanceof DensityFunctions.MarkerOrMarked) {
                why[0] = "contains a marker";
            } else if (g instanceof DensityFunctions.BeardifierOrMarker) {
                why[0] = "contains the beardifier";
            } else if (g instanceof RustGpuDensityFunction w) {
                scan(w.original(), why, depth + 1);
                for (DensityFunction in : w.inputs()) scan(in, why, depth + 1);
            }
            return g;
        });
    }

    // =============================================================================================
    // Job: one chunk
    // =============================================================================================

    public static final class Job {
        private final Plan plan;
        private final int minX, minY, minZ;
        private final double[] grids;
        private final DensityFunction beard; // null: no structure pieces near, adds 0.0
        private final CompletableFuture<Boolean> gpu;
        private final VeinCtx ctx = new VeinCtx();
        /** Per cell: 1 = no vein can be in it, 2 = ask the vein rule, 0 = not looked at yet. */
        private byte[] veinCells;

        private Job(Plan plan, int minX, int minY, int minZ, double[] grids, DensityFunction beard,
                    CompletableFuture<Boolean> gpu) {
            this.plan = plan;
            this.minX = minX;
            this.minY = minY;
            this.minZ = minZ;
            this.grids = grids;
            this.beard = beard;
            this.gpu = gpu;
            this.ctx.job = this;
        }

        /** True once the densities are finished (or failed). */
        public boolean isDone() {
            return this.gpu.isDone();
        }

        /** Waits for the GPU; false: the densities are not there (use pass 1). */
        public boolean await() {
            long t0 = System.nanoTime();
            boolean ok = TwoPassFill.await(this.gpu);
            GPU_NANOS.addAndGet(System.nanoTime() - t0);
            if (!ok) GPU_FAILED.incrementAndGet();
            return ok;
        }

        /**
         * final_density + beardifier for the whole chunk (vanilla: add(finalDensity, beardifier)).
         * Only blocks near a structure piece are asked: everywhere else the beardifier is exactly 0.
         */
        public void addBeard(double[] density, ChunkLayout layout) {
            if (this.beard == null) return;
            int[] box = beardBox(this.beard);
            int x0 = 0, x1 = 15, y0 = 0, y1 = Integer.MAX_VALUE, z0 = 0, z1 = 15;
            if (box != null) {
                x0 = box[0] - this.minX;
                x1 = box[3] - this.minX;
                y0 = box[1] - this.minY;
                y1 = box[4] - this.minY;
                z0 = box[2] - this.minZ;
                z1 = box[5] - this.minZ;
            } else {
                BEARD_UNBOUNDED.incrementAndGet();
            }
            int[] rx = layout.rx, ry = layout.ry, rz = layout.rz;
            for (int i = 0; i < layout.total; i++) {
                int y = ry[i], x = rx[i], z = rz[i];
                if (y < y0 || y > y1 || x < x0 || x > x1 || z < z0 || z > z1) continue;
                density[i] = density[i] + this.beard(this.minX + x, this.minY + y, this.minZ + z);
            }
        }

        /** False: {@link #vein} is null at this block without asking the vein rule. */
        public boolean veinPossible(int x, int y, int z) {
            return this.plan.veins && y >= this.plan.veinMinY && y <= this.plan.veinMaxY
                    && !(this.plan.toggleGrid >= 0 && this.veinless(x - this.minX, y - this.minY, z - this.minZ));
        }

        /** The beardifier at a block (0.0 without structure pieces near, like vanilla's empty one). */
        public double beard(int x, int y, int z) {
            if (this.beard == null) return 0.0;
            this.ctx.x = x;
            this.ctx.y = y;
            this.ctx.z = z;
            return this.beard.compute(this.ctx);
        }

        /** Vanilla's ore vein rule (OreVeinifier) at a block; null = no vein block. */
        public BlockState vein(int x, int y, int z) {
            if (!this.veinPossible(x, y, z)) return null;
            this.ctx.x = x;
            this.ctx.y = y;
            this.ctx.z = z;
            return this.plan.veinFiller.calculate(this.ctx);
        }

        /**
         * The vein rule needs |vein_toggle| >= 0.4 before anything else (its height term only lowers
         * the value). An interpolated value never exceeds the corners it comes from, so a cell whose
         * eight corners are all below that has no vein: nearly every cell.
         */
        private boolean veinless(int rx, int ry, int rz) {
            Plan p = this.plan;
            int off = (rx / p.cellW * p.nxz + rz / p.cellW) * p.ny + ry / p.cellH;
            if (this.veinCells == null) this.veinCells = new byte[p.gridSize];
            byte known = this.veinCells[off];
            if (known == 0) {
                int b = (p.finalGrids + p.toggleGrid) * p.gridSize + off;
                int dx = p.nxz * p.ny, dz = p.ny;
                known = small(b) && small(b + 1) && small(b + dz) && small(b + dz + 1) && small(b + dx) && small(b + dx + 1)
                        && small(b + dx + dz) && small(b + dx + dz + 1) ? (byte) 1 : (byte) 2;
                this.veinCells[off] = known;
            }
            return known == 1;
        }

        /** Clearly below 0.4 (the margin is far larger than any rounding in the interpolation). */
        private boolean small(int i) {
            return Math.abs(this.grids[i]) < 0.399999;
        }

        /** Interpolated value of vein grid {@code which}, updateForY/X/Z order (NoiseInterpolator.value). */
        double veinValue(int which) {
            Plan p = this.plan;
            int off = (p.finalGrids + which) * p.gridSize;
            int rx = this.ctx.x - this.minX;
            int ry = this.ctx.y - this.minY;
            int rz = this.ctx.z - this.minZ;
            int cx = rx / p.cellW, cy = ry / p.cellH, cz = rz / p.cellW;
            double fx = (double) (rx - cx * p.cellW) / (double) p.cellW;
            double fy = (double) (ry - cy * p.cellH) / (double) p.cellH;
            double fz = (double) (rz - cz * p.cellW) / (double) p.cellW;
            double[] g = this.grids;
            int b00 = off + (cx * p.nxz + cz) * p.ny + cy;
            int b10 = b00 + p.nxz * p.ny;
            int b01 = b00 + p.ny;
            int b11 = b10 + p.ny;
            // NoiseChunk.NoiseInterpolator: updateForY, updateForX, updateForZ (Mth.lerp)
            double xz00 = lerp(fy, g[b00], g[b00 + 1]);
            double xz10 = lerp(fy, g[b10], g[b10 + 1]);
            double xz01 = lerp(fy, g[b01], g[b01 + 1]);
            double xz11 = lerp(fy, g[b11], g[b11 + 1]);
            double z0 = lerp(fx, xz00, xz10);
            double z1 = lerp(fx, xz01, xz11);
            return lerp(fz, z0, z1);
        }

        /**
         * Compares this chunk's densities (after the beardifier) and veins with a vanilla pass-1
         * walk of the same chunk; only statistics and a log line, the block check decides.
         */
        public void check(double[] density, double[] walkDensity, Object[] walkVeins, ChunkLayout layout) {
            int total = layout.total;
            int[] rx = layout.rx, ry = layout.ry, rz = layout.rz;
            int dDiff = 0, vDiff = 0, first = -1;
            double max = 0.0;
            for (int i = 0; i < total; i++) {
                if (Double.doubleToRawLongBits(density[i]) != Double.doubleToRawLongBits(walkDensity[i])) {
                    dDiff++;
                    max = Math.max(max, Math.abs(density[i] - walkDensity[i]));
                    if (first < 0) first = i;
                }
                if (this.vein(this.minX + rx[i], this.minY + ry[i], this.minZ + rz[i]) != walkVeins[i]) vDiff++;
            }
            long n = CHECKED.incrementAndGet();
            CHECK_BLOCKS.addAndGet(total);
            CHECK_DENSITY_DIFF.addAndGet(dDiff);
            CHECK_VEIN_DIFF.addAndGet(vDiff);
            if (max > checkMaxDiff) checkMaxDiff = max;
            // Last-bit density differences are expected (the GPU may fuse multiply-adds); the
            // totals are in describe(). Per-chunk lines only for the first chunks and for veins.
            if (vDiff > 0 || n <= 3 || n == CHECK_CHUNKS) {
                LOGGER.info("[RustGPU] GPU block densities check #{}: {} blocks, densities differing {} (max {}){}, veins differing {}",
                        n, total, dDiff, max,
                        first >= 0 ? String.format(" first at %d %d %d: gpu %s vanilla %s",
                                this.minX + rx[first], this.minY + ry[first], this.minZ + rz[first],
                                density[first], walkDensity[first]) : "",
                        vDiff);
            }
        }
    }

    private static double lerp(double delta, double start, double end) {
        return start + delta * (end - start); // Mth.lerp
    }

    /** Position for the vein rule and the beardifier; the vein grids read the job through it. */
    private static final class VeinCtx implements DensityFunction.FunctionContext {
        Job job;
        int x, y, z;

        @Override
        public int blockX() {
            return this.x;
        }

        @Override
        public int blockY() {
            return this.y;
        }

        @Override
        public int blockZ() {
            return this.z;
        }
    }

    /** An interpolated marker of vein_toggle / vein_ridged: its interpolated value at the VeinCtx's block. */
    private static final class GridFn implements DensityFunction {
        private final int which;
        private final double min, max;

        GridFn(int which, double min, double max) {
            this.which = which;
            this.min = min;
            this.max = max;
        }

        @Override
        public double compute(FunctionContext context) {
            if (context instanceof VeinCtx c) return c.job.veinValue(this.which);
            throw new IllegalStateException("GPU block densities: vein grid read outside a job");
        }

        @Override
        public void fillArray(double[] array, ContextProvider provider) {
            provider.fillAllDirectly(array, this);
        }

        @Override
        public DensityFunction mapAll(Visitor visitor) {
            return visitor.apply(this);
        }

        @Override
        public double minValue() {
            return this.min;
        }

        @Override
        public double maxValue() {
            return this.max;
        }

        @Override
        public KeyDispatchDataCodec<? extends DensityFunction> codec() {
            return DensityFunctions.zero().codec();
        }
    }

    /** Should this chunk's densities also be compared with a pass-1 walk (first chunks)? */
    public static boolean wantCheck() {
        return CHECKED.get() < CHECK_CHUNKS;
    }

    /**
     * Starts the GPU densities of a chunk into density[0..layout.total) (doFill's loop order).
     * Everything heavy (corner grids, GPU batches) runs on helper threads; this only checks that
     * the chunk can be done exactly here. Null when it can't (use pass 1).
     */
    public static Job start(Plan plan, NoiseChunk noiseChunk, int minX, int minCellY, int minZ,
                            ChunkLayout layout, double[] density) {
        int cellW = layout.cellW, cellH = layout.cellH;
        int minY = minCellY * cellH;
        if (cellW != plan.cellW || cellH != plan.cellH || minY != plan.noiseMinY || layout.cellCountY + 1 != plan.ny) {
            SKIP_GEOMETRY.incrementAndGet();
            return null;
        }
        // Blending with old terrain changes the corner values per chunk (and blend_alpha/offset):
        // those chunks keep the vanilla walk.
        if (noiseChunk.getBlender() != Blender.empty()) {
            SKIP_BLENDED.incrementAndGet();
            return null;
        }
        DensityFunction beard;
        try {
            beard = beardifierOf(noiseChunk);
        } catch (Throwable t) {
            disable("beardifier not readable: " + t);
            return null;
        }
        if (beard != null) BEARD_CHUNKS.incrementAndGet();

        double[] grids = new double[plan.sources.length * plan.gridSize];
        int total = layout.total;
        int batch = NativeGpuBridge.MAX_BATCH_ELEMENTS;
        int tasks = (total + batch - 1) / batch;
        int gridLen = plan.finalGrids * plan.gridSize;
        CompletableFuture<Boolean> all;
        try {
            all = CompletableFuture.supplyAsync(() -> {
                long t0 = System.nanoTime();
                try {
                    for (int k = 0; k < plan.sources.length; k++) {
                        if (!plan.sources[k].fill(plan, minX, minY, minZ, grids, k * plan.gridSize)) {
                            SKIP_CORNERS.incrementAndGet();
                            return false;
                        }
                    }
                } catch (Throwable t) {
                    disable("corner grids failed: " + t);
                    return false;
                }
                CORNER_NANOS.addAndGet(System.nanoTime() - t0);
                return true;
            }, POOL).thenCompose(ok -> {
                if (!ok) return CompletableFuture.completedFuture(false);
                @SuppressWarnings("unchecked")
                CompletableFuture<Boolean>[] parts = new CompletableFuture[tasks];
                for (int t = 0; t < tasks; t++) {
                    int off = t * batch;
                    int len = Math.min(batch, total - off);
                    parts[t] = CompletableFuture.supplyAsync(() -> {
                        try {
                            return runBatch(plan, minX, minY, minZ, grids, gridLen, layout, off, len, density);
                        } catch (Throwable e) {
                            LOGGER.warn("[RustGPU] GPU block densities batch failed", e);
                            return false;
                        }
                    }, POOL);
                }
                return CompletableFuture.allOf(parts).thenApply(v -> {
                    for (CompletableFuture<Boolean> f : parts) {
                        if (!f.join()) return false;
                    }
                    return true;
                });
            });
        } catch (RejectedExecutionException e) {
            return null;
        }
        JOBS.incrementAndGet();
        return new Job(plan, minX, minY, minZ, grids, beard, all);
    }

    /** One GPU batch: blocks [off, off + len) of the layout. */
    private static boolean runBatch(Plan plan, int minX, int minY, int minZ, double[] grids, int gridLen,
                                    ChunkLayout layout, int off, int len, double[] density) {
        NativeGpuBridge.Frame frame = NativeGpuBridge.enterFrame();
        if (frame == null) return false;
        try {
            // No points: the kernel derives each block from its index (router64.wgsl layout_point).
            ByteBuffer ptBuf = frame.points(16);
            ByteBuffer gridBuf = frame.coords(gridLen * 8);
            gridBuf.asDoubleBuffer().put(0, grids, 0, gridLen);
            ByteBuffer outBuf = frame.out(len * 8);
            ByteBuffer dataBuf = frame.routerData();
            RouterProgram prog = plan.program;
            prog.writeData(dataBuf, minX, minY, minZ);
            // rdata[10] = geometry block + 1 (compileBlock puts it right after the header),
            // rdata[11] = layout index of this batch's first block
            dataBuf.asDoubleBuffer().put(10, RouterProgram.HEADER + 1).put(11, off);

            int[] bases = NativeGpuBridge.acquireRouter(frame, prog);
            if (bases == null) return false;
            boolean ok;
            try {
                ok = NativeGpuBridge.dispatchRouterGridBatch(ptBuf, len, gridBuf, gridLen,
                        dataBuf, prog.data.length, bases[0], bases[1], prog.opCount, bases[2], bases[3],
                        prog.levelJobs, outBuf);
            } finally {
                NativeGpuBridge.releaseAtlas();
            }
            if (!ok) return false;
            outBuf.asDoubleBuffer().get(0, density, off, len);
            BATCHES.incrementAndGet();
            return true;
        } finally {
            NativeGpuBridge.exitFrame();
        }
    }

    /** A block difference in the two-pass verification while this path was used. */
    public static void recordMismatch(int blocks, Object ours, Object vanilla, int x, int y, int z) {
        LOGGER.warn("[RustGPU] GPU block densities MISMATCH: {} blocks differ from vanilla, first at {} {} {}: ours={} vanilla={}",
                blocks, x, y, z, ours, vanilla);
        disable("block mismatch");
    }

    public static String describe() {
        long j = Math.max(1, JOBS.get());
        long c = CHECK_BLOCKS.get();
        return String.format("GPU block densities: %d chunks (skipped: blended %d, geometry %d, corners %d; GPU failed %d), corners %.2f ms + GPU wait %.2f ms per chunk, %d batches, %d chunks with structures (%d without a known extent) | checked %d chunks: densities differing %d of %d (max %s), veins differing %d%s",
                JOBS.get(), SKIP_BLENDED.get(), SKIP_GEOMETRY.get(), SKIP_CORNERS.get(), GPU_FAILED.get(),
                CORNER_NANOS.get() / 1e6 / j, GPU_NANOS.get() / 1e6 / j, BATCHES.get(), BEARD_CHUNKS.get(), BEARD_UNBOUNDED.get(),
                CHECKED.get(), CHECK_DENSITY_DIFF.get(), c, checkMaxDiff, CHECK_VEIN_DIFF.get(),
                disabled ? " [DISABLED]" : "");
    }

    // =============================================================================================
    // Reflection (by type, so it works with dev and production names alike)
    // =============================================================================================

    private static final Class<?> BLEND_DENSITY;
    private static final Field BLEND_INPUT;
    private static final Field BEARDIFIER_FIELD;
    private static final Method VEIN_CREATE;

    static {
        Class<?> bd = null;
        Field bi = null;
        try {
            bd = DensityFunctions.blendDensity(DensityFunctions.zero()).getClass();
            for (Field f : bd.getDeclaredFields()) {
                if (!Modifier.isStatic(f.getModifiers()) && f.getType() == DensityFunction.class) {
                    f.setAccessible(true);
                    bi = f;
                    break;
                }
            }
        } catch (Throwable t) {
            bd = null;
        }
        BLEND_DENSITY = bi != null ? bd : null;
        BLEND_INPUT = bi;

        Field bf = null;
        try {
            for (Field f : NoiseChunk.class.getDeclaredFields()) {
                Class<?> t = f.getType();
                if (!Modifier.isStatic(f.getModifiers()) && t != DensityFunction.class
                        && DensityFunction.class.isAssignableFrom(t) && t.isAssignableFrom(Beardifier.class)) {
                    f.setAccessible(true);
                    bf = f;
                    break;
                }
            }
        } catch (Throwable t) {
            bf = null;
        }
        BEARDIFIER_FIELD = bf;

        Method vc = null;
        try {
            for (Method m : OreVeinifier.class.getDeclaredMethods()) {
                Class<?>[] p = m.getParameterTypes();
                if (Modifier.isStatic(m.getModifiers()) && p.length == 4
                        && p[0] == DensityFunction.class && p[1] == DensityFunction.class && p[2] == DensityFunction.class
                        && p[3] == PositionalRandomFactory.class
                        && NoiseChunk.BlockStateFiller.class.isAssignableFrom(m.getReturnType())) {
                    m.setAccessible(true);
                    vc = m;
                    break;
                }
            }
        } catch (Throwable t) {
            vc = null;
        }
        VEIN_CREATE = vc;
    }

    /**
     * [lowest, highest] y of any OreVeinifier.VeinType (vanilla: -60..50), from the enum's int
     * fields (min and max over all of them, so the field order does not matter); null if unknown.
     */
    private static int[] veinRange() {
        try {
            int lo = Integer.MAX_VALUE, hi = Integer.MIN_VALUE;
            int found = 0;
            Class<?> veinType = null;
            for (Class<?> c : OreVeinifier.class.getDeclaredClasses()) {
                if (c.isEnum()) veinType = c;
            }
            if (veinType == null) return null;
            for (Object t : veinType.getEnumConstants()) {
                for (Field f : veinType.getDeclaredFields()) {
                    if (Modifier.isStatic(f.getModifiers()) || f.getType() != int.class) continue;
                    f.setAccessible(true);
                    int v = f.getInt(t);
                    lo = Math.min(lo, v);
                    hi = Math.max(hi, v);
                    found++;
                }
            }
            return found >= 2 && lo <= hi ? new int[]{lo, hi} : null;
        } catch (Throwable t) {
            return null;
        }
    }

    private static DensityFunction blendInput(DensityFunction blendDensity) {
        try {
            return BLEND_INPUT == null ? null : (DensityFunction) BLEND_INPUT.get(blendDensity);
        } catch (Throwable t) {
            return null;
        }
    }

    private static NoiseChunk.BlockStateFiller createVeinifier(DensityFunction toggle, DensityFunction ridged,
                                                              DensityFunction gap, PositionalRandomFactory random) {
        if (VEIN_CREATE == null) return null;
        try {
            return (NoiseChunk.BlockStateFiller) VEIN_CREATE.invoke(null, toggle, ridged, gap, random);
        } catch (Throwable t) {
            LOGGER.warn("[RustGPU] OreVeinifier.create failed: {}", t.toString());
            return null;
        }
    }

    /**
     * The chunk's beardifier, or null when it has no structure pieces/junctions (vanilla's then
     * adds exactly 0.0).
     */
    private static DensityFunction beardifierOf(NoiseChunk noiseChunk) throws IllegalAccessException {
        Object b = BEARDIFIER_FIELD.get(noiseChunk);
        // DensityFunctions.BeardifierMarker (no structures) always gives 0.0.
        if (!(b instanceof Beardifier)) return null;
        {
            boolean any = false;
            boolean sawIterator = false;
            for (Field f : iteratorFields()) {
                Object it = f.get(b);
                if (it instanceof it.unimi.dsi.fastutil.objects.ObjectListIterator<?> li) {
                    sawIterator = true;
                    if (li.hasNext() || li.hasPrevious()) any = true;
                }
            }
            if (sawIterator && !any) return null;
        }
        return (DensityFunction) b;
    }

    /** How far a piece or junction reaches: the beard kernel is 24 wide, burying ends at 6 (12 when halved). */
    private static final int BEARD_REACH = 12;
    private static volatile Field[] beardFields;

    /**
     * {minX, minY, minZ, maxX, maxY, maxZ} outside which the beardifier is exactly 0, from its
     * pieces and junctions. Null (= anywhere) when it holds anything that is not vanilla's, such as
     * the longer-reaching pieces some structure mods add.
     */
    private static int[] beardBox(DensityFunction beardifier) {
        if (beardifier.getClass() != Beardifier.class) return null;
        try {
            Field[] fields = beardFields;
            if (fields == null) {
                List<Field> l = new ArrayList<>();
                for (Field f : Beardifier.class.getDeclaredFields()) {
                    if (Modifier.isStatic(f.getModifiers()) || f.getType().isPrimitive()) continue;
                    f.setAccessible(true);
                    l.add(f);
                }
                beardFields = fields = l.toArray(new Field[0]);
            }
            int[] box = {Integer.MAX_VALUE, Integer.MAX_VALUE, Integer.MAX_VALUE,
                    Integer.MIN_VALUE, Integer.MIN_VALUE, Integer.MIN_VALUE};
            int iterators = 0;
            for (Field f : fields) {
                Object v = f.get(beardifier);
                if (v == null) continue;
                if (v instanceof it.unimi.dsi.fastutil.objects.ObjectListIterator<?> li) {
                    iterators++;
                    boolean known = true;
                    while (li.hasPrevious()) li.previous();
                    while (li.hasNext()) known &= grow(box, li.next());
                    while (li.hasPrevious()) li.previous(); // compute() expects it at the start
                    if (!known) return null;
                } else if (v instanceof Object[] array) {
                    for (Object o : array) {
                        if (o != null && !grow(box, o)) return null;
                    }
                } else {
                    return null;
                }
            }
            return iterators >= 2 ? box : null;
        } catch (Throwable t) {
            return null;
        }
    }

    private static boolean grow(int[] box, Object o) {
        if (o instanceof Beardifier.Rigid r) {
            net.minecraft.world.level.levelgen.structure.BoundingBox b = r.box();
            int ground = b.minY() + r.groundLevelDelta();
            grow(box, b.minX(), Math.min(b.minY(), ground), b.minZ(), b.maxX(), Math.max(b.maxY(), ground), b.maxZ());
            return true;
        }
        if (o instanceof net.minecraft.world.level.levelgen.structure.pools.JigsawJunction j) {
            int x = j.getSourceX(), y = j.getSourceGroundY(), z = j.getSourceZ();
            grow(box, x, y, z, x, y, z);
            return true;
        }
        return false;
    }

    private static void grow(int[] box, int x0, int y0, int z0, int x1, int y1, int z1) {
        box[0] = Math.min(box[0], x0 - BEARD_REACH);
        box[1] = Math.min(box[1], y0 - BEARD_REACH);
        box[2] = Math.min(box[2], z0 - BEARD_REACH);
        box[3] = Math.max(box[3], x1 + BEARD_REACH);
        box[4] = Math.max(box[4], y1 + BEARD_REACH);
        box[5] = Math.max(box[5], z1 + BEARD_REACH);
    }

    private static volatile List<Field> beardIterators;

    private static List<Field> iteratorFields() {
        List<Field> l = beardIterators;
        if (l == null) {
            l = new ArrayList<>();
            for (Field f : Beardifier.class.getDeclaredFields()) {
                if (!Modifier.isStatic(f.getModifiers())
                        && it.unimi.dsi.fastutil.objects.ObjectListIterator.class.isAssignableFrom(f.getType())) {
                    f.setAccessible(true);
                    l.add(f);
                }
            }
            beardIterators = l;
        }
        return l;
    }
}
