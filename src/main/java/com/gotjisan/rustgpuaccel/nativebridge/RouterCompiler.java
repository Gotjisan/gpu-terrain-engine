package com.gotjisan.rustgpuaccel.nativebridge;

import net.minecraft.core.Holder;
import net.minecraft.util.CubicSpline;
import net.minecraft.util.Mth;
import net.minecraft.world.level.levelgen.DensityFunction;
import net.minecraft.world.level.levelgen.DensityFunctions;
import net.minecraft.world.level.levelgen.synth.NormalNoise;

import java.io.ByteArrayOutputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.ArrayList;
import java.util.IdentityHashMap;
import java.util.List;

/**
 * Compiles a density-function subtree into a single GPU program for {@code main_router}.
 *
 * Supported on the GPU: constants, Ap2 (add/mul/min/max), MulOrAdd, Clamp, Mapped, RangeChoice,
 * YClampedGradient, Noise, ShiftedNoise, ShiftA/ShiftB/Shift and Spline.
 * Everything else - most importantly every cache/interpolation MARKER, blending and beardifier -
 * becomes an INPUT: it is evaluated on the CPU through its own fillArray() and fed to the kernel
 * as a column. Markers must stay CPU-side so NoiseChunk (or C2ME) can bind them per chunk and
 * interpolation keeps producing exactly the vanilla values.
 */
public final class RouterCompiler {
    static final int MAX_INPUTS = 31;
    static final int MAX_STACK = 64;
    static final int MAX_OPS = 4096;
    static final int MAX_SPLINE_NODES = 4096;
    static final int MAX_SPLINE_TABLES = 8192;
    static final int MAX_PROGRAM_PERM_TABLES = 2048;
    /** A program without noise/spline needs at least this many arithmetic ops to be worth a GPU trip. */
    static final int MIN_ARITH = Math.max(1, Integer.getInteger("rustgpuaccel.routerMinArith", 8));
    /**
     * Minimum noise octaves for a noise-only program. Measured in-game: a lone 6-octave shifted
     * noise never beat the CPU (GPU ~160-540 us/batch vs ~24 ns per octave-sample on the CPU).
     */
    static final int MIN_OCTAVES = Math.max(1, Integer.getInteger("rustgpuaccel.routerMinOctaves", 8));

    private RouterCompiler() {}

    /** Identity of an emitted noise descriptor (plan compared by identity: one plan per NormalNoise). */
    private record NoiseKey(ExactNoisePlan plan, double sx, double sy, double sz, int mapping, double outMult,
                            boolean precompute, double src0, double src1, double src2) {}

    private static final class Ctx {
        final DensityFunction root;
        final List<DensityFunction> inputs = new ArrayList<>();
        /** Programs of nested wrappers that this compile saw through (they become redundant). */
        final java.util.Set<RouterProgram> inlined = java.util.Collections.newSetFromMap(new IdentityHashMap<>());
        final IdentityHashMap<DensityFunction, Integer> inputIdx = new IdentityHashMap<>();
        final List<int[]> ops = new ArrayList<>();
        final ByteArrayOutputStream perm = new ByteArrayOutputStream();
        int permTables;
        int octaves;
        int noises;
        int blendeds;
        /**
         * The program's f64 data block (binding 4 of router64.wgsl): a header (batch origin and
         * shared constants, filled per batch), then constants, noise descriptors/levels and
         * BlendedNoise blocks, all referenced by index from the ops.
         */
        final List<Double> data = new ArrayList<>(java.util.Collections.nCopies(RouterProgram.HEADER, 0.0));
        final java.util.HashMap<Long, Integer> constIdx = new java.util.HashMap<>();
        /** Level-parallel pre-pass jobs (4 doubles each), see router64_levels. */
        final List<double[]> jobs = new ArrayList<>();
        /** Data indices holding a jobBase (noise desc + 9, blended block + 5), reset if jobs overflow. */
        final List<Integer> jobBaseSlots = new ArrayList<>();
        /**
         * Shared subtrees (e.g. sloped_cheese is used three times in final_density) contain the
         * same noises again: one descriptor - and one set of pre-pass levels - per distinct use.
         */
        final java.util.HashMap<NoiseKey, Integer> noiseDescs = new java.util.HashMap<>();
        final IdentityHashMap<BlendedNoiseInfo, Integer> blendedBlocks = new IdentityHashMap<>();

        int cnst(double v) {
            return this.constIdx.computeIfAbsent(Double.doubleToRawLongBits(v), k -> {
                this.data.add(v);
                return this.data.size() - 1;
            });
        }
        final List<int[]> splineNodes = new ArrayList<>();   // {opType, coordIdx, count, payload}
        final List<float[]> splineTable = new ArrayList<>(); // {location, derivative}
        int splines;
        int arith;
        int depth;
        int maxDepth;
        String reason; // first failure reason (diagnostics)
        String splineWhy; // why the last spline shape was rejected (diagnostics)
        final java.util.TreeMap<String, Integer> stats = new java.util.TreeMap<>(); // what became what

        void stat(String k) {
            this.stats.merge(k, 1, Integer::sum);
        }

        Ctx(DensityFunction root) {
            this.root = root;
        }

        // ---- block mode (compileBlock) ----
        /** Interpolated markers read the chunk's corner grids (op 22); no CPU inputs allowed. */
        boolean block;
        int blockMode;
        int gridSize;
        int geo;
        final List<DensityFunction> interps = new ArrayList<>();
        final IdentityHashMap<DensityFunction, Integer> interpIdx = new IdentityHashMap<>();

        boolean push(int delta) {
            this.depth += delta;
            if (this.depth > this.maxDepth) this.maxDepth = this.depth;
            if (this.depth > MAX_STACK) return fail("stack>" + MAX_STACK);
            if (this.depth < 0) return fail("stack-underflow");
            return true;
        }

        boolean fail(String r) {
            if (this.reason == null) this.reason = r;
            return false;
        }

        void op(int op, int arg, int p0, int p1) {
            this.ops.add(new int[]{op, arg, p0, p1});
            if (op >= 2) this.arith++;
        }
    }

    private static final ThreadLocal<String> LAST_REASON = new ThreadLocal<>();
    private static final ThreadLocal<String> LAST_STATS = new ThreadLocal<>();
    private static final ThreadLocal<Integer> LAST_SIZE = new ThreadLocal<>();

    /** Op count + leaf/noise breakdown of the last compile on this thread (diagnostics only). */
    public static String lastStats() {
        String s = LAST_STATS.get();
        return s == null ? "" : s;
    }

    public static int lastSize() {
        Integer i = LAST_SIZE.get();
        return i == null ? 0 : i;
    }

    /** Why the last {@link #compile} on this thread returned null (diagnostics only). */
    public static String lastReason() {
        String r = LAST_REASON.get();
        return r == null ? "unknown" : r;
    }

    static String name(Object o) {
        if (o == null) return "null";
        String n = o.getClass().getName();
        int i = n.lastIndexOf('.');
        return i >= 0 ? n.substring(i + 1) : n;
    }

    /** Compiled program plus the input leaves (identity = nodes of {@code root}). */
    public record Result(RouterProgram program, DensityFunction[] inputs, java.util.Set<RouterProgram> inlined) {}

    /** Returns null when the subtree is unsupported or too small to be worth a GPU dispatch. */
    public static Result compile(DensityFunction root) {
        Ctx c = new Ctx(root);
        boolean ok;
        try {
            ok = compileNode(root, c);
        } catch (RuntimeException e) {
            ok = c.fail("exception:" + e); // never let compilation break world loading
        }
        LAST_SIZE.set(c.ops.size());
        LAST_STATS.set("ops=" + c.ops.size() + " octaves=" + c.octaves + " arith=" + c.arith + " " + c.stats);
        if (!ok) {
            LAST_REASON.set(c.reason == null ? "failed" : c.reason);
            return null;
        }

        boolean worthIt = c.octaves >= MIN_OCTAVES || c.splines > 0 || (c.noises == 0 && c.arith >= MIN_ARITH);
        if (!worthIt) {
            LAST_REASON.set("small(oct=" + c.octaves + ",arith=" + c.arith + ",noises=" + c.noises + ")");
            return null;
        }
        RouterProgram program = build(c);
        return program == null ? null : new Result(program, c.inputs.toArray(new DensityFunction[0]), c.inlined);
    }

    /**
     * Like {@link #compile} but without the "worth a GPU trip" threshold, and only for subtrees
     * with no CPU inputs at all (BlockFill's small corner programs: they run per 3x3-chunk group).
     */
    public static RouterProgram compileStandalone(DensityFunction root) {
        Ctx c = new Ctx(root);
        boolean ok;
        try {
            ok = compileNode(root, c);
        } catch (RuntimeException e) {
            ok = c.fail("exception:" + e);
        }
        if (!ok || !c.inputs.isEmpty()) {
            LAST_REASON.set(c.reason != null ? c.reason : "has CPU inputs");
            return null;
        }
        return build(c);
    }

    /** Block program plus its interpolated markers in grid order (grid k starts at k * gridSize). */
    public record BlockResult(RouterProgram program, List<DensityFunction> interps) {}

    /**
     * Compiles {@code root} for every block of a chunk (BlockFill): each interpolated marker
     * becomes op 22, which interpolates the marker's cell-corner grid (uploaded per chunk) at the
     * block, in vanilla's order ({@code mode} 0 = Mth.lerp3 as while filling cache_all_in_cell,
     * 1 = updateForY/X/Z). Anything that would need a CPU input fails the compile.
     *
     * @param nxz corners per x/z side of a chunk, {@code ny} corners along y
     */
    public static BlockResult compileBlock(DensityFunction root, int cellW, int cellH, int nxz, int ny, int mode) {
        Ctx c = new Ctx(root);
        c.block = true;
        c.blockMode = mode;
        c.gridSize = nxz * nxz * ny;
        c.geo = c.data.size();
        c.data.add((double) cellW);
        c.data.add((double) cellH);
        c.data.add((double) nxz);
        c.data.add((double) ny);
        for (int i = 0; i < cellW; i++) c.data.add((double) i / (double) cellW);
        for (int i = 0; i < cellH; i++) c.data.add((double) i / (double) cellH);
        boolean ok;
        try {
            ok = compileNode(root, c);
        } catch (RuntimeException e) {
            ok = c.fail("exception:" + e);
        }
        LAST_SIZE.set(c.ops.size());
        LAST_STATS.set("ops=" + c.ops.size() + " octaves=" + c.octaves + " arith=" + c.arith + " " + c.stats);
        if (!ok) {
            LAST_REASON.set(c.reason == null ? "failed" : c.reason);
            return null;
        }
        RouterProgram program = build(c);
        return program == null ? null : new BlockResult(program, List.copyOf(c.interps));
    }

    /** Op 22 for an interpolated marker (block mode). */
    private static boolean interp(DensityFunction node, Ctx c) {
        Integer k = c.interpIdx.get(node);
        if (k == null) {
            k = c.interps.size();
            long end = (long) (k + 1) * c.gridSize;
            if (end * 8 > (long) NativeGpuBridge.MAX_BATCH_ELEMENTS * NativeGpuBridge.MAX_SPLINE_COORDS * 4) {
                return c.fail("grids>buffer");
            }
            c.interps.add(node);
            c.interpIdx.put(node, k);
        }
        c.stat("interp");
        if (!c.push(1)) return false;
        c.op(22, k * c.gridSize, c.geo, c.blockMode);
        return true;
    }

    /** Checks the limits and packs a compiled Ctx into a program; null (LAST_REASON set) if it does not fit. */
    private static RouterProgram build(Ctx c) {
        int opCount = c.ops.size();
        String limit = opCount == 0 ? "no-ops"
                : opCount > MAX_OPS ? "ops>" + MAX_OPS
                : c.inputs.size() > MAX_INPUTS ? "inputs>" + MAX_INPUTS
                : c.maxDepth > MAX_STACK ? "stack>" + MAX_STACK
                : c.depth != 1 ? "bad-stack-end:" + c.depth
                : c.data.size() > NativeGpuBridge.MAX_ROUTER_DATA ? "data>" + NativeGpuBridge.MAX_ROUTER_DATA
                : c.permTables > MAX_PROGRAM_PERM_TABLES ? "perm>" + MAX_PROGRAM_PERM_TABLES
                : c.splineNodes.size() > NativeGpuBridge.MAX_TOTAL_SPLINE_NODES / 4 ? "spline-nodes"
                : c.splineTable.size() > NativeGpuBridge.MAX_TOTAL_SPLINE_TABLES / 4 ? "spline-tables"
                : null;
        if (limit != null) {
            LAST_REASON.set(limit);
            return null;
        }

        ByteOrder order = ByteOrder.nativeOrder();
        byte[] opBytes = new byte[opCount * 16];
        ByteBuffer ob = ByteBuffer.wrap(opBytes).order(order);
        for (int i = 0; i < opCount; i++) {
            int[] e = c.ops.get(i);
            ob.putInt(i * 16, e[0]).putInt(i * 16 + 4, e[1]).putInt(i * 16 + 8, e[2]).putInt(i * 16 + 12, e[3]);
        }

        int sn = c.splineNodes.size();
        byte[] nodeBytes = new byte[sn * 16];
        ByteBuffer nb = ByteBuffer.wrap(nodeBytes).order(order);
        for (int i = 0; i < sn; i++) {
            int[] e = c.splineNodes.get(i);
            nb.putInt(i * 16, e[0]).putInt(i * 16 + 4, e[1]).putInt(i * 16 + 8, e[2]).putInt(i * 16 + 12, e[3]);
        }
        int st = c.splineTable.size();
        byte[] tableBytes = new byte[st * 8];
        ByteBuffer tb = ByteBuffer.wrap(tableBytes).order(order);
        for (int i = 0; i < st; i++) {
            float[] e = c.splineTable.get(i);
            tb.putFloat(i * 8, e[0]).putFloat(i * 8 + 4, e[1]);
        }

        int costUnits = c.octaves + Math.max(1, (c.arith + sn) / 8);
        String summary = String.format("ops=%d noises=%d octaves=%d splines=%d inputs=%d%s%s",
                opCount, c.noises, c.octaves, c.splines, c.inputs.size(), c.blendeds > 0 ? " +blended" : "",
                c.block ? " interps=" + c.interps.size() : "");

        // Level job table (appended last). Too many jobs: run every noise serially instead.
        if (c.jobs.size() > NativeGpuBridge.LEVEL_MAX_JOBS) {
            for (int slot : c.jobBaseSlots) c.data.set(slot, -1.0);
            c.jobs.clear();
        }
        c.data.set(8, (double) c.data.size());
        c.data.set(9, (double) c.jobs.size());
        for (double[] j : c.jobs) {
            for (double v : j) c.data.add(v);
        }
        if (c.data.size() > NativeGpuBridge.MAX_ROUTER_DATA) {
            LAST_REASON.set("data>" + NativeGpuBridge.MAX_ROUTER_DATA);
            return null;
        }

        double[] data = new double[c.data.size()];
        for (int i = 0; i < data.length; i++) data[i] = c.data.get(i);

        int[] flatOps = new int[opCount * 4];
        for (int i = 0; i < opCount; i++) System.arraycopy(c.ops.get(i), 0, flatOps, i * 4, 4);
        RouterProgram program = new RouterProgram(
                flatOps, c.octaves, opBytes, opCount,
                c.perm.toByteArray(), c.permTables,
                nodeBytes, sn, tableBytes, st,
                data, c.jobs.size(), c.inputs.size(), costUnits, summary);
        return program;
    }

    // ------------------------------------------------------------------------------------------

    private static boolean pushConst(Ctx c, double v) {
        if (!c.push(1)) return false;
        c.op(0, c.cnst(v), 0, 0);
        return true;
    }

    private static boolean leaf(DensityFunction node, Ctx c) {
        if (c.block) {
            return c.fail("block-leaf:" + (node instanceof MarkerInfo m ? "Marker#" + m.rustgpu$markerKind() : name(node)));
        }
        if (node == c.root) return c.fail("root-not-compilable:" + name(node)); // would recurse forever
        c.stat("leaf:" + (node instanceof MarkerInfo m ? "Marker#" + m.rustgpu$markerKind() : name(node)));
        Integer idx = c.inputIdx.get(node);
        if (idx == null) {
            if (c.inputs.size() >= MAX_INPUTS) return c.fail("inputs>" + MAX_INPUTS);
            idx = c.inputs.size();
            c.inputs.add(node);
            c.inputIdx.put(node, idx);
        }
        if (!c.push(1)) return false;
        c.op(1, idx, 0, 0);
        return true;
    }

    private static Double constantOf(DensityFunction node) {
        if (node instanceof RustGpuDensityFunction w) return constantOf(w.original());
        if (node instanceof DensityFunctions.HolderHolder hh && hh.function().isBound()) {
            return constantOf(hh.function().value());
        }
        if (node instanceof GraphNodeAccessor acc && acc.rustgpu$nodeKind() == GraphNodeAccessor.KIND_CONSTANT) {
            return acc.rustgpu$param0();
        }
        return null;
    }

    private static boolean compileNode(DensityFunction node, Ctx c) {
        if (node == null) return c.fail("null-node");
        if (node instanceof RustGpuDensityFunction w) {
            c.inlined.add(w.program());
            return compileNode(w.original(), c);
        }
        if (node instanceof DensityFunctions.HolderHolder hh) {
            if (!hh.function().isBound()) return c.fail("unbound-holder");
            return compileNode(hh.function().value(), c);
        }
        if (node instanceof MarkerInfo m) {
            // Pure memoisation markers can be inlined: the GPU recomputes exactly the value the
            // cache would have returned. Everything that changes values (interpolation,
            // flat_cache's quart-aligned y=0 sampling) or that NoiseChunk fills eagerly anyway
            // (cache_all_in_cell) stays a CPU input.
            int kind = m.rustgpu$markerKind();
            if (c.block && kind == MarkerInfo.INTERPOLATED) return interp(node, c);
            if (kind == MarkerInfo.CACHE_ONCE) {
                return compileNode(m.rustgpu$markerWrapped(), c);
            }
            if (kind == MarkerInfo.CACHE_2D && isYIndependent(m.rustgpu$markerWrapped())) {
                // cache_2d keeps the first value of each column; identical only if y is unused.
                return compileNode(m.rustgpu$markerWrapped(), c);
            }
            return leaf(node, c);
        }
        if (node instanceof DensityFunctions.MarkerOrMarked) return leaf(node, c);
        if (node instanceof NoiseNodeAccessor n) return compileNoise(node, n, c);
        if (node instanceof DensityFunctions.Spline sp) return compileSpline(node, sp, c);
        if (node instanceof GraphNodeAccessor acc) return compileGraphNode(node, acc, c);
        if (node instanceof BlendedNoiseInfo b) return compileBlended(node, b, c);
        if (node instanceof WeirdSamplerInfo w) return compileWeird(node, w, c);
        return leaf(node, c);
    }

    /**
     * BlendedNoise (base_3d_noise): evaluated in the kernel (op 19). Data block: the five
     * multipliers/factors, then 40 levels {xo, yo, zo, table or -1} (0..7 main, 8..23 min, 24..39 max).
     */
    private static boolean compileBlended(DensityFunction node, BlendedNoiseInfo b, Ctx c) {
        BlendedNoisePlan plan = b.rustgpu$blendedPlan();
        double[] prm = b.rustgpu$blendedParams();
        byte[] tables = plan.packedTables();
        if (prm == null || prm.length != 5 || tables.length != NativeGpuBridge.BLENDED_OCTAVES * 256) {
            return leaf(node, c);
        }
        Integer existing = c.blendedBlocks.get(b);
        if (existing != null) {
            c.stat("blended-shared");
            c.op(19, existing, 0, 0);
            return c.push(1);
        }
        int block = c.data.size();
        c.blendedBlocks.put(b, block);
        for (double v : prm) c.data.add(v);
        int jobBase = c.jobs.size();
        c.data.add((double) jobBase); // block + 5: first pre-pass job of the 40 levels
        c.data.add(0.0);
        c.data.add(0.0);
        c.jobBaseSlots.add(block + 5);
        for (int i = 0; i < NativeGpuBridge.BLENDED_OCTAVES; i++) {
            c.jobs.add(new double[]{1.0, block, i, 0.0});
        }
        int tableBase = c.permTables;
        net.minecraft.world.level.levelgen.synth.ImprovedNoise[] octs = plan.octaves();
        for (int i = 0; i < NativeGpuBridge.BLENDED_OCTAVES; i++) {
            var n = octs[i];
            c.data.add(n == null ? 0.0 : n.xo);
            c.data.add(n == null ? 0.0 : n.yo);
            c.data.add(n == null ? 0.0 : n.zo);
            c.data.add(n == null ? -1.0 : (double) (tableBase + i));
        }
        c.perm.write(tables, 0, tables.length);
        c.permTables += NativeGpuBridge.BLENDED_OCTAVES;
        c.blendeds++;
        c.stat("blended");
        c.octaves += 24; // ~8 main + 16 of the 32 limit octaves run per point
        c.op(19, block, 0, 0);
        return c.push(1);
    }

    // ---- y-independence (for cache_2d inlining) -------------------------------------------------

    static boolean isYIndependent(DensityFunction node) {
        if (node == null) return false;
        if (node instanceof RustGpuDensityFunction w) return isYIndependent(w.original());
        if (node instanceof DensityFunctions.HolderHolder hh) {
            return hh.function().isBound() && isYIndependent(hh.function().value());
        }
        if (node instanceof MarkerInfo m) {
            int kind = m.rustgpu$markerKind();
            if (kind == MarkerInfo.FLAT_CACHE || kind == MarkerInfo.CACHE_2D) return true; // 2D by construction
            if (kind == MarkerInfo.CACHE_ONCE || kind == MarkerInfo.CACHE_ALL_IN_CELL) {
                return isYIndependent(m.rustgpu$markerWrapped());
            }
            return false;
        }
        if (node instanceof NoiseNodeAccessor n) {
            return switch (n.rustgpu$noiseKind()) {
                case NoiseNodeAccessor.SHIFT_A, NoiseNodeAccessor.SHIFT_B -> true;
                case NoiseNodeAccessor.NOISE -> n.rustgpu$yScale() == 0.0;
                case NoiseNodeAccessor.SHIFTED_NOISE -> n.rustgpu$yScale() == 0.0
                        && isYIndependent(n.rustgpu$shiftX())
                        && isYIndependent(n.rustgpu$shiftY())
                        && isYIndependent(n.rustgpu$shiftZ());
                default -> false;
            };
        }
        if (node instanceof DensityFunctions.Spline sp) {
            return splineYIndependent(sp.spline());
        }
        if (node instanceof GraphNodeAccessor acc) {
            int kind = acc.rustgpu$nodeKind();
            if (kind == GraphNodeAccessor.KIND_CONSTANT) return true;
            if (kind == GraphNodeAccessor.KIND_Y_GRADIENT) return false;
            DensityFunction a = acc.rustgpu$child0();
            DensityFunction b = acc.rustgpu$child1();
            DensityFunction d = acc.rustgpu$child2();
            if (a == null && b == null && d == null) return false; // unknown node kind
            return (a == null || isYIndependent(a)) && (b == null || isYIndependent(b)) && (d == null || isYIndependent(d));
        }
        return false; // unknown CPU node: assume it depends on y
    }

    private static boolean splineYIndependent(
            CubicSpline<DensityFunctions.Spline.Point, DensityFunctions.Spline.Coordinate> s) {
        if (s instanceof CubicSpline.Constant<?, ?>) return true;
        if (s instanceof CubicSpline.Multipoint<DensityFunctions.Spline.Point, DensityFunctions.Spline.Coordinate> mp) {
            Holder<DensityFunction> h = mp.coordinate().function();
            if (!h.isBound() || !isYIndependent(h.value())) return false;
            for (CubicSpline<DensityFunctions.Spline.Point, DensityFunctions.Spline.Coordinate> v : mp.values()) {
                if (!splineYIndependent(v)) return false;
            }
            return true;
        }
        return false;
    }

    // ---- noises --------------------------------------------------------------------------------

    private static boolean compileNoise(DensityFunction node, NoiseNodeAccessor n, Ctx c) {
        DensityFunction.NoiseHolder holder = n.rustgpu$noiseHolder();
        NormalNoise nn = holder == null ? null : holder.noise();
        if (nn == null) {
            // NoiseHolder.getValue() returns 0 for an absent noise (shifts are irrelevant then).
            c.stat("noise-null");
            return pushConst(c, 0.0);
        }
        ExactNoisePlan plan = ExactNoisePlan.of(nn);
        if (plan.levels() == 0) {
            c.stat("noise-empty");
            return pushConst(c, 0.0);
        }

        int kind = n.rustgpu$noiseKind();
        double sx, sy, sz;
        int mapping;
        double outMult = 1.0;
        switch (kind) {
            case NoiseNodeAccessor.NOISE, NoiseNodeAccessor.SHIFTED_NOISE -> {
                sx = n.rustgpu$xzScale();
                sy = n.rustgpu$yScale();
                sz = n.rustgpu$xzScale();
                mapping = 0;
            }
            case NoiseNodeAccessor.SHIFT_A -> { sx = sy = sz = 0.25; mapping = 1; outMult = 4.0; }
            case NoiseNodeAccessor.SHIFT_B -> { sx = sy = sz = 0.25; mapping = 2; outMult = 4.0; }
            case NoiseNodeAccessor.SHIFT -> { sx = sy = sz = 0.25; mapping = 0; outMult = 4.0; }
            default -> {
                return leaf(node, c);
            }
        }

        boolean shifted = kind == NoiseNodeAccessor.SHIFTED_NOISE;
        double[] shiftSrc = null;
        boolean precompute = true;
        if (shifted) {
            shiftSrc = new double[3];
            DensityFunction[] shifts = {n.rustgpu$shiftX(), n.rustgpu$shiftY(), n.rustgpu$shiftZ()};
            for (int k = 0; k < 3; k++) {
                int before = c.ops.size();
                if (!compileNode(shifts[k], c)) return false;
                // Precomputable only if the shift became exactly one input or constant push.
                if (c.ops.size() == before + 1 && (c.ops.get(before)[0] == 1 || c.ops.get(before)[0] == 0)) {
                    int[] o = c.ops.get(before);
                    shiftSrc[k] = o[0] == 1 ? o[1] : -(o[1] + 1.0);
                } else {
                    precompute = false;
                }
            }
        }

        c.stat("noise:" + switch (kind) {
            case NoiseNodeAccessor.NOISE -> "Noise";
            case NoiseNodeAccessor.SHIFTED_NOISE -> "Shifted";
            default -> "Shift";
        });
        int desc = emitNoise(c, plan, sx, sy, sz, mapping, outMult, precompute, shifted ? shiftSrc : null);
        c.op(shifted ? 17 : 16, desc, 0, 0);
        if (shifted) c.push(-3);
        return c.push(1);
    }

    /**
     * Appends a NormalNoise descriptor to the data block and its tables to the perm block.
     * Descriptor (10 doubles): levelsStart, nFirst, nSecond, valueFactor, sx, sy, sz, mapping,
     * outMult, 0 - followed by 8 doubles per level: xo, yo, zo, e, amp, f, table, 0.
     */
    private static int emitNoise(Ctx c, ExactNoisePlan plan, double sx, double sy, double sz, int mapping, double outMult) {
        return emitNoise(c, plan, sx, sy, sz, mapping, outMult, false, null);
    }

    /**
     * @param precompute add level-parallel pre-pass jobs for this noise (its coordinates must be
     *                   known before the interpreter runs: block position, or shifts that are
     *                   plain input columns / constants, given in {@code shiftSrc})
     */
    private static int emitNoise(Ctx c, ExactNoisePlan plan, double sx, double sy, double sz, int mapping,
                                 double outMult, boolean precompute, double[] shiftSrc) {
        NoiseKey key = new NoiseKey(plan, sx, sy, sz, mapping, outMult, precompute,
                shiftSrc != null ? shiftSrc[0] : Double.NaN,
                shiftSrc != null ? shiftSrc[1] : Double.NaN,
                shiftSrc != null ? shiftSrc[2] : Double.NaN);
        Integer existing = c.noiseDescs.get(key);
        if (existing != null) {
            c.stat("noise-shared");
            return existing;
        }
        int desc = c.data.size();
        c.noiseDescs.put(key, desc);
        int tableBase = c.permTables;
        int jobBase = precompute ? c.jobs.size() : -1;
        c.data.add((double) (desc + 16));
        c.data.add((double) plan.first.length);
        c.data.add((double) plan.second.length);
        c.data.add(plan.valueFactor);
        c.data.add(sx);
        c.data.add(sy);
        c.data.add(sz);
        c.data.add((double) mapping);
        c.data.add(outMult);
        c.data.add((double) jobBase);                         // 9
        c.data.add(shiftSrc != null ? 1.0 : 0.0);             // 10
        c.data.add(shiftSrc != null ? shiftSrc[0] : 0.0);     // 11
        c.data.add(shiftSrc != null ? shiftSrc[1] : 0.0);     // 12
        c.data.add(shiftSrc != null ? shiftSrc[2] : 0.0);     // 13
        c.data.add(0.0);
        c.data.add(0.0);
        if (precompute) c.jobBaseSlots.add(desc + 9);
        int levelIdx = 0;
        for (ExactNoisePlan.Level[] part : new ExactNoisePlan.Level[][]{plan.first, plan.second}) {
            boolean second = part == plan.second;
            for (ExactNoisePlan.Level l : part) {
                int ptr = c.data.size();
                c.data.add(l.xo());
                c.data.add(l.yo());
                c.data.add(l.zo());
                c.data.add(l.e());
                c.data.add(l.amp());
                c.data.add(l.f());
                c.data.add((double) (tableBase + l.table()));
                c.data.add(0.0);
                if (precompute) c.jobs.add(new double[]{0.0, desc, ptr, second ? 1.0 : 0.0});
                levelIdx++;
            }
        }
        c.perm.write(plan.packedTables, 0, plan.packedTables.length);
        c.permTables += plan.tableCount;
        c.octaves += plan.levels();
        c.noises++;
        return desc;
    }

    /**
     * Rarity mappers of WeirdScaledSampler as threshold tables: value[i] for the first i with
     * d < threshold[i], else the last value (NoiseRouterData.QuantizedSpaghettiRarity).
     */
    private static final double[][] RARITY_TYPE_1 = {{-0.5, 0.0, 0.5}, {0.75, 1.0, 1.5, 2.0}};         // getSpaghettiRarity3D
    private static final double[][] RARITY_TYPE_2 = {{-0.75, -0.5, 0.5, 0.75}, {0.5, 0.75, 1.0, 2.0, 3.0}}; // getSphaghettiRarity2D

    /** WeirdScaledSampler: e = rarity(input); e * |noise(x / e, y / e, z / e)| (op 21). */
    private static boolean compileWeird(DensityFunction node, WeirdSamplerInfo w, Ctx c) {
        double[][] rarity = switch (w.rustgpu$weirdType()) {
            case WeirdSamplerInfo.TYPE_1 -> RARITY_TYPE_1;
            case WeirdSamplerInfo.TYPE_2 -> RARITY_TYPE_2;
            default -> null;
        };
        DensityFunction.NoiseHolder holder = w.rustgpu$weirdNoise();
        DensityFunction input = w.rustgpu$weirdInput();
        if (rarity == null || holder == null || input == null) return leaf(node, c);
        NormalNoise nn = holder.noise();
        if (nn == null || ExactNoisePlan.of(nn).levels() == 0) {
            c.stat("weird-null-noise");
            return pushConst(c, 0.0); // e * |0|
        }
        if (!compileNode(input, c)) return false;
        int table = c.data.size();
        c.data.add((double) rarity[0].length);
        for (double t : rarity[0]) c.data.add(t);
        for (double v : rarity[1]) c.data.add(v);
        int desc = emitNoise(c, ExactNoisePlan.of(nn), 1.0, 1.0, 1.0, 0, 1.0);
        c.stat("weird");
        c.op(21, desc, table, 0);
        return true; // pops the input, pushes the result
    }

    // ---- splines -------------------------------------------------------------------------------

    private static boolean compileSpline(DensityFunction node, DensityFunctions.Spline sp, Ctx c) {
        int nodeStart = c.splineNodes.size();
        int tableStart = c.splineTable.size();
        List<DensityFunction> coords = new ArrayList<>();
        java.util.Map<DensityFunction, Integer> coordIdx = new java.util.HashMap<>(); // by equals: mapAll copies the same coordinate per nested spline
        int[] depth = new int[2]; // {current, max}

        boolean ok;
        String why = null;
        try {
            ok = compileSplineNode(sp.spline(), c, coords, coordIdx, tableStart, depth);
            if (!ok) why = "spline-shape(" + (c.splineWhy != null ? c.splineWhy : "?") + ")";
        } catch (RuntimeException e) {
            ok = false;
            why = "spline-exception:" + e;
        }
        int nodeCount = c.splineNodes.size() - nodeStart;
        int tableCount = c.splineTable.size() - tableStart;
        if (ok) {
            why = coords.isEmpty() ? "spline-no-coords"
                    : nodeCount == 0 ? "spline-empty"
                    : nodeCount > MAX_SPLINE_NODES ? "spline-nodes:" + nodeCount + ">" + MAX_SPLINE_NODES
                    : tableCount > MAX_SPLINE_TABLES ? "spline-tables:" + tableCount + ">" + MAX_SPLINE_TABLES
                    : depth[1] > MAX_STACK ? "spline-stack:" + depth[1] + ">" + MAX_STACK
                    : null;
        }
        if (!ok || why != null) {
            if (node == c.root) {
                // report the real reason instead of the generic "root-not-compilable"
                c.splineNodes.subList(nodeStart, c.splineNodes.size()).clear();
                c.splineTable.subList(tableStart, c.splineTable.size()).clear();
                return c.fail(why == null ? "spline" : why);
            }
            // roll back and evaluate this spline on the CPU instead
            c.splineNodes.subList(nodeStart, c.splineNodes.size()).clear();
            c.splineTable.subList(tableStart, c.splineTable.size()).clear();
            return leaf(node, c);
        }

        // Coordinates are pushed in index order, then the spline op pops them.
        for (DensityFunction coord : coords) {
            if (!compileNode(coord, c)) return false;
        }
        c.op(18, nodeStart, nodeCount | (coords.size() << 16), tableStart);
        c.push(-coords.size());
        c.splines++;
        return c.push(1);
    }

    private static boolean compileSplineNode(
            CubicSpline<DensityFunctions.Spline.Point, DensityFunctions.Spline.Coordinate> spline,
            Ctx c, List<DensityFunction> coords, java.util.Map<DensityFunction, Integer> coordIdx,
            int tableStart, int[] depth
    ) {
        if (spline instanceof CubicSpline.Constant<?, ?> k) {
            c.splineNodes.add(new int[]{0, 0, 0, Float.floatToRawIntBits(k.value())});
            depth[0]++;
            depth[1] = Math.max(depth[1], depth[0]);
            if (depth[0] > MAX_STACK) {
                c.splineWhy = "stack>" + MAX_STACK;
                return false;
            }
            return true;
        }
        if (spline instanceof CubicSpline.Multipoint<DensityFunctions.Spline.Point, DensityFunctions.Spline.Coordinate> mp) {
            List<CubicSpline<DensityFunctions.Spline.Point, DensityFunctions.Spline.Coordinate>> values = mp.values();
            int k = values.size();
            float[] locs = mp.locations();
            float[] derivs = mp.derivatives();
            if (k == 0 || k > MAX_STACK || locs.length < k || derivs.length < k) {
                c.splineWhy = "points=" + k;
                return false;
            }

            for (int i = 0; i < k; i++) {
                if (!compileSplineNode(values.get(i), c, coords, coordIdx, tableStart, depth)) return false;
            }

            Holder<DensityFunction> h = mp.coordinate().function();
            if (!h.isBound()) {
                c.splineWhy = "unbound-coordinate";
                return false;
            }
            DensityFunction fn = h.value();
            Integer ci = coordIdx.get(fn);
            if (ci == null) {
                if (coords.size() >= NativeGpuBridge.MAX_SPLINE_COORDS) {
                    c.splineWhy = "coords>" + NativeGpuBridge.MAX_SPLINE_COORDS;
                    return false;
                }
                ci = coords.size();
                coords.add(fn);
                coordIdx.put(fn, ci);
            }

            int localTable = c.splineTable.size() - tableStart;
            for (int i = 0; i < k; i++) {
                c.splineTable.add(new float[]{locs[i], derivs[i]});
            }
            c.splineNodes.add(new int[]{1, ci, k, localTable});
            depth[0] = depth[0] - k + 1;
            return true;
        }
        return false;
    }

    // ---- arithmetic ----------------------------------------------------------------------------

    private static boolean compileGraphNode(DensityFunction node, GraphNodeAccessor acc, Ctx c) {
        switch (acc.rustgpu$nodeKind()) {
            case GraphNodeAccessor.KIND_CONSTANT -> {
                return pushConst(c, acc.rustgpu$param0());
            }
            case GraphNodeAccessor.KIND_MUL_OR_ADD -> {
                int subOp = acc.rustgpu$subOp();
                DensityFunction child = acc.rustgpu$child0();
                if ((subOp == 2 || subOp == 3) && child != null) {
                    double arg = acc.rustgpu$param0();
                    Double kc = constantOf(child);
                    if (kc != null) return pushConst(c, subOp == 2 ? kc + arg : kc * arg);
                    if (subOp == 2 && arg == 0.0) return compileNode(child, c);
                    if (subOp == 3 && arg == 1.0) return compileNode(child, c);
                    if (subOp == 3 && arg == 0.0) return pushConst(c, 0.0);
                    if (!compileNode(child, c)) return false;
                    // vanilla MulOrAdd: d + argument / d * argument
                    c.op(20, c.cnst(arg), subOp == 3 ? 1 : 0, 0);
                    return true;
                }
            }
            case GraphNodeAccessor.KIND_AP2 -> {
                int subOp = acc.rustgpu$subOp();
                if (subOp >= 2 && subOp <= 5) {
                    DensityFunction a = acc.rustgpu$child0();
                    DensityFunction b = acc.rustgpu$child1();
                    Double ka = constantOf(a);
                    Double kb = constantOf(b);
                    if (ka != null && kb != null) {
                        return pushConst(c, switch (subOp) {
                            case 2 -> ka + kb;
                            case 3 -> ka * kb;
                            case 4 -> Math.min(ka, kb);
                            default -> Math.max(ka, kb);
                        });
                    }
                    if (subOp == 2) {
                        if (ka != null && ka == 0.0) return compileNode(b, c);
                        if (kb != null && kb == 0.0) return compileNode(a, c);
                    } else if (subOp == 3) {
                        if ((ka != null && ka == 0.0) || (kb != null && kb == 0.0)) return pushConst(c, 0.0);
                        if (ka != null && ka == 1.0) return compileNode(b, c);
                        if (kb != null && kb == 1.0) return compileNode(a, c);
                    }
                    if (!compileNode(a, c)) return false;
                    if (!compileNode(b, c)) return false;
                    c.op(subOp, 0, 0, 0);
                    return c.push(-1);
                }
            }
            case GraphNodeAccessor.KIND_RANGE_CHOICE -> {
                DensityFunction in = acc.rustgpu$child0();
                DensityFunction yes = acc.rustgpu$child1();
                DensityFunction no = acc.rustgpu$child2();
                double lo = acc.rustgpu$param0();
                double hi = acc.rustgpu$param1();
                Double kIn = constantOf(in);
                if (kIn != null) return compileNode(kIn >= lo && kIn < hi ? yes : no, c);
                if (!compileNode(in, c)) return false;
                if (!compileNode(yes, c)) return false;
                if (!compileNode(no, c)) return false;
                c.op(13, 0, c.cnst(lo), c.cnst(hi));
                return c.push(-2);
            }
            case GraphNodeAccessor.KIND_CLAMP -> {
                DensityFunction child = acc.rustgpu$child0();
                double lo = acc.rustgpu$param0();
                double hi = acc.rustgpu$param1();
                Double kc = constantOf(child);
                if (kc != null) return pushConst(c, Mth.clamp(kc, lo, hi));
                if (!compileNode(child, c)) return false;
                c.op(6, 0, c.cnst(lo), c.cnst(hi));
                return true;
            }
            case GraphNodeAccessor.KIND_MAPPED -> {
                int op = acc.rustgpu$subOp();
                if (op >= 7 && op <= 12) {
                    DensityFunction child = acc.rustgpu$child0();
                    Double kc = constantOf(child);
                    if (kc != null) {
                        double v = kc;
                        return pushConst(c, switch (op) {
                            case 7 -> Math.abs(v);
                            case 8 -> v * v;
                            case 9 -> v * v * v;
                            case 10 -> v > 0.0 ? v : v * 0.5;
                            case 11 -> v > 0.0 ? v : v * 0.25;
                            default -> {
                                double cl = Mth.clamp(v, -1.0, 1.0);
                                yield cl / 2.0 - cl * cl * cl / 24.0;
                            }
                        });
                    }
                    if (!compileNode(child, c)) return false;
                    c.op(op, 0, 0, 0);
                    return true;
                }
            }
            case GraphNodeAccessor.KIND_Y_GRADIENT -> {
                // Mth.clampedMap(blockY, fromY, toY, fromValue, toValue), evaluated exactly.
                int base = c.data.size();
                c.data.add(acc.rustgpu$param0());
                c.data.add(acc.rustgpu$param1());
                c.data.add(acc.rustgpu$param2());
                c.data.add(acc.rustgpu$param3());
                if (!c.push(1)) return false;
                c.op(14, base, 0, 0);
                return true;
            }
            default -> {
            }
        }
        return leaf(node, c);
    }
}
