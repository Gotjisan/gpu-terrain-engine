package com.gotjisan.rustgpuaccel.nativebridge;

import net.minecraft.world.level.levelgen.DensityFunction;
import net.minecraft.world.level.levelgen.DensityFunctions;
import net.minecraft.world.level.levelgen.NoiseRouter;
import net.minecraft.world.level.levelgen.synth.NormalNoise;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.lang.reflect.Field;
import java.lang.reflect.Modifier;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.atomic.AtomicInteger;

/**
 * Diagnostics: writes the (installed) density-function tree to run/rustgpu-router-N.txt so it can
 * be checked where GPU programs ended up and what cut the tree into small pieces.
 * Off by default; enable with -Drustgpuaccel.routerDump=true.
 */
public final class RouterDump {
    private static final boolean ENABLED =
            Boolean.parseBoolean(System.getProperty("rustgpuaccel.routerDump", "false"));
    private static final AtomicInteger COUNTER = new AtomicInteger();
    private static final int MAX_LINES = 20000;
    private static final int MAX_DEPTH = 80;

    private RouterDump() {}

    /** Structural ids of already-printed subtrees (shared registry functions repeat a lot). */
    private static final ThreadLocal<Map<DensityFunction, Integer>> SEEN = ThreadLocal.withInitial(HashMap::new);

    /** Test-compiles {@code df} as a root and describes the outcome. */
    private static String verdict(DensityFunction df) {
        try {
            RouterCompiler.Result r = RouterCompiler.compile(df);
            if (r != null) return "  <<OK " + r.program().summary + ">>";
            return "  <<NO " + RouterCompiler.lastReason() + " | " + RouterCompiler.lastStats() + ">>";
        } catch (Throwable t) {
            return "  <<ERR " + t + ">>";
        }
    }

    /** Returns a back-reference line for an already printed subtree, else registers it. */
    private static String seen(DensityFunction df) {
        Map<DensityFunction, Integer> m = SEEN.get();
        try {
            Integer id = m.get(df);
            if (id != null) return "#" + id;
            m.put(df, m.size() + 1);
        } catch (Throwable ignored) {
        }
        return null;
    }

    private static String id(DensityFunction df) {
        try {
            Integer id = SEEN.get().get(df);
            return id == null ? "" : "#" + id + " ";
        } catch (Throwable t) {
            return "";
        }
    }

    /** DensityFunction children of an arbitrary node, found reflectively (BlendDensity, WeirdScaledSampler, ...). */
    private static List<DensityFunction> reflectChildren(DensityFunction df) {
        List<DensityFunction> out = new ArrayList<>();
        for (Class<?> k = df.getClass(); k != null && k != Object.class; k = k.getSuperclass()) {
            for (Field f : k.getDeclaredFields()) {
                if (Modifier.isStatic(f.getModifiers())) continue;
                try {
                    f.setAccessible(true);
                    Object v = f.get(df);
                    if (v instanceof DensityFunction d) out.add(d);
                    else if (v instanceof net.minecraft.core.Holder<?> h && h.isBound() && h.value() instanceof DensityFunction d) out.add(d);
                } catch (Throwable ignored) {
                }
            }
        }
        return out;
    }

    static void dump(NoiseRouter router) {
        if (!ENABLED) return;
        int n = COUNTER.incrementAndGet();
        StringBuilder sb = new StringBuilder();
        int[] lines = {0};
        SEEN.get().clear();
        try {
            section(sb, lines, "finalDensity", router.finalDensity());
            section(sb, lines, "initialDensityWithoutJaggedness", router.initialDensityWithoutJaggedness());
            section(sb, lines, "veinToggle", router.veinToggle());
        } catch (Throwable t) {
            sb.append("\n!! dump failed: ").append(t).append('\n');
        }
        try {
            Path out = Path.of(System.getProperty("user.dir"), "rustgpu-router-" + n + ".txt");
            Files.writeString(out, sb.toString(), StandardCharsets.UTF_8);
        } catch (IOException ignored) {
        }
    }

    private static void section(StringBuilder sb, int[] lines, String name, DensityFunction df) {
        sb.append("==== ").append(name).append(" ====\n");
        node(sb, lines, df, 0);
        sb.append('\n');
    }

    private static void line(StringBuilder sb, int[] lines, int depth, String text) {
        if (lines[0] >= MAX_LINES) return;
        lines[0]++;
        sb.append("  ".repeat(depth)).append(text).append('\n');
    }

    private static void node(StringBuilder sb, int[] lines, DensityFunction df, int depth) {
        if (lines[0] >= MAX_LINES) return;
        if (depth > MAX_DEPTH) {
            line(sb, lines, depth, "...");
            return;
        }
        if (df == null) {
            line(sb, lines, depth, "null");
            return;
        }
        if (df instanceof RustGpuDensityFunction w) {
            StringBuilder in = new StringBuilder();
            for (DensityFunction i : w.inputs()) {
                in.append(i instanceof MarkerInfo m ? "Marker#" + m.rustgpu$markerKind() : RouterCompiler.name(i)).append(' ');
            }
            line(sb, lines, depth, "GPU[" + w.program().summary + "] inputs: " + in.toString().trim());
            node(sb, lines, w.original(), depth + 1);
            return;
        }
        if (df instanceof DensityFunctions.HolderHolder hh) {
            if (!hh.function().isBound()) {
                line(sb, lines, depth, "HolderHolder(unbound)");
                return;
            }
            node(sb, lines, hh.function().value(), depth); // transparent
            return;
        }
        if (!(df instanceof GraphNodeAccessor g0 && g0.rustgpu$nodeKind() == GraphNodeAccessor.KIND_CONSTANT)) {
            String ref = seen(df);
            if (ref != null) {
                line(sb, lines, depth, "= " + ref + " " + RouterCompiler.name(df));
                return;
            }
        }
        if (df instanceof MarkerInfo m) {
            String k = switch (m.rustgpu$markerKind()) {
                case MarkerInfo.INTERPOLATED -> "interpolated";
                case MarkerInfo.FLAT_CACHE -> "flat_cache";
                case MarkerInfo.CACHE_2D -> "cache_2d";
                case MarkerInfo.CACHE_ONCE -> "cache_once";
                case MarkerInfo.CACHE_ALL_IN_CELL -> "cache_all_in_cell";
                default -> "marker?";
            };
            line(sb, lines, depth, id(df) + "Marker(" + k + ")");
            node(sb, lines, m.rustgpu$markerWrapped(), depth + 1);
            return;
        }
        if (df instanceof NoiseNodeAccessor n) {
            DensityFunction.NoiseHolder h = n.rustgpu$noiseHolder();
            NormalNoise nn = h == null ? null : h.noise();
            String oct = nn == null ? "null" : String.valueOf(NormalNoiseGpuEvaluator.getPlan(nn).entries().length);
            line(sb, lines, depth, id(df) + RouterCompiler.name(df) + "(kind=" + n.rustgpu$noiseKind() + ", oct=" + oct
                    + ", xz=" + n.rustgpu$xzScale() + ", y=" + n.rustgpu$yScale() + ")" + verdict(df));
            if (n.rustgpu$noiseKind() == NoiseNodeAccessor.SHIFTED_NOISE) {
                node(sb, lines, n.rustgpu$shiftX(), depth + 1);
                node(sb, lines, n.rustgpu$shiftY(), depth + 1);
                node(sb, lines, n.rustgpu$shiftZ(), depth + 1);
            }
            return;
        }
        if (df instanceof DensityFunctions.Spline) {
            line(sb, lines, depth, id(df) + "Spline" + verdict(df));
            for (DensityFunction ch : reflectSplineCoords(df)) node(sb, lines, ch, depth + 1);
            return;
        }
        if (df instanceof GraphNodeAccessor acc) {
            int kind = acc.rustgpu$nodeKind();
            String desc = switch (kind) {
                case GraphNodeAccessor.KIND_CONSTANT -> "Constant(" + acc.rustgpu$param0() + ")";
                case GraphNodeAccessor.KIND_AP2 -> "Ap2(op=" + acc.rustgpu$subOp() + ")";
                case GraphNodeAccessor.KIND_MUL_OR_ADD -> "MulOrAdd(op=" + acc.rustgpu$subOp() + ", arg=" + acc.rustgpu$param0() + ")";
                case GraphNodeAccessor.KIND_CLAMP -> "Clamp(" + acc.rustgpu$param0() + ".." + acc.rustgpu$param1() + ")";
                case GraphNodeAccessor.KIND_MAPPED -> "Mapped(op=" + acc.rustgpu$subOp() + ")";
                case GraphNodeAccessor.KIND_RANGE_CHOICE -> "RangeChoice(" + acc.rustgpu$param0() + ".." + acc.rustgpu$param1() + ")";
                case GraphNodeAccessor.KIND_Y_GRADIENT -> "YClampedGradient";
                default -> "Graph?" + kind;
            };
            line(sb, lines, depth, id(df) + desc + "  [" + RouterCompiler.name(df) + "]"
                    + (kind == GraphNodeAccessor.KIND_CONSTANT || kind == GraphNodeAccessor.KIND_Y_GRADIENT ? "" : verdict(df)));
            if (acc.rustgpu$child0() != null) node(sb, lines, acc.rustgpu$child0(), depth + 1);
            if (acc.rustgpu$child1() != null) node(sb, lines, acc.rustgpu$child1(), depth + 1);
            if (acc.rustgpu$child2() != null) node(sb, lines, acc.rustgpu$child2(), depth + 1);
            return;
        }
        line(sb, lines, depth, id(df) + "LEAF " + RouterCompiler.name(df));
        for (DensityFunction ch : reflectChildren(df)) node(sb, lines, ch, depth + 1);
    }

    /** Coordinate functions of a spline (each distinct one once). */
    private static List<DensityFunction> reflectSplineCoords(DensityFunction df) {
        List<DensityFunction> out = new ArrayList<>();
        try {
            collectCoords(((DensityFunctions.Spline) df).spline(), out, 0);
        } catch (Throwable ignored) {
        }
        return out;
    }

    private static void collectCoords(net.minecraft.util.CubicSpline<DensityFunctions.Spline.Point, DensityFunctions.Spline.Coordinate> s,
                                      List<DensityFunction> out, int depth) {
        if (depth > 16) return;
        if (s instanceof net.minecraft.util.CubicSpline.Multipoint<DensityFunctions.Spline.Point, DensityFunctions.Spline.Coordinate> mp) {
            DensityFunction f = mp.coordinate().function().value();
            boolean dup = false;
            for (DensityFunction o : out) if (o == f) dup = true;
            if (!dup) out.add(f);
            for (var v : mp.values()) collectCoords(v, out, depth + 1);
        }
    }
}
