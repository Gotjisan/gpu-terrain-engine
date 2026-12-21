package com.gotjisan.rustgpuaccel.nativebridge;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.util.ArrayDeque;
import java.util.Deque;
import java.util.HashMap;
import java.util.Map;

/**
 * Turns a router program into its own WGSL entry point ({@code main_prog}) for big programs.
 *
 * The interpreter in router64.wgsl keeps an f64 stack in an array (local memory) and branches on
 * every op; here the RPN ops become straight-line code where every value is a {@code let} the
 * shader compiler can keep in registers. Each op calls the same helper the interpreter uses
 * (op_noise, op_clamp, ...), so the maths - and the results - are identical; RouterVerifier keeps
 * checking them. If pipeline creation fails the program simply stays on the interpreter.
 *
 * Enable with -Drustgpuaccel.codegen=true (off by default, see ENABLED).
 */
final class RouterCodegen {
    private static final Logger LOGGER = LoggerFactory.getLogger("rust_gpu_accel");

    // Off by default: measured no faster than the interpreter (the f64 noise work dominates, not
    // interpretation), and the driver needed ~12 s to compile the specialised shader, blocking
    // world loading. Enable with -Drustgpuaccel.codegen=true for experiments.
    static final boolean ENABLED = Boolean.getBoolean("rustgpuaccel.codegen");
    /** Only programs at least this heavy get their own pipeline (shader compiles take time). */
    static final int MIN_OCTAVES = Math.max(1, Integer.getInteger("rustgpuaccel.codegenMinOctaves", 64));

    /** Same source -> same pipeline (e.g. re-opening a world). */
    private static final Map<String, Integer> CACHE = new HashMap<>();

    private RouterCodegen() {}

    /** Creates (or reuses) a pipeline for {@code p} if it is worth it; safe to call repeatedly. */
    static synchronized void attach(RouterProgram p) {
        if (!ENABLED || p.pipelineId >= 0 || p.octaves < MIN_OCTAVES || !NativeGpuBridge.routerReady()) return;
        String src;
        try {
            src = generate(p.ops, p.opCount);
        } catch (RuntimeException e) {
            LOGGER.warn("[RustGPU] Codegen failed for {}: {}", p.summary, e.toString());
            return;
        }
        Integer id = CACHE.get(src);
        if (id == null) {
            long t0 = System.nanoTime();
            id = NativeGpuBridge.createRouterPipeline(src);
            long ms = (System.nanoTime() - t0) / 1_000_000L;
            if (id < 0) {
                LOGGER.warn("[RustGPU] Codegen pipeline rejected for {} (staying on the interpreter): {}",
                        p.summary, NativeGpuBridge.codegenError());
                CACHE.put(src, -1);
                return;
            }
            LOGGER.info("[RustGPU] Codegen pipeline #{} built in {} ms for {} ({} lines)",
                    id, ms, p.summary, src.lines().count());
            CACHE.put(src, id);
        }
        if (id >= 0) p.pipelineId = id;
    }

    /** ops: 4 ints per op {op, arg, p0, p1}, as emitted by RouterCompiler. */
    static String generate(int[] ops, int opCount) {
        StringBuilder b = new StringBuilder(opCount * 64 + 1024);
        b.append("@compute @workgroup_size(16)\n");
        b.append("fn main_prog(@builtin(global_invocation_id) global_id: vec3<u32>) {\n");
        b.append("    let idx = global_id.x;\n");
        b.append("    if (idx >= um.point_count) {\n        return;\n    }\n");
        b.append("    let pt = points[idx];\n");
        b.append("    let ax = rdata[0] + f64(pt.dx);\n");
        b.append("    let ay = rdata[1] + f64(pt.dy);\n");
        b.append("    let az = rdata[2] + f64(pt.dz);\n");
        b.append("    let ib = idx * um.extra_count;\n");
        b.append("    var cs: array<f32, 32>;\n");

        Deque<String> st = new ArrayDeque<>();
        int[] next = {0};
        for (int i = 0; i < opCount; i++) {
            int op = ops[i * 4];
            int arg = ops[i * 4 + 1];
            int p0 = ops[i * 4 + 2];
            int p1 = ops[i * 4 + 3];
            String expr;
            switch (op) {
                case 0 -> expr = "rdata[" + arg + "u]";
                case 1 -> expr = "rin[ib + " + arg + "u]";
                case 2, 3, 4, 5 -> {
                    String y = pop(st);
                    String x = pop(st);
                    expr = switch (op) {
                        case 2 -> x + " + " + y;
                        case 3 -> x + " * " + y;
                        case 4 -> "op_min(" + x + ", " + y + ")";
                        default -> "op_max(" + x + ", " + y + ")";
                    };
                }
                case 6 -> expr = "op_clamp(" + pop(st) + ", rdata[" + p0 + "u], rdata[" + p1 + "u])";
                case 7 -> expr = "op_abs(" + pop(st) + ")";
                case 8 -> {
                    String x = pop(st);
                    expr = x + " * " + x;
                }
                case 9 -> {
                    String x = pop(st);
                    expr = x + " * " + x + " * " + x;
                }
                case 10 -> expr = "op_half_negative(" + pop(st) + ")";
                case 11 -> expr = "op_quarter_negative(" + pop(st) + ")";
                case 12 -> expr = "op_squeeze(" + pop(st) + ")";
                case 13 -> {
                    String no = pop(st);
                    String yes = pop(st);
                    String in = pop(st);
                    expr = "op_range(" + in + ", " + yes + ", " + no + ", rdata[" + p0 + "u], rdata[" + p1 + "u])";
                }
                case 14 -> expr = "op_ygrad(" + arg + "u, ay)";
                case 16 -> expr = "op_noise(" + arg + "u, idx, ax, ay, az)";
                case 17 -> {
                    String sz = pop(st);
                    String sy = pop(st);
                    String sx = pop(st);
                    expr = "op_shifted(" + arg + "u, idx, ax, ay, az, " + sx + ", " + sy + ", " + sz + ")";
                }
                case 18 -> {
                    int nCount = p0 & 0xFFFF;
                    int cCount = p0 >>> 16;
                    String[] cs = new String[cCount];
                    for (int c = cCount - 1; c >= 0; c--) cs[c] = pop(st);
                    for (int c = 0; c < cCount; c++) {
                        b.append("    cs[").append(c).append("] = f32(").append(cs[c]).append(");\n");
                    }
                    expr = "f64(spline_eval(um.spline_node_base + " + arg + "u, " + nCount
                            + "u, um.spline_table_base + " + p1 + "u, &cs))";
                }
                case 19 -> expr = "blended_noise(" + arg + "u, ax, ay, az, idx)";
                case 20 -> expr = "op_muladd(" + pop(st) + ", rdata[" + arg + "u], " + (p0 == 1 ? "true" : "false") + ")";
                case 21 -> expr = "op_weird(" + arg + "u, " + p0 + "u, " + pop(st) + ", ax, ay, az)";
                case 22 -> expr = "op_interp(" + arg + "u, " + p0 + "u, " + p1 + "u, pt)";
                default -> throw new IllegalStateException("unknown op " + op);
            }
            String v = "v" + next[0]++;
            b.append("    let ").append(v).append(": f64 = ").append(expr).append(";\n");
            st.push(v);
        }
        if (st.size() != 1) throw new IllegalStateException("stack ends with " + st.size() + " values");
        b.append("    results[idx] = ").append(st.pop()).append(";\n");
        b.append("}\n");
        return b.toString();
    }

    private static String pop(Deque<String> st) {
        if (st.isEmpty()) throw new IllegalStateException("stack underflow");
        return st.pop();
    }
}
