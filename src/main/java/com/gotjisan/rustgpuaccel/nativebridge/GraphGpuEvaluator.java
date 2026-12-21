package com.gotjisan.rustgpuaccel.nativebridge;

import net.minecraft.util.Mth;
import net.minecraft.world.level.levelgen.DensityFunction;
import net.minecraft.world.level.levelgen.DensityFunctions;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.ArrayList;
import java.util.IdentityHashMap;
import java.util.List;

public final class GraphGpuEvaluator {
    private static final int MAX_WGSL_STACK_DEPTH = 64;
    private static final int MAX_SINGLE_GRAPH_OPS = 512;
    private static final int MAX_GRAPH_INPUTS = 31;
    private static final int MIN_POINTS = 32;

    private GraphGpuEvaluator() {}

    private record OpEntry(int op, int argU32, int param0, int param1) {}

    private record CachedGraphPlan(
            boolean supported,
            DensityFunction[] inputs,
            boolean usesY,
            byte[] packedOps,
            NativeGpuBridge.AtlasKey key,
            int opCount,
            int arithOps
    ) {}

    private static final CachedGraphPlan UNSUPPORTED =
            new CachedGraphPlan(false, new DensityFunction[0], false, null, null, 0, 0);

    private static final class Compiler {
        final DensityFunction root;
        final List<DensityFunction> inputs = new ArrayList<>();
        final IdentityHashMap<DensityFunction, Integer> inputMap = new IdentityHashMap<>();
        final List<OpEntry> ops = new ArrayList<>();
        int depth;
        int maxDepth;
        boolean usesY;

        Compiler(DensityFunction root) {
            this.root = root;
        }

        boolean push(int delta) {
            depth += delta;
            if (depth > maxDepth) maxDepth = depth;
            return depth <= MAX_WGSL_STACK_DEPTH;
        }
    }

    private static CachedGraphPlan getPlan(DensityFunction root) {
        // Only instances that carry their own plan field are cached. The previous fallback
        // WeakHashMap used equals()/hashCode(), and DensityFunctions are RECORDS: every lookup
        // hashed the whole subtree (O(tree) per fillArray, O(n^2) per batch), all worker threads
        // contended on one synchronized map, and structurally-equal trees of different chunks
        // shared a plan whose leaf inputs belonged to the OTHER chunk.
        if (!(root instanceof GpuPlanHolder holder)) return UNSUPPORTED;
        if (holder.rustgpu$getGpuPlan() instanceof CachedGraphPlan plan) return plan;

        synchronized (holder) {
            if (holder.rustgpu$getGpuPlan() instanceof CachedGraphPlan plan) return plan;
            CachedGraphPlan plan = buildPlan(root);
            holder.rustgpu$setGpuPlan(plan);
            return plan;
        }
    }

    private static CachedGraphPlan buildPlan(DensityFunction root) {
        Compiler c = new Compiler(root);
        boolean ok;
        try {
            ok = compileNode(root, c);
        } catch (RuntimeException e) {
            ok = false;
        }

        int opCount = c.ops.size();
        int stride = c.inputs.size() + (c.usesY ? 1 : 0);
        if (!ok
                || opCount == 0
                || opCount > MAX_SINGLE_GRAPH_OPS
                || c.inputs.size() > MAX_GRAPH_INPUTS
                || stride == 0
                || c.maxDepth > MAX_WGSL_STACK_DEPTH
                || opCount <= c.inputs.size()) {
            return UNSUPPORTED;
        }

        byte[] opBytes = new byte[opCount * 16];
        ByteBuffer opBuf = ByteBuffer.wrap(opBytes).order(ByteOrder.nativeOrder());
        for (int i = 0; i < opCount; i++) {
            OpEntry e = c.ops.get(i);
            int off = i * 16;
            opBuf.putInt(off, e.op);
            opBuf.putInt(off + 4, e.argU32);
            opBuf.putInt(off + 8, e.param0);
            opBuf.putInt(off + 12, e.param1);
        }
        int arithOps = 0;
        for (OpEntry e : c.ops) {
            if (e.op >= 2) arithOps++; // 0 = PUSH_CONST, 1 = LOAD_INPUT
        }
        return new CachedGraphPlan(true, c.inputs.toArray(new DensityFunction[0]), c.usesY, opBytes,
                new NativeGpuBridge.AtlasKey(opBytes), opCount, arithOps);
    }

    private static Double tryGetConstant(DensityFunction node) {
        if (node instanceof DensityFunctions.HolderHolder hh && hh.function().isBound()) {
            return tryGetConstant(hh.function().value());
        }
        if (node instanceof GraphNodeAccessor acc && acc.rustgpu$nodeKind() == GraphNodeAccessor.KIND_CONSTANT) {
            return acc.rustgpu$param0();
        }
        return null;
    }

    private static int mappedOp(int subOp) {
        return subOp >= 7 && subOp <= 12 ? subOp : 0;
    }

    private static boolean pushConst(Compiler c, double val) {
        if (!c.push(1)) return false;
        c.ops.add(new OpEntry(0, Float.floatToRawIntBits((float) val), 0, 0));
        return true;
    }

    private static boolean compileNode(DensityFunction node, Compiler c) {
        if (node == null) return false;

        if (node instanceof DensityFunctions.HolderHolder hh) {
            if (!hh.function().isBound()) return false;
            return compileNode(hh.function().value(), c);
        }

        if (!(node instanceof DensityFunctions.MarkerOrMarked) && node instanceof GraphNodeAccessor acc) {
            switch (acc.rustgpu$nodeKind()) {
                case GraphNodeAccessor.KIND_CONSTANT -> {
                    return pushConst(c, acc.rustgpu$param0());
                }
                case GraphNodeAccessor.KIND_MUL_OR_ADD -> {
                    int subOp = acc.rustgpu$subOp();
                    DensityFunction child = acc.rustgpu$child0();
                    if ((subOp == 2 || subOp == 3) && child != null) {
                        double arg = acc.rustgpu$param0();
                        Double kc = tryGetConstant(child);
                        if (kc != null) {
                            return pushConst(c, subOp == 2 ? kc + arg : kc * arg);
                        }
                        if (subOp == 2 && arg == 0.0) return compileNode(child, c);
                        if (subOp == 3) {
                            if (arg == 0.0) return pushConst(c, 0.0);
                            if (arg == 1.0) return compileNode(child, c);
                        }
                        if (!compileNode(child, c)) return false;
                        // op 15 = LERP_CONST: from_v + stack[top] * delta_v
                        float fromV = (subOp == 2) ? (float) arg : 0.0f;
                        float deltaV = (subOp == 2) ? 1.0f : (float) arg;
                        c.ops.add(new OpEntry(15, 0, Float.floatToRawIntBits(fromV), Float.floatToRawIntBits(deltaV)));
                        return true;
                    }
                }
                case GraphNodeAccessor.KIND_AP2 -> {
                    int subOp = acc.rustgpu$subOp();
                    if (subOp >= 2 && subOp <= 5) {
                        DensityFunction c0 = acc.rustgpu$child0();
                        DensityFunction c1 = acc.rustgpu$child1();
                        Double k0 = tryGetConstant(c0);
                        Double k1 = tryGetConstant(c1);

                        if (k0 != null && k1 != null) {
                            double folded = switch (subOp) {
                                case 2 -> k0 + k1;
                                case 3 -> k0 * k1;
                                case 4 -> Math.min(k0, k1);
                                default -> Math.max(k0, k1);
                            };
                            return pushConst(c, folded);
                        }

                        if (subOp == 2) {
                            if (k0 != null && k0 == 0.0) return compileNode(c1, c);
                            if (k1 != null && k1 == 0.0) return compileNode(c0, c);
                        } else if (subOp == 3) {
                            if ((k0 != null && k0 == 0.0) || (k1 != null && k1 == 0.0)) {
                                return pushConst(c, 0.0);
                            }
                            if (k0 != null && k0 == 1.0) return compileNode(c1, c);
                            if (k1 != null && k1 == 1.0) return compileNode(c0, c);
                        }

                        if (!compileNode(c0, c)) return false;
                        if (!compileNode(c1, c)) return false;
                        c.ops.add(new OpEntry(subOp, 0, 0, 0));
                        c.push(-1);
                        return true;
                    }
                }
                case GraphNodeAccessor.KIND_RANGE_CHOICE -> {
                    DensityFunction inFn = acc.rustgpu$child0();
                    DensityFunction yesFn = acc.rustgpu$child1();
                    DensityFunction noFn = acc.rustgpu$child2();
                    double minInc = acc.rustgpu$param0();
                    double maxExc = acc.rustgpu$param1();

                    Double kIn = tryGetConstant(inFn);
                    if (kIn != null) {
                        return compileNode((kIn >= minInc && kIn < maxExc) ? yesFn : noFn, c);
                    }

                    if (!compileNode(inFn, c)) return false;
                    if (!compileNode(yesFn, c)) return false;
                    if (!compileNode(noFn, c)) return false;
                    c.ops.add(new OpEntry(13, 0, Float.floatToRawIntBits((float) minInc), Float.floatToRawIntBits((float) maxExc)));
                    c.push(-2);
                    return true;
                }
                case GraphNodeAccessor.KIND_CLAMP -> {
                    double lo = acc.rustgpu$param0();
                    double hi = acc.rustgpu$param1();
                    DensityFunction child = acc.rustgpu$child0();

                    Double kc = tryGetConstant(child);
                    if (kc != null) {
                        return pushConst(c, Mth.clamp(kc, lo, hi));
                    }

                    if (child instanceof GraphNodeAccessor childAcc && childAcc.rustgpu$nodeKind() == GraphNodeAccessor.KIND_CLAMP) {
                        double mergedLo = Math.max(lo, childAcc.rustgpu$param0());
                        double mergedHi = Math.min(hi, childAcc.rustgpu$param1());
                        // clamp(clamp(x,a,b),c,d) == clamp(x,max(a,c),min(b,d)) ONLY if the ranges
                        // overlap; otherwise the result is constant and WGSL clamp(lo>hi) is wrong.
                        if (mergedLo <= mergedHi) {
                            lo = mergedLo;
                            hi = mergedHi;
                            child = childAcc.rustgpu$child0();
                        }
                    }

                    if (!compileNode(child, c)) return false;
                    int loBits = Float.floatToRawIntBits((float) lo);
                    int hiBits = Float.floatToRawIntBits((float) hi);
                    c.ops.add(new OpEntry(6, 0, loBits, hiBits));
                    return true;
                }
                case GraphNodeAccessor.KIND_MAPPED -> {
                    int op = mappedOp(acc.rustgpu$subOp());
                    if (op != 0) {
                        DensityFunction child = acc.rustgpu$child0();
                        Double kc = tryGetConstant(child);
                        if (kc != null) {
                            double v = kc;
                            double folded = switch (op) {
                                case 7 -> Math.abs(v);
                                case 8 -> v * v;
                                case 9 -> v * v * v;
                                case 10 -> v > 0.0 ? v : v * 0.5;
                                case 11 -> v > 0.0 ? v : v * 0.25;
                                default -> {
                                    double cl = Mth.clamp(v, -1.0, 1.0);
                                    yield cl / 2.0 - cl * cl * cl / 24.0;
                                }
                            };
                            return pushConst(c, folded);
                        }
                        if (!compileNode(child, c)) return false;
                        c.ops.add(new OpEntry(op, 0, 0, 0));
                        return true;
                    }
                }
                case GraphNodeAccessor.KIND_Y_GRADIENT -> {
                    double fromY = acc.rustgpu$param0();
                    double toY = acc.rustgpu$param1();
                    double fromVal = acc.rustgpu$param2();
                    double toVal = acc.rustgpu$param3();
                    float invDy = (fromY == toY) ? 0.0f : (float) (1.0 / (toY - fromY));
                    float deltaVal = (float) (toVal - fromVal);

                    if (!c.push(1)) return false;
                    c.usesY = true;
                    c.ops.add(new OpEntry(14, 0, Float.floatToRawIntBits((float) fromY), Float.floatToRawIntBits(invDy)));
                    c.ops.add(new OpEntry(15, 0, Float.floatToRawIntBits((float) fromVal), Float.floatToRawIntBits(deltaVal)));
                    return true;
                }
                default -> {}
            }
        }

        return addLeaf(node, c);
    }

    private static boolean addLeaf(DensityFunction node, Compiler c) {
        if (node == c.root) return false;

        Integer idx = c.inputMap.get(node);
        if (idx == null) {
            if (c.inputs.size() >= MAX_GRAPH_INPUTS) return false;
            idx = c.inputs.size();
            c.inputs.add(node);
            c.inputMap.put(node, idx);
        }
        if (!c.push(1)) return false;
        c.ops.add(new OpEntry(1, idx, 0, 0));
        return true;
    }

    public static boolean evaluateBatch(
            DensityFunction root,
            double[] outResults,
            DensityFunction.ContextProvider contextProvider
    ) {
        if (!NativeGpuBridge.legacyReady()) return false;

        int len = outResults.length;
        if (len < MIN_POINTS || len > NativeGpuBridge.MAX_BATCH_ELEMENTS) {
            NativeGpuBridge.CPU_SKIPPED_BATCHES.incrementAndGet();
            return false;
        }

        CachedGraphPlan plan = getPlan(root);
        if (!plan.supported) return false;
        if (plan.arithOps < NativeGpuBridge.MIN_GRAPH_ARITH_OPS
                || (long) len * plan.arithOps < NativeGpuBridge.MIN_GRAPH_WORK) {
            NativeGpuBridge.CPU_SKIPPED_BATCHES.incrementAndGet();
            return false;
        }

        int inputCount = plan.inputs.length;
        int stride = inputCount + (plan.usesY ? 1 : 0);
        if (stride > NativeGpuBridge.MAX_SPLINE_COORDS) return false;

        NativeGpuBridge.Frame frame = NativeGpuBridge.enterFrame();
        if (frame == null) return false;
        try {
            int total = len * stride;
            float[] packed = frame.floats(total);
            double[] scratch = frame.doubles(0, len);

            for (int col = 0; col < inputCount; col++) {
                plan.inputs[col].fillArray(scratch, contextProvider);
                for (int i = 0, j = col; i < len; i++, j += stride) {
                    packed[j] = (float) scratch[i];
                }
            }

            int yColOffset = -1;
            if (plan.usesY) {
                yColOffset = inputCount;
                for (int i = 0, j = yColOffset; i < len; i++, j += stride) {
                    packed[j] = (float) contextProvider.forIndex(i).blockY();
                }
            }

            frame.coordsF(total * 4).put(0, packed, 0, total);
            ByteBuffer inputBuf = frame.coords(total * 4);
            ByteBuffer outBuf = frame.out(len * 4);

            int nodeOffset = NativeGpuBridge.acquireGraph(frame, plan.key, plan.packedOps, plan.opCount);
            if (nodeOffset < 0) return false;
            boolean ok;
            try {
                ok = NativeGpuBridge.dispatchFusedGraphBatch(
                        inputBuf, len, stride, nodeOffset, plan.opCount, yColOffset, outBuf);
            } finally {
                NativeGpuBridge.releaseAtlas();
            }
            if (!ok) return false;

            frame.readOut(outResults, len);
            return true;
        } finally {
            NativeGpuBridge.exitFrame();
        }
    }
}