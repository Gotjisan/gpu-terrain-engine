package com.gotjisan.rustgpuaccel.nativebridge;

import net.minecraft.core.Holder;
import net.minecraft.util.CubicSpline;
import net.minecraft.world.level.levelgen.DensityFunction;
import net.minecraft.world.level.levelgen.DensityFunctions;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.ArrayList;
import java.util.IdentityHashMap;
import java.util.List;

public final class SplineGpuEvaluator {
    private static final int MAX_WGSL_STACK_DEPTH = 64;
    private static final int MAX_SINGLE_SPLINE_NODES = 512;
    private static final int MAX_SINGLE_SPLINE_TABLES = 2048;

    private SplineGpuEvaluator() {}

    private record NodeEntry(int opType, int coordIdx, int count, int payload) {}

    private record CachedSplinePlan(
            boolean supported,
            DensityFunction[] coordinates,
            byte[] packedNodes,
            int nodeCount,
            byte[] packedTables,
            int tableCount,
            NativeGpuBridge.AtlasKey key
    ) {}

    private static final CachedSplinePlan UNSUPPORTED =
            new CachedSplinePlan(false, new DensityFunction[0], null, 0, null, 0, null);

    private static final class Compiler {
        final List<DensityFunction> coords = new ArrayList<>();
        final IdentityHashMap<DensityFunction, Integer> coordMap = new IdentityHashMap<>();
        final List<NodeEntry> nodes = new ArrayList<>();
        final List<Float> tables = new ArrayList<>();
        int depth;
        int maxDepth;
    }

    private static CachedSplinePlan getPlan(
            GpuPlanHolder holder,
            CubicSpline<DensityFunctions.Spline.Point, DensityFunctions.Spline.Coordinate> root
    ) {
        if (holder.rustgpu$getGpuPlan() instanceof CachedSplinePlan plan) return plan;

        synchronized (holder) {
            if (holder.rustgpu$getGpuPlan() instanceof CachedSplinePlan plan) return plan;
            CachedSplinePlan plan = buildPlan(root);
            holder.rustgpu$setGpuPlan(plan);
            return plan;
        }
    }

    private static CachedSplinePlan buildPlan(CubicSpline<DensityFunctions.Spline.Point, DensityFunctions.Spline.Coordinate> root) {
        Compiler c = new Compiler();
        boolean ok;
        try {
            ok = compileNode(root, c);
        } catch (RuntimeException e) {
            ok = false;
        }

        int nodeCount = c.nodes.size();
        int tableCount = c.tables.size() / 2;
        if (!ok
                || c.coords.isEmpty()
                || c.coords.size() > NativeGpuBridge.MAX_SPLINE_COORDS
                || nodeCount == 0
                || nodeCount > MAX_SINGLE_SPLINE_NODES
                || tableCount == 0
                || tableCount > MAX_SINGLE_SPLINE_TABLES
                || c.maxDepth > MAX_WGSL_STACK_DEPTH) {
            return UNSUPPORTED;
        }

        byte[] nodeBytes = new byte[nodeCount * 16];
        ByteBuffer nodeBuf = ByteBuffer.wrap(nodeBytes).order(ByteOrder.nativeOrder());
        for (int i = 0; i < nodeCount; i++) {
            NodeEntry n = c.nodes.get(i);
            int off = i * 16;
            nodeBuf.putInt(off, n.opType);
            nodeBuf.putInt(off + 4, n.coordIdx);
            nodeBuf.putInt(off + 8, n.count);
            nodeBuf.putInt(off + 12, n.payload);
        }

        byte[] tableBytes = new byte[tableCount * 8];
        ByteBuffer tableBuf = ByteBuffer.wrap(tableBytes).order(ByteOrder.nativeOrder());
        for (int i = 0; i < tableCount; i++) {
            int off = i * 8;
            tableBuf.putFloat(off, c.tables.get(i * 2));
            tableBuf.putFloat(off + 4, c.tables.get(i * 2 + 1));
        }

        byte[] keyData = new byte[4 + nodeBytes.length + tableBytes.length];
        ByteBuffer.wrap(keyData).putInt(0, nodeCount);
        System.arraycopy(nodeBytes, 0, keyData, 4, nodeBytes.length);
        System.arraycopy(tableBytes, 0, keyData, 4 + nodeBytes.length, tableBytes.length);
        NativeGpuBridge.AtlasKey key = new NativeGpuBridge.AtlasKey(keyData);

        return new CachedSplinePlan(true, c.coords.toArray(new DensityFunction[0]),
                nodeBytes, nodeCount, tableBytes, tableCount, key);
    }

    private static boolean compileNode(
            CubicSpline<DensityFunctions.Spline.Point, DensityFunctions.Spline.Coordinate> node,
            Compiler c
    ) {
        if (node instanceof CubicSpline.Constant<?, ?> k) {
            if (c.depth + 1 > MAX_WGSL_STACK_DEPTH) return false;
            c.nodes.add(new NodeEntry(0, 0, 0, Float.floatToRawIntBits(k.value())));
            c.depth += 1;
            if (c.depth > c.maxDepth) c.maxDepth = c.depth;
            return true;
        }

        if (node instanceof CubicSpline.Multipoint<DensityFunctions.Spline.Point, DensityFunctions.Spline.Coordinate> mp) {
            List<CubicSpline<DensityFunctions.Spline.Point, DensityFunctions.Spline.Coordinate>> children = mp.values();
            int k = children.size();
            float[] locs = mp.locations();
            float[] derivs = mp.derivatives();
            if (k == 0 || k > MAX_WGSL_STACK_DEPTH || locs.length < k || derivs.length < k) return false;

            for (int i = 0; i < k; i++) {
                if (!compileNode(children.get(i), c)) return false;
            }

            Holder<DensityFunction> holder = mp.coordinate().function();
            if (!holder.isBound()) return false;
            DensityFunction fn = holder.value();
            Integer cIdx = c.coordMap.get(fn);
            if (cIdx == null) {
                if (c.coords.size() >= NativeGpuBridge.MAX_SPLINE_COORDS) return false;
                cIdx = c.coords.size();
                c.coords.add(fn);
                c.coordMap.put(fn, cIdx);
            }

            int tableOffset = c.tables.size() / 2;
            for (int i = 0; i < k; i++) {
                c.tables.add(locs[i]);
                c.tables.add(derivs[i]);
            }

            c.nodes.add(new NodeEntry(1, cIdx, k, tableOffset));
            c.depth = c.depth - k + 1;
            return true;
        }

        return false;
    }

    public static boolean evaluateBatch(
            GpuPlanHolder owner,
            CubicSpline<DensityFunctions.Spline.Point, DensityFunctions.Spline.Coordinate> spline,
            double[] outResults,
            DensityFunction.ContextProvider contextProvider
    ) {
        if (!NativeGpuBridge.legacyReady()) return false;

        int len = outResults.length;
        if (len < NativeGpuBridge.MIN_SPLINE_POINTS || len > NativeGpuBridge.MAX_BATCH_ELEMENTS) return false;

        CachedSplinePlan plan = getPlan(owner, spline);
        if (!plan.supported) return false;
        if ((long) len * plan.nodeCount < NativeGpuBridge.MIN_SPLINE_WORK) return false;

        int coordCount = plan.coordinates.length;

        NativeGpuBridge.Frame frame = NativeGpuBridge.enterFrame();
        if (frame == null) return false;
        try {
            int total = len * coordCount;
            float[] packed = frame.floats(total);
            double[] scratch = frame.doubles(0, len);

            for (int col = 0; col < coordCount; col++) {
                plan.coordinates[col].fillArray(scratch, contextProvider);
                for (int i = 0, j = col; i < len; i++, j += coordCount) {
                    packed[j] = (float) scratch[i];
                }
            }

            frame.coordsF(total * 4).put(0, packed, 0, total);
            ByteBuffer coordBuf = frame.coords(total * 4);
            ByteBuffer outBuf = frame.out(len * 4);

            NativeGpuBridge.SplineAllocation alloc = NativeGpuBridge.acquireSpline(
                    frame, plan.key, plan.packedNodes, plan.nodeCount, plan.packedTables, plan.tableCount);
            if (alloc == null) return false;
            boolean ok;
            try {
                ok = NativeGpuBridge.dispatchFusedSplineBatch(
                        coordBuf, len, coordCount, alloc.nodeOffset(), plan.nodeCount, alloc.tableOffset(), outBuf);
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