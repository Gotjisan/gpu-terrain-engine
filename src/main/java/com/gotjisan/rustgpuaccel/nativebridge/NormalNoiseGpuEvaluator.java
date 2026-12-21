package com.gotjisan.rustgpuaccel.nativebridge;

import com.gotjisan.rustgpuaccel.mixin.ImprovedNoiseAccessor;
import com.gotjisan.rustgpuaccel.mixin.NormalNoiseAccessor;
import com.gotjisan.rustgpuaccel.mixin.PerlinNoiseAccessor;
import it.unimi.dsi.fastutil.doubles.DoubleList;
import net.minecraft.world.level.levelgen.synth.ImprovedNoise;
import net.minecraft.world.level.levelgen.synth.NormalNoise;
import net.minecraft.world.level.levelgen.synth.PerlinNoise;

import java.nio.ByteBuffer;
import java.util.ArrayList;
import java.util.List;

public final class NormalNoiseGpuEvaluator {
    private static final double INPUT_FACTOR = 1.0181268882175227;

    private NormalNoiseGpuEvaluator() {}

    /** Per-octave constants, resolved once (multiplier already includes INPUT_FACTOR for the second noise). */
    /** Package-private: reused by RouterCompiler. */
    record OctaveEntry(double xo, double yo, double zo, double mult, float weight) {}

    record CachedPlan(OctaveEntry[] entries, byte[] packedTables, NativeGpuBridge.AtlasKey key, float valueFactor) {
        boolean supported() {
            return entries.length > 0 && entries.length <= NativeGpuBridge.MAX_FUSED_OCTAVES;
        }
    }

    /**
     * Plan is cached on the NormalNoise instance. The old cache was keyed by
     * System.identityHashCode(), which is NOT unique: two different noises with colliding hashes
     * would silently share octave tables (wrong terrain), and the map was never cleared.
     */
    static CachedPlan getPlan(NormalNoise normalNoise) {
        GpuPlanHolder holder = (GpuPlanHolder) (Object) normalNoise;
        if (holder.rustgpu$getGpuPlan() instanceof CachedPlan plan) return plan;

        synchronized (holder) {
            if (holder.rustgpu$getGpuPlan() instanceof CachedPlan plan) return plan;
            CachedPlan plan = buildPlan(normalNoise);
            holder.rustgpu$setGpuPlan(plan);
            return plan;
        }
    }

    private static CachedPlan buildPlan(NormalNoise normalNoise) {
        NormalNoiseAccessor acc = (NormalNoiseAccessor) (Object) normalNoise;
        List<ImprovedNoise> noises = new ArrayList<>();
        List<OctaveEntry> entries = new ArrayList<>();

        collectPerlin(acc.getFirst(), 1.0, noises, entries);
        collectPerlin(acc.getSecond(), INPUT_FACTOR, noises, entries);

        byte[] packed = new byte[noises.size() * 256];
        for (int i = 0; i < noises.size(); i++) {
            byte[] perm = ((ImprovedNoiseAccessor) (Object) noises.get(i)).getPermutationTable();
            System.arraycopy(perm, 0, packed, i * 256, 256);
        }

        return new CachedPlan(
                entries.toArray(new OctaveEntry[0]),
                packed,
                new NativeGpuBridge.AtlasKey(packed),
                (float) acc.getValueFactor()
        );
    }

    private static void collectPerlin(PerlinNoise perlin, double inputScale, List<ImprovedNoise> noises, List<OctaveEntry> out) {
        PerlinNoiseAccessor pAcc = (PerlinNoiseAccessor) (Object) perlin;
        ImprovedNoise[] levels = pAcc.getNoiseLevels();
        DoubleList amps = pAcc.getAmplitudes();
        double e = pAcc.getLowestFreqInputFactor();
        double f = pAcc.getLowestFreqValueFactor();

        for (int i = 0; i < levels.length; i++) {
            ImprovedNoise n = levels[i];
            if (n != null) {
                double weight = amps.getDouble(i) * f;
                if (weight != 0.0) {
                    noises.add(n);
                    out.add(new OctaveEntry(n.xo, n.yo, n.zo, e * inputScale, (float) weight));
                }
            }
            e *= 2.0;
            f /= 2.0;
        }
    }

    private static float wrapTo256(double value) {
        return (float) (value - Math.floor(value / 256.0) * 256.0);
    }

    /** Cheap pre-check so callers don't build coordinate arrays for batches that will be rejected. */
    public static boolean canEvaluate(NormalNoise normalNoise, int len) {
        if (!NativeGpuBridge.legacyReady() || normalNoise == null) {
            return false;
        }
        if (len < NativeGpuBridge.MIN_NOISE_POINTS || len > NativeGpuBridge.MAX_BATCH_ELEMENTS) {
            NativeGpuBridge.CPU_SKIPPED_BATCHES.incrementAndGet();
            return false;
        }
        CachedPlan plan = getPlan(normalNoise);
        if (!plan.supported()) {
            return false;
        }
        if ((long) len * plan.entries.length < NativeGpuBridge.MIN_NOISE_WORK) {
            NativeGpuBridge.CPU_SKIPPED_BATCHES.incrementAndGet();
            return false;
        }
        return true;
    }

    /**
     * Always fills {@code outResults}: on the GPU or on the CPU, whichever {@link AdaptiveDispatch}
     * currently measures as faster for this batch size. Call only after {@link #canEvaluate}.
     */
    public static void evaluate(NormalNoise normalNoise, double[] xs, double[] ys, double[] zs, double[] outResults) {
        int len = outResults.length;
        long work = (long) len * getPlan(normalNoise).entries.length;
        AdaptiveDispatch ad = AdaptiveDispatch.NORMAL_NOISE;

        if (ad.preferGpu(work)) {
            long t0 = System.nanoTime();
            if (evaluateBatch(normalNoise, xs, ys, zs, outResults)) {
                ad.recordGpu(System.nanoTime() - t0);
                return;
            }
        }

        long t0 = System.nanoTime();
        for (int i = 0; i < len; i++) {
            outResults[i] = normalNoise.getValue(xs[i], ys[i], zs[i]);
        }
        ad.recordCpu(System.nanoTime() - t0, work);
    }

    public static boolean evaluateBatch(NormalNoise normalNoise, double[] xs, double[] ys, double[] zs, double[] outResults) {
        int len = outResults.length;
        if (!canEvaluate(normalNoise, len) || xs.length < len || ys.length < len || zs.length < len) {
            return false;
        }

        CachedPlan plan = getPlan(normalNoise);
        OctaveEntry[] entries = plan.entries;
        int octaves = entries.length;

        NativeGpuBridge.Frame frame = NativeGpuBridge.enterFrame();
        if (frame == null) return false;
        try {
            double baseX = xs[0];
            double baseY = ys[0];
            double baseZ = zs[0];

            // Relative coordinates (dx, dy, dz, pad) - packed into a float[] and copied in bulk.
            float[] tmp = frame.floats(len * 4);
            for (int i = 0, j = 0; i < len; i++, j += 4) {
                tmp[j] = (float) (xs[i] - baseX);
                tmp[j + 1] = (float) (ys[i] - baseY);
                tmp[j + 2] = (float) (zs[i] - baseZ);
                tmp[j + 3] = 0.0f;
            }
            frame.pointsF(len * 16).put(0, tmp, 0, len * 4);
            ByteBuffer ptBuf = frame.points(len * 16);
            ByteBuffer octBuf = frame.octaves();
            ByteBuffer outBuf = frame.out(len * 4);

            int baseSlot = NativeGpuBridge.acquirePermTables(plan.key, plan.packedTables, octaves);
            if (baseSlot < 0) return false;
            boolean ok;
            try {
                for (int o = 0; o < octaves; o++) {
                    OctaveEntry entry = entries[o];
                    double mult = entry.mult;
                    int offset = o * 32;
                    octBuf.putFloat(offset, wrapTo256(PerlinNoise.wrap(baseX * mult) + entry.xo));
                    octBuf.putFloat(offset + 4, wrapTo256(PerlinNoise.wrap(baseY * mult) + entry.yo));
                    octBuf.putFloat(offset + 8, wrapTo256(PerlinNoise.wrap(baseZ * mult) + entry.zo));
                    octBuf.putFloat(offset + 12, (float) mult);
                    octBuf.putFloat(offset + 16, entry.weight);
                    octBuf.putInt(offset + 20, (baseSlot + o) * 512);
                    octBuf.putInt(offset + 24, 0);
                    octBuf.putInt(offset + 28, 0);
                }
                ok = NativeGpuBridge.dispatchFusedNormalNoiseBatch(ptBuf, len, octBuf, octaves, plan.valueFactor, outBuf);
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