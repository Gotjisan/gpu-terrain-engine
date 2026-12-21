package com.gotjisan.rustgpuaccel.mixin;

import com.gotjisan.rustgpuaccel.nativebridge.BlendedNoiseInfo;
import com.gotjisan.rustgpuaccel.nativebridge.BlendedNoisePlan;
import com.gotjisan.rustgpuaccel.nativebridge.NativeGpuBridge;
import net.minecraft.world.level.levelgen.DensityFunction;
import net.minecraft.world.level.levelgen.synth.BlendedNoise;
import net.minecraft.world.level.levelgen.synth.ImprovedNoise;
import net.minecraft.world.level.levelgen.synth.PerlinNoise;
import org.spongepowered.asm.mixin.Final;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Shadow;
import org.spongepowered.asm.mixin.Unique;

import java.nio.ByteBuffer;

@Mixin(BlendedNoise.class)
public abstract class BlendedNoiseMixin implements DensityFunction.SimpleFunction, BlendedNoiseInfo {

    @Shadow @Final private PerlinNoise minLimitNoise;
    @Shadow @Final private PerlinNoise maxLimitNoise;
    @Shadow @Final private PerlinNoise mainNoise;
    @Shadow @Final private double xzMultiplier;
    @Shadow @Final private double yMultiplier;
    @Shadow @Final private double xzFactor;
    @Shadow @Final private double yFactor;
    @Shadow @Final private double smearScaleMultiplier;

    @Unique private volatile BlendedNoisePlan rustgpu$plan;

    @Unique
    private BlendedNoisePlan rustgpu$getPlan() {
        BlendedNoisePlan plan = this.rustgpu$plan;
        if (plan != null) return plan;

        synchronized (this) {
            plan = this.rustgpu$plan;
            if (plan != null) return plan;

            ImprovedNoise[] octaves = new ImprovedNoise[NativeGpuBridge.BLENDED_OCTAVES];
            byte[] packed = new byte[NativeGpuBridge.BLENDED_OCTAVES * 256];
            rustgpu$collect(this.mainNoise, 8, 0, octaves, packed);
            rustgpu$collect(this.minLimitNoise, 16, 8, octaves, packed);
            rustgpu$collect(this.maxLimitNoise, 16, 24, octaves, packed);

            plan = new BlendedNoisePlan(octaves, packed, new NativeGpuBridge.AtlasKey(packed));
            this.rustgpu$plan = plan;
            return plan;
        }
    }

    @Unique
    private static void rustgpu$collect(PerlinNoise perlin, int count, int base, ImprovedNoise[] octaves, byte[] packed) {
        for (int i = 0; i < count; i++) {
            ImprovedNoise n = perlin.getOctaveNoise(i);
            octaves[base + i] = n;
            if (n != null) {
                System.arraycopy(((ImprovedNoiseAccessor) (Object) n).getPermutationTable(), 0, packed, (base + i) * 256, 256);
            }
        }
    }

    @Unique
    private static float rustgpu$wrapTo256(double value) {
        return (float) (value - Math.floor(value / 256.0) * 256.0);
    }

    @Unique
    private static void rustgpu$packBlendedOctave(
            ByteBuffer octBuf,
            int index,
            int permSlot,
            ImprovedNoise noise,
            double baseX,
            double baseY,
            double baseZ,
            double xzMult,
            double yMult,
            double yScale,
            double invO
    ) {
        int offset = index * 48;
        if (noise == null) {
            for (int k = 0; k < 32; k += 4) {
                octBuf.putFloat(offset + k, 0.0f);
            }
            octBuf.putInt(offset + 32, 0xFFFFFFFF);
            octBuf.putInt(offset + 36, 0);
            octBuf.putInt(offset + 40, 0);
            octBuf.putInt(offset + 44, 0);
            return;
        }

        octBuf.putFloat(offset, rustgpu$wrapTo256(PerlinNoise.wrap(baseX * xzMult) + noise.xo));
        octBuf.putFloat(offset + 4, rustgpu$wrapTo256(PerlinNoise.wrap(baseY * yMult) + noise.yo));
        octBuf.putFloat(offset + 8, rustgpu$wrapTo256(PerlinNoise.wrap(baseZ * xzMult) + noise.zo));
        octBuf.putFloat(offset + 12, (float) (baseY * yMult));
        octBuf.putFloat(offset + 16, (float) xzMult);
        octBuf.putFloat(offset + 20, (float) yMult);
        octBuf.putFloat(offset + 24, (float) yScale);
        octBuf.putFloat(offset + 28, (float) invO);
        octBuf.putInt(offset + 32, permSlot * 512);
        octBuf.putInt(offset + 36, 0);
        octBuf.putInt(offset + 40, 0);
        octBuf.putInt(offset + 44, 0);
    }

    @Override
    public double[] rustgpu$blendedParams() {
        return new double[]{this.xzMultiplier, this.yMultiplier, this.xzFactor, this.yFactor, this.smearScaleMultiplier};
    }

    @Override
    public BlendedNoisePlan rustgpu$blendedPlan() {
        return this.rustgpu$getPlan();
    }

    @Override
    public void rustgpu$packBlended(ByteBuffer octBuf, int baseSlot, int bx, int by, int bz) {
        ImprovedNoise[] octs = this.rustgpu$getPlan().octaves();
        double baseX = bx;
        double baseY = by;
        double baseZ = bz;
        double mainXzBase = this.xzMultiplier / this.xzFactor;
        double mainYBase = this.yMultiplier / this.yFactor;
        double j = this.yMultiplier * this.smearScaleMultiplier;
        double k = j / this.yFactor;

        double o = 1.0;
        double invO = 1.0;
        for (int p = 0; p < 8; p++) {
            rustgpu$packBlendedOctave(octBuf, p, baseSlot + p, octs[p],
                    baseX, baseY, baseZ, mainXzBase * o, mainYBase * o, k * o, invO);
            o /= 2.0;
            invO *= 2.0;
        }

        o = 1.0;
        invO = 1.0;
        for (int r = 0; r < 16; r++) {
            double xzM = this.xzMultiplier * o;
            double yM = this.yMultiplier * o;
            double yS = j * o;
            rustgpu$packBlendedOctave(octBuf, 8 + r, baseSlot + 8 + r, octs[8 + r],
                    baseX, baseY, baseZ, xzM, yM, yS, invO);
            rustgpu$packBlendedOctave(octBuf, 24 + r, baseSlot + 24 + r, octs[24 + r],
                    baseX, baseY, baseZ, xzM, yM, yS, invO);
            o /= 2.0;
            invO *= 2.0;
        }
    }

    @Override
    public void fillArray(double[] array, DensityFunction.ContextProvider contextProvider) {
        int len = array.length;
        long work = (long) len * NativeGpuBridge.BLENDED_OCTAVES;
        boolean eligible = NativeGpuBridge.legacyReady()
                && len >= NativeGpuBridge.MIN_NOISE_POINTS
                && len <= NativeGpuBridge.MAX_BATCH_ELEMENTS
                && work >= NativeGpuBridge.MIN_NOISE_WORK;
        if (!eligible) {
            contextProvider.fillAllDirectly(array, this);
            return;
        }

        com.gotjisan.rustgpuaccel.nativebridge.AdaptiveDispatch ad =
                com.gotjisan.rustgpuaccel.nativebridge.AdaptiveDispatch.BLENDED_NOISE;
        if (ad.preferGpu(work)) {
            long t0 = System.nanoTime();
            if (this.rustgpu$tryGpu(array, contextProvider)) {
                ad.recordGpu(System.nanoTime() - t0);
                return;
            }
        }
        long t0 = System.nanoTime();
        contextProvider.fillAllDirectly(array, this);
        ad.recordCpu(System.nanoTime() - t0, work);
    }

    @Unique
    private boolean rustgpu$tryGpu(double[] array, DensityFunction.ContextProvider contextProvider) {
        int len = array.length;
        if (!NativeGpuBridge.legacyReady()) return false;
        if (len < NativeGpuBridge.MIN_NOISE_POINTS
                || len > NativeGpuBridge.MAX_BATCH_ELEMENTS
                || (long) len * NativeGpuBridge.BLENDED_OCTAVES < NativeGpuBridge.MIN_NOISE_WORK) {
            NativeGpuBridge.CPU_SKIPPED_BATCHES.incrementAndGet();
            return false;
        }

        BlendedNoisePlan plan = this.rustgpu$getPlan();
        ImprovedNoise[] octs = plan.octaves();

        NativeGpuBridge.Frame frame = NativeGpuBridge.enterFrame();
        if (frame == null) return false;
        try {
            DensityFunction.FunctionContext firstCtx = contextProvider.forIndex(0);
            int bx = firstCtx.blockX();
            int by = firstCtx.blockY();
            int bz = firstCtx.blockZ();

            float[] tmp = frame.floats(len * 4);
            for (int i = 0, j = 0; i < len; i++, j += 4) {
                DensityFunction.FunctionContext ctx = contextProvider.forIndex(i);
                tmp[j] = (float) (ctx.blockX() - bx);
                tmp[j + 1] = (float) (ctx.blockY() - by);
                tmp[j + 2] = (float) (ctx.blockZ() - bz);
                tmp[j + 3] = 0.0f;
            }
            frame.pointsF(len * 16).put(0, tmp, 0, len * 4);
            ByteBuffer ptBuf = frame.points(len * 16);
            ByteBuffer octBuf = frame.octaves();
            ByteBuffer outBuf = frame.out(len * 4);

            int baseSlot = NativeGpuBridge.acquirePermTables(plan.key(), plan.packedTables(), NativeGpuBridge.BLENDED_OCTAVES);
            if (baseSlot < 0) return false;
            boolean ok;
            try {
                this.rustgpu$packBlended(octBuf, baseSlot, bx, by, bz);
                ok = NativeGpuBridge.dispatchFusedBlendedNoiseBatch(ptBuf, len, octBuf, outBuf);
            } finally {
                NativeGpuBridge.releaseAtlas();
            }
            if (!ok) return false;

            frame.readOut(array, len);
            return true;
        } finally {
            NativeGpuBridge.exitFrame();
        }
    }
}