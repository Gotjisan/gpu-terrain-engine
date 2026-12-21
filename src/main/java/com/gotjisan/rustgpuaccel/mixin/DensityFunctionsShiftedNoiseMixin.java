package com.gotjisan.rustgpuaccel.mixin;

import com.gotjisan.rustgpuaccel.nativebridge.NativeGpuBridge;
import com.gotjisan.rustgpuaccel.nativebridge.NoiseNodeAccessor;
import com.gotjisan.rustgpuaccel.nativebridge.NormalNoiseGpuEvaluator;
import net.minecraft.world.level.levelgen.DensityFunction;
import net.minecraft.world.level.levelgen.synth.NormalNoise;
import org.spongepowered.asm.mixin.Final;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Shadow;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

@Mixin(targets = "net.minecraft.world.level.levelgen.DensityFunctions$ShiftedNoise")
public abstract class DensityFunctionsShiftedNoiseMixin implements NoiseNodeAccessor {

    @Shadow @Final private DensityFunction shiftX;
    @Shadow @Final private DensityFunction shiftY;
    @Shadow @Final private DensityFunction shiftZ;
    @Shadow @Final private double xzScale;
    @Shadow @Final private double yScale;
    @Shadow @Final private DensityFunction.NoiseHolder noise;

    @Override
    public int rustgpu$noiseKind() {
        return SHIFTED_NOISE;
    }

    @Override
    public DensityFunction.NoiseHolder rustgpu$noiseHolder() {
        return this.noise;
    }

    @Override
    public double rustgpu$xzScale() {
        return this.xzScale;
    }

    @Override
    public double rustgpu$yScale() {
        return this.yScale;
    }

    @Override
    public DensityFunction rustgpu$shiftX() {
        return this.shiftX;
    }

    @Override
    public DensityFunction rustgpu$shiftY() {
        return this.shiftY;
    }

    @Override
    public DensityFunction rustgpu$shiftZ() {
        return this.shiftZ;
    }

    @Inject(method = "fillArray", at = @At("HEAD"), cancellable = true)
    private void rustgpu$fillArray(double[] array, DensityFunction.ContextProvider contextProvider, CallbackInfo ci) {
        int len = array.length;
        NormalNoise normalNoise = this.noise.noise();
        if (!NormalNoiseGpuEvaluator.canEvaluate(normalNoise, len)) {
            return;
        }

        NativeGpuBridge.Frame frame = NativeGpuBridge.enterFrame();
        if (frame == null) return;
        try {
            // Own frame: shiftX/Y/Z.fillArray may recurse into other GPU evaluators.
            double[] xs = frame.doubles(1, len);
            double[] ys = frame.doubles(2, len);
            double[] zs = frame.doubles(3, len);
            this.shiftX.fillArray(xs, contextProvider);
            this.shiftY.fillArray(ys, contextProvider);
            this.shiftZ.fillArray(zs, contextProvider);

            for (int i = 0; i < len; i++) {
                DensityFunction.FunctionContext ctx = contextProvider.forIndex(i);
                xs[i] += (double) ctx.blockX() * this.xzScale;
                ys[i] += (double) ctx.blockY() * this.yScale;
                zs[i] += (double) ctx.blockZ() * this.xzScale;
            }
            // GPU or CPU – chosen by measured cost; coordinates are reused either way.
            NormalNoiseGpuEvaluator.evaluate(normalNoise, xs, ys, zs, array);
            ci.cancel();
        } finally {
            NativeGpuBridge.exitFrame();
        }
    }
}
