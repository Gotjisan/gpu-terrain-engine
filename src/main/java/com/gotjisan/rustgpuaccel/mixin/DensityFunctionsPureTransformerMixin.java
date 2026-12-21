package com.gotjisan.rustgpuaccel.mixin;

import com.gotjisan.rustgpuaccel.nativebridge.GraphGpuEvaluator;
import net.minecraft.world.level.levelgen.DensityFunction;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

@Mixin(targets = "net.minecraft.world.level.levelgen.DensityFunctions$PureTransformer")
public interface DensityFunctionsPureTransformerMixin {

    @Inject(method = "fillArray", at = @At("HEAD"), cancellable = true)
    private void rustgpu$fillArray(double[] array, DensityFunction.ContextProvider contextProvider, CallbackInfo ci) {
        if (GraphGpuEvaluator.evaluateBatch((DensityFunction) this, array, contextProvider)) {
            ci.cancel();
        }
    }
}