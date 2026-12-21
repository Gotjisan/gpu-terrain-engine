package com.gotjisan.rustgpuaccel.mixin;

import com.gotjisan.rustgpuaccel.nativebridge.WorldgenProfiler;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfoReturnable;

/** Timing only (see WorldgenProfiler). */
@Mixin(targets = "net.minecraft.world.level.levelgen.Aquifer$NoiseBasedAquifer")
public abstract class AquiferProfilerMixin {

    @Inject(method = "computeSubstance", at = @At("HEAD"), require = 0)
    private void rustgpu$aquiferBegin(CallbackInfoReturnable<?> cir) {
        WorldgenProfiler.beginSampled(WorldgenProfiler.AQUIFER);
    }

    @Inject(method = "computeSubstance", at = @At("RETURN"), require = 0)
    private void rustgpu$aquiferEnd(CallbackInfoReturnable<?> cir) {
        WorldgenProfiler.endSampled(WorldgenProfiler.AQUIFER);
    }

    @Inject(method = "computeFluid", at = @At("HEAD"), require = 0)
    private void rustgpu$fluidBegin(CallbackInfoReturnable<?> cir) {
        WorldgenProfiler.begin(WorldgenProfiler.FLUID);
    }

    @Inject(method = "computeFluid", at = @At("RETURN"), require = 0)
    private void rustgpu$fluidEnd(CallbackInfoReturnable<?> cir) {
        WorldgenProfiler.end(WorldgenProfiler.FLUID);
    }

    @Inject(method = "calculatePressure", at = @At("HEAD"), require = 0)
    private void rustgpu$pressureBegin(CallbackInfoReturnable<?> cir) {
        WorldgenProfiler.beginSampled(WorldgenProfiler.PRESSURE);
    }

    @Inject(method = "calculatePressure", at = @At("RETURN"), require = 0)
    private void rustgpu$pressureEnd(CallbackInfoReturnable<?> cir) {
        WorldgenProfiler.endSampled(WorldgenProfiler.PRESSURE);
    }
}
