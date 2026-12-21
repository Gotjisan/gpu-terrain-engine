package com.gotjisan.rustgpuaccel.mixin;

import com.gotjisan.rustgpuaccel.nativebridge.WorldgenProfiler;
import net.minecraft.world.level.levelgen.NoiseChunk;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfoReturnable;

/** Timing only (see WorldgenProfiler): where the noise step's time goes. */
@Mixin(NoiseChunk.class)
public abstract class NoiseChunkProfilerMixin {

    @Inject(method = "getInterpolatedState", at = @At("HEAD"), require = 0)
    private void rustgpu$stateBegin(CallbackInfoReturnable<?> cir) {
        WorldgenProfiler.beginSampled(WorldgenProfiler.STATE);
    }

    @Inject(method = "getInterpolatedState", at = @At("RETURN"), require = 0)
    private void rustgpu$stateEnd(CallbackInfoReturnable<?> cir) {
        WorldgenProfiler.endSampled(WorldgenProfiler.STATE);
    }

    @Inject(method = "fillSlice", at = @At("HEAD"), require = 0)
    private void rustgpu$sliceBegin(CallbackInfo ci) {
        WorldgenProfiler.begin(WorldgenProfiler.SLICE);
    }

    @Inject(method = "fillSlice", at = @At("RETURN"), require = 0)
    private void rustgpu$sliceEnd(CallbackInfo ci) {
        WorldgenProfiler.end(WorldgenProfiler.SLICE);
    }
}
