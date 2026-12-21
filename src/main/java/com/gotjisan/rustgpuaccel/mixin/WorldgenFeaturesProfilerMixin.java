package com.gotjisan.rustgpuaccel.mixin;

import com.gotjisan.rustgpuaccel.nativebridge.WorldgenProfiler;
import net.minecraft.world.level.chunk.ChunkGenerator;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

/** Timing only (see WorldgenProfiler). */
@Mixin(ChunkGenerator.class)
public abstract class WorldgenFeaturesProfilerMixin {

    @Inject(method = "applyBiomeDecoration", at = @At("HEAD"), require = 0)
    private void rustgpu$featuresBegin(CallbackInfo ci) {
        WorldgenProfiler.begin(WorldgenProfiler.FEATURES);
    }

    @Inject(method = "applyBiomeDecoration", at = @At("RETURN"), require = 0)
    private void rustgpu$featuresEnd(CallbackInfo ci) {
        WorldgenProfiler.end(WorldgenProfiler.FEATURES);
    }
}
