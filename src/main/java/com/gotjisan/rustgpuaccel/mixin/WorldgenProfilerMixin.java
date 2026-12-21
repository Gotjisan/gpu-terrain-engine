package com.gotjisan.rustgpuaccel.mixin;

import com.gotjisan.rustgpuaccel.nativebridge.WorldgenProfiler;
import net.minecraft.world.level.levelgen.NoiseBasedChunkGenerator;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfoReturnable;

/** Timing only (see WorldgenProfiler); require = 0 so C2ME rewrites can never make this fail. */
@Mixin(NoiseBasedChunkGenerator.class)
public abstract class WorldgenProfilerMixin {

    @Inject(method = "doCreateBiomes", at = @At("HEAD"), require = 0)
    private void rustgpu$biomesBegin(CallbackInfo ci) {
        WorldgenProfiler.begin(WorldgenProfiler.BIOMES);
    }

    @Inject(method = "doCreateBiomes", at = @At("RETURN"), require = 0)
    private void rustgpu$biomesEnd(CallbackInfo ci) {
        WorldgenProfiler.end(WorldgenProfiler.BIOMES);
    }

    @Inject(method = "createNoiseChunk", at = @At("HEAD"), require = 0)
    private void rustgpu$noiseChunkBegin(CallbackInfoReturnable<?> cir) {
        WorldgenProfiler.begin(WorldgenProfiler.NOISECHUNK);
    }

    @Inject(method = "createNoiseChunk", at = @At("RETURN"), require = 0)
    private void rustgpu$noiseChunkEnd(CallbackInfoReturnable<?> cir) {
        WorldgenProfiler.end(WorldgenProfiler.NOISECHUNK);
    }

    @Inject(method = "doFill", at = @At("HEAD"), require = 0)
    private void rustgpu$noiseBegin(CallbackInfoReturnable<?> cir) {
        WorldgenProfiler.begin(WorldgenProfiler.NOISE);
    }

    @Inject(method = "doFill", at = @At("RETURN"), require = 0)
    private void rustgpu$noiseEnd(CallbackInfoReturnable<?> cir) {
        WorldgenProfiler.end(WorldgenProfiler.NOISE);
    }

    @Inject(method = "buildSurface(Lnet/minecraft/server/level/WorldGenRegion;Lnet/minecraft/world/level/StructureManager;Lnet/minecraft/world/level/levelgen/RandomState;Lnet/minecraft/world/level/chunk/ChunkAccess;)V",
            at = @At("HEAD"), require = 0)
    private void rustgpu$surfaceBegin(CallbackInfo ci) {
        WorldgenProfiler.begin(WorldgenProfiler.SURFACE);
    }

    @Inject(method = "buildSurface(Lnet/minecraft/server/level/WorldGenRegion;Lnet/minecraft/world/level/StructureManager;Lnet/minecraft/world/level/levelgen/RandomState;Lnet/minecraft/world/level/chunk/ChunkAccess;)V",
            at = @At("RETURN"), require = 0)
    private void rustgpu$surfaceEnd(CallbackInfo ci) {
        WorldgenProfiler.end(WorldgenProfiler.SURFACE);
    }

    @Inject(method = "applyCarvers", at = @At("HEAD"), require = 0)
    private void rustgpu$carversBegin(CallbackInfo ci) {
        WorldgenProfiler.begin(WorldgenProfiler.CARVERS);
    }

    @Inject(method = "applyCarvers", at = @At("RETURN"), require = 0)
    private void rustgpu$carversEnd(CallbackInfo ci) {
        WorldgenProfiler.end(WorldgenProfiler.CARVERS);
    }
}
