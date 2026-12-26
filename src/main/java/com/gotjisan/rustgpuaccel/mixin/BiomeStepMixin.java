package com.gotjisan.rustgpuaccel.mixin;

import com.gotjisan.rustgpuaccel.nativebridge.BiomeFill;
import net.minecraft.world.level.StructureManager;
import net.minecraft.world.level.chunk.ChunkAccess;
import net.minecraft.world.level.levelgen.NoiseBasedChunkGenerator;
import net.minecraft.world.level.levelgen.RandomState;
import net.minecraft.world.level.levelgen.blending.Blender;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

/** Tells BiomeFill which dimension the biomes step on this thread belongs to. */
@Mixin(NoiseBasedChunkGenerator.class)
public abstract class BiomeStepMixin {
    @Inject(method = "doCreateBiomes", at = @At("HEAD"), require = 0)
    private void rustgpu$enterBiomes(Blender blender, RandomState randomState, StructureManager structures, ChunkAccess chunk, CallbackInfo ci) {
        BiomeFill.enter(randomState);
    }

    @Inject(method = "doCreateBiomes", at = @At("RETURN"), require = 0)
    private void rustgpu$leaveBiomes(Blender blender, RandomState randomState, StructureManager structures, ChunkAccess chunk, CallbackInfo ci) {
        BiomeFill.leave();
    }
}
