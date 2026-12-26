package com.gotjisan.rustgpuaccel.mixin;

import com.gotjisan.rustgpuaccel.nativebridge.BiomeFill;
import net.minecraft.world.level.biome.BiomeResolver;
import net.minecraft.world.level.biome.Climate;
import net.minecraft.world.level.chunk.ChunkAccess;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

/** The biomes step (see BiomeFill, which calls this method again with the finished answers). */
@Mixin(ChunkAccess.class)
public abstract class ChunkBiomesMixin {
    @Inject(method = "fillBiomesFromNoise", at = @At("HEAD"), cancellable = true, require = 0)
    private void rustgpu$fillBiomes(BiomeResolver resolver, Climate.Sampler sampler, CallbackInfo ci) {
        if (BiomeFill.fill((ChunkAccess) (Object) this, resolver, sampler)) ci.cancel();
    }
}
