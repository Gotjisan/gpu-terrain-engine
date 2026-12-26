package com.gotjisan.rustgpuaccel.mixin;

import com.gotjisan.rustgpuaccel.nativebridge.BiomeFill;
import net.minecraft.core.RegistryAccess;
import net.minecraft.world.level.StructureManager;
import net.minecraft.world.level.chunk.ChunkAccess;
import net.minecraft.world.level.chunk.ChunkGenerator;
import net.minecraft.world.level.chunk.ChunkGeneratorStructureState;
import net.minecraft.world.level.levelgen.NoiseBasedChunkGenerator;
import net.minecraft.world.level.levelgen.structure.templatesystem.StructureTemplateManager;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

/** Structure starts are done: BiomeFill may begin with the biomes of this chunk's group. */
@Mixin(ChunkGenerator.class)
public abstract class StructureStartsMixin {
    @Inject(method = "createStructures", at = @At("RETURN"), require = 0)
    private void rustgpu$structuresDone(RegistryAccess registries, ChunkGeneratorStructureState state, StructureManager structures,
                                        ChunkAccess chunk, StructureTemplateManager templates, CallbackInfo ci) {
        ChunkGenerator self = (ChunkGenerator) (Object) this;
        if (self instanceof NoiseBasedChunkGenerator) BiomeFill.structuresDone(self.getBiomeSource(), state.randomState(), chunk);
    }
}
