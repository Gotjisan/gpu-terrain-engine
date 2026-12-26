package com.gotjisan.rustgpuaccel.mixin;

import net.minecraft.core.Holder;
import net.minecraft.world.level.biome.Biome;
import net.minecraft.world.level.biome.Climate;
import net.minecraft.world.level.biome.MultiNoiseBiomeSource;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.gen.Invoker;

/** The biome list of a dimension (read by BiomePlan). */
@Mixin(MultiNoiseBiomeSource.class)
public interface MultiNoiseSourceInvoker {
    @Invoker("parameters")
    Climate.ParameterList<Holder<Biome>> rustgpu$parameters();
}
