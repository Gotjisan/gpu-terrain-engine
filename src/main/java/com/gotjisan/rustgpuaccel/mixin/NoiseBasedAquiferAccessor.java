package com.gotjisan.rustgpuaccel.mixin;

import net.minecraft.world.level.levelgen.Aquifer;
import net.minecraft.world.level.levelgen.DensityFunction;
import net.minecraft.world.level.levelgen.PositionalRandomFactory;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.gen.Accessor;
import org.spongepowered.asm.mixin.gen.Invoker;

/** Read access for FastAquifer (exact port of computeSubstance, barrier noise batched on the GPU). */
@Mixin(Aquifer.NoiseBasedAquifer.class)
public interface NoiseBasedAquiferAccessor {
    @Accessor("positionalRandomFactory")
    PositionalRandomFactory rustgpu$positionalRandomFactory();

    @Accessor("globalFluidPicker")
    Aquifer.FluidPicker rustgpu$globalFluidPicker();

    @Accessor("barrierNoise")
    DensityFunction rustgpu$barrierNoise();

    @Invoker("getAquiferStatus")
    Aquifer.FluidStatus rustgpu$getAquiferStatus(long location);
}
