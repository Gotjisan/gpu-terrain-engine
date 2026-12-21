package com.gotjisan.rustgpuaccel.mixin;

import it.unimi.dsi.fastutil.doubles.DoubleList;
import net.minecraft.world.level.levelgen.synth.ImprovedNoise;
import net.minecraft.world.level.levelgen.synth.PerlinNoise;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.gen.Accessor;

@Mixin(PerlinNoise.class)
public interface PerlinNoiseAccessor {
    @Accessor("noiseLevels")
    ImprovedNoise[] getNoiseLevels();

    @Accessor("amplitudes")
    DoubleList getAmplitudes();

    @Accessor("lowestFreqInputFactor")
    double getLowestFreqInputFactor();

    @Accessor("lowestFreqValueFactor")
    double getLowestFreqValueFactor();
}