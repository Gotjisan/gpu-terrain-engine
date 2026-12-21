package com.gotjisan.rustgpuaccel.nativebridge;

import net.minecraft.world.level.levelgen.DensityFunction;

/**
 * Duck interface for DensityFunctions.WeirdScaledSampler (record input, noise, rarityValueMapper):
 * {@code e = mapper(input); return e * |noise.getValue(x / e, y / e, z / e)|}.
 */
public interface WeirdSamplerInfo {
    int TYPE_UNKNOWN = 0;
    int TYPE_1 = 1; // "type_1": QuantizedSpaghettiRarity.getSpaghettiRarity3D
    int TYPE_2 = 2; // "type_2": QuantizedSpaghettiRarity.getSphaghettiRarity2D

    DensityFunction rustgpu$weirdInput();

    DensityFunction.NoiseHolder rustgpu$weirdNoise();

    int rustgpu$weirdType();
}
