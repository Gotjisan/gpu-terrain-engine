package com.gotjisan.rustgpuaccel.nativebridge;

import net.minecraft.world.level.levelgen.DensityFunction;

/**
 * Duck interface mixed into the vanilla noise density functions so the router compiler can read
 * their (package-private) records: DensityFunctions.Noise / ShiftedNoise / ShiftA / ShiftB / Shift.
 */
public interface NoiseNodeAccessor {
    int NOISE = 1;          // noise.getValue(x*xz, y*y, z*xz)
    int SHIFTED_NOISE = 2;  // noise.getValue(x*xz + sx, y*y + sy, z*xz + sz)
    int SHIFT_A = 3;        // offset.getValue(x*0.25, 0, z*0.25) * 4
    int SHIFT_B = 4;        // offset.getValue(z*0.25, x*0.25, 0) * 4
    int SHIFT = 5;          // offset.getValue(x*0.25, y*0.25, z*0.25) * 4

    int rustgpu$noiseKind();

    DensityFunction.NoiseHolder rustgpu$noiseHolder();

    default double rustgpu$xzScale() {
        return 0.25;
    }

    default double rustgpu$yScale() {
        return 0.25;
    }

    default DensityFunction rustgpu$shiftX() {
        return null;
    }

    default DensityFunction rustgpu$shiftY() {
        return null;
    }

    default DensityFunction rustgpu$shiftZ() {
        return null;
    }
}
