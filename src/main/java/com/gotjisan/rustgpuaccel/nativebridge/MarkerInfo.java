package com.gotjisan.rustgpuaccel.nativebridge;

import net.minecraft.world.level.levelgen.DensityFunction;

/** Duck interface mixed into DensityFunctions.Marker (its Type enum is not accessible directly). */
public interface MarkerInfo {
    int INTERPOLATED = 1;
    int FLAT_CACHE = 2;
    int CACHE_2D = 3;
    int CACHE_ONCE = 4;
    int CACHE_ALL_IN_CELL = 5;
    int UNKNOWN = 0;

    int rustgpu$markerKind();

    DensityFunction rustgpu$markerWrapped();
}
