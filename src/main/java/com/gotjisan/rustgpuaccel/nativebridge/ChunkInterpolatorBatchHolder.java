package com.gotjisan.rustgpuaccel.nativebridge;

import net.minecraft.world.level.levelgen.DensityFunction;

public interface ChunkInterpolatorBatchHolder {
    DensityFunction rustgpu$getNoiseFiller();

    double[] rustgpu$getFlatCache();

    void rustgpu$setFlatCache(double[] cache, int sizeZ, int sizeY);

    void rustgpu$clearFlatCache();

    void rustgpu$copySliceFromFlat(boolean isSlice0, int xIdx, int sizeZ, int sizeY);
}