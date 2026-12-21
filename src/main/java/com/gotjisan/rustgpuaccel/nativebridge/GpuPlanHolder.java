package com.gotjisan.rustgpuaccel.nativebridge;

/**
 * Duck interface mixed into NormalNoise / BlendedNoise / DensityFunctions.Ap2 / DensityFunctions.Spline.
 * The compiled GPU plan is stored on the instance itself, so it is garbage-collected together with
 * it. The previous global identity maps kept every per-chunk density-function tree (and through it
 * the whole NoiseChunk) alive forever, which leaked memory during long play sessions.
 */
public interface GpuPlanHolder {
    Object rustgpu$getGpuPlan();

    void rustgpu$setGpuPlan(Object plan);
}
