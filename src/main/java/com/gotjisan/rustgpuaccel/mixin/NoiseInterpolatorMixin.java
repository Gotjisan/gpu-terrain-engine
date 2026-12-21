package com.gotjisan.rustgpuaccel.mixin;

import com.gotjisan.rustgpuaccel.nativebridge.ChunkGridContextProvider;
import com.gotjisan.rustgpuaccel.nativebridge.ChunkInterpolatorBatchHolder;
import net.minecraft.world.level.levelgen.DensityFunction;
import net.minecraft.world.level.levelgen.NoiseChunk;
import org.spongepowered.asm.mixin.Final;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Shadow;
import org.spongepowered.asm.mixin.Unique;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

@Mixin(NoiseChunk.NoiseInterpolator.class)
public abstract class NoiseInterpolatorMixin implements ChunkInterpolatorBatchHolder {

    @Shadow @Final private DensityFunction noiseFiller;
    @Shadow double[][] slice0;
    @Shadow double[][] slice1;

    @Unique private double[] rustgpu$flatCache;
    @Unique private boolean rustgpu$cacheValid = false;

    @Inject(method = "fillArray", at = @At("HEAD"), cancellable = true)
    private void rustgpu$reusePrecomputedGrid(double[] array, DensityFunction.ContextProvider contextProvider, CallbackInfo ci) {
        if (this.rustgpu$cacheValid
                && contextProvider instanceof ChunkGridContextProvider
                && this.rustgpu$flatCache != null
                && this.rustgpu$flatCache.length == array.length) {
            System.arraycopy(this.rustgpu$flatCache, 0, array, 0, array.length);
            ci.cancel();
        }
    }

    @Override
    public DensityFunction rustgpu$getNoiseFiller() {
        return this.noiseFiller;
    }

    @Override
    public double[] rustgpu$getFlatCache() {
        return this.rustgpu$flatCache;
    }

    @Override
    public void rustgpu$setFlatCache(double[] cache, int sizeZ, int sizeY) {
        this.rustgpu$flatCache = cache;
        this.rustgpu$cacheValid = (cache != null);
    }

    @Override
    public void rustgpu$clearFlatCache() {
        this.rustgpu$cacheValid = false;
    }

    @Override
    public void rustgpu$copySliceFromFlat(boolean isSlice0, int xIdx, int sizeZ, int sizeY) {
        double[] src = this.rustgpu$flatCache;
        if (src == null) return;
        double[][] target = isSlice0 ? this.slice0 : this.slice1;
        int xBase = xIdx * sizeZ * sizeY;
        for (int zIdx = 0; zIdx < sizeZ; zIdx++) {
            System.arraycopy(src, xBase + zIdx * sizeY, target[zIdx], 0, sizeY);
        }
    }
}