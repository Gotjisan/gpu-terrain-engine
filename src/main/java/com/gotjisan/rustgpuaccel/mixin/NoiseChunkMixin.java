package com.gotjisan.rustgpuaccel.mixin;

import com.gotjisan.rustgpuaccel.nativebridge.ChunkGridContextProvider;
import com.gotjisan.rustgpuaccel.nativebridge.ChunkInterpolatorBatchHolder;
import com.gotjisan.rustgpuaccel.nativebridge.NativeGpuBridge;
import com.gotjisan.rustgpuaccel.nativebridge.Prefetch;
import net.minecraft.world.level.levelgen.DensityFunction;
import net.minecraft.world.level.levelgen.NoiseChunk;
import org.spongepowered.asm.mixin.Final;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Shadow;
import org.spongepowered.asm.mixin.Unique;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

import java.util.List;

@Mixin(NoiseChunk.class)
public abstract class NoiseChunkMixin implements Prefetch.Holder {

    /** GPU work started when this NoiseChunk was created (Prefetch); taken by doFill. */
    @Unique
    private volatile Prefetch rustgpu$prefetch;

    @Override
    public Prefetch rustgpu$takePrefetch() {
        Prefetch p = this.rustgpu$prefetch;
        this.rustgpu$prefetch = null;
        return p;
    }

    @Override
    public void rustgpu$setPrefetch(Prefetch p) {
        this.rustgpu$prefetch = p;
    }


    @Shadow @Final private List<NoiseChunk.NoiseInterpolator> interpolators;
    @Shadow @Final private int cellCountXZ;
    @Shadow @Final private int cellCountY;
    @Shadow @Final int cellNoiseMinY;
    @Shadow @Final private int firstCellX;
    @Shadow @Final private int firstCellZ;
    @Shadow @Final int cellWidth;
    @Shadow @Final int cellHeight;

    @Unique
    private boolean rustgpu$chunkPrecomputed = false;

    @Inject(method = "initializeForFirstCellX", at = @At("HEAD"))
    private void rustgpu$precomputeWholeChunkGrid(CallbackInfo ci) {
        this.rustgpu$chunkPrecomputed = false;
        if (!NativeGpuBridge.isReady() || this.interpolators.isEmpty()) {
            return;
        }

        int sizeX = this.cellCountXZ + 1;
        int sizeZ = this.cellCountXZ + 1;
        int sizeY = this.cellCountY + 1;
        int totalPoints = sizeX * sizeZ * sizeY;

        if (totalPoints < NativeGpuBridge.MIN_NOISE_POINTS || totalPoints > NativeGpuBridge.MAX_BATCH_ELEMENTS) {
            return;
        }

        for (NoiseChunk.NoiseInterpolator interpolator : this.interpolators) {
            ((ChunkInterpolatorBatchHolder) (Object) interpolator).rustgpu$clearFlatCache();
        }

        ChunkGridContextProvider gridProvider = new ChunkGridContextProvider(
                this.firstCellX,
                this.firstCellZ,
                this.cellNoiseMinY,
                this.cellWidth,
                this.cellHeight,
                sizeZ,
                sizeY,
                // NoiseChunk is itself a FunctionContext whose getBlender() returns its blender.
                ((DensityFunction.FunctionContext) (Object) this).getBlender()
        );

        for (NoiseChunk.NoiseInterpolator interpolator : this.interpolators) {
            ChunkInterpolatorBatchHolder holder = (ChunkInterpolatorBatchHolder) (Object) interpolator;
            DensityFunction filler = holder.rustgpu$getNoiseFiller();
            if (filler == null) {
                return;
            }

            double[] cache = holder.rustgpu$getFlatCache();
            if (cache == null || cache.length != totalPoints) {
                cache = new double[totalPoints];
            }

            filler.fillArray(cache, gridProvider);
            holder.rustgpu$setFlatCache(cache, sizeZ, sizeY);
        }

        this.rustgpu$chunkPrecomputed = true;
        NativeGpuBridge.CHUNK_GRID_BATCHES.incrementAndGet();
    }

    @Inject(method = "fillSlice", at = @At("HEAD"), cancellable = true)
    private void rustgpu$fillSliceFromPrecomputedGrid(boolean isSlice0, int start, CallbackInfo ci) {
        if (!this.rustgpu$chunkPrecomputed) {
            return;
        }

        int xIdx = start - this.firstCellX;
        if (xIdx < 0 || xIdx > this.cellCountXZ) {
            return;
        }

        int sizeZ = this.cellCountXZ + 1;
        int sizeY = this.cellCountY + 1;
        for (NoiseChunk.NoiseInterpolator interpolator : this.interpolators) {
            ChunkInterpolatorBatchHolder holder = (ChunkInterpolatorBatchHolder) (Object) interpolator;
            if (holder.rustgpu$getFlatCache() == null) {
                return;
            }
            holder.rustgpu$copySliceFromFlat(isSlice0, xIdx, sizeZ, sizeY);
        }

        ci.cancel();
    }
}