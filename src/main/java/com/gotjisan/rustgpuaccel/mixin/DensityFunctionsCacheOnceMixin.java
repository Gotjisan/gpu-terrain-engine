package com.gotjisan.rustgpuaccel.mixin;

import com.gotjisan.rustgpuaccel.nativebridge.ChunkGridContextProvider;
import net.minecraft.world.level.levelgen.DensityFunction;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

@Mixin(targets = "net.minecraft.world.level.levelgen.DensityFunctions$CacheOnce")
public abstract class DensityFunctionsCacheOnceMixin {

    @Inject(method = "fillArray", at = @At("HEAD"), cancellable = true)
    private void rustgpu$readChunkGridCache(double[] array, DensityFunction.ContextProvider contextProvider, CallbackInfo ci) {
        if (contextProvider instanceof ChunkGridContextProvider grid) {
            double[] cached = grid.getCached(this);
            if (cached != null && cached.length == array.length) {
                System.arraycopy(cached, 0, array, 0, array.length);
                ci.cancel();
            }
        }
    }

    @Inject(method = "fillArray", at = @At("RETURN"))
    private void rustgpu$writeChunkGridCache(double[] array, DensityFunction.ContextProvider contextProvider, CallbackInfo ci) {
        if (contextProvider instanceof ChunkGridContextProvider grid) {
            if (grid.getCached(this) == null) {
                grid.putCached(this, array.clone());
            }
        }
    }
}