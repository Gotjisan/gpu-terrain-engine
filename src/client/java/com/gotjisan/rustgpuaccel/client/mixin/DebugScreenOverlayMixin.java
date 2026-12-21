package com.gotjisan.rustgpuaccel.client.mixin;

import com.gotjisan.rustgpuaccel.nativebridge.NativeGpuBridge;
import net.minecraft.client.gui.components.DebugScreenOverlay;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfoReturnable;

import java.util.List;

@Mixin(DebugScreenOverlay.class)
public class DebugScreenOverlayMixin {

    @Inject(method = "getSystemInformation", at = @At("RETURN"))
    private void rustgpu$appendGpuStats(CallbackInfoReturnable<List<String>> cir) {
        List<String> lines = cir.getReturnValue();
        if (NativeGpuBridge.isReady()) {
            lines.add("");
            lines.add(String.format("[RustGPU] %s (Active)", NativeGpuBridge.cachedGpuName));
            lines.add(String.format("[RustGPU] GPU: %,d batches | %,d samples | Last: %d us",
                    NativeGpuBridge.TOTAL_BATCHES.get(),
                    NativeGpuBridge.TOTAL_SAMPLES.get(),
                    NativeGpuBridge.lastBatchMicros));
            lines.add(String.format("[RustGPU] Chunk Grids: %,d | CPU Fast-Path: %,d",
                    NativeGpuBridge.CHUNK_GRID_BATCHES.get(),
                    NativeGpuBridge.CPU_SKIPPED_BATCHES.get()));
        } else {
            lines.add("[RustGPU] CPU Fallback Mode");
        }
    }
}