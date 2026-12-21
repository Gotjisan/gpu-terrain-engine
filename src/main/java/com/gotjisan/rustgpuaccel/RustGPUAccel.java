package com.gotjisan.rustgpuaccel;

import com.gotjisan.rustgpuaccel.nativebridge.NativeGpuBridge;
import net.fabricmc.api.ModInitializer;
import net.fabricmc.loader.api.FabricLoader;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

public class RustGPUAccel implements ModInitializer {
	public static final String MOD_ID = "rust_gpu_accel";
	public static final Logger LOGGER = LoggerFactory.getLogger(MOD_ID);

	@Override
	public void onInitialize() {
		NativeGpuBridge.init();
		if (NativeGpuBridge.isReady()) {
			NativeGpuBridge.cachedGpuName = NativeGpuBridge.getGpuName();
			LOGGER.info("[RustGPU] Initialized compute pipeline on GPU: {}", NativeGpuBridge.cachedGpuName);
			if (NativeGpuBridge.routerF64Supported()) {
				LOGGER.info("[RustGPU] Router programs: double-precision kernel (vanilla-exact maths, runtime-verified)");
			} else {
				LOGGER.warn("[RustGPU] This GPU/driver has no double-precision shader support: GPU router programs are disabled (terrain must match vanilla)");
			}
			if (NativeGpuBridge.LEGACY_F32) {
				LOGGER.warn("[RustGPU] -Drustgpuaccel.legacyF32=true: old f32 GPU paths enabled, terrain may differ slightly from vanilla");
			}
		} else {
			LOGGER.warn("[RustGPU] GPU compute unavailable, falling back to CPU.");
		}

		if (FabricLoader.getInstance().isModLoaded("c2me-opts-dfc")) {
			// DFC compiles the router to bytecode; a GPU router program would hide the terrain subtree
			// from it, which measured clearly slower than DFC alone. So the router stays off with DFC.
			com.gotjisan.rustgpuaccel.nativebridge.RouterInstaller.setDfcPresent(true);
			if (Boolean.getBoolean("rustgpuaccel.routerWithDfc")) {
				LOGGER.info("[RustGPU] C2ME DFC detected, router forced on (-Drustgpuaccel.routerWithDfc=true): programs run as DFC delegate nodes.");
			} else {
				LOGGER.info("[RustGPU] C2ME DFC detected: only terrain corner programs run on the GPU (batched per chunk group), DFC compiles the rest. Full router: -Drustgpuaccel.routerWithDfc=true.");
			}
		}
	}
}