package com.gotjisan.rustgpuaccel.nativebridge;

import net.minecraft.world.level.levelgen.NoiseRouter;

/** Duck interface on RandomState (RandomStateMixin): the router as installed, before C2ME's DFC. */
public interface GpuRouterHolder {
    /** Null if RandomState was built before our mixin ran (should not happen). */
    NoiseRouter rustgpu$gpuRouter();
}
