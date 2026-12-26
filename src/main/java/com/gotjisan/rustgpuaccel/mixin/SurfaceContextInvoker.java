package com.gotjisan.rustgpuaccel.mixin;


import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.gen.Invoker;

/** The position the surface rules are asked about (read by SurfacePlan / SurfaceFill). */
@Mixin(targets = "net.minecraft.world.level.levelgen.SurfaceRules$Context")
public interface SurfaceContextInvoker {
    @Invoker("updateXZ")
    void rustgpu$updateXZ(int x, int z);

    @Invoker("updateY")
    void rustgpu$updateY(int stoneDepthAbove, int stoneDepthBelow, int waterHeight, int x, int y, int z);

    @Invoker("getMinSurfaceLevel")
    int rustgpu$getMinSurfaceLevel();
}
