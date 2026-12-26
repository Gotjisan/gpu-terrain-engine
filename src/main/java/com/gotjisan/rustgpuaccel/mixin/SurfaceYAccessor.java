package com.gotjisan.rustgpuaccel.mixin;

import net.minecraft.world.level.levelgen.VerticalAnchor;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.gen.Accessor;

/** Surface condition: at or above a height (read by SurfacePlan / SurfaceFill). */
@Mixin(targets = "net.minecraft.world.level.levelgen.SurfaceRules$YConditionSource")
public interface SurfaceYAccessor {
    @Accessor("anchor")
    VerticalAnchor rustgpu$anchor();

    @Accessor("surfaceDepthMultiplier")
    int rustgpu$surfaceDepthMultiplier();

    @Accessor("addStoneDepth")
    boolean rustgpu$addStoneDepth();
}
