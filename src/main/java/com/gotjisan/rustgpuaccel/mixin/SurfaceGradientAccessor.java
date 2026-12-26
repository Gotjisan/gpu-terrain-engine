package com.gotjisan.rustgpuaccel.mixin;

import net.minecraft.world.level.levelgen.VerticalAnchor;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.gen.Accessor;

/** Surface condition: true below one height, false above another, random in between (read by SurfacePlan / SurfaceFill). */
@Mixin(targets = "net.minecraft.world.level.levelgen.SurfaceRules$VerticalGradientConditionSource")
public interface SurfaceGradientAccessor {
    @Accessor("trueAtAndBelow")
    VerticalAnchor rustgpu$trueAtAndBelow();

    @Accessor("falseAtAndAbove")
    VerticalAnchor rustgpu$falseAtAndAbove();
}
