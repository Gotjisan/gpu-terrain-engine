package com.gotjisan.rustgpuaccel.mixin;

import net.minecraft.world.level.levelgen.SurfaceRules;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.gen.Accessor;

/** Surface condition: not (read by SurfacePlan / SurfaceFill). */
@Mixin(targets = "net.minecraft.world.level.levelgen.SurfaceRules$NotConditionSource")
public interface SurfaceNotAccessor {
    @Accessor("target")
    SurfaceRules.ConditionSource rustgpu$target();
}
