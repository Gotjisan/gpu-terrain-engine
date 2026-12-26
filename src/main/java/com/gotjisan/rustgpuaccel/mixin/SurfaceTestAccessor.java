package com.gotjisan.rustgpuaccel.mixin;

import net.minecraft.world.level.levelgen.SurfaceRules;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.gen.Accessor;

/** Surface rule: a rule behind a condition (read by SurfacePlan / SurfaceFill). */
@Mixin(targets = "net.minecraft.world.level.levelgen.SurfaceRules$TestRuleSource")
public interface SurfaceTestAccessor {
    @Accessor("ifTrue")
    SurfaceRules.ConditionSource rustgpu$ifTrue();

    @Accessor("thenRun")
    SurfaceRules.RuleSource rustgpu$thenRun();
}
