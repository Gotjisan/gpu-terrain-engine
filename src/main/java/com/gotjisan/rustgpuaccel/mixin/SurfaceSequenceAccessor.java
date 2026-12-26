package com.gotjisan.rustgpuaccel.mixin;

import net.minecraft.world.level.levelgen.SurfaceRules;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.gen.Accessor;

/** Surface rule: the first of several rules that gives a block (read by SurfacePlan / SurfaceFill). */
@Mixin(targets = "net.minecraft.world.level.levelgen.SurfaceRules$SequenceRuleSource")
public interface SurfaceSequenceAccessor {
    @Accessor("sequence")
    java.util.List<SurfaceRules.RuleSource> rustgpu$sequence();
}
