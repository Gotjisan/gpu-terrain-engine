package com.gotjisan.rustgpuaccel.mixin;

import net.minecraft.world.level.block.state.BlockState;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.gen.Accessor;

/** Surface rule: always this block (read by SurfacePlan / SurfaceFill). */
@Mixin(targets = "net.minecraft.world.level.levelgen.SurfaceRules$BlockRuleSource")
public interface SurfaceBlockAccessor {
    @Accessor("resultState")
    BlockState rustgpu$resultState();
}
