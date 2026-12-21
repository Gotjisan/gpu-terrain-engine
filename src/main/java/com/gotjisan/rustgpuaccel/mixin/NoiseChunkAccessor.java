package com.gotjisan.rustgpuaccel.mixin;

import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.levelgen.Aquifer;
import net.minecraft.world.level.levelgen.NoiseChunk;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Mutable;
import org.spongepowered.asm.mixin.gen.Accessor;
import org.spongepowered.asm.mixin.gen.Invoker;

/** Two-pass noise fill (TwoPassFillMixin): swap the aquifer for a recorder, query block states. */
@Mixin(NoiseChunk.class)
public interface NoiseChunkAccessor {
    @Mutable
    @Accessor("aquifer")
    void rustgpu$setAquifer(Aquifer aquifer);

    @Invoker("getInterpolatedState")
    BlockState rustgpu$getInterpolatedState();

    @Invoker("cellWidth")
    int rustgpu$cellWidth();

    @Invoker("cellHeight")
    int rustgpu$cellHeight();
}
