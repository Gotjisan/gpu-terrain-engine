package com.gotjisan.rustgpuaccel.mixin;

import com.gotjisan.rustgpuaccel.nativebridge.GraphNodeAccessor;
import org.spongepowered.asm.mixin.Final;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Shadow;

@Mixin(targets = "net.minecraft.world.level.levelgen.DensityFunctions$Constant")
public abstract class DensityFunctionsConstantMixin implements GraphNodeAccessor {

    @Shadow @Final private double value;

    @Override
    public int rustgpu$nodeKind() {
        return KIND_CONSTANT;
    }

    @Override
    public double rustgpu$param0() {
        return this.value;
    }
}