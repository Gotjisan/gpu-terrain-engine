package com.gotjisan.rustgpuaccel.mixin;

import com.gotjisan.rustgpuaccel.nativebridge.GraphNodeAccessor;
import org.spongepowered.asm.mixin.Final;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Shadow;

@Mixin(targets = "net.minecraft.world.level.levelgen.DensityFunctions$YClampedGradient")
public abstract class DensityFunctionsYClampedGradientMixin implements GraphNodeAccessor {

    @Shadow @Final private int fromY;
    @Shadow @Final private int toY;
    @Shadow @Final private double fromValue;
    @Shadow @Final private double toValue;

    @Override
    public int rustgpu$nodeKind() {
        return KIND_Y_GRADIENT;
    }

    @Override
    public double rustgpu$param0() {
        return this.fromY;
    }

    @Override
    public double rustgpu$param1() {
        return this.toY;
    }

    @Override
    public double rustgpu$param2() {
        return this.fromValue;
    }

    @Override
    public double rustgpu$param3() {
        return this.toValue;
    }
}