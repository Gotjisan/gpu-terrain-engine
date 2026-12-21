package com.gotjisan.rustgpuaccel.mixin;

import com.gotjisan.rustgpuaccel.nativebridge.NoiseNodeAccessor;
import net.minecraft.world.level.levelgen.DensityFunction;
import org.spongepowered.asm.mixin.Final;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Shadow;

/** Exposes DensityFunctions.ShiftA(offsetNoise) to the router compiler. Read-only, no injections. */
@Mixin(targets = "net.minecraft.world.level.levelgen.DensityFunctions$ShiftA")
public abstract class DensityFunctionsShiftAMixin implements NoiseNodeAccessor {

    @Shadow @Final private DensityFunction.NoiseHolder offsetNoise;

    @Override
    public int rustgpu$noiseKind() {
        return SHIFT_A;
    }

    @Override
    public DensityFunction.NoiseHolder rustgpu$noiseHolder() {
        return this.offsetNoise;
    }
}
