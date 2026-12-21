package com.gotjisan.rustgpuaccel.mixin;

import com.gotjisan.rustgpuaccel.nativebridge.NoiseNodeAccessor;
import net.minecraft.world.level.levelgen.DensityFunction;
import org.spongepowered.asm.mixin.Final;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Shadow;

/** Exposes DensityFunctions.ShiftB(offsetNoise) to the router compiler. Read-only, no injections. */
@Mixin(targets = "net.minecraft.world.level.levelgen.DensityFunctions$ShiftB")
public abstract class DensityFunctionsShiftBMixin implements NoiseNodeAccessor {

    @Shadow @Final private DensityFunction.NoiseHolder offsetNoise;

    @Override
    public int rustgpu$noiseKind() {
        return SHIFT_B;
    }

    @Override
    public DensityFunction.NoiseHolder rustgpu$noiseHolder() {
        return this.offsetNoise;
    }
}
