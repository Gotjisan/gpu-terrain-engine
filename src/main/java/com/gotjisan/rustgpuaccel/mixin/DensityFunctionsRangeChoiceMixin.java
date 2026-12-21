package com.gotjisan.rustgpuaccel.mixin;

import com.gotjisan.rustgpuaccel.nativebridge.GpuPlanHolder;
import com.gotjisan.rustgpuaccel.nativebridge.GraphGpuEvaluator;
import com.gotjisan.rustgpuaccel.nativebridge.GraphNodeAccessor;
import net.minecraft.world.level.levelgen.DensityFunction;
import org.spongepowered.asm.mixin.Final;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Shadow;
import org.spongepowered.asm.mixin.Unique;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

@Mixin(targets = "net.minecraft.world.level.levelgen.DensityFunctions$RangeChoice")
public abstract class DensityFunctionsRangeChoiceMixin implements GraphNodeAccessor, GpuPlanHolder {

    @Shadow @Final private DensityFunction input;
    @Shadow @Final private double minInclusive;
    @Shadow @Final private double maxExclusive;
    @Shadow @Final private DensityFunction whenInRange;
    @Shadow @Final private DensityFunction whenOutOfRange;

    @Unique
    private volatile Object rustgpu$gpuPlan;

    @Override
    public Object rustgpu$getGpuPlan() {
        return this.rustgpu$gpuPlan;
    }

    @Override
    public void rustgpu$setGpuPlan(Object plan) {
        this.rustgpu$gpuPlan = plan;
    }

    @Override
    public int rustgpu$nodeKind() {
        return KIND_RANGE_CHOICE;
    }

    @Override
    public DensityFunction rustgpu$child0() {
        return this.input;
    }

    @Override
    public DensityFunction rustgpu$child1() {
        return this.whenInRange;
    }

    @Override
    public DensityFunction rustgpu$child2() {
        return this.whenOutOfRange;
    }

    @Override
    public double rustgpu$param0() {
        return this.minInclusive;
    }

    @Override
    public double rustgpu$param1() {
        return this.maxExclusive;
    }

    @Inject(method = "fillArray", at = @At("HEAD"), cancellable = true)
    private void rustgpu$fillArray(double[] array, DensityFunction.ContextProvider contextProvider, CallbackInfo ci) {
        if (GraphGpuEvaluator.evaluateBatch((DensityFunction) (Object) this, array, contextProvider)) {
            ci.cancel();
        }
    }
}