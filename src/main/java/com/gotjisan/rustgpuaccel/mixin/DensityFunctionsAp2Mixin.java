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

import java.lang.reflect.Field;

@Mixin(targets = "net.minecraft.world.level.levelgen.DensityFunctions$Ap2")
public abstract class DensityFunctionsAp2Mixin implements GraphNodeAccessor, GpuPlanHolder {

    @Shadow @Final private DensityFunction argument1;
    @Shadow @Final private DensityFunction argument2;

    /** Per-instance plan cache (dies with the per-chunk density function tree – no global leak). */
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
        return KIND_AP2;
    }

    private static volatile Field cachedEnumField;
    private static volatile boolean enumFieldResolved = false;

    @Override
    public int rustgpu$subOp() {
        try {
            if (!enumFieldResolved) {
                Field found = null;
                for (Field f : this.getClass().getDeclaredFields()) {
                    if (f.getType().isEnum() && !java.lang.reflect.Modifier.isStatic(f.getModifiers())) {
                        f.setAccessible(true);
                        found = f;
                        break;
                    }
                }
                cachedEnumField = found; // publish the field before the flag
                enumFieldResolved = true;
            }
            if (cachedEnumField != null) {
                Enum<?> val = (Enum<?>) cachedEnumField.get(this);
                return switch (val.name()) {
                    case "ADD" -> 2;
                    case "MUL" -> 3;
                    case "MIN" -> 4;
                    case "MAX" -> 5;
                    default -> 0;
                };
            }
        } catch (Throwable ignored) {
        }
        return 0;
    }

    @Override
    public DensityFunction rustgpu$child0() {
        return this.argument1;
    }

    @Override
    public DensityFunction rustgpu$child1() {
        return this.argument2;
    }

    @Inject(method = "fillArray", at = @At("HEAD"), cancellable = true)
    private void rustgpu$fillArray(double[] array, DensityFunction.ContextProvider contextProvider, CallbackInfo ci) {
        if (GraphGpuEvaluator.evaluateBatch((DensityFunction) (Object) this, array, contextProvider)) {
            ci.cancel();
        }
    }
}