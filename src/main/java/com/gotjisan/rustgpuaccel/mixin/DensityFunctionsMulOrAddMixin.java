package com.gotjisan.rustgpuaccel.mixin;

import com.gotjisan.rustgpuaccel.nativebridge.GpuPlanHolder;
import com.gotjisan.rustgpuaccel.nativebridge.GraphNodeAccessor;
import com.gotjisan.rustgpuaccel.nativebridge.RouterInstaller;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfoReturnable;
import net.minecraft.world.level.levelgen.DensityFunction;
import org.spongepowered.asm.mixin.Final;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Shadow;
import org.spongepowered.asm.mixin.Unique;

import java.lang.reflect.Field;
import java.lang.reflect.Modifier;

@Mixin(targets = "net.minecraft.world.level.levelgen.DensityFunctions$MulOrAdd")
public abstract class DensityFunctionsMulOrAddMixin implements GraphNodeAccessor, GpuPlanHolder {

    // record MulOrAdd(Type specificType, DensityFunction input, double minValue, double maxValue, double argument)
    // @Shadow by name (remapped by the refmap). The old reflection loop took "the last double
    // field" – but MulOrAdd has THREE doubles and getDeclaredFields() order is unspecified, so it
    // could silently pick minValue/maxValue as the argument.
    @Shadow @Final private DensityFunction input;
    @Shadow @Final private double argument;

    @Unique
    private volatile Object rustgpu$gpuPlan;

    // The Type enum is package-private, so it is still read reflectively (only enum field).
    @Unique
    private static volatile Field rustgpu$typeField;
    @Unique
    private static volatile boolean rustgpu$typeResolved = false;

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
        return KIND_MUL_OR_ADD;
    }

    @Override
    public int rustgpu$subOp() {
        try {
            if (!rustgpu$typeResolved) {
                Field found = null;
                for (Field f : this.getClass().getDeclaredFields()) {
                    if (!Modifier.isStatic(f.getModifiers()) && f.getType().isEnum()) {
                        f.setAccessible(true);
                        found = f;
                        break;
                    }
                }
                rustgpu$typeField = found;
                rustgpu$typeResolved = true;
            }
            Field tf = rustgpu$typeField;
            if (tf != null) {
                return switch (((Enum<?>) tf.get(this)).name()) {
                    case "ADD" -> 2;
                    case "MUL" -> 3;
                    default -> 0;
                };
            }
        } catch (Throwable ignored) {
        }
        return 0;
    }

    @Override
    public DensityFunction rustgpu$child0() {
        return this.input;
    }

    @Override
    public double rustgpu$param0() {
        return this.argument;
    }

    /**
     * Vanilla PureTransformers (Clamp, Mapped, MulOrAdd) rebuild themselves in mapAll() WITHOUT
     * calling visitor.apply(this). That hid every subtree rooted at one of them from the router
     * installer - e.g. the whole interpolated part of overworld final_density. Offer the rebuilt
     * node to OUR install visitor only; every other visitor (NoiseChunk, C2ME, ...) is untouched.
     */
    // Explicit descriptor: Mapped (and possibly others) also has a covariant
    // "Mapped mapAll(Visitor)"; injecting there and returning our node threw ClassCastException.
    // Only the DensityFunction-returning variant (the interface/bridge method) may be replaced.
    @Inject(method = "mapAll(Lnet/minecraft/world/level/levelgen/DensityFunction$Visitor;)Lnet/minecraft/world/level/levelgen/DensityFunction;",
            at = @At("RETURN"), cancellable = true, require = 0)
    private void rustgpu$offerToRouterInstaller(DensityFunction.Visitor visitor,
                                               CallbackInfoReturnable<DensityFunction> cir) {
        if (RouterInstaller.isInstallVisitor(visitor)) {
            cir.setReturnValue(visitor.apply(cir.getReturnValue()));
        }
    }
}
