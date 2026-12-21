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

@Mixin(targets = "net.minecraft.world.level.levelgen.DensityFunctions$Mapped")
public abstract class DensityFunctionsMappedMixin implements GraphNodeAccessor, GpuPlanHolder {

    /** Own plan slot: this node is a graph root via the PureTransformer fillArray inject. */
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

    @Shadow @Final private DensityFunction input;

    @Override
    public int rustgpu$nodeKind() {
        return KIND_MAPPED;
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
                cachedEnumField = found;
                enumFieldResolved = true;
            }
            if (cachedEnumField != null) {
                Enum<?> val = (Enum<?>) cachedEnumField.get(this);
                return switch (val.name()) {
                    case "ABS" -> 7;
                    case "SQUARE" -> 8;
                    case "CUBE" -> 9;
                    case "HALF_NEGATIVE" -> 10;
                    case "QUARTER_NEGATIVE" -> 11;
                    case "SQUEEZE" -> 12;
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
