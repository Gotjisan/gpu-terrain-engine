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

@Mixin(targets = "net.minecraft.world.level.levelgen.DensityFunctions$Clamp")
public abstract class DensityFunctionsClampMixin implements GraphNodeAccessor, GpuPlanHolder {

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
    @Shadow @Final private double minValue;
    @Shadow @Final private double maxValue;

    @Override
    public int rustgpu$nodeKind() {
        return KIND_CLAMP;
    }

    @Override
    public DensityFunction rustgpu$child0() {
        return this.input;
    }

    @Override
    public double rustgpu$param0() {
        return this.minValue;
    }

    @Override
    public double rustgpu$param1() {
        return this.maxValue;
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
