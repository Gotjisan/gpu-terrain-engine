package com.gotjisan.rustgpuaccel.mixin;

import com.gotjisan.rustgpuaccel.nativebridge.GpuRouterHolder;
import com.gotjisan.rustgpuaccel.nativebridge.RouterInstaller;
import net.minecraft.core.HolderGetter;
import net.minecraft.world.level.levelgen.NoiseGeneratorSettings;
import net.minecraft.world.level.levelgen.NoiseRouter;
import net.minecraft.world.level.levelgen.NoiseSettings;
import net.minecraft.world.level.levelgen.RandomState;
import net.minecraft.world.level.levelgen.synth.NormalNoise;
import org.spongepowered.asm.mixin.Final;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Mutable;
import org.spongepowered.asm.mixin.Shadow;
import org.spongepowered.asm.mixin.Unique;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

/**
 * Installs GPU router programs once per RandomState (per dimension/seed), after vanilla has wired
 * the noises into the router.
 *
 * priority = 800: RETURN injectors of lower-priority mixins run first, and C2ME's DFC compiles the
 * router in its own NoiseConfig mixin at priority 900. Running before it means DFC sees our
 * RustGpuDensityFunction nodes, keeps them as DelegateNodes and feeds them coordinate batches.
 *
 * The router as installed here (still made of ordinary density functions, before DFC turns it into
 * bytecode) is also kept for BlockFill, which compiles the per-block part of it for the GPU.
 */
@Mixin(value = RandomState.class, priority = 800)
public abstract class RandomStateMixin implements GpuRouterHolder {

    @Mutable
    @Shadow @Final private NoiseRouter router;

    @Unique
    private NoiseRouter rustgpu$gpuRouter;

    @Inject(method = "<init>", at = @At("RETURN"))
    private void rustgpu$installGpuRouter(NoiseGeneratorSettings settings,
                                          HolderGetter<NormalNoise.NoiseParameters> noiseParameters,
                                          long seed, CallbackInfo ci) {
        // The noise geometry lets corner programs (CornerCache) compute whole cell-corner grids.
        NoiseSettings ns = settings.noiseSettings();
        this.router = RouterInstaller.install(this.router, ns.minY(), ns.height(), ns.getCellWidth(), ns.getCellHeight());
        this.rustgpu$gpuRouter = this.router;
    }

    @Override
    public NoiseRouter rustgpu$gpuRouter() {
        return this.rustgpu$gpuRouter;
    }
}
