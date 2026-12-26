package com.gotjisan.rustgpuaccel.mixin;

import com.gotjisan.rustgpuaccel.nativebridge.SurfaceFill;
import net.minecraft.core.BlockPos;
import net.minecraft.core.Registry;
import net.minecraft.world.level.LevelHeightAccessor;
import net.minecraft.world.level.biome.Biome;
import net.minecraft.world.level.biome.BiomeManager;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.chunk.BlockColumn;
import net.minecraft.world.level.chunk.ChunkAccess;
import net.minecraft.world.level.levelgen.NoiseChunk;
import net.minecraft.world.level.levelgen.RandomState;
import net.minecraft.world.level.levelgen.SurfaceRules;
import net.minecraft.world.level.levelgen.SurfaceSystem;
import net.minecraft.world.level.levelgen.WorldGenerationContext;
import org.spongepowered.asm.mixin.Final;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Shadow;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

/** Runs SurfaceFill instead of the game's surface loop; on self-check chunks, both (see SurfaceFill). */
@Mixin(SurfaceSystem.class)
public abstract class SurfaceSystemMixin {
    @Shadow @Final private BlockState defaultBlock;

    @Shadow
    private void erodedBadlandsExtension(BlockColumn column, int x, int z, int top, LevelHeightAccessor level) {
        throw new AssertionError();
    }

    @Shadow
    private void frozenOceanExtension(int minSurface, Biome biome, BlockColumn column, BlockPos.MutableBlockPos pos, int x, int z, int top) {
        throw new AssertionError();
    }

    @Inject(method = "buildSurface", at = @At("HEAD"), cancellable = true, require = 0)
    private void rustgpu$surface(RandomState randomState, BiomeManager biomeManager, Registry<Biome> registry, boolean legacy,
                                 WorldGenerationContext world, ChunkAccess chunk, NoiseChunk noiseChunk,
                                 SurfaceRules.RuleSource source, CallbackInfo ci) {
        SurfaceFill.expect(null);
        if (!SurfaceFill.active()) return;
        boolean verify = SurfaceFill.shouldVerify();
        SurfaceFill.Snapshot before = null;
        try {
            if (verify) before = new SurfaceFill.Snapshot(chunk);
            boolean done = SurfaceFill.run((SurfaceSystem) (Object) this, this.defaultBlock, randomState, biomeManager, registry,
                    legacy, world, chunk, noiseChunk, source,
                    (column, x, z, top, level) -> this.erodedBadlandsExtension(column, x, z, top, level),
                    (minSurface, biome, column, pos, x, z, top) -> this.frozenOceanExtension(minSurface, biome, column, pos, x, z, top));
            if (!done) return;
            if (!verify) {
                ci.cancel();
                return;
            }
            SurfaceFill.Snapshot ours = new SurfaceFill.Snapshot(chunk);
            before.restore(chunk);
            SurfaceFill.expect(ours);
        } catch (Throwable t) {
            // Blocks already done are no longer stone, so the game's code continues from here.
            if (before != null) before.restore(chunk);
            SurfaceFill.fail(t);
        }
    }

    @Inject(method = "buildSurface", at = @At("RETURN"), require = 0)
    private void rustgpu$compare(RandomState randomState, BiomeManager biomeManager, Registry<Biome> registry, boolean legacy,
                                 WorldGenerationContext world, ChunkAccess chunk, NoiseChunk noiseChunk,
                                 SurfaceRules.RuleSource source, CallbackInfo ci) {
        SurfaceFill.compare(chunk);
    }
}
