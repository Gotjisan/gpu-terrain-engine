package com.gotjisan.rustgpuaccel.mixin;

import com.gotjisan.rustgpuaccel.nativebridge.BlockFill;
import com.gotjisan.rustgpuaccel.nativebridge.ChunkLayout;
import com.gotjisan.rustgpuaccel.nativebridge.Prefetch;
import com.gotjisan.rustgpuaccel.nativebridge.FastAquifer;
import com.gotjisan.rustgpuaccel.nativebridge.RecordingAquifer;
import com.gotjisan.rustgpuaccel.nativebridge.TwoPassFill;
import com.gotjisan.rustgpuaccel.nativebridge.WorldgenProfiler;
import net.minecraft.SharedConstants;
import net.minecraft.core.BlockPos;
import net.minecraft.core.Holder;
import net.minecraft.world.level.ChunkPos;
import net.minecraft.world.level.StructureManager;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.chunk.ChunkAccess;
import net.minecraft.world.level.chunk.LevelChunkSection;
import net.minecraft.world.level.levelgen.Aquifer;
import net.minecraft.world.level.levelgen.DensityFunction;
import net.minecraft.world.level.levelgen.Heightmap;
import net.minecraft.world.level.levelgen.NoiseBasedChunkGenerator;
import net.minecraft.world.level.levelgen.NoiseChunk;
import net.minecraft.world.level.levelgen.NoiseGeneratorSettings;
import net.minecraft.world.level.levelgen.RandomState;
import net.minecraft.world.level.levelgen.blending.Blender;
import org.spongepowered.asm.mixin.Final;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Shadow;
import org.spongepowered.asm.mixin.Unique;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfoReturnable;

import java.util.concurrent.CompletableFuture;

/**
 * Two-pass replacement for NoiseBasedChunkGenerator.doFill (see TwoPassFill). The loops copy
 * vanilla's doFill one to one; only the order in which the aquifer is asked changes (all densities
 * first, then all aquifer decisions), which is what lets the decisions move to the GPU as one batch.
 *
 * The densities come from the GPU too when BlockFill can do the chunk (the whole final density of
 * every block from the cell-corner grids); otherwise pass 1 walks the NoiseChunk like vanilla.
 */
@Mixin(NoiseBasedChunkGenerator.class)
public abstract class TwoPassFillMixin {
    @Shadow @Final private Holder<NoiseGeneratorSettings> settings;
    @Shadow @Final private static BlockState AIR;

    @Shadow
    private NoiseChunk createNoiseChunk(ChunkAccess chunk, StructureManager structureManager, Blender blender, RandomState randomState) {
        throw new AssertionError();
    }

    @Shadow
    private BlockState debugPreliminarySurfaceLevel(NoiseChunk noiseChunk, int x, int y, int z, BlockState state) {
        throw new AssertionError();
    }

    @Inject(method = "doFill", at = @At("HEAD"), cancellable = true, require = 0)
    private void rustgpu$twoPassFill(Blender blender, StructureManager structureManager, RandomState randomState,
                                     ChunkAccess chunk, int minCellY, int cellCountY,
                                     CallbackInfoReturnable<ChunkAccess> cir) {
        if (!TwoPassFill.active()) return;
        TwoPassFill.logOtherMixins(NoiseBasedChunkGenerator.class);
        NoiseChunk noiseChunk = chunk.getOrCreateNoiseChunk(c -> this.createNoiseChunk(c, structureManager, blender, randomState));
        NoiseChunkAccessor acc = (NoiseChunkAccessor) noiseChunk;
        int cellW = acc.rustgpu$cellWidth();
        int cellH = acc.rustgpu$cellHeight();
        int total = 16 * 16 * cellCountY * cellH;
        TwoPassFill.Scratch s = TwoPassFill.SCRATCH.get();
        s.ensure(total);
        boolean verify = TwoPassFill.shouldVerify();

        long t0 = System.nanoTime();
        Aquifer realAquifer = noiseChunk.aquifer();
        ChunkPos chunkPos = chunk.getPos();
        int minX = chunkPos.getMinBlockX();
        int minZ = chunkPos.getMinBlockZ();

        // GPU work started when the NoiseChunk was created (biomes step), if it was; else start it now.
        Prefetch pf = Prefetch.take(noiseChunk, minX, minZ, minCellY, cellCountY, cellW, cellH);
        try {
            this.rustgpu$fill(pf, noiseChunk, acc, realAquifer, chunk, structureManager, blender, randomState,
                    minCellY, cellCountY, cellW, cellH, total, s, verify, t0, cir);
        } finally {
            if (pf != null) Prefetch.finish(pf);
        }
    }

    @Unique
    private void rustgpu$fill(Prefetch pf, NoiseChunk noiseChunk, NoiseChunkAccessor acc, Aquifer realAquifer,
                              ChunkAccess chunk, StructureManager structureManager, Blender blender, RandomState randomState,
                              int minCellY, int cellCountY, int cellW, int cellH, int total, TwoPassFill.Scratch s,
                              boolean verify, long t0, CallbackInfoReturnable<ChunkAccess> cir) {
        ChunkPos pos = chunk.getPos();
        int minX = pos.getMinBlockX();
        int minZ = pos.getMinBlockZ();
        int minY = minCellY * cellH;
        // Every block in loop order (the order of pass 2 and of the writes), relative to (minX, minY, minZ).
        ChunkLayout layout = pf != null ? pf.layout : ChunkLayout.of(cellW, cellH, cellCountY);
        int[] rx = layout.rx, ry = layout.ry, rz = layout.rz;

        BlockFill.Job job;
        FastAquifer fast;
        CompletableFuture<Boolean> search;
        double[] density;
        int[] packed;
        if (pf != null) {
            job = pf.job;
            fast = pf.fast;
            search = pf.search;
            density = pf.density;
            packed = pf.packed;
        } else {
            density = s.density;
            packed = s.packed;
            // Final densities of every block on the GPU (no CPU walk), when this chunk allows it.
            job = null;
            if (BlockFill.active()) {
                BlockFill.Plan plan = BlockFill.plan(randomState, this.settings.value());
                if (plan != null) job = BlockFill.start(plan, noiseChunk, minX, minCellY, minZ, layout, density);
            }
            // The nearest-aquifer-cell search does not depend on the density: it runs on the GPU
            // (other threads) while the densities are made.
            fast = FastAquifer.create(realAquifer,
                    minX, minY, minZ, minX + 15, minY + cellCountY * cellH - 1, minZ + 15);
            search = fast == null ? null : fast.searchGpuAsync(layout, minX, minY, minZ, packed);
        }

        Object[] veins = s.veins;
        if (job == null) {
            // ---- pass 1: vanilla walk, aquifer swapped for the recorder -------------------------
            if (!this.rustgpu$pass1(noiseChunk, acc, chunk, minCellY, cellCountY, cellW, cellH, density, veins, search)) {
                this.rustgpu$fallbackFill(search, chunk, structureManager, blender, randomState,
                        minCellY, cellCountY, cellW, cellH, s, total, cir);
                return;
            }
        }
        long t1 = System.nanoTime();

        if (job != null && !job.await()) {
            // No GPU densities after all. The NoiseChunk has not been walked yet: walk it now, into
            // fresh arrays (a late GPU result must not land in what this chunk uses).
            job = null;
            density = new double[total];
            veins = new Object[total];
            if (!this.rustgpu$pass1(noiseChunk, acc, chunk, minCellY, cellCountY, cellW, cellH, density, veins, search)) {
                this.rustgpu$fallbackFill(search, chunk, structureManager, blender, randomState,
                        minCellY, cellCountY, cellW, cellH, s, total, cir);
                return;
            }
        }

        // ---- pass 2: every aquifer decision, in vanilla order --------------------------------------
        BlockState defaultBlock = this.settings.value().defaultBlock();
        Object[] states = s.states;
        boolean[] flags = s.flags;
        boolean gpu = TwoPassFill.await(search);
        long ta = System.nanoTime();
        int candidates = 0;
        if (fast != null) {
            for (int i = 0; i < total; i++) {
                int x = minX + rx[i], y = minY + ry[i], z = minZ + rz[i];
                double d = density[i];
                if (job != null) {
                    // final_density + beardifier (vanilla: add(finalDensity, beardifier))
                    d = d + job.beard(x, y, z);
                    density[i] = d;
                }
                if (!fast.early(x, y, z, d)) {
                    candidates++;
                    if (gpu) {
                        fast.decideSearched(x, y, z, d, packed[2 * i], packed[2 * i + 1]);
                    } else {
                        fast.decideAfterEarly(x, y, z, d);
                    }
                }
                BlockState state = fast.result;
                if (state == null) {
                    state = job != null ? job.vein(x, y, z) : (BlockState) veins[i];
                    if (state == null) state = defaultBlock;
                }
                states[i] = this.debugPreliminarySurfaceLevel(noiseChunk, x, y, z, state);
                flags[i] = fast.flag;
                veins[i] = null;
            }
            FastAquifer.record(ta - t1, System.nanoTime() - ta, candidates);
        } else {
            for (int i = 0; i < total; i++) {
                int x = minX + rx[i], y = minY + ry[i], z = minZ + rz[i];
                double d = density[i];
                if (job != null) {
                    d = d + job.beard(x, y, z);
                    density[i] = d;
                }
                BlockState state = realAquifer.computeSubstance(new DensityFunction.SinglePointContext(x, y, z), d);
                boolean flag = realAquifer.shouldScheduleFluidUpdate();
                if (state == null) {
                    state = job != null ? job.vein(x, y, z) : (BlockState) veins[i];
                    if (state == null) state = defaultBlock;
                }
                states[i] = this.debugPreliminarySurfaceLevel(noiseChunk, x, y, z, state);
                flags[i] = flag;
                veins[i] = null;
            }
        }
        long t2 = System.nanoTime();

        if (job != null && (verify || BlockFill.wantCheck())) {
            // The NoiseChunk is still unwalked: walk it the vanilla way and compare every density
            // and vein (statistics; the block check below decides).
            double[] wDensity = new double[total];
            Object[] wVeins = new Object[total];
            if (this.rustgpu$pass1(noiseChunk, acc, chunk, minCellY, cellCountY, cellW, cellH, wDensity, wVeins, null)) {
                job.check(density, wDensity, wVeins, layout);
            }
        }

        if (verify) {
            // Same chunk, fresh NoiseChunk, vanilla's own single-pass order; compare every block.
            NoiseChunk fresh = this.rustgpu$freshNoiseChunk(chunk, structureManager, blender, randomState);
            Object[] vStates = new Object[total];
            boolean[] vFlags = new boolean[total];
            rustgpu$vanillaStates(fresh, chunk, minCellY, cellCountY, cellW, cellH, vStates, vFlags);
            int bad = 0, first = -1;
            for (int i = 0; i < total; i++) {
                boolean fluidMarkOurs = flags[i] && !((BlockState) states[i]).getFluidState().isEmpty();
                boolean fluidMarkVan = vFlags[i] && !((BlockState) vStates[i]).getFluidState().isEmpty();
                if (states[i] != vStates[i] || fluidMarkOurs != fluidMarkVan) {
                    if (first < 0) first = i;
                    bad++;
                }
            }
            int[] p = first >= 0 ? rustgpu$position(first, minX, minZ, minCellY, cellCountY, cellW, cellH) : new int[3];
            String ours = first >= 0 ? states[first] + "/fluid=" + flags[first] : null;
            String van = first >= 0 ? vStates[first] + "/fluid=" + vFlags[first] : null;
            if (job != null && bad > 0) {
                // A GPU-density chunk: turn only that path off (pass 1 is back for the next chunks).
                BlockFill.recordMismatch(bad, ours, van, p[0], p[1], p[2]);
                TwoPassFill.recordVerify(0, null, null, 0, 0, 0);
            } else {
                TwoPassFill.recordVerify(bad, ours, van, p[0], p[1], p[2]);
            }
            if (bad > 0) {
                FastAquifer.diagnose(realAquifer, p[0], p[1], p[2], density[first],
                        minX, minY, minZ, minX + 15, minY + cellCountY * cellH - 1, minZ + 15);
                // Never write a wrong chunk: use vanilla's states for this one.
                states = vStates;
                flags = vFlags;
            }
        }

        rustgpu$write(chunk, minCellY, cellCountY, cellW, cellH, states, flags, total);
        java.util.Arrays.fill(s.states, 0, total, null);
        long t3 = System.nanoTime();
        TwoPassFill.recordTimes(t1 - t0, (t2 - t1) + (t3 - t2));
        WorldgenProfiler.end(WorldgenProfiler.NOISE); // doFill's RETURN hook is skipped by the cancel
        cir.setReturnValue(chunk);
    }

    /** A NoiseChunk for doFill's own use (verification): no prefetch is started for it. */
    @Unique
    private NoiseChunk rustgpu$freshNoiseChunk(ChunkAccess chunk, StructureManager structureManager, Blender blender, RandomState randomState) {
        Prefetch.suppress(true);
        try {
            return this.createNoiseChunk(chunk, structureManager, blender, randomState);
        } finally {
            Prefetch.suppress(false);
        }
    }

    /** Starts the chunk's GPU work as soon as its NoiseChunk exists (normally in the biomes step). */
    @Inject(method = "createNoiseChunk", at = @At("RETURN"), require = 0)
    private void rustgpu$prefetch(ChunkAccess chunk, StructureManager structureManager, Blender blender,
                                  RandomState randomState, CallbackInfoReturnable<NoiseChunk> cir) {
        Prefetch.start(cir.getReturnValue(), chunk, randomState, this.settings.value());
    }

    /**
     * Pass 1: walks the NoiseChunk with its aquifer swapped for a recorder, storing every block's
     * density and vein result. False if the block state rule skipped the aquifer somewhere.
     */
    @Unique
    private boolean rustgpu$pass1(NoiseChunk noiseChunk, NoiseChunkAccessor acc, ChunkAccess chunk,
                                  int minCellY, int cellCountY, int cellW, int cellH,
                                  double[] density, Object[] veins, CompletableFuture<Boolean> search) {
        Aquifer realAquifer = noiseChunk.aquifer();
        RecordingAquifer recorder = new RecordingAquifer(density);
        acc.rustgpu$setAquifer(recorder);
        try {
            return rustgpu$walk(noiseChunk, acc, recorder, chunk, minCellY, cellCountY, cellW, cellH, veins);
        } catch (Throwable t) {
            // The GPU search writes into this thread's scratch arrays: never leave it running into
            // the next chunk's data.
            TwoPassFill.await(search);
            throw t;
        } finally {
            acc.rustgpu$setAquifer(realAquifer);
        }
    }

    /**
     * The state rule did not go through the aquifer for every block (some other mod changed it).
     * The NoiseChunk has run to the end, so this chunk cannot fall back to vanilla here; it is
     * filled from a fresh NoiseChunk instead and the two-pass fill is turned off.
     */
    @Unique
    private void rustgpu$fallbackFill(CompletableFuture<Boolean> search, ChunkAccess chunk, StructureManager structureManager,
                                      Blender blender, RandomState randomState, int minCellY, int cellCountY,
                                      int cellW, int cellH, TwoPassFill.Scratch s, int total,
                                      CallbackInfoReturnable<ChunkAccess> cir) {
        TwoPassFill.await(search); // it writes into this thread's scratch arrays
        TwoPassFill.unsupported();
        NoiseChunk fresh = this.rustgpu$freshNoiseChunk(chunk, structureManager, blender, randomState);
        rustgpu$vanillaStates(fresh, chunk, minCellY, cellCountY, cellW, cellH, s.states, s.flags);
        rustgpu$write(chunk, minCellY, cellCountY, cellW, cellH, s.states, s.flags, total);
        java.util.Arrays.fill(s.states, 0, total, null);
        WorldgenProfiler.end(WorldgenProfiler.NOISE); // doFill's RETURN hook is skipped by the cancel
        cir.setReturnValue(chunk);
    }

    /** Vanilla's walk over the NoiseChunk, storing each block's vein result (the recorder stores the density). */
    @Unique
    private boolean rustgpu$walk(NoiseChunk noiseChunk, NoiseChunkAccessor acc, RecordingAquifer recorder,
                                 ChunkAccess chunk, int minCellY, int cellCountY, int cellW, int cellH,
                                 Object[] veins) {
        ChunkPos pos = chunk.getPos();
        int minX = pos.getMinBlockX();
        int minZ = pos.getMinBlockZ();
        int cellsXZ = 16 / cellW;
        boolean complete = true;
        int idx = 0;
        noiseChunk.initializeForFirstCellX();
        for (int cx = 0; cx < cellsXZ; cx++) {
            noiseChunk.advanceCellX(cx);
            for (int cz = 0; cz < cellsXZ; cz++) {
                for (int cy = cellCountY - 1; cy >= 0; cy--) {
                    noiseChunk.selectCellYZ(cy, cz);
                    for (int iy = cellH - 1; iy >= 0; iy--) {
                        int y = (minCellY + cy) * cellH + iy;
                        noiseChunk.updateForY(y, (double) iy / (double) cellH);
                        for (int ix = 0; ix < cellW; ix++) {
                            int x = minX + cx * cellW + ix;
                            noiseChunk.updateForX(x, (double) ix / (double) cellW);
                            for (int iz = 0; iz < cellW; iz++) {
                                int z = minZ + cz * cellW + iz;
                                noiseChunk.updateForZ(z, (double) iz / (double) cellW);
                                recorder.idx = idx;
                                recorder.called = false;
                                veins[idx] = acc.rustgpu$getInterpolatedState();
                                if (!recorder.called) complete = false;
                                idx++;
                            }
                        }
                    }
                }
            }
            noiseChunk.swapSlices();
        }
        noiseChunk.stopInterpolation();
        return complete;
    }

    /** Vanilla's single-pass state decisions on a fresh NoiseChunk (no writes). */
    @Unique
    private void rustgpu$vanillaStates(NoiseChunk noiseChunk, ChunkAccess chunk, int minCellY, int cellCountY,
                                       int cellW, int cellH, Object[] states, boolean[] flags) {
        NoiseChunkAccessor acc = (NoiseChunkAccessor) noiseChunk;
        Aquifer aquifer = noiseChunk.aquifer();
        BlockState defaultBlock = this.settings.value().defaultBlock();
        ChunkPos pos = chunk.getPos();
        int minX = pos.getMinBlockX();
        int minZ = pos.getMinBlockZ();
        int cellsXZ = 16 / cellW;
        int idx = 0;
        noiseChunk.initializeForFirstCellX();
        for (int cx = 0; cx < cellsXZ; cx++) {
            noiseChunk.advanceCellX(cx);
            for (int cz = 0; cz < cellsXZ; cz++) {
                for (int cy = cellCountY - 1; cy >= 0; cy--) {
                    noiseChunk.selectCellYZ(cy, cz);
                    for (int iy = cellH - 1; iy >= 0; iy--) {
                        int y = (minCellY + cy) * cellH + iy;
                        noiseChunk.updateForY(y, (double) iy / (double) cellH);
                        for (int ix = 0; ix < cellW; ix++) {
                            int x = minX + cx * cellW + ix;
                            noiseChunk.updateForX(x, (double) ix / (double) cellW);
                            for (int iz = 0; iz < cellW; iz++) {
                                int z = minZ + cz * cellW + iz;
                                noiseChunk.updateForZ(z, (double) iz / (double) cellW);
                                BlockState state = acc.rustgpu$getInterpolatedState();
                                if (state == null) state = defaultBlock;
                                state = this.debugPreliminarySurfaceLevel(noiseChunk, x, y, z, state);
                                states[idx] = state;
                                flags[idx] = aquifer.shouldScheduleFluidUpdate();
                                idx++;
                            }
                        }
                    }
                }
            }
            noiseChunk.swapSlices();
        }
        noiseChunk.stopInterpolation();
    }

    /** Pass 3: vanilla's writes (sections, the two heightmaps, fluid post-processing), same order. */
    @Unique
    private void rustgpu$write(ChunkAccess chunk, int minCellY, int cellCountY, int cellW, int cellH,
                               Object[] states, boolean[] flags, int total) {
        Heightmap oceanFloor = chunk.getOrCreateHeightmapUnprimed(Heightmap.Types.OCEAN_FLOOR_WG);
        Heightmap worldSurface = chunk.getOrCreateHeightmapUnprimed(Heightmap.Types.WORLD_SURFACE_WG);
        ChunkPos pos = chunk.getPos();
        if (SharedConstants.debugVoidTerrain(pos)) return;
        int minX = pos.getMinBlockX();
        int minZ = pos.getMinBlockZ();
        int cellsXZ = 16 / cellW;
        BlockPos.MutableBlockPos mutable = new BlockPos.MutableBlockPos();
        int idx = 0;
        for (int cx = 0; cx < cellsXZ; cx++) {
            for (int cz = 0; cz < cellsXZ; cz++) {
                int sectionIndex = chunk.getSectionsCount() - 1;
                LevelChunkSection section = chunk.getSection(sectionIndex);
                for (int cy = cellCountY - 1; cy >= 0; cy--) {
                    for (int iy = cellH - 1; iy >= 0; iy--) {
                        int y = (minCellY + cy) * cellH + iy;
                        int ly = y & 15;
                        int si = chunk.getSectionIndex(y);
                        if (sectionIndex != si) {
                            sectionIndex = si;
                            section = chunk.getSection(si);
                        }
                        for (int ix = 0; ix < cellW; ix++) {
                            int x = minX + cx * cellW + ix;
                            int lx = x & 15;
                            for (int iz = 0; iz < cellW; iz++) {
                                int z = minZ + cz * cellW + iz;
                                BlockState state = (BlockState) states[idx];
                                boolean flag = flags[idx];
                                idx++;
                                if (state == AIR) continue;
                                int lz = z & 15;
                                section.setBlockState(lx, ly, lz, state, false);
                                oceanFloor.update(lx, y, lz, state);
                                worldSurface.update(lx, y, lz, state);
                                if (flag && !state.getFluidState().isEmpty()) {
                                    mutable.set(x, y, z);
                                    chunk.markPosForPostprocessing(mutable);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    /** Block position of loop index i (for log messages). */
    @Unique
    private static int[] rustgpu$position(int i, int minX, int minZ, int minCellY, int cellCountY, int cellW, int cellH) {
        int iz = i % cellW; i /= cellW;
        int ix = i % cellW; i /= cellW;
        int iy = cellH - 1 - (i % cellH); i /= cellH;
        int cy = cellCountY - 1 - (i % cellCountY); i /= cellCountY;
        int cellsXZ = 16 / cellW;
        int cz = i % cellsXZ; i /= cellsXZ;
        int cx = i;
        return new int[]{minX + cx * cellW + ix, (minCellY + cy) * cellH + iy, minZ + cz * cellW + iz};
    }
}
