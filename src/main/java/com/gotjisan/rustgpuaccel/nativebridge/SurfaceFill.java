package com.gotjisan.rustgpuaccel.nativebridge;

import com.gotjisan.rustgpuaccel.mixin.SurfaceContextInvoker;
import it.unimi.dsi.fastutil.shorts.ShortList;
import net.minecraft.core.BlockPos;
import net.minecraft.core.Holder;
import net.minecraft.core.Registry;
import net.minecraft.world.level.LevelHeightAccessor;
import net.minecraft.world.level.biome.Biome;
import net.minecraft.world.level.biome.BiomeManager;
import net.minecraft.world.level.biome.Biomes;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.chunk.BlockColumn;
import net.minecraft.world.level.chunk.ChunkAccess;
import net.minecraft.world.level.chunk.LevelChunkSection;
import net.minecraft.world.level.chunk.ProtoChunk;
import net.minecraft.world.level.chunk.status.ChunkStatus;
import net.minecraft.world.level.dimension.DimensionType;
import net.minecraft.world.level.levelgen.Heightmap;
import net.minecraft.world.level.levelgen.NoiseChunk;
import net.minecraft.world.level.levelgen.RandomState;
import net.minecraft.world.level.levelgen.SurfaceRules;
import net.minecraft.world.level.levelgen.SurfaceSystem;
import net.minecraft.world.level.levelgen.WorldGenerationContext;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.lang.invoke.MethodHandle;
import java.lang.invoke.MethodHandles;
import java.lang.invoke.MethodType;
import java.lang.reflect.Constructor;
import java.lang.reflect.Method;
import java.util.EnumMap;
import java.util.Map;
import java.util.concurrent.atomic.AtomicLong;
import java.util.function.Function;

/**
 * The surface step (stone to grass, sand, deepslate, bedrock, ...) with the game's own surface
 * rules, asked only where the answer is not known beforehand:
 *   - below the surface zone most heights always give the same answer (see SurfacePlan);
 *   - the biome of a block is looked up once per 4x4x4 group (see QuartBiomes);
 *   - blocks are read and written directly in the chunk sections when nothing else depends on them.
 *
 * Runs on the CPU, GPU or not. Self-check: the first chunks and then one in VERIFY_EVERY are done
 * again by the game's own code and compared (blocks, heightmaps, fluid updates); the game's result
 * is the one that stays, and any difference turns this off.
 * Off with -Drustgpuaccel.surface=false.
 */
public final class SurfaceFill {
    static final Logger LOGGER = LoggerFactory.getLogger("rust_gpu_accel");

    private static final boolean ENABLED = !Boolean.getBoolean("rustgpuaccel.disable")
            && !"false".equalsIgnoreCase(System.getProperty("rustgpuaccel.surface"));
    private static final int VERIFY_EVERY = Math.max(1, Integer.getInteger("rustgpuaccel.surfaceVerifyEvery", TwoPassFill.VERIFY_EVERY));
    private static final int VERIFY_FIRST = 32;

    /** new SurfaceRules.Context(...) and SurfaceRule.tryApply(x, y, z): both types are not public. */
    private static final Constructor<?> NEW_CONTEXT;
    private static final MethodHandle TRY_APPLY;

    static {
        Constructor<?> ctor = null;
        MethodHandle apply = null;
        try {
            for (Class<?> c : SurfaceRules.class.getDeclaredClasses()) {
                if (SurfaceContextInvoker.class.isAssignableFrom(c)) {
                    for (Constructor<?> k : c.getDeclaredConstructors()) {
                        if (k.getParameterCount() == 7) {
                            k.setAccessible(true);
                            ctor = k;
                        }
                    }
                } else if (c.isInterface()) {
                    for (Method m : c.getDeclaredMethods()) {
                        if (m.getReturnType() == BlockState.class && m.getParameterCount() == 3 && m.getParameterTypes()[0] == int.class) {
                            m.setAccessible(true);
                            apply = MethodHandles.lookup().unreflect(m)
                                    .asType(MethodType.methodType(BlockState.class, Object.class, int.class, int.class, int.class));
                        }
                    }
                }
            }
        } catch (Throwable t) {
            LOGGER.warn("[RustGPU] Surface step: rule classes not usable", t);
        }
        NEW_CONTEXT = ctor;
        TRY_APPLY = apply;
        LOGGER.info("[RustGPU] Faster surface step: {}", !ENABLED ? "off"
                : ctor == null || apply == null ? "off (rule classes not found)"
                : "on (verifying the first " + VERIFY_FIRST + " chunks and 1 in " + VERIFY_EVERY + ")");
    }

    private static volatile boolean disabled = ENABLED && (NEW_CONTEXT == null || TRY_APPLY == null);

    private static final AtomicLong CHUNKS = new AtomicLong();
    private static final AtomicLong DONE = new AtomicLong();
    private static final AtomicLong VERIFIED = new AtomicLong();
    private static final AtomicLong TOTAL_NANOS = new AtomicLong();
    private static final AtomicLong SETUP_NANOS = new AtomicLong();
    private static final AtomicLong RULE_NANOS = new AtomicLong();
    private static final AtomicLong ASKED = new AtomicLong();
    private static final AtomicLong KNOWN = new AtomicLong();

    private SurfaceFill() {}

    /** SurfaceSystem.erodedBadlandsExtension (private there). */
    @FunctionalInterface
    public interface Badlands {
        void extend(BlockColumn column, int x, int z, int top, LevelHeightAccessor level);
    }

    /** SurfaceSystem.frozenOceanExtension (private there). */
    @FunctionalInterface
    public interface FrozenOcean {
        void extend(int minSurface, Biome biome, BlockColumn column, BlockPos.MutableBlockPos pos, int x, int z, int top);
    }

    /** Our result for the chunk the game's own code is doing right now on this thread. */
    private static final ThreadLocal<Snapshot> PENDING = new ThreadLocal<>();

    public static boolean active() {
        return ENABLED && !disabled;
    }

    public static void fail(Throwable t) {
        disabled = true;
        LOGGER.warn("[RustGPU] Faster surface step failed; using the game's own from now on", t);
    }

    /** False: nothing was changed, the game's own code has to do this chunk. */
    public static boolean run(SurfaceSystem system, BlockState stone, RandomState randomState, BiomeManager biomeManager,
                              Registry<Biome> registry, boolean legacy, WorldGenerationContext world, ChunkAccess chunk,
                              NoiseChunk noiseChunk, SurfaceRules.RuleSource source,
                              Badlands badlands, FrozenOcean frozenOcean) throws Throwable {
        if (chunk.getClass() != ProtoChunk.class || chunk.isUpgrading()) return false;
        ChunkStatus status = chunk.getPersistedStatus();
        if (status.isOrAfter(ChunkStatus.INITIALIZE_LIGHT) || stone.isAir() || !stone.getFluidState().isEmpty()) return false;
        Heightmap.Types[] maps = status.heightmapsAfter().toArray(new Heightmap.Types[0]);
        for (Heightmap.Types t : maps) {
            if (!chunk.hasPrimedHeightmap(t)) return false;
        }

        long t0 = System.nanoTime();
        int minX = chunk.getPos().getMinBlockX(), minZ = chunk.getPos().getMinBlockZ();
        int minY = chunk.getMinBuildHeight(), height = chunk.getHeight();
        SurfacePlan plan = SurfacePlan.of(source, world, minY, height);
        QuartBiomes biomes = new QuartBiomes(biomeManager, minX, minY, minZ, height);
        Function<BlockPos, Holder<Biome>> getBiome = biomes::get;
        Object context = NEW_CONTEXT.newInstance(system, randomState, chunk, noiseChunk, getBiome, registry, world);
        SurfaceContextInvoker ctx = (SurfaceContextInvoker) context;
        @SuppressWarnings({"unchecked", "rawtypes"})
        Object rule = ((Function) source).apply(context);
        long t1 = System.nanoTime();

        LevelChunkSection[] sections = chunk.getSections();
        BlockPos.MutableBlockPos columnPos = new BlockPos.MutableBlockPos();
        BlockPos.MutableBlockPos pos = new BlockPos.MutableBlockPos();
        BlockColumn column = new BlockColumn() {
            @Override
            public BlockState getBlock(int y) {
                return chunk.getBlockState(columnPos.setY(y));
            }

            @Override
            public void setBlock(int y, BlockState state) {
                if (y < minY || y >= minY + height) return;
                chunk.setBlockState(columnPos.setY(y), state, false);
                if (!state.getFluidState().isEmpty()) chunk.markPosForPostprocessing(columnPos);
            }
        };
        BlockState[] blocks = new BlockState[height];
        BlockState lastState = null;
        boolean lastPlain = false;
        int asked = 0, known = 0;
        BlockPos.MutableBlockPos biomePos = new BlockPos.MutableBlockPos();
        Holder<Biome> deepBiome = null;
        Object[] deepInBiome = null;
        long ruleNanos = 0L;

        for (int cx = 0; cx < 16; cx++) {
            for (int cz = 0; cz < 16; cz++) {
                int x = minX + cx, z = minZ + cz;
                int top = chunk.getHeight(Heightmap.Types.WORLD_SURFACE_WG, cx, cz) + 1;
                columnPos.setX(x).setZ(z);
                Holder<Biome> biome = biomes.get(pos.set(x, legacy ? 0 : top, z));
                if (biome.is(Biomes.ERODED_BADLANDS)) badlands.extend(column, x, z, top, chunk);
                int from = Math.min(chunk.getHeight(Heightmap.Types.WORLD_SURFACE_WG, cx, cz) + 1, minY + height - 1);
                ctx.rustgpu$updateXZ(x, z);

                // Nothing below reads a block after it was replaced, so the column is read up front.
                for (int i = from - minY; i >= 0; i--) {
                    blocks[i] = sections[i >> 4].getBlockState(cx, i & 15, cz);
                }
                int zone = plan == null ? Integer.MIN_VALUE : ctx.rustgpu$getMinSurfaceLevel();
                boolean timed = WorldgenProfiler.ENABLED && (cx & 3) == 1 && (cz & 3) == 2;
                int above = 0;                        // solid blocks since the last air
                int water = Integer.MIN_VALUE;        // one above the highest fluid since the last air
                int bottom = Integer.MAX_VALUE;       // lowest block of the solid run
                for (int i = from - minY; i >= 0; i--) {
                    BlockState state = blocks[i];
                    int y = minY + i;
                    if (state != stone) {
                        if (state.isAir()) {
                            above = 0;
                            water = Integer.MIN_VALUE;
                        } else if (!state.getFluidState().isEmpty()) {
                            if (water == Integer.MIN_VALUE) water = y + 1;
                        } else {
                            above++;
                        }
                        continue;
                    }
                    above++;
                    BlockState result;
                    Object fixed = y < zone ? plan.deep[i] : SurfacePlan.ASK;
                    if (fixed == SurfacePlan.PER_BIOME) {
                        Holder<Biome> here = biomes.get(biomePos.set(x, y, z));
                        if (here != deepBiome) {
                            deepBiome = here;
                            deepInBiome = plan.inBiome(here);
                        }
                        fixed = deepInBiome[i];
                    }
                    if (fixed == SurfacePlan.KEEP) {
                        known++;
                        continue;
                    }
                    if (fixed != SurfacePlan.ASK) {
                        known++;
                        result = (BlockState) fixed;
                    } else {
                        asked++;
                        if (bottom >= y) {
                            int j = i - 1;
                            while (j >= 0 && solid(blocks[j], stone)) j--;
                            bottom = minY + j + 1;
                        }
                        long r0 = timed ? System.nanoTime() : 0L;
                        ctx.rustgpu$updateY(above, y - bottom + 1, water, x, y, z);
                        result = (BlockState) TRY_APPLY.invokeExact(rule, x, y, z);
                        if (timed) ruleNanos += System.nanoTime() - r0;
                        if (result == null) continue;
                    }
                    if (result == stone) continue;
                    if (result != lastState) {
                        lastState = result;
                        lastPlain = plain(result, stone, maps);
                    }
                    if (lastPlain) {
                        sections[i >> 4].setBlockState(cx, i & 15, cz, result, false);
                    } else {
                        column.setBlock(y, result);
                    }
                }

                if (biome.is(Biomes.FROZEN_OCEAN) || biome.is(Biomes.DEEP_FROZEN_OCEAN)) {
                    frozenOcean.extend(ctx.rustgpu$getMinSurfaceLevel(), biome.value(), column, pos, x, z, top);
                }
            }
        }
        DONE.incrementAndGet();
        ASKED.addAndGet(asked);
        KNOWN.addAndGet(known);
        SETUP_NANOS.addAndGet(t1 - t0);
        RULE_NANOS.addAndGet(16L * ruleNanos);
        TOTAL_NANOS.addAndGet(System.nanoTime() - t0);
        return true;
    }

    private static boolean solid(BlockState state, BlockState stone) {
        return state == stone || !state.isAir() && state.getFluidState().isEmpty();
    }

    /** Replacing stone by this block changes no heightmap and needs no fluid update. */
    private static boolean plain(BlockState state, BlockState stone, Heightmap.Types[] maps) {
        if (state.isAir() || !state.getFluidState().isEmpty()) return false;
        for (Heightmap.Types t : maps) {
            if (!t.isOpaque().test(state) || !t.isOpaque().test(stone)) return false;
        }
        return true;
    }

    // ---- self-check -------------------------------------------------------------------------------

    public static boolean shouldVerify() {
        long n = CHUNKS.getAndIncrement();
        return n < VERIFY_FIRST || n % VERIFY_EVERY == 0;
    }

    /** Everything the surface step can change in a chunk. */
    public static final class Snapshot {
        private final BlockState[] blocks;
        private final Map<Heightmap.Types, long[]> heights = new EnumMap<>(Heightmap.Types.class);
        private final short[][] fluids;

        public Snapshot(ChunkAccess chunk) {
            LevelChunkSection[] sections = chunk.getSections();
            this.blocks = new BlockState[sections.length * 4096];
            for (int i = 0; i < this.blocks.length; i++) {
                this.blocks[i] = sections[i >> 12].getBlockState(i & 15, i >> 8 & 15, i >> 4 & 15);
            }
            for (Map.Entry<Heightmap.Types, Heightmap> e : chunk.getHeightmaps()) {
                this.heights.put(e.getKey(), e.getValue().getRawData().clone());
            }
            ShortList[] lists = chunk.getPostProcessing();
            this.fluids = new short[lists.length][];
            for (int i = 0; i < lists.length; i++) this.fluids[i] = lists[i] == null ? new short[0] : lists[i].toShortArray();
        }

        /** Puts the chunk back to this state. */
        public void restore(ChunkAccess chunk) {
            LevelChunkSection[] sections = chunk.getSections();
            for (int i = 0; i < this.blocks.length; i++) {
                int x = i & 15, y = i >> 8 & 15, z = i >> 4 & 15;
                if (sections[i >> 12].getBlockState(x, y, z) != this.blocks[i]) {
                    sections[i >> 12].setBlockState(x, y, z, this.blocks[i], false);
                }
            }
            this.heights.forEach((type, data) -> chunk.setHeightmap(type, data.clone()));
            ShortList[] lists = chunk.getPostProcessing();
            for (int i = 0; i < lists.length; i++) {
                if (lists[i] != null) lists[i].size(this.fluids[i].length); // entries are only ever appended
            }
        }
    }

    /** The chunk goes through the game's own code next; {@link #compare} checks it against {@code ours}. */
    public static void expect(Snapshot ours) {
        PENDING.set(ours);
    }

    /** After the game's own code: compares its result (now in the chunk) with ours, on self-check chunks. */
    public static void compare(ChunkAccess chunk) {
        Snapshot ours = PENDING.get();
        if (ours == null) return;
        PENDING.remove();
        Snapshot game = new Snapshot(chunk);
        VERIFIED.incrementAndGet();
        int bad = 0, first = -1;
        for (int i = 0; i < ours.blocks.length; i++) {
            if (ours.blocks[i] != game.blocks[i]) {
                if (first < 0) first = i;
                bad++;
            }
        }
        boolean heights = true;
        for (Map.Entry<Heightmap.Types, long[]> e : game.heights.entrySet()) {
            heights &= java.util.Arrays.equals(e.getValue(), ours.heights.get(e.getKey()));
        }
        boolean fluids = java.util.Arrays.deepEquals(ours.fluids, game.fluids);
        if (bad == 0 && heights && fluids) return;
        disabled = true;
        LOGGER.warn("[RustGPU] Surface MISMATCH in chunk {}: {} blocks differ{}, heightmaps {}, fluid updates {}; the game's result is kept and the faster surface step is off",
                chunk.getPos(), bad, first < 0 ? "" : " (first at section " + (first >> 12) + " x " + (first & 15) + " y " + (first >> 8 & 15)
                        + " z " + (first >> 4 & 15) + ": ours " + ours.blocks[first] + ", game " + game.blocks[first] + ")",
                heights ? "same" : "differ", fluids ? "same" : "differ");
    }

    public static String describe() {
        double c = Math.max(1, DONE.get());
        return String.format("Surface step: %d chunks, %.2f ms per chunk = setup %.2f + rules %.2f (%.0f blocks asked) + rest | %.0f blocks answered without the rules | verified %d chunks%s",
                DONE.get(), TOTAL_NANOS.get() / 1e6 / c, SETUP_NANOS.get() / 1e6 / c, RULE_NANOS.get() / 1e6 / c, ASKED.get() / c,
                KNOWN.get() / c, VERIFIED.get(), disabled ? " [DISABLED]" : "");
    }
}
