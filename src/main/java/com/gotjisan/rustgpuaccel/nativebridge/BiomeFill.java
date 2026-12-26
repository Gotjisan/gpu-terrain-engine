package com.gotjisan.rustgpuaccel.nativebridge;

import net.fabricmc.loader.api.FabricLoader;
import net.minecraft.core.Holder;
import net.minecraft.core.QuartPos;
import net.minecraft.world.level.LevelHeightAccessor;
import net.minecraft.world.level.biome.Biome;
import net.minecraft.world.level.biome.BiomeResolver;
import net.minecraft.world.level.biome.BiomeSource;
import net.minecraft.world.level.biome.Climate;
import net.minecraft.world.level.biome.MultiNoiseBiomeSource;
import net.minecraft.world.level.chunk.ChunkAccess;
import net.minecraft.world.level.levelgen.DensityFunction;
import net.minecraft.world.level.levelgen.RandomState;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.util.concurrent.atomic.AtomicLong;

/**
 * The biomes step: one biome per 4x4x4 blocks. The game works out six climate values and searches
 * the biome list for each of them (1,536 per overworld chunk).
 *
 * The search is done ahead of time on the GPU: it starts when a chunk of the group finishes its
 * structure starts, which all chunks within eight of this one have to do before this step begins
 * (see BiomePlan). This step never waits for it: if the answers are not there, the climate values
 * that do not change with the height are computed once per column and only the searches stay.
 *
 * Self-check: the first chunks and then one in VERIFY_EVERY are done by the game's own code and
 * compared; the game's result is the one used, and a difference turns this off. Where two biomes
 * are equally near, the game's own answer depends on what it searched before; those are counted
 * but are no difference.
 *
 * Off unless -Drustgpuaccel.biomes=true. Measured with a 371-mod pack: the step itself gets about
 * 80 % cheaper, but the noise step then waits longer for the GPU and the whole run is not faster
 * (RX 6600: 52 and 53 s without, 54 and 56 s with; RTX 5070: 39 and 41 s).
 * -Drustgpuaccel.biomesGpu=false: without the GPU part.
 */
public final class BiomeFill {
    static final Logger LOGGER = LoggerFactory.getLogger("rust_gpu_accel");

    private static final boolean WANTED = Boolean.getBoolean("rustgpuaccel.biomes");
    private static final boolean GPU_WANTED = !"false".equalsIgnoreCase(System.getProperty("rustgpuaccel.biomesGpu"));
    private static final int VERIFY_EVERY = Math.max(1, Integer.getInteger("rustgpuaccel.biomeVerifyEvery", TwoPassFill.VERIFY_EVERY));
    private static final int VERIFY_FIRST = 32;
    /** With profileWorldgen=true and this off: one chunk in this many is timed in parts. */
    private static final int MEASURE_EVERY = 16;

    private static volatile boolean disabled = NativeGpuBridge.DISABLED || !WANTED || FabricLoader.getInstance().isModLoaded("terrablender");
    private static volatile boolean gpuDisabled = !GPU_WANTED;

    static {
        LOGGER.info("[RustGPU] Faster biomes step: {}", !disabled
                ? "on (" + (GPU_WANTED ? "GPU" : "CPU only") + ", verifying the first " + VERIFY_FIRST + " chunks and 1 in " + VERIFY_EVERY + ")"
                : NativeGpuBridge.DISABLED || !WANTED ? "off" : "off (TerraBlender chooses biomes its own way)");
    }

    private static final AtomicLong CHUNKS = new AtomicLong(), DONE = new AtomicLong(), FROM_GPU = new AtomicLong();
    private static final AtomicLong ASKED = new AtomicLong(), VERIFIED = new AtomicLong(), TIES = new AtomicLong();
    private static final AtomicLong NANOS = new AtomicLong(), GPU_CHUNK_NANOS = new AtomicLong();
    private static final AtomicLong MEASURED = new AtomicLong(), CLIMATE = new AtomicLong(), SEARCH = new AtomicLong(), WRITE = new AtomicLong();

    /** The RandomState of the biomes step this thread is in. */
    private static final ThreadLocal<RandomState> STEP = new ThreadLocal<>();

    private BiomeFill() {}

    static boolean gpu() {
        return !gpuDisabled && NativeGpuBridge.isReady();
    }

    static void gpuOff(String why) {
        if (gpuDisabled) return;
        gpuDisabled = true;
        LOGGER.warn("[RustGPU] Biomes: GPU part off for the rest of the session ({})", why);
    }

    public static void enter(RandomState randomState) {
        STEP.set(randomState);
    }

    public static void leave() {
        STEP.remove();
    }

    /** A chunk has its structure starts: a good moment to begin with the biomes around it. */
    public static void structuresDone(BiomeSource source, RandomState randomState, ChunkAccess chunk) {
        if (disabled || !gpu() || source.getClass() != MultiNoiseBiomeSource.class) return;
        try {
            BiomePlan plan = BiomePlan.of(randomState, (MultiNoiseBiomeSource) source);
            if (plan == null) return;
            LevelHeightAccessor height = chunk.getHeightAccessorForGeneration();
            plan.start(chunk.getPos().x, chunk.getPos().z, QuartPos.fromSection(height.getMinSection()),
                    QuartPos.fromSection(height.getSectionsCount()));
        } catch (Throwable t) {
            gpuOff("start failed: " + t);
        }
    }

    /**
     * In place of ChunkAccess.fillBiomesFromNoise. False: nothing was changed, the game does it.
     * (With old terrain to blend with, or below-zero upgrades, the resolver is not the plain
     * biome source, so those chunks stay with the game too.)
     */
    public static boolean fill(ChunkAccess chunk, BiomeResolver resolver, Climate.Sampler sampler) {
        if (resolver.getClass() != MultiNoiseBiomeSource.class) return false;
        RandomState randomState = STEP.get();
        if (randomState == null) return false;
        MultiNoiseBiomeSource source = (MultiNoiseBiomeSource) resolver;
        LevelHeightAccessor accessor = chunk.getHeightAccessorForGeneration();
        int minX = QuartPos.fromBlock(chunk.getPos().getMinBlockX()), minZ = QuartPos.fromBlock(chunk.getPos().getMinBlockZ());
        int minY = QuartPos.fromSection(accessor.getMinSection()), height = QuartPos.fromSection(accessor.getSectionsCount());
        Holder<Biome>[] table;
        try {
            if (disabled) {
                if (!WorldgenProfiler.ENABLED || NativeGpuBridge.DISABLED || CHUNKS.getAndIncrement() % MEASURE_EVERY != 0) return false;
                measure(chunk, source, sampler, minX, minY, minZ, height);
                return true;
            }
            BiomePlan plan = BiomePlan.of(randomState, source);
            if (plan == null) return false;
            long t0 = System.nanoTime();
            short[] answers = gpu() ? plan.take(chunk.getPos().x, chunk.getPos().z, minY, height) : null;
            table = answers != null ? fromAnswers(answers, plan, source, sampler, minX, minY, minZ, height)
                    : byColumn(source, sampler, minX, minY, minZ, height);
            long n = CHUNKS.getAndIncrement();
            boolean check = n < VERIFY_FIRST || n % VERIFY_EVERY == 0;
            if (check) {
                verify(table, plan, source, sampler, chunk, minX, minY, minZ, height, answers != null);
                write(chunk, table, sampler, minX, minY, minZ, height);
            } else {
                write(chunk, table, sampler, minX, minY, minZ, height);
                long t = System.nanoTime() - t0;
                DONE.incrementAndGet();
                NANOS.addAndGet(t);
                if (answers != null) {
                    FROM_GPU.incrementAndGet();
                    GPU_CHUNK_NANOS.addAndGet(t);
                }
            }
            return true;
        } catch (Throwable t) {
            // Writing again from scratch is harmless: the step only sets biomes.
            disabled = true;
            LOGGER.warn("[RustGPU] Faster biomes step failed; using the game's own from now on", t);
            return false;
        }
    }

    @SuppressWarnings("unchecked")
    private static Holder<Biome>[] newTable(int height) {
        return new Holder[16 * height];
    }

    private static Holder<Biome>[] fromAnswers(short[] answers, BiomePlan plan, MultiNoiseBiomeSource source, Climate.Sampler sampler,
                                               int minX, int minY, int minZ, int height) {
        Holder<Biome>[] table = newTable(height);
        int asked = 0;
        for (int i = 0; i < table.length; i++) {
            if (answers[i] >= 0) {
                table[i] = plan.biomes[answers[i]];
            } else {
                int column = i / height;
                table[i] = source.getNoiseBiome(minX + (column >> 2), minY + i % height, minZ + (column & 3), sampler);
                asked++;
            }
        }
        ASKED.addAndGet(asked);
        return table;
    }

    /** Without the GPU: everything but the depth once per column. */
    private static Holder<Biome>[] byColumn(MultiNoiseBiomeSource source, Climate.Sampler sampler, int minX, int minY, int minZ, int height) {
        Holder<Biome>[] table = newTable(height);
        DensityFunction depth = sampler.depth();
        for (int column = 0; column < 16; column++) {
            int x = QuartPos.toBlock(minX + (column >> 2)), z = QuartPos.toBlock(minZ + (column & 3));
            DensityFunction.FunctionContext p = new DensityFunction.SinglePointContext(x, QuartPos.toBlock(minY), z);
            long temperature = Climate.quantizeCoord((float) sampler.temperature().compute(p));
            long humidity = Climate.quantizeCoord((float) sampler.humidity().compute(p));
            long continentalness = Climate.quantizeCoord((float) sampler.continentalness().compute(p));
            long erosion = Climate.quantizeCoord((float) sampler.erosion().compute(p));
            long weirdness = Climate.quantizeCoord((float) sampler.weirdness().compute(p));
            for (int y = 0; y < height; y++) {
                long d = Climate.quantizeCoord((float) depth.compute(
                        new DensityFunction.SinglePointContext(x, QuartPos.toBlock(minY + y), z)));
                table[column * height + y] = source.getNoiseBiome(
                        new Climate.TargetPoint(temperature, humidity, continentalness, erosion, d, weirdness));
            }
        }
        return table;
    }

    /** Through the game's own method (and whatever mods do in there), with the answers looked up. */
    private static void write(ChunkAccess chunk, Holder<Biome>[] table, Climate.Sampler sampler, int minX, int minY, int minZ, int height) {
        chunk.fillBiomesFromNoise((x, y, z, s) -> table[((x - minX) * 4 + z - minZ) * height + y - minY], sampler);
    }

    /** Puts the game's own answers into the table; a difference that is not a tie turns this off. */
    private static void verify(Holder<Biome>[] table, BiomePlan plan, MultiNoiseBiomeSource source, Climate.Sampler sampler,
                               ChunkAccess chunk, int minX, int minY, int minZ, int height, boolean gpu) {
        int bad = 0, ties = 0;
        String first = "";
        for (int i = 0; i < table.length; i++) {
            int x = minX + (i / height >> 2), y = minY + i % height, z = minZ + (i / height & 3);
            Holder<Biome> game = source.getNoiseBiome(x, y, z, sampler), ours = table[i];
            table[i] = game;
            if (game == ours) continue;
            Climate.TargetPoint t = sampler.sample(x, y, z);
            if (plan.equallyNear(t, ours, game)) {
                ties++;
            } else if (bad++ == 0) {
                first = "first at quart " + x + " " + y + " " + z + ": ours " + name(ours) + ", game " + name(game) + ", " + t;
            }
        }
        VERIFIED.incrementAndGet();
        TIES.addAndGet(ties);
        if (bad == 0) return;
        disabled = true;
        LOGGER.warn("[RustGPU] Biome MISMATCH in chunk {} ({}): {} of {} differ, {}; the game's result is kept and the faster biomes step is off",
                chunk.getPos(), gpu ? "GPU" : "CPU", bad, table.length, first);
    }

    private static String name(Holder<Biome> biome) {
        return biome.unwrapKey().map(k -> k.location().toString()).orElse("?");
    }

    /** The game's own step in three timed parts; same result. */
    private static void measure(ChunkAccess chunk, MultiNoiseBiomeSource source, Climate.Sampler sampler,
                                int minX, int minY, int minZ, int height) {
        Climate.TargetPoint[] points = new Climate.TargetPoint[16 * height];
        Holder<Biome>[] table = newTable(height);
        long t0 = System.nanoTime();
        for (int i = 0; i < points.length; i++) {
            points[i] = sampler.sample(minX + (i / height >> 2), minY + i % height, minZ + (i / height & 3));
        }
        long t1 = System.nanoTime();
        for (int i = 0; i < points.length; i++) table[i] = source.getNoiseBiome(points[i]);
        long t2 = System.nanoTime();
        write(chunk, table, sampler, minX, minY, minZ, height);
        long t3 = System.nanoTime();
        MEASURED.incrementAndGet();
        CLIMATE.addAndGet(t1 - t0);
        SEARCH.addAndGet(t2 - t1);
        WRITE.addAndGet(t3 - t2);
    }

    public static String describe() {
        long m = MEASURED.get();
        if (m > 0) {
            return String.format("Biomes step, the game's own, timed in %d chunks: climate %.2f ms + search %.2f ms + write %.2f ms per chunk",
                    m, CLIMATE.get() / 1e6 / m, SEARCH.get() / 1e6 / m, WRITE.get() / 1e6 / m);
        }
        long n = DONE.get(), g = FROM_GPU.get(), groups = BiomePlan.GROUPS.get();
        return String.format("Biomes step: %d chunks, %.2f ms per chunk; %d from the GPU at %.2f ms, the others %.2f ms | %d GPU groups (climate %.2f ms, GPU %.2f ms each), %d skipped (busy), %d failed | %d quarts asked | verified %d chunks, %d ties%s",
                n, NANOS.get() / 1e6 / Math.max(1, n), g, GPU_CHUNK_NANOS.get() / 1e6 / Math.max(1, g),
                (NANOS.get() - GPU_CHUNK_NANOS.get()) / 1e6 / Math.max(1, n - g),
                groups, BiomePlan.CLIMATE_NANOS.get() / 1e6 / Math.max(1, groups), BiomePlan.GPU_NANOS.get() / 1e6 / Math.max(1, groups),
                BiomePlan.SKIPPED.get(), BiomePlan.FAILED.get(), ASKED.get(), VERIFIED.get(), TIES.get(), disabled ? " [OFF]" : "");
    }
}
