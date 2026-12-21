package com.gotjisan.rustgpuaccel.nativebridge;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.util.concurrent.atomic.AtomicLong;
import java.util.concurrent.atomic.AtomicLongArray;

/**
 * Measures how much thread time each world-generation step takes (diagnostics for deciding what
 * is worth moving to the GPU). Logged every 30 s while chunks are being generated.
 * Off by default (log noise on servers); enable with -Drustgpuaccel.profileWorldgen=true.
 */
public final class WorldgenProfiler {
    private static final Logger LOGGER = LoggerFactory.getLogger("rust_gpu_accel");

    public static final boolean ENABLED =
            Boolean.getBoolean("rustgpuaccel.profileWorldgen");

    public static final int BIOMES = 0;
    public static final int NOISE = 1;
    public static final int SURFACE = 2;
    public static final int CARVERS = 3;
    public static final int FEATURES = 4;
    /** Inside the noise step (doFill): interpolator corner fills, per-block states, aquifer. */
    public static final int SLICE = 5;
    public static final int STATE = 6;   // sampled 1/32
    public static final int AQUIFER = 7; // sampled 1/32, part of STATE
    public static final int FLUID = 8;    // Aquifer.computeFluid (per aquifer cell, cached), part of AQUIFER
    public static final int PRESSURE = 9; // Aquifer.calculatePressure (incl. barrier noise), sampled 1/32
    public static final int NOISECHUNK = 10; // createNoiseChunk (normally inside the biomes step)
    public static final int MAPALL = 11;     // our wrappers' mapAll, part of NOISECHUNK
    private static final int TOP = 5;    // stages 0..4 are the generation steps
    private static final String[] NAMES = {"biomes", "noise", "surface", "carvers", "features", "slices", "states", "aquifer", "fluid", "pressure", "noisechunk", "mapall"};
    private static final int SAMPLE_MASK = 31;
    private static final ThreadLocal<int[]> SAMPLE_COUNT = ThreadLocal.withInitial(() -> new int[NAMES.length]);

    private static final AtomicLongArray NANOS = new AtomicLongArray(NAMES.length);
    private static final AtomicLongArray COUNT = new AtomicLongArray(NAMES.length);
    private static final AtomicLong NEXT_LOG = new AtomicLong(System.nanoTime() + 30_000_000_000L);
    private static final ThreadLocal<long[]> START = ThreadLocal.withInitial(() -> new long[NAMES.length]);

    private WorldgenProfiler() {}

    public static void begin(int stage) {
        if (!ENABLED) return;
        START.get()[stage] = System.nanoTime();
    }

    public static void end(int stage) {
        if (!ENABLED) return;
        long[] s = START.get();
        long t0 = s[stage];
        if (t0 == 0) return;
        s[stage] = 0;
        long now = System.nanoTime();
        NANOS.addAndGet(stage, now - t0);
        COUNT.incrementAndGet(stage);
        long due = NEXT_LOG.get();
        if (now >= due && NEXT_LOG.compareAndSet(due, now + 30_000_000_000L)) log();
    }

    /** For very hot calls: times one call in 32 and counts it 32 times (keeps the overhead low). */
    /** Adds an already measured duration (no count). */
    public static void add(int stage, long nanos) {
        if (!ENABLED) return;
        NANOS.addAndGet(stage, nanos);
    }

    public static void beginSampled(int stage) {
        if (!ENABLED) return;
        int[] c = SAMPLE_COUNT.get();
        if ((c[stage]++ & SAMPLE_MASK) == 0) START.get()[stage] = System.nanoTime();
    }

    public static void endSampled(int stage) {
        if (!ENABLED) return;
        long[] s = START.get();
        long t0 = s[stage];
        if (t0 == 0) return;
        s[stage] = 0;
        NANOS.addAndGet(stage, (System.nanoTime() - t0) * (SAMPLE_MASK + 1));
        COUNT.addAndGet(stage, SAMPLE_MASK + 1);
    }

    private static void log() {
        long total = 0;
        for (int i = 0; i < TOP; i++) total += NANOS.get(i);
        StringBuilder sb = new StringBuilder("[RustGPU] Worldgen thread time:");
        for (int i = 0; i < TOP; i++) {
            long n = NANOS.get(i);
            long c = COUNT.get(i);
            sb.append(String.format(" %s %.0f ms (%d x %.2f ms, %.0f%%)", NAMES[i], n / 1e6, c,
                    c == 0 ? 0.0 : n / 1e6 / c, total == 0 ? 0.0 : 100.0 * n / total));
            if (i < TOP - 1) sb.append(" |");
        }
        LOGGER.info(sb.toString());
        long bio = COUNT.get(BIOMES);
        if (bio > 0) {
            double b = NANOS.get(BIOMES) / 1e6 / bio;
            double nc = NANOS.get(NOISECHUNK) / 1e6 / bio;
            double ma = NANOS.get(MAPALL) / 1e6 / bio;
            LOGGER.info(String.format("[RustGPU] Biomes step per chunk: %.2f ms = NoiseChunk creation %.2f (%d x, of which our wrappers' mapAll %.3f) + biome sampling %.2f",
                    b, nc, COUNT.get(NOISECHUNK), ma, b - nc));
        }
        long chunks = COUNT.get(NOISE);
        if (chunks > 0) {
            double noise = NANOS.get(NOISE) / 1e6 / chunks;
            double slices = NANOS.get(SLICE) / 1e6 / chunks;
            double states = NANOS.get(STATE) / 1e6 / chunks;
            double aquifer = NANOS.get(AQUIFER) / 1e6 / chunks;
            double fluid = NANOS.get(FLUID) / 1e6 / chunks;
            double pressure = NANOS.get(PRESSURE) / 1e6 / chunks;
            LOGGER.info(String.format("[RustGPU] Noise step per chunk: %.2f ms = corner slices %.2f + block states %.2f (of which aquifer %.2f) + rest (loop, setBlockState, heightmaps) %.2f",
                    noise, slices, states, aquifer, noise - slices - states));
            LOGGER.info(String.format("[RustGPU] Aquifer per chunk: %.2f ms = cell fluid levels %.2f (%.0f cells) + pressure/barrier %.2f + nearest-cell search etc. %.2f",
                    aquifer, fluid, (double) COUNT.get(FLUID) / chunks, pressure, aquifer - fluid - pressure));
        }
    }
}
