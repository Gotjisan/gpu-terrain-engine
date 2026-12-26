package com.gotjisan.rustgpuaccel.nativebridge;

import com.gotjisan.rustgpuaccel.mixin.MultiNoiseSourceInvoker;
import com.mojang.datafixers.util.Pair;
import net.minecraft.core.Holder;
import net.minecraft.core.QuartPos;
import net.minecraft.world.level.biome.Biome;
import net.minecraft.world.level.biome.Climate;
import net.minecraft.world.level.biome.MultiNoiseBiomeSource;
import net.minecraft.world.level.levelgen.DensityFunction;
import net.minecraft.world.level.levelgen.DensityFunctions;
import net.minecraft.world.level.levelgen.NoiseRouter;
import net.minecraft.world.level.levelgen.RandomState;

import java.lang.ref.WeakReference;
import java.nio.ByteBuffer;
import java.nio.IntBuffer;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.ConcurrentLinkedQueue;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicLong;

/**
 * The biomes of one dimension, worked out ahead of time on the GPU in groups of 4x4 chunks.
 *
 * Only dimensions whose climate looks like the overworld's: temperature, humidity,
 * continentalness, erosion and weirdness do not depend on the height, and the depth is a gradient
 * over the height plus something that does not. A helper thread computes those once per column
 * with the game's own functions, rounds them like the game does and lets the GPU search the biome
 * list (biome.wgsl). Answers are numbers into {@link #biomes}, or -1 where the game has to decide.
 */
final class BiomePlan {
    /** Groups worked on at once: more would keep the GPU from the noise step's work. */
    private static final int MAX_IN_FLIGHT = Math.max(1, Integer.getInteger("rustgpuaccel.biomeGroupsInFlight", 8));
    /** Finished groups kept (about 50 KB each in the overworld). */
    private static final int MAX_GROUPS = 256;

    private static final ExecutorService POOL = Executors.newFixedThreadPool(4, r -> {
        Thread t = new Thread(r, "RustGPU-biomes");
        t.setDaemon(true);
        return t;
    });
    private static final AtomicInteger IN_FLIGHT = new AtomicInteger();
    static final AtomicLong GROUPS = new AtomicLong(), SKIPPED = new AtomicLong(), FAILED = new AtomicLong();
    static final AtomicLong CLIMATE_NANOS = new AtomicLong(), GPU_NANOS = new AtomicLong();

    private static final List<BiomePlan> PLANS = new ArrayList<>();
    private static volatile BiomePlan last;

    private final WeakReference<NoiseRouter> router;
    private final Object parameters;
    /** Why this dimension keeps the game's own step, or null. */
    private String unsuitable;

    /** temperature, humidity, continentalness, erosion, weirdness, and the flat part of the depth. */
    private DensityFunction[] flat;
    private DensityFunction gradient;
    private ThreadLocal<DensityFunction[]> columnFunctions;
    /** Null: the biome list does not fit the shader. */
    ClimateIndex index;
    Holder<Biome>[] biomes;
    private Map<Holder<Biome>, Integer> numbers;

    private final ConcurrentHashMap<Long, Group> groups = new ConcurrentHashMap<>();
    private final ConcurrentLinkedQueue<Long> order = new ConcurrentLinkedQueue<>();

    private static final class Group {
        final int chunkX, chunkZ, side, minQuartY, height;
        volatile short[] answers;

        Group(int chunkX, int chunkZ, int side, int minQuartY, int height) {
            this.chunkX = chunkX;
            this.chunkZ = chunkZ;
            this.side = side;
            this.minQuartY = minQuartY;
            this.height = height;
        }
    }

    private record Point(int blockX, int blockY, int blockZ) implements DensityFunction.FunctionContext {}

    private BiomePlan(NoiseRouter router, Object parameters) {
        this.router = new WeakReference<>(router);
        this.parameters = parameters;
    }

    /** Null when this dimension is not suitable. */
    static BiomePlan of(RandomState randomState, MultiNoiseBiomeSource source) {
        NoiseRouter router = ((Object) randomState) instanceof GpuRouterHolder h ? h.rustgpu$gpuRouter() : null;
        if (router == null) return null;
        Climate.ParameterList<Holder<Biome>> parameters = ((MultiNoiseSourceInvoker) source).rustgpu$parameters();
        BiomePlan p = last;
        if (p == null || p.router.get() != router || p.parameters != parameters) {
            p = find(router, parameters);
            last = p;
        }
        return p.unsuitable == null ? p : null;
    }

    private static BiomePlan find(NoiseRouter router, Climate.ParameterList<Holder<Biome>> parameters) {
        synchronized (PLANS) {
            PLANS.removeIf(p -> p.router.get() == null);
            for (BiomePlan p : PLANS) {
                if (p.router.get() == router && p.parameters == parameters) return p;
            }
            BiomePlan p = new BiomePlan(router, parameters);
            try {
                p.build(router, parameters);
            } catch (Throwable t) {
                p.unsuitable = t.toString();
            }
            PLANS.add(p);
            if (p.unsuitable != null) {
                BiomeFill.LOGGER.info("[RustGPU] Faster biomes step: not used for this dimension ({})", p.unsuitable);
            } else {
                BiomeFill.LOGGER.info("[RustGPU] Faster biomes step: on for this dimension ({} entries, {} biomes{})", parameters.values().size(),
                        p.biomes.length, !BiomeFill.gpu() ? ", CPU only" : p.index == null ? ", CPU only: values beyond 16 bits" : ", searched on the GPU");
            }
            return p;
        }
    }

    @SuppressWarnings("unchecked")
    private void build(NoiseRouter router, Climate.ParameterList<Holder<Biome>> parameters) {
        DensityFunction[] five = {router.temperature(), router.vegetation(), router.continents(), router.erosion(), router.ridges()};
        String[] names = {"temperature", "vegetation", "continents", "erosion", "ridges"};
        for (int i = 0; i < five.length; i++) {
            if (!isFlat(five[i])) {
                this.unsuitable = names[i] + " may depend on the height";
                return;
            }
        }
        DensityFunction depthFlat = null;
        if (open(router.depth()) instanceof GraphNodeAccessor sum && sum.rustgpu$nodeKind() == GraphNodeAccessor.KIND_AP2 && sum.rustgpu$subOp() == 2) {
            DensityFunction a = sum.rustgpu$child0(), b = sum.rustgpu$child1();
            if (isGradient(b)) {
                DensityFunction t = a;
                a = b;
                b = t;
            }
            if (isGradient(a) && isFlat(b)) {
                this.gradient = open(a);
                depthFlat = b;
            }
        }
        if (depthFlat == null) {
            this.unsuitable = "depth is not a gradient plus a flat part";
            return;
        }
        this.flat = new DensityFunction[]{five[0], five[1], five[2], five[3], five[4], depthFlat};
        this.columnFunctions = ThreadLocal.withInitial(() -> ColumnMemo.remember(this.flat));

        List<Pair<Climate.ParameterPoint, Holder<Biome>>> values = parameters.values();
        this.numbers = new HashMap<>();
        List<Holder<Biome>> list = new ArrayList<>();
        long[] params = new long[values.size() * ClimateIndex.PARAMS];
        int[] ids = new int[values.size()];
        for (int e = 0; e < ids.length; e++) {
            Climate.ParameterPoint p = values.get(e).getFirst();
            Climate.Parameter[] box = {p.temperature(), p.humidity(), p.continentalness(), p.erosion(), p.weirdness(), p.depth()};
            for (int d = 0; d < 6; d++) {
                params[e * ClimateIndex.PARAMS + d * 2] = box[d].min();
                params[e * ClimateIndex.PARAMS + d * 2 + 1] = box[d].max();
            }
            params[e * ClimateIndex.PARAMS + 12] = p.offset();
            ids[e] = this.numbers.computeIfAbsent(values.get(e).getSecond(), h -> {
                list.add(h);
                return list.size() - 1;
            });
        }
        this.biomes = list.toArray(new Holder[0]);
        this.index = this.biomes.length > Short.MAX_VALUE ? null : ClimateIndex.of(params, ids);
    }

    private static DensityFunction open(DensityFunction f) {
        while (true) {
            if (f instanceof DensityFunctions.HolderHolder h && h.function().isBound()) f = h.function().value();
            else if (f instanceof RustGpuDensityFunction gpu) f = gpu.original();
            else return f;
        }
    }

    private static boolean isGradient(DensityFunction f) {
        return open(f) instanceof GraphNodeAccessor n && n.rustgpu$nodeKind() == GraphNodeAccessor.KIND_Y_GRADIENT;
    }

    /** Surely the same at every height of a column (with nothing to blend). */
    private static boolean isFlat(DensityFunction f) {
        f = open(f);
        if (f instanceof MarkerInfo m) {
            return switch (m.rustgpu$markerKind()) {
                case MarkerInfo.FLAT_CACHE -> true; // NoiseChunk computes these at y = 0
                case MarkerInfo.CACHE_2D, MarkerInfo.CACHE_ONCE -> isFlat(m.rustgpu$markerWrapped());
                default -> false;
            };
        }
        if (f instanceof NoiseNodeAccessor n) {
            return switch (n.rustgpu$noiseKind()) {
                case NoiseNodeAccessor.SHIFT_A, NoiseNodeAccessor.SHIFT_B -> true;
                case NoiseNodeAccessor.NOISE -> n.rustgpu$yScale() == 0.0;
                case NoiseNodeAccessor.SHIFTED_NOISE -> n.rustgpu$yScale() == 0.0 && isFlat(n.rustgpu$shiftX())
                        && isFlat(n.rustgpu$shiftY()) && isFlat(n.rustgpu$shiftZ());
                default -> false;
            };
        }
        if (f instanceof GraphNodeAccessor n) {
            return switch (n.rustgpu$nodeKind()) {
                case GraphNodeAccessor.KIND_CONSTANT -> true;
                case GraphNodeAccessor.KIND_AP2, GraphNodeAccessor.KIND_CLAMP, GraphNodeAccessor.KIND_MAPPED,
                     GraphNodeAccessor.KIND_MUL_OR_ADD, GraphNodeAccessor.KIND_RANGE_CHOICE ->
                        n.rustgpu$child0() != null && isFlat(n.rustgpu$child0())
                                && (n.rustgpu$child1() == null || isFlat(n.rustgpu$child1()))
                                && (n.rustgpu$child2() == null || isFlat(n.rustgpu$child2()));
                default -> false;
            };
        }
        return false;
    }

    /** Two biomes at the same distance: the game's choice between them depends on earlier searches. */
    boolean equallyNear(Climate.TargetPoint t, Holder<Biome> a, Holder<Biome> b) {
        Integer i = this.numbers.get(a), j = this.numbers.get(b);
        return this.index != null && i != null && j != null && this.index.equallyNear(new long[]{t.temperature(), t.humidity(),
                t.continentalness(), t.erosion(), t.weirdness(), t.depth()}, i, j);
    }

    // ---- groups -----------------------------------------------------------------------------------

    /** Starts the group of this chunk unless it is there already or the GPU has enough to do. */
    void start(int chunkX, int chunkZ, int minQuartY, int height) {
        if (this.index == null) return;
        int side = ClimateIndex.groupSide(height, this.index.entries);
        if (side == 0) return;
        long key = ClimateIndex.groupKey(chunkX, chunkZ, side);
        if (this.groups.containsKey(key)) return;
        if (IN_FLIGHT.incrementAndGet() > MAX_IN_FLIGHT) {
            IN_FLIGHT.decrementAndGet();
            SKIPPED.incrementAndGet();
            return;
        }
        Group g = new Group(Math.floorDiv(chunkX, side) * side, Math.floorDiv(chunkZ, side) * side, side, minQuartY, height);
        if (this.groups.putIfAbsent(key, g) != null) {
            IN_FLIGHT.decrementAndGet();
            return;
        }
        this.order.add(key);
        while (this.groups.size() > MAX_GROUPS) {
            Long old = this.order.poll();
            if (old == null) break;
            this.groups.remove(old);
        }
        POOL.execute(() -> {
            try {
                g.answers = this.compute(g);
                (g.answers == null ? FAILED : GROUPS).incrementAndGet();
            } catch (Throwable t) {
                BiomeFill.gpuOff("a group failed: " + t);
            } finally {
                IN_FLIGHT.decrementAndGet();
            }
        });
    }

    /** The chunk's answers as [x][z][y] quarts, or null when they are not there (yet). */
    short[] take(int chunkX, int chunkZ, int minQuartY, int height) {
        if (this.index == null) return null;
        int side = ClimateIndex.groupSide(height, this.index.entries);
        Group g = side == 0 ? null : this.groups.get(ClimateIndex.groupKey(chunkX, chunkZ, side));
        short[] all = g == null ? null : g.answers;
        if (all == null || g.minQuartY != minQuartY || g.height != height) return null;
        short[] out = new short[16 * height];
        for (int x = 0; x < 4; x++) {
            int from = (((chunkX - g.chunkX) * 4 + x) * side * 4 + (chunkZ - g.chunkZ) * 4) * height;
            System.arraycopy(all, from, out, x * 4 * height, 4 * height);
        }
        return out;
    }

    private short[] compute(Group g) {
        long t0 = System.nanoTime();
        int n = g.side * 4, columns = n * n, height = g.height;
        int[] climate = new int[columns * 5];
        int[] depths = new int[columns * height];
        boolean[] beyond = new boolean[columns * height];
        double[] slope = new double[height];
        for (int y = 0; y < height; y++) slope[y] = this.gradient.compute(new Point(0, QuartPos.toBlock(g.minQuartY + y), 0));
        DensityFunction[] f = this.columnFunctions.get();
        long[] v = new long[5];
        for (int x = 0; x < n; x++) {
            for (int z = 0; z < n; z++) {
                int c = x * n + z;
                Point p = new Point(QuartPos.toBlock(g.chunkX * 4 + x), 0, QuartPos.toBlock(g.chunkZ * 4 + z));
                boolean far = false;
                for (int d = 0; d < 5; d++) {
                    v[d] = Climate.quantizeCoord((float) f[d].compute(p));
                    far |= Math.abs(v[d]) > ClimateIndex.LIMIT;
                    climate[c * 5 + d] = clamp(v[d]);
                }
                double base = f[5].compute(p);
                for (int y = 0; y < height; y++) {
                    long depth = Climate.quantizeCoord((float) (slope[y] + base));
                    depths[c * height + y] = clamp(depth);
                    beyond[c * height + y] = far || Math.abs(depth) > ClimateIndex.LIMIT;
                }
            }
        }
        long t1 = System.nanoTime();
        CLIMATE_NANOS.addAndGet(t1 - t0);

        NativeGpuBridge.Frame frame = NativeGpuBridge.enterFrame();
        if (frame == null) return null;
        try {
            int columnsAt = this.index.words.length, depthsAt = columnsAt + climate.length, words = depthsAt + depths.length;
            ByteBuffer in = frame.coords(words * 4);
            in.asIntBuffer().put(this.index.words).put(climate).put(depths);
            ByteBuffer out = frame.out(depths.length * 4);
            if (!NativeGpuBridge.dispatchBiomeBatch(in, words, depths.length, this.index.entries, height, columnsAt, depthsAt, out)) return null;
            IntBuffer result = out.asIntBuffer();
            short[] answers = new short[depths.length];
            for (int i = 0; i < answers.length; i++) answers[i] = beyond[i] ? -1 : (short) result.get(i);
            GPU_NANOS.addAndGet(System.nanoTime() - t1);
            return answers;
        } finally {
            NativeGpuBridge.exitFrame();
        }
    }

    private static int clamp(long v) {
        return (int) Math.max(-ClimateIndex.LIMIT, Math.min(ClimateIndex.LIMIT, v));
    }
}
