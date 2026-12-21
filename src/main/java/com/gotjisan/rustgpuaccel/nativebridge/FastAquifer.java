package com.gotjisan.rustgpuaccel.nativebridge;

import com.gotjisan.rustgpuaccel.mixin.FluidStatusAccessor;
import com.gotjisan.rustgpuaccel.mixin.NoiseBasedAquiferAccessor;
import net.minecraft.core.BlockPos;
import net.minecraft.util.RandomSource;
import net.minecraft.world.level.block.Blocks;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.levelgen.Aquifer;
import net.minecraft.world.level.levelgen.DensityFunction;
import net.minecraft.world.level.levelgen.PositionalRandomFactory;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.nio.ByteBuffer;
import java.nio.IntBuffer;
import java.util.concurrent.atomic.AtomicLong;

/**
 * Exact port of Aquifer.NoiseBasedAquifer.computeSubstance for pass 2 of the two-pass fill.
 *
 * Where the time goes: almost every non-solid block runs the nearest-aquifer-cell search (12
 * cells, squared distances, keep the closest three or four). That search is pure integer
 * arithmetic, so it runs on the GPU for all of a chunk's candidate blocks at once (aquifer.wgsl)
 * and gives exactly the CPU's answer, tie order included. The rest of the decision (fluid levels,
 * similarity, pressure, barrier noise for the few blocks that need it) stays here in Java, in
 * vanilla's operation order, so it is bit-identical.
 *
 * Two variants of computeSubstance exist and the one matching the installed code is used:
 *   vanilla 1.21.1 (read from the bytecode), and
 *   C2ME's replacement (opts-worldgen-vanilla MixinAquiferSamplerImpl, MIT): tie order, a fourth
 *   nearest cell and a different fluid-update flag. The world must not change when this mod is
 *   added, so with C2ME installed its version is followed.
 */
public final class FastAquifer {
    private static final Logger LOGGER = LoggerFactory.getLogger("rust_gpu_accel");

    public static final boolean ENABLED = !"false".equals(System.getProperty("rustgpuaccel.fastAquifer"));
    /** false: nearest-cell search on the CPU (same Java logic, for comparisons). */
    public static final boolean GPU_SEARCH = !"false".equals(System.getProperty("rustgpuaccel.aquiferGpu"));

    private static final double FLOWING_UPDATE_SIMILARITY = similarity(100, 144);
    private static final BlockState LAVA = Blocks.LAVA.defaultBlockState();
    private static final int NONE = Integer.MAX_VALUE;

    static final boolean C2ME_MODE = detectC2me();

    private static boolean detectC2me() {
        boolean found = false;
        try {
            Class<?> c = Aquifer.NoiseBasedAquifer.class;
            for (java.lang.reflect.Field f : c.getDeclaredFields()) {
                if (f.getName().contains("c2me$packed4")) found = true;
            }
            for (java.lang.reflect.Method m : c.getDeclaredMethods()) {
                if (m.getName().contains("refreshDistPosIdx")) found = true;
            }
        } catch (Throwable t) {
            LOGGER.warn("[RustGPU] Aquifer: could not inspect the aquifer class", t);
        }
        LOGGER.info("[RustGPU] Aquifer decisions follow {}", found
                ? "C2ME's computeSubstance (C2ME aquifer optimisation detected)" : "vanilla 1.21.1 computeSubstance");
        return found;
    }

    // ---- statistics ---------------------------------------------------------------------------
    private static final AtomicLong CHUNKS = new AtomicLong();
    private static final AtomicLong SEARCH_NANOS = new AtomicLong();
    private static final AtomicLong LOGIC_NANOS = new AtomicLong();
    private static final AtomicLong CANDIDATES = new AtomicLong();
    private static final AtomicLong GPU_NANOS = new AtomicLong();
    private static final AtomicLong GPU_BLOCKS = new AtomicLong();
    private static final AtomicLong GPU_BATCHES = new AtomicLong();
    private static final AtomicLong BARRIERS = new AtomicLong();
    private static final AtomicLong CELLS = new AtomicLong();

    // ---- per chunk ----------------------------------------------------------------------------
    private final NoiseBasedAquiferAccessor aquifer;
    private final Aquifer.FluidPicker picker;
    private final PositionalRandomFactory random;
    private final DensityFunction barrierNoise;
    private final int gx0, gy0, gz0, sx, sy, sz;
    private final boolean[] cellDone;
    private final int[] locX, locY, locZ;
    private final Aquifer.FluidStatus[] status;
    private final int[] level;
    /** fluid type of the cell: 1 water, 2 lava, 0 anything else */
    private final byte[] type;

    // ---- the block being decided --------------------------------------------------------------
    public BlockState result;
    public boolean flag;
    private int p1, p2, p3, p4;
    private final int[] rankCell = new int[12];
    private int bx, by, bz;
    private double barrier;
    private boolean barrierKnown;

    private FastAquifer(NoiseBasedAquiferAccessor aquifer, int minX, int minY, int minZ, int maxX, int maxY, int maxZ) {
        this.aquifer = aquifer;
        this.minX = minX;
        this.minY = minY;
        this.minZ = minZ;
        this.maxX = maxX;
        this.maxY = maxY;
        this.maxZ = maxZ;
        this.picker = aquifer.rustgpu$globalFluidPicker();
        this.random = aquifer.rustgpu$positionalRandomFactory();
        this.barrierNoise = aquifer.rustgpu$barrierNoise();
        this.gx0 = Math.floorDiv(minX - 5, 16);
        this.gy0 = Math.floorDiv(minY + 1, 12) - 1;
        this.gz0 = Math.floorDiv(minZ - 5, 16);
        this.sx = Math.floorDiv(maxX - 5, 16) + 1 - this.gx0 + 1;
        this.sy = Math.floorDiv(maxY + 1, 12) + 1 - this.gy0 + 1;
        this.sz = Math.floorDiv(maxZ - 5, 16) + 1 - this.gz0 + 1;
        int n = this.sx * this.sy * this.sz;
        this.cellDone = new boolean[n];
        this.locX = new int[n];
        this.locY = new int[n];
        this.locZ = new int[n];
        this.status = new Aquifer.FluidStatus[n];
        this.level = new int[n];
        this.type = new byte[n];
        if (yOnlyPicker(this.picker)) {
            this.lavaMinY = minY - 1;
            this.lavaY = new byte[maxY - minY + 2];
        }
        for (int r = 0; r < 12; r++) {
            int k = 11 - r;
            int xo, yo, zo;
            if (C2ME_MODE) {
                xo = k & 1;
                zo = (k >> 1) & 1;
                yo = (k >> 2) - 1;
            } else {
                xo = k / 6;
                yo = (k % 6) / 2 - 1;
                zo = k & 1;
            }
            this.rankDelta[r] = (yo * this.sz + zo) * this.sx + xo;
        }
    }

    /** Null when the aquifer is not the noise-based one (e.g. disabled aquifers). */
    public static FastAquifer create(Aquifer aquifer, int minX, int minY, int minZ, int maxX, int maxY, int maxZ) {
        if (!ENABLED || !(aquifer instanceof NoiseBasedAquiferAccessor acc)) return null;
        return new FastAquifer(acc, minX, minY, minZ, maxX, maxY, maxZ);
    }

    static double similarity(int a, int b) {
        return 1.0 - (double) Math.abs(b - a) / 25.0;
    }

    // ---- cells --------------------------------------------------------------------------------

    private int index(int gx, int gy, int gz) {
        return ((gy - this.gy0) * this.sz + (gz - this.gz0)) * this.sx + (gx - this.gx0);
    }

    /** Location of a cell (positional random, as vanilla); fluid status is filled on first use. */
    private void location(int i, int gx, int gy, int gz) {
        RandomSource r = this.random.at(gx, gy, gz);
        this.locX[i] = gx * 16 + r.nextInt(10);
        this.locY[i] = gy * 12 + r.nextInt(9);
        this.locZ[i] = gz * 16 + r.nextInt(10);
        this.cellDone[i] = true;
    }

    private int cell(int gx, int gy, int gz) {
        int i = this.index(gx, gy, gz);
        if (!this.cellDone[i]) this.location(i, gx, gy, gz);
        return i;
    }

    private Aquifer.FluidStatus status(int i) {
        Aquifer.FluidStatus s = this.status[i];
        if (s == null) {
            s = this.aquifer.rustgpu$getAquiferStatus(BlockPos.asLong(this.locX[i], this.locY[i], this.locZ[i]));
            this.status[i] = s;
            FluidStatusAccessor sa = (FluidStatusAccessor) (Object) s;
            this.level[i] = sa.rustgpu$fluidLevel();
            BlockState t = sa.rustgpu$fluidType();
            this.type[i] = (byte) (t.is(Blocks.WATER) ? 1 : t.is(Blocks.LAVA) ? 2 : 0);
            CELLS.incrementAndGet();
        }
        return s;
    }

    /** Fluid code of FluidStatus.at(y): 1 water, 2 lava, 0 air or anything else. */
    private int at(int cell, int y) {
        return y < this.level[cell] ? this.type[cell] : 0;
    }

    private boolean globalLava(int x, int y, int z) {
        if (this.lavaY != null) {
            int i = y - this.lavaMinY;
            if (i >= 0 && i < this.lavaY.length) {
                byte v = this.lavaY[i];
                if (v == 0) {
                    v = this.picker.computeFluid(x, y, z).at(y).is(Blocks.LAVA) ? (byte) 2 : (byte) 1;
                    this.lavaY[i] = v;
                }
                return v == 2;
            }
        }
        return this.picker.computeFluid(x, y, z).at(y).is(Blocks.LAVA);
    }

    /**
     * Vanilla's global fluid picker (NoiseBasedChunkGenerator.createFluidPicker) only looks at y,
     * so its answer is cached per y. Recognised as a lambda defined by NoiseBasedChunkGenerator;
     * any other picker (other mods) is asked for every block, as before.
     */
    private static final java.util.Map<Class<?>, Boolean> Y_ONLY = new java.util.concurrent.ConcurrentHashMap<>();

    private static boolean yOnlyPicker(Aquifer.FluidPicker picker) {
        return Y_ONLY.computeIfAbsent(picker.getClass(), c -> {
            boolean ok;
            try {
                ok = c.isSynthetic() && c.getNestHost() == net.minecraft.world.level.levelgen.NoiseBasedChunkGenerator.class
                        && !"false".equals(System.getProperty("rustgpuaccel.aquiferLavaCache"));
            } catch (Throwable t) {
                ok = false;
            }
            LOGGER.info("[RustGPU] Aquifer global fluid picker {}: {}", c.getName(),
                    ok ? "vanilla, cached per y" : "not recognised, asked per block");
            return ok;
        });
    }

    private final int minX, minY, minZ, maxX, maxY, maxZ;

    private byte[] lavaY;
    private int lavaMinY;

    /** Per-chunk tables: cell offset of each rank. */
    private final int[] rankDelta = new int[12];

    // ---- decision -----------------------------------------------------------------------------

    /**
     * The checks before the search. Returns true when the block is decided (result/flag set):
     * positive density (no aquifer) or the global fluid picker gives lava.
     */
    public boolean early(int x, int y, int z, double density) {
        if (density > 0.0) {
            this.flag = false;
            this.result = null;
            return true;
        }
        if (this.globalLava(x, y, z)) {
            this.flag = false;
            this.result = LAVA;
            return true;
        }
        return false;
    }

    /** Decision for a block that passed {@link #early}, searched on the CPU. */
    public void decideAfterEarly(int x, int y, int z, double density) {
        this.searchCpu(x, y, z);
        this.finish(x, y, z, density);
    }

    /** Decision for a block that passed {@link #early} and whose search came from the GPU. */
    public void decideSearched(int x, int y, int z, double density, int w0, int w1) {
        if (w0 == -1) {
            this.searchCpu(x, y, z); // a cell was outside the table: cannot happen, but stay exact
        } else {
            this.p1 = unpack(w0 & 0x7FFF);
            this.p2 = unpack(w0 >>> 15);
            this.p3 = unpack(w1 & 0x7FFF);
            this.p4 = unpack(w1 >>> 15);
        }
        this.finish(x, y, z, density);
    }

    private static int unpack(int c) {
        if (c == 0x7FFF) return NONE;
        int rank = c & 15;
        return (c >>> 4) << 20 | rank << 16 | rank;
    }

    private void insert(int v) {
        if (v <= this.p3) {
            int t1 = Math.max(this.p1, v);
            this.p1 = Math.min(this.p1, v);
            int t2 = Math.max(this.p2, t1);
            this.p2 = Math.min(this.p2, t1);
            int t3 = Math.max(this.p3, t2);
            this.p3 = Math.min(this.p3, t2);
            this.p4 = Math.min(this.p4, t3);
        }
    }

    private void candidate(int c, int rank, int x, int y, int z) {
        int dx = this.locX[c] - x;
        int dy = this.locY[c] - y;
        int dz = this.locZ[c] - z;
        this.insert((dx * dx + dy * dy + dz * dz) << 20 | rank << 16 | rank);
    }

    /** Same as aquifer.wgsl. */
    private void searchCpu(int x, int y, int z) {
        int l = (x - 5) >> 4;
        int m = Math.floorDiv(y + 1, 12);
        int n = (z - 5) >> 4;
        this.p1 = this.p2 = this.p3 = this.p4 = NONE;
        if (C2ME_MODE) {
            int counter = 12;
            for (int yo = -1; yo <= 1; yo++) {
                for (int zo = 0; zo <= 1; zo++) {
                    this.candidate(this.cell(l, m + yo, n + zo), counter - 1, x, y, z);
                    this.candidate(this.cell(l + 1, m + yo, n + zo), counter - 2, x, y, z);
                    counter -= 2;
                }
            }
        } else {
            int k = 0;
            for (int xo = 0; xo <= 1; xo++) {
                for (int yo = -1; yo <= 1; yo++) {
                    for (int zo = 0; zo <= 1; zo++) {
                        this.candidate(this.cell(l + xo, m + yo, n + zo), 11 - k, x, y, z);
                        k++;
                    }
                }
            }
        }
    }

    /** Cell of a candidate rank around (x, y, z), in the iteration order of the active variant. */
    private int cellOfRank(int rank, int x, int y, int z) {
        int k = 11 - rank;
        int l = (x - 5) >> 4;
        int m = Math.floorDiv(y + 1, 12);
        int n = (z - 5) >> 4;
        int xo, yo, zo;
        if (C2ME_MODE) {
            xo = k & 1;
            zo = (k >> 1) & 1;
            yo = (k >> 2) - 1;
        } else {
            xo = k / 6;
            yo = (k % 6) / 2 - 1;
            zo = k & 1;
        }
        return this.cell(l + xo, m + yo, n + zo);
    }

    private void finish(int x, int y, int z, double density) {
        this.bx = x;
        this.by = y;
        this.bz = z;
        this.barrierKnown = false;
        // every cell around the block has its location already (searchCpu / prepareCells)
        int base = this.index((x - 5) >> 4, Math.floorDiv(y + 1, 12), (z - 5) >> 4);
        int cA = base + this.rankDelta[(this.p1 >> 16) & 15];
        int cB = base + this.rankDelta[(this.p2 >> 16) & 15];
        int cC = base + this.rankDelta[(this.p3 >> 16) & 15];
        int d1 = this.p1 >> 20, d2 = this.p2 >> 20, d3 = this.p3 >> 20;
        if (C2ME_MODE) {
            this.finishC2me(x, y, z, density, cA, cB, cC, d1, d2, d3);
        } else {
            this.finishVanilla(x, y, z, density, cA, cB, cC, d1, d2, d3);
        }
    }

    /** Vanilla 1.21.1 computeSubstance after the search. */
    private void finishVanilla(int x, int y, int z, double density, int cA, int cB, int cC, int o, int p, int q) {
        Aquifer.FluidStatus a = this.status(cA);
        double sim12 = similarity(o, p);
        BlockState stateA = a.at(y);
        if (sim12 <= 0.0) {
            this.flag = sim12 >= FLOWING_UPDATE_SIMILARITY;
            this.result = stateA;
            return;
        }
        if (this.at(cA, y) == 1 && this.globalLava(x, y - 1, z)) {
            this.flag = true;
            this.result = stateA;
            return;
        }
        this.status(cB);
        if (density + sim12 * this.pressure(y, cA, cB) > 0.0) {
            this.flag = false;
            this.result = null;
            return;
        }
        this.status(cC);
        double sim13 = similarity(o, q);
        if (sim13 > 0.0 && density + sim12 * sim13 * this.pressure(y, cA, cC) > 0.0) {
            this.flag = false;
            this.result = null;
            return;
        }
        double sim23 = similarity(p, q);
        if (sim23 > 0.0 && density + sim12 * sim23 * this.pressure(y, cB, cC) > 0.0) {
            this.flag = false;
            this.result = null;
            return;
        }
        this.flag = true;
        this.result = stateA;
    }

    /** C2ME's computeSubstance (applyPost / getFinalBlockState) after the search. */
    private void finishC2me(int x, int y, int z, double density, int cA, int cB, int cC, int d1, int d2, int d3) {
        Aquifer.FluidStatus a = this.status(cA);
        double sim12 = similarity(d1, d2);
        BlockState stateA = a.at(y);
        if (sim12 <= 0.0) {
            this.flag = sim12 >= FLOWING_UPDATE_SIMILARITY && !a.equals(this.status(cB));
            this.result = stateA;
            return;
        }
        if (this.at(cA, y) == 1 && this.globalLava(x, y - 1, z)) {
            this.flag = true;
            this.result = stateA;
            return;
        }
        Aquifer.FluidStatus b = this.status(cB);
        if (density + sim12 * this.pressure(y, cA, cB) > 0.0) {
            this.flag = false;
            this.result = null;
            return;
        }
        Aquifer.FluidStatus c = this.status(cC);
        double simAC = similarity(d1, d3);
        if (simAC > 0.0 && density + sim12 * simAC * this.pressure(y, cA, cC) > 0.0) {
            this.flag = false;
            this.result = null;
            return;
        }
        double simBC = similarity(d2, d3);
        if (simBC > 0.0 && density + sim12 * simBC * this.pressure(y, cB, cC) > 0.0) {
            this.flag = false;
            this.result = null;
            return;
        }
        boolean f18 = !a.equals(b);
        boolean f19 = simBC >= FLOWING_UPDATE_SIMILARITY && !b.equals(c);
        boolean f20 = simAC >= FLOWING_UPDATE_SIMILARITY && !a.equals(c);
        if (f18 || f19 || f20) {
            this.flag = true;
        } else {
            this.flag = simAC >= FLOWING_UPDATE_SIMILARITY
                    && similarity(d1, this.p4 >> 20) >= FLOWING_UPDATE_SIMILARITY
                    && this.p4 != NONE
                    && !a.equals(this.status(this.cellOfRank(this.p4 & 0xFFFF, x, y, z)));
        }
        this.result = stateA;
    }

    /** calculatePressure (statuses of a and b already loaded); the barrier noise is computed lazily. */
    private double pressure(int y, int a, int b) {
        int sa = this.at(a, y);
        int sb = this.at(b, y);
        if ((sa == 2 && sb == 1) || (sa == 1 && sb == 2)) return 2.0;
        int la = this.level[a];
        int lb = this.level[b];
        int i = Math.abs(la - lb);
        if (i == 0) return 0.0;
        double d = 0.5 * (double) (la + lb);
        double e = (double) y + 0.5 - d;
        double f = (double) i / 2.0;
        double o = f - Math.abs(e);
        double q;
        if (e > 0.0) {
            double r = 0.0 + o;
            q = r > 0.0 ? r / 1.5 : r / 2.5;
        } else {
            double r = 3.0 + o;
            q = r > 0.0 ? r / 3.0 : r / 10.0;
        }
        double s;
        if (q < -2.0 || q > 2.0) {
            s = 0.0;
        } else {
            if (!this.barrierKnown) {
                this.barrier = this.barrierNoise.compute(new DensityFunction.SinglePointContext(this.bx, this.by, this.bz));
                this.barrierKnown = true;
                BARRIERS.incrementAndGet();
            }
            s = this.barrier;
        }
        return 2.0 * (s + q);
    }

    // ---- GPU search ---------------------------------------------------------------------------

    private static final java.util.concurrent.ExecutorService SEARCH_POOL = java.util.concurrent.Executors.newFixedThreadPool(
            Math.max(2, Integer.getInteger("rustgpuaccel.aquiferThreads", 16)), r -> {
                Thread t = new Thread(r, "RustGPU-aquifer");
                t.setDaemon(true);
                return t;
            });

    /**
     * Starts the GPU search on helper threads for every block of the layout at origin (ox, oy, oz).
     * The future's value says whether out[] holds GPU results; false: decide with the CPU search.
     */
    public java.util.concurrent.CompletableFuture<Boolean> searchGpuAsync(ChunkLayout layout, int ox, int oy, int oz, int[] out) {
        int n = layout.total;
        if (!GPU_SEARCH || n == 0 || !NativeGpuBridge.isReady()) return java.util.concurrent.CompletableFuture.completedFuture(false);
        if ((2 + this.sx * this.sy * this.sz) * 16 > NativeGpuBridge.MAX_ROUTER_DATA * 8) {
            return java.util.concurrent.CompletableFuture.completedFuture(false);
        }
        this.prepareCells();
        // One task per batch, all in flight at once: when the GPU is shared (a game client
        // rendering on it) every dispatch waits behind its frames, and doing the batches one
        // after another multiplied that wait by the batch count. The submitter also merges
        // concurrent batches into fewer GPU submits.
        long start = System.nanoTime();
        boolean check = CHECKED_CHUNKS.get() < CHECK_CHUNKS;
        int batch = NativeGpuBridge.MAX_BATCH_ELEMENTS;
        int tasks = (n + batch - 1) / batch;
        @SuppressWarnings("unchecked")
        java.util.concurrent.CompletableFuture<Boolean>[] parts = new java.util.concurrent.CompletableFuture[tasks];
        try {
            for (int t = 0; t < tasks; t++) {
                int off = t * batch;
                int len = Math.min(batch, n - off);
                parts[t] = java.util.concurrent.CompletableFuture.supplyAsync(() -> {
                    try {
                        return this.searchGpuRange(layout, ox, oy, oz, off, len, out, check);
                    } catch (Throwable e) {
                        LOGGER.warn("[RustGPU] Aquifer GPU search failed", e);
                        return false;
                    }
                }, SEARCH_POOL);
            }
        } catch (java.util.concurrent.RejectedExecutionException e) {
            return java.util.concurrent.CompletableFuture.completedFuture(false);
        }
        return java.util.concurrent.CompletableFuture.allOf(parts).thenApply(v -> {
            for (java.util.concurrent.CompletableFuture<Boolean> f : parts) {
                if (!f.join()) return false;
            }
            GPU_BLOCKS.addAndGet(n);
            GPU_NANOS.addAndGet(System.nanoTime() - start);
            if (check) CHECKED_CHUNKS.incrementAndGet();
            return true;
        });
    }

    /** Location of every cell in the table (the GPU needs them all). */
    private void prepareCells() {
        for (int gy = 0; gy < this.sy; gy++) {
            for (int gz = 0; gz < this.sz; gz++) {
                for (int gx = 0; gx < this.sx; gx++) {
                    int i = (gy * this.sz + gz) * this.sx + gx;
                    if (!this.cellDone[i]) this.location(i, this.gx0 + gx, this.gy0 + gy, this.gz0 + gz);
                }
            }
        }
    }

    /** GPU search for blocks [off, off + len) (at most one batch), on the calling thread. */
    private boolean searchGpuRange(ChunkLayout layout, int ox, int oy, int oz, int off, int len, int[] out, boolean check) {
        int[] xs = layout.rx, ys = layout.ry, zs = layout.rz;
        int cellCount = this.sx * this.sy * this.sz;
        int vecs = 2 + cellCount;
        NativeGpuBridge.Frame frame = NativeGpuBridge.enterFrame();
        if (frame == null) return false;
        try {
            ByteBuffer cellBuf = frame.coords(vecs * 16);
            IntBuffer c = cellBuf.asIntBuffer();
            c.put(0, this.gx0).put(1, this.gy0).put(2, this.gz0).put(3, C2ME_MODE ? 1 : 0);
            c.put(4, this.sx).put(5, this.sy).put(6, this.sz).put(7, cellCount);
            for (int i = 0; i < cellCount; i++) {
                int j = 8 + i * 4;
                c.put(j, this.locX[i]).put(j + 1, this.locY[i]).put(j + 2, this.locZ[i]).put(j + 3, 0);
            }
            ByteBuffer outBuf = frame.out(len * 8);
            if (NativeGpuBridge.aquiferLayoutAvailable()) {
                // No points buffer: the kernel derives each block from its layout index.
                int geometry = layout.cellW | layout.cellH << 8 | layout.cellCountY << 16;
                if (!NativeGpuBridge.dispatchAquiferLayout(cellBuf, vecs, ox, oy, oz, geometry, off, len, outBuf)) return false;
            } else {
                ByteBuffer ptBuf = frame.points(len * 16);
                IntBuffer p = ptBuf.asIntBuffer();
                for (int i = 0; i < len; i++) {
                    int j = i * 4;
                    p.put(j, ox + xs[off + i]).put(j + 1, oy + ys[off + i]).put(j + 2, oz + zs[off + i]).put(j + 3, 0);
                }
                if (!NativeGpuBridge.dispatchAquiferNearest(ptBuf, len, cellBuf, vecs, outBuf)) return false;
            }
            outBuf.asIntBuffer().get(0, out, off * 2, len * 2);
            GPU_BATCHES.incrementAndGet();
            if (check) this.checkSearch(xs, ys, zs, ox, oy, oz, off, len, out);
            return true;
        } finally {
            NativeGpuBridge.exitFrame();
        }
    }

    // ---- checks -------------------------------------------------------------------------------

    /** The first chunks: every GPU search result compared with the CPU search. */
    private static final int CHECK_CHUNKS = Integer.getInteger("rustgpuaccel.aquiferCheckChunks", 64);
    private static final AtomicLong CHECKED_CHUNKS = new AtomicLong();
    private static final AtomicLong CHECK_BLOCKS = new AtomicLong();
    private static final AtomicLong CHECK_DIFF = new AtomicLong();

    private void checkSearch(int[] xs, int[] ys, int[] zs, int ox, int oy, int oz, int off, int len, int[] out) {
        // own instance: batches are checked in parallel, and this one may be deciding blocks
        FastAquifer c = new FastAquifer(this.aquifer, this.minX, this.minY, this.minZ, this.maxX, this.maxY, this.maxZ);
        for (int i = off; i < off + len; i++) {
            c.searchCpu(ox + xs[i], oy + ys[i], oz + zs[i]);
            int g1 = out[2 * i], g2 = out[2 * i + 1];
            int c1 = compact(c.p1) | compact(c.p2) << 15;
            int c2 = compact(c.p3) | compact(c.p4) << 15;
            CHECK_BLOCKS.incrementAndGet();
            if (g1 != c1 || g2 != c2) {
                if (CHECK_DIFF.incrementAndGet() <= 5) {
                    LOGGER.warn("[RustGPU] Aquifer GPU search differs at {} {} {}: gpu {} {} cpu {} {} ({})",
                            ox + xs[i], oy + ys[i], oz + zs[i], decode(g1), decode(g2), decode(c1), decode(c2), this.cellInfo());
                }
            }
        }
    }

    private static int compact(int p) {
        return p == NONE ? 0x7FFF : (p >> 20) << 4 | (p >> 16) & 15;
    }

    private static String decode(int w) {
        if (w == -1) return "[bad]";
        int a = w & 0x7FFF, b = w >>> 15;
        return "[d" + (a >> 4) + " r" + (a & 15) + ", d" + (b >> 4) + " r" + (b & 15) + "]";
    }

    private String cellInfo() {
        return "grid " + this.gx0 + "," + this.gy0 + "," + this.gz0 + " size " + this.sx + "x" + this.sy + "x" + this.sz;
    }

    private static String describeP(int p) {
        return p == NONE ? "none" : "d" + (p >> 20) + "/r" + ((p >> 16) & 15) + "/i" + (p & 0xFFFF);
    }

    /**
     * Mismatch diagnosis: our decision for one block (CPU search) next to the real aquifer's, and,
     * with C2ME, the four cells C2ME picked (read back from its packed fields).
     */
    public static void diagnose(Aquifer real, int x, int y, int z, double density, int minX, int minY, int minZ, int maxX, int maxY, int maxZ) {
        try {
            FastAquifer f = create(real, minX, minY, minZ, maxX, maxY, maxZ);
            if (f == null) return;
            StringBuilder sb = new StringBuilder();
            sb.append(String.format("[RustGPU] Aquifer diagnosis at %d %d %d, density %s: ", x, y, z, density));
            if (f.early(x, y, z, density)) {
                sb.append("ours early -> ").append(f.result).append("/").append(f.flag);
            } else {
                f.searchCpu(x, y, z);
                int q1 = f.p1, q2 = f.p2, q3 = f.p3, q4 = f.p4;
                f.finish(x, y, z, density);
                sb.append("ours ").append(describeP(q1)).append(' ').append(describeP(q2)).append(' ')
                        .append(describeP(q3)).append(' ').append(describeP(q4))
                        .append(" -> ").append(f.result).append("/").append(f.flag)
                        .append(f.barrierKnown ? " barrier " + f.barrier : " no barrier");
                for (int p : new int[]{q1, q2, q3}) {
                    int c = f.cellOfRank(p & 0xFFFF, x, y, z);
                    f.status(c);
                    sb.append(String.format(" | cell %d,%d,%d level %d type %d", f.locX[c], f.locY[c], f.locZ[c], f.level[c], f.type[c]));
                }
            }
            BlockState rs = real.computeSubstance(new DensityFunction.SinglePointContext(x, y, z), density);
            sb.append(" || real -> ").append(rs).append("/").append(real.shouldScheduleFluidUpdate());
            for (String name : new String[]{"c2me$packed1", "c2me$packed2", "c2me$packed3", "c2me$packed4"}) {
                for (java.lang.reflect.Field fl : Aquifer.NoiseBasedAquifer.class.getDeclaredFields()) {
                    if (fl.getName().contains(name)) {
                        fl.setAccessible(true);
                        sb.append(' ').append(name.substring(5)).append('=').append(describeP(fl.getInt(real)));
                    }
                }
            }
            LOGGER.warn(sb.toString());
        } catch (Throwable t) {
            LOGGER.warn("[RustGPU] Aquifer diagnosis failed", t);
        }
    }

    // ---- statistics ---------------------------------------------------------------------------

    public static void record(long wait, long logic, int candidates) {
        SEARCH_NANOS.addAndGet(wait);
        LOGIC_NANOS.addAndGet(logic);
        CANDIDATES.addAndGet(candidates);
        CHUNKS.incrementAndGet();
    }

    public static String describe() {
        double c = Math.max(1, CHUNKS.get());
        return String.format("aquifer per chunk: GPU search %.2f ms, waited after pass 1 %.2f ms, decisions %.2f ms | %.0f candidate blocks, GPU %.0f (%.1f batches), barrier evals %.1f, cells %.1f | GPU search check: %d blocks, %d differ",
                GPU_NANOS.get() / 1e6 / c, SEARCH_NANOS.get() / 1e6 / c, LOGIC_NANOS.get() / 1e6 / c,
                CANDIDATES.get() / c, GPU_BLOCKS.get() / c, GPU_BATCHES.get() / c, BARRIERS.get() / c, CELLS.get() / c,
                CHECK_BLOCKS.get(), CHECK_DIFF.get());
    }
}
