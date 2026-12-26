package com.gotjisan.rustgpuaccel.nativebridge;

import com.gotjisan.rustgpuaccel.mixin.FluidStatusAccessor;
import com.gotjisan.rustgpuaccel.mixin.NoiseBasedAquiferAccessor;
import net.minecraft.core.BlockPos;
import net.minecraft.util.RandomSource;
import net.minecraft.world.level.block.Blocks;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.levelgen.Aquifer;
import net.minecraft.world.level.levelgen.DensityFunction;
import net.minecraft.world.level.levelgen.NoiseBasedChunkGenerator;
import net.minecraft.world.level.levelgen.PositionalRandomFactory;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicLong;

/**
 * The aquifer of one chunk for the two-pass fill: connects {@link AquiferField} (all the rules) to
 * the game's own aquifer, which still computes the fluid of every cell and the barrier noise.
 *
 * The game's rules differ slightly when C2ME's aquifer optimisation is installed (which cell wins
 * a tie, and when a fluid block needs an update). The variant that is active is followed, so that
 * adding this mod never changes a world.
 */
public final class FastAquifer extends AquiferField {
    private static final Logger LOGGER = LoggerFactory.getLogger("rust_gpu_accel");

    public static final boolean ENABLED = !"false".equals(System.getProperty("rustgpuaccel.fastAquifer"));

    private static final BlockState AIR_STATE = Blocks.AIR.defaultBlockState();
    private static final BlockState LAVA_STATE = Blocks.LAVA.defaultBlockState();

    private static final boolean C2ME_RULES = c2meRules();

    private static final AtomicLong CHUNKS = new AtomicLong();
    private static final AtomicLong WAIT_NANOS = new AtomicLong();
    private static final AtomicLong DECIDE_NANOS = new AtomicLong();
    private static final AtomicLong LOAD_NANOS = new AtomicLong();
    private static final AtomicLong BEARD_NANOS = new AtomicLong();
    private static final AtomicLong VEIN_NANOS = new AtomicLong();
    private static final AtomicLong ORES = new AtomicLong();
    private static final AtomicLong OPEN_BLOCKS = new AtomicLong();
    private static final AtomicLong SEARCHED = new AtomicLong();
    private static final AtomicLong BARRIERS = new AtomicLong();
    private static final AtomicLong CELLS = new AtomicLong();

    private final NoiseBasedAquiferAccessor aquifer;
    private final PositionalRandomFactory random;
    private final Aquifer.FluidPicker worldFluid;
    private final DensityFunction barrierFunction;
    private final Aquifer.FluidStatus[] status;
    /** Distinct fluid statuses seen in this chunk; a cell's id is its status's position here. */
    private Aquifer.FluidStatus[] distinct = new Aquifer.FluidStatus[16];
    private int distinctCount;
    private long loadNanos;

    /** Per y: 1 = lava is the default fluid there, 2 = it is not, 0 = not asked yet. Null: ask per block. */
    private final byte[] lavaByY;
    private final int lavaBase;

    private FastAquifer(NoiseBasedAquiferAccessor aquifer, int minX, int minY, int minZ, int maxX, int maxY, int maxZ) {
        super(C2ME_RULES, minX, minY, minZ, maxX, maxY, maxZ);
        this.aquifer = aquifer;
        this.random = aquifer.rustgpu$positionalRandomFactory();
        this.worldFluid = aquifer.rustgpu$globalFluidPicker();
        this.barrierFunction = aquifer.rustgpu$barrierNoise();
        this.status = new Aquifer.FluidStatus[this.level.length];
        this.lavaBase = minY - 1;
        this.lavaByY = dependsOnlyOnY(this.worldFluid) ? new byte[maxY - minY + 2] : null;
    }

    /** Null when this chunk does not use the noise-based aquifer. */
    public static FastAquifer create(Aquifer aquifer, int minX, int minY, int minZ, int maxX, int maxY, int maxZ) {
        if (!ENABLED || !(aquifer instanceof NoiseBasedAquiferAccessor acc)) return null;
        return new FastAquifer(acc, minX, minY, minZ, maxX, maxY, maxZ);
    }

    /** The block at (x, y, z) for a terrain density; null = solid. {@link #flows} says if it needs a fluid update. */
    public BlockState resolve(int x, int y, int z, double density) {
        return switch (this.decide(x, y, z, density)) {
            case SOLID -> null;
            case AIR -> AIR_STATE;
            case LAVA -> LAVA_STATE;
            default -> this.status[this.cell].at(y);
        };
    }

    // ---- AquiferField ---------------------------------------------------------------------------

    @Override
    protected void place(int i, int gx, int gy, int gz) {
        RandomSource r = this.random.at(gx, gy, gz);
        this.cx[i] = gx * 16 + r.nextInt(10);
        this.cy[i] = gy * 12 + r.nextInt(9);
        this.cz[i] = gz * 16 + r.nextInt(10);
    }

    @Override
    protected void load(int i) {
        long t0 = WorldgenProfiler.ENABLED ? System.nanoTime() : 0L;
        Aquifer.FluidStatus s = this.aquifer.rustgpu$getAquiferStatus(BlockPos.asLong(this.cx[i], this.cy[i], this.cz[i]));
        if (WorldgenProfiler.ENABLED) this.loadNanos += System.nanoTime() - t0;
        FluidStatusAccessor values = (FluidStatusAccessor) (Object) s;
        BlockState fluid = values.rustgpu$fluidType();
        this.status[i] = s;
        this.level[i] = values.rustgpu$fluidLevel();
        this.kind[i] = fluid.is(Blocks.WATER) ? WATER_KIND : fluid.is(Blocks.LAVA) ? LAVA_KIND : 0;
        this.id[i] = this.idOf(s);
    }

    private int idOf(Aquifer.FluidStatus s) {
        for (int k = 0; k < this.distinctCount; k++) {
            if (s.equals(this.distinct[k])) return k;
        }
        if (this.distinctCount == this.distinct.length) {
            this.distinct = java.util.Arrays.copyOf(this.distinct, 2 * this.distinctCount);
        }
        this.distinct[this.distinctCount] = s;
        return this.distinctCount++;
    }

    @Override
    protected boolean lavaAt(int x, int y, int z) {
        if (this.lavaByY == null) return this.asksForLava(x, y, z);
        byte known = this.lavaByY[y - this.lavaBase];
        if (known == 0) {
            known = this.asksForLava(x, y, z) ? (byte) 1 : (byte) 2;
            this.lavaByY[y - this.lavaBase] = known;
        }
        return known == 1;
    }

    private boolean asksForLava(int x, int y, int z) {
        return this.worldFluid.computeFluid(x, y, z).at(y).is(Blocks.LAVA);
    }

    @Override
    protected double barrierNoise(int x, int y, int z) {
        return this.barrierFunction.compute(new DensityFunction.SinglePointContext(x, y, z));
    }

    // ---- which rules, which fluid picker ----------------------------------------------------------

    /** C2ME's aquifer optimisation adds its own fields to the aquifer class. */
    private static boolean c2meRules() {
        boolean found = false;
        try {
            for (java.lang.reflect.Field f : Aquifer.NoiseBasedAquifer.class.getDeclaredFields()) {
                found |= f.getName().contains("c2me$packed");
            }
            for (java.lang.reflect.Method m : Aquifer.NoiseBasedAquifer.class.getDeclaredMethods()) {
                found |= m.getName().contains("refreshDistPosIdx");
            }
        } catch (Throwable t) {
            LOGGER.warn("[RustGPU] Aquifer: could not inspect the aquifer class", t);
        }
        LOGGER.info("[RustGPU] Aquifer rules: {}", found ? "C2ME (its aquifer optimisation is installed)" : "vanilla");
        return found;
    }

    private static final Map<Class<?>, Boolean> BY_Y = new ConcurrentHashMap<>();

    /**
     * The chunk generator's own fluid picker looks at nothing but y, so its answers can be kept per
     * y. It is a lambda of NoiseBasedChunkGenerator; any other picker is asked for every block.
     */
    private static boolean dependsOnlyOnY(Aquifer.FluidPicker picker) {
        return BY_Y.computeIfAbsent(picker.getClass(), c -> {
            boolean known = false;
            try {
                known = c.isSynthetic() && c.getNestHost() == NoiseBasedChunkGenerator.class;
            } catch (Throwable ignored) {
                // treated as unknown
            }
            LOGGER.info("[RustGPU] Aquifer default fluid: {}", known ? "vanilla (kept per y)" : c.getName() + " (asked per block)");
            return known;
        });
    }

    // ---- messages -----------------------------------------------------------------------------------

    /** After a mismatch: our answer for the block next to the game's. */
    public static void diagnose(Aquifer real, int x, int y, int z, double density, int minX, int minY, int minZ, int maxX, int maxY, int maxZ) {
        try {
            FastAquifer f = create(real, minX, minY, minZ, maxX, maxY, maxZ);
            if (f == null) return;
            BlockState ours = f.resolve(x, y, z, density);
            boolean flows = f.flows;
            BlockState game = real.computeSubstance(new DensityFunction.SinglePointContext(x, y, z), density);
            LOGGER.warn("[RustGPU] Aquifer at {} {} {}, density {}: ours {} (update {}), game {} (update {}); searched {}, barrier used {}, last cell level {} kind {}",
                    x, y, z, density, ours, flows, game, real.shouldScheduleFluidUpdate(), f.searched, f.barriers,
                    f.level[f.cell], f.kind[f.cell]);
        } catch (Throwable t) {
            LOGGER.warn("[RustGPU] Aquifer diagnosis failed", t);
        }
    }

    /** One chunk done: time per part, blocks that were not solid, solid blocks given to the vein rule. */
    public void record(long waited, long beard, long deciding, long veins, int open, int ores) {
        BEARD_NANOS.addAndGet(beard);
        VEIN_NANOS.addAndGet(veins);
        ORES.addAndGet(ores);
        CHUNKS.incrementAndGet();
        WAIT_NANOS.addAndGet(waited);
        DECIDE_NANOS.addAndGet(deciding);
        OPEN_BLOCKS.addAndGet(open);
        SEARCHED.addAndGet(this.searched);
        BARRIERS.addAndGet(this.barriers);
        CELLS.addAndGet(this.cellsLoaded);
        LOAD_NANOS.addAndGet(this.loadNanos);
    }

    public static String describe() {
        double c = Math.max(1, CHUNKS.get());
        return String.format("per chunk: waited for GPU densities %.2f ms, structures %.2f ms, aquifer %.2f ms (of which cell fluids %.2f), ore veins %.2f ms (%.0f blocks) | %.0f open blocks, of which %.0f needed the aquifer search, %.1f barrier noise, %.0f cell fluids",
                WAIT_NANOS.get() / 1e6 / c, BEARD_NANOS.get() / 1e6 / c, DECIDE_NANOS.get() / 1e6 / c, LOAD_NANOS.get() / 1e6 / c,
                VEIN_NANOS.get() / 1e6 / c, ORES.get() / c, OPEN_BLOCKS.get() / c, SEARCHED.get() / c,
                BARRIERS.get() / c, CELLS.get() / c);
    }
}
