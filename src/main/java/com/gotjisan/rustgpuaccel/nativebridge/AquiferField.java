package com.gotjisan.rustgpuaccel.nativebridge;

/**
 * Decides, for the non-solid blocks of one chunk, whether the noise-based aquifer leaves air, a
 * fluid, or a stone barrier. No Minecraft types: the subclass supplies cell positions, their
 * fluids and the barrier noise, which also makes this class testable on its own.
 *
 * The world is divided into 16 x 12 x 16 cells with one centre each. A block's result depends on
 * the nearest centres among the 2 x 3 x 2 cells around it. All blocks that look at the same twelve
 * cells form a "cube", and most cubes need no search at all:
 *
 *   Air. Two cells only push a block towards stone (positive pressure) when their fluid levels
 *   differ and the block is less than five blocks above the higher one. So with density <= 0,
 *   every block at or above (highest level + 5) is air; and if all twelve levels are equal, every
 *   block at or above that level is. That covers the whole sky and most dry caves.
 *
 *   Still fluid (FOUR_CELLS rule only). If all twelve cells share one fluid status, a block below
 *   its level is that fluid and never needs a fluid update.
 *
 * Only blocks near a fluid surface or between different cells reach the nearest-centre search.
 */
public abstract class AquiferField {
    public static final int SOLID = 0;
    public static final int AIR = 1;
    public static final int LAVA = 2;
    /** The fluid of cell {@link #cell} at the block's height. */
    public static final int CELL = 3;

    public static final int WATER_KIND = 1;
    public static final int LAVA_KIND = 2;

    private static final int NONE = Integer.MAX_VALUE;
    /** Squared-distance gaps: closer than BLEND, two cells interact; up to FLOW, fluid can flow. */
    private static final int BLEND = 25;
    private static final int FLOW = 44;
    /** Blocks decided one by one in a cube before its twelve fluids are all loaded for the shortcuts. */
    private static final int SUMMARISE_AFTER = 16;

    /** false: vanilla's flow rule (three cells); true: the four-cell rule used when C2ME is installed. */
    private final boolean fourCells;
    private final int minY;
    private final int gx0, gy0, gz0, sx, sy, sz;
    private final int[] band; // y - minY -> cell row of the block

    // cells
    private final boolean[] placed, loaded;
    protected final int[] cx, cy, cz;
    /** Fluid level, kind (WATER_KIND, LAVA_KIND, 0 = other) and identity (equal ids = equal status). */
    protected final int[] level, kind, id;

    // cubes, indexed by the cell at relative (0, 0, 0)
    private final int[] airFrom;
    private final int[] stillBelow;
    private final byte[] visits;

    /** The twelve cells in the order the rule visits them, relative to the cube's index. */
    private final int[] visit = new int[12];

    /** Results besides the return value of {@link #decide}. */
    public int cell;
    public boolean flows;

    private int blockX, blockY, blockZ;
    private double barrier;
    private boolean barrierKnown;

    public int searched, barriers, cellsLoaded;

    protected AquiferField(boolean fourCells, int minX, int minY, int minZ, int maxX, int maxY, int maxZ) {
        this.fourCells = fourCells;
        this.minY = minY;
        this.gx0 = (minX - 5) >> 4;
        this.gz0 = (minZ - 5) >> 4;
        this.gy0 = Math.floorDiv(minY + 1, 12) - 1;
        this.sx = ((maxX - 5) >> 4) + 2 - this.gx0;
        this.sz = ((maxZ - 5) >> 4) + 2 - this.gz0;
        this.sy = Math.floorDiv(maxY + 1, 12) + 2 - this.gy0;
        this.band = new int[maxY - minY + 1];
        for (int i = 0; i < this.band.length; i++) {
            this.band[i] = (Math.floorDiv(minY + i + 1, 12) - this.gy0) * this.sz * this.sx;
        }
        int n = this.sx * this.sy * this.sz;
        this.placed = new boolean[n];
        this.loaded = new boolean[n];
        this.cx = new int[n];
        this.cy = new int[n];
        this.cz = new int[n];
        this.level = new int[n];
        this.kind = new int[n];
        this.id = new int[n];
        this.airFrom = new int[n];
        this.stillBelow = new int[n];
        this.visits = new byte[n];
        java.util.Arrays.fill(this.airFrom, NONE);
        java.util.Arrays.fill(this.stillBelow, Integer.MIN_VALUE);
        int layer = this.sx * this.sz;
        int v = 0;
        if (fourCells) {
            for (int dy = -1; dy <= 1; dy++)
                for (int dz = 0; dz <= 1; dz++)
                    for (int dx = 0; dx <= 1; dx++) this.visit[v++] = dy * layer + dz * this.sx + dx;
        } else {
            for (int dx = 0; dx <= 1; dx++)
                for (int dy = -1; dy <= 1; dy++)
                    for (int dz = 0; dz <= 1; dz++) this.visit[v++] = dy * layer + dz * this.sx + dx;
        }
    }

    /** Sets cx/cy/cz[i] for the cell at grid position (gx, gy, gz). */
    protected abstract void place(int i, int gx, int gy, int gz);

    /** Sets level/kind/id[i]; the cell has been placed. */
    protected abstract void load(int i);

    /** Whether the world's default fluid at this block is lava. */
    protected abstract boolean lavaAt(int x, int y, int z);

    protected abstract double barrierNoise(int x, int y, int z);

    /** What is at (x, y, z) when the terrain density there is {@code density}; also sets cell and flows. */
    public final int decide(int x, int y, int z, double density) {
        if (density > 0.0) {
            this.flows = false;
            return SOLID;
        }
        int cube = this.band[y - this.minY] + (((z - 5) >> 4) - this.gz0) * this.sx + ((x - 5) >> 4) - this.gx0;
        if (this.lavaAt(x, y, z)) {
            this.flows = false;
            return LAVA;
        }
        if (this.visits[cube] < SUMMARISE_AFTER && ++this.visits[cube] == SUMMARISE_AFTER) this.summarise(cube);
        if (y >= this.airFrom[cube]) {
            this.flows = false;
            return AIR;
        }
        if (y < this.stillBelow[cube] && !(this.kind[cube] == WATER_KIND && this.lavaAt(x, y - 1, z))) {
            this.cell = cube;
            this.flows = false;
            return CELL;
        }
        return this.search(cube, x, y, z, density);
    }

    private void summarise(int cube) {
        int high = Integer.MIN_VALUE, low = Integer.MAX_VALUE;
        int first = this.fluid(cube);
        boolean same = true;
        for (int d : this.visit) {
            int c = this.fluid(cube + d);
            high = Math.max(high, this.level[c]);
            low = Math.min(low, this.level[c]);
            same &= this.id[c] == this.id[first];
        }
        this.airFrom[cube] = high == low ? high : high + 5;
        if (same && this.fourCells) this.stillBelow[cube] = high;
    }

    private void placeAt(int i) {
        int layer = this.sx * this.sz;
        int inLayer = i % layer;
        this.place(i, this.gx0 + inLayer % this.sx, this.gy0 + i / layer, this.gz0 + inLayer / this.sx);
        this.placed[i] = true;
    }

    /** Makes sure the cell's fluid is known; returns the cell. */
    private int fluid(int i) {
        if (!this.loaded[i]) {
            if (!this.placed[i]) this.placeAt(i);
            this.load(i);
            this.loaded[i] = true;
            this.cellsLoaded++;
        }
        return i;
    }

    private int search(int cube, int x, int y, int z, double density) {
        this.searched++;
        // Nearest centres as distance² << 4 | (11 - visiting position): on equal distance the cell
        // visited later counts as nearer.
        int k1 = NONE, k2 = NONE, k3 = NONE, k4 = NONE;
        for (int v = 0; v < 12; v++) {
            int c = cube + this.visit[v];
            if (!this.placed[c]) this.placeAt(c);
            int dx = this.cx[c] - x, dy = this.cy[c] - y, dz = this.cz[c] - z;
            int k = (dx * dx + dy * dy + dz * dz) << 4 | 11 - v;
            if (k >= k3) continue;
            // The four-cell rule's fourth is the nearest one ever pushed out of the first three
            // (a cell that never made the first three is not considered).
            if (k3 < k4) k4 = k3;
            if (k < k1) {
                k3 = k2;
                k2 = k1;
                k1 = k;
            } else if (k < k2) {
                k3 = k2;
                k2 = k;
            } else {
                k3 = k;
            }
        }
        int a = this.fluid(cube + this.visit[11 - (k1 & 15)]);
        int d1 = k1 >> 4, d2 = k2 >> 4, d3 = k3 >> 4;
        int gap12 = d2 - d1;
        this.cell = a;
        if (gap12 >= BLEND) {
            this.flows = gap12 <= FLOW
                    && (!this.fourCells || this.id[a] != this.id[this.fluid(cube + this.visit[11 - (k2 & 15)])]);
            return CELL;
        }
        if (y < this.level[a] && this.kind[a] == WATER_KIND && this.lavaAt(x, y - 1, z)) {
            this.flows = true;
            return CELL;
        }
        this.blockX = x;
        this.blockY = y;
        this.blockZ = z;
        this.barrierKnown = false;
        this.flows = false;
        double near12 = nearness(gap12);
        int b = this.fluid(cube + this.visit[11 - (k2 & 15)]);
        if (density + near12 * this.pressure(a, b) > 0.0) return SOLID;
        int c = this.fluid(cube + this.visit[11 - (k3 & 15)]);
        int gap13 = d3 - d1, gap23 = d3 - d2;
        if (gap13 < BLEND && density + near12 * nearness(gap13) * this.pressure(a, c) > 0.0) return SOLID;
        if (gap23 < BLEND && density + near12 * nearness(gap23) * this.pressure(b, c) > 0.0) return SOLID;
        if (!this.fourCells) {
            this.flows = true;
        } else {
            int ia = this.id[a], ib = this.id[b], ic = this.id[c];
            this.flows = ia != ib
                    || gap23 <= FLOW && ib != ic
                    || gap13 <= FLOW && (ia != ic || k4 != NONE && (k4 >> 4) - d1 <= FLOW
                            && ia != this.id[this.fluid(cube + this.visit[11 - (k4 & 15)])]);
        }
        return CELL;
    }

    /** 1 for equally near cells, falling to 0 at a squared-distance gap of BLEND. */
    private static double nearness(int gap) {
        return 1.0 - (double) gap / 25.0;
    }

    /** How strongly the border between two cells wants to be stone at the current block. */
    private double pressure(int a, int b) {
        int y = this.blockY;
        int la = this.level[a], lb = this.level[b];
        int ka = y < la ? this.kind[a] : 0, kb = y < lb ? this.kind[b] : 0;
        if (ka + kb == WATER_KIND + LAVA_KIND && ka != 0 && kb != 0) return 2.0; // water against lava
        if (la == lb) return 0.0;
        double above = (double) y + 0.5 - 0.5 * (double) (la + lb); // height over the middle of both levels
        double inside = (double) Math.abs(la - lb) / 2.0 - Math.abs(above); // depth into the gap between them
        double p;
        if (above > 0.0) {
            p = inside > 0.0 ? inside / 1.5 : inside / 2.5;
        } else {
            double t = 3.0 + inside;
            p = t > 0.0 ? t / 3.0 : t / 10.0;
        }
        if (p >= -2.0 && p <= 2.0) {
            if (!this.barrierKnown) {
                this.barrier = this.barrierNoise(this.blockX, this.blockY, this.blockZ);
                this.barrierKnown = true;
                this.barriers++;
            }
            return 2.0 * (this.barrier + p);
        }
        return 2.0 * p;
    }
}
