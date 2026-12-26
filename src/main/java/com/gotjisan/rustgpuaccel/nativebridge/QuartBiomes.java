package com.gotjisan.rustgpuaccel.nativebridge;

import net.minecraft.core.BlockPos;
import net.minecraft.core.Holder;
import net.minecraft.world.level.biome.Biome;
import net.minecraft.world.level.biome.BiomeManager;

/**
 * BiomeManager.getBiome for one chunk. The game picks the biome of one of the eight 4x4x4 biome
 * samples around a block (the "nearest" after some random jitter, which is slow to work out). If
 * all eight are the same biome the choice does not matter; that is remembered per 4x4x4 group.
 * Groups on a biome border ask the game for every block.
 */
final class QuartBiomes {
    private static final Object MIXED = new Object();
    private static final int CELLS = 5, CORNERS = CELLS + 1;

    private final BiomeManager biomes;
    private final int qx, qy, qz, ny;
    private final Object[] cells;
    private final Holder<Biome>[] corners;

    @SuppressWarnings("unchecked")
    QuartBiomes(BiomeManager biomes, int minX, int minY, int minZ, int height) {
        this.biomes = biomes;
        this.qx = minX - 2 >> 2;
        this.qy = minY - 2 >> 2;
        this.qz = minZ - 2 >> 2;
        this.ny = (minY + height - 2 >> 2) - this.qy + 1;
        this.cells = new Object[CELLS * CELLS * this.ny];
        this.corners = new Holder[CORNERS * CORNERS * (this.ny + 1)];
    }

    @SuppressWarnings("unchecked")
    Holder<Biome> get(BlockPos pos) {
        int x = (pos.getX() - 2 >> 2) - this.qx, y = (pos.getY() - 2 >> 2) - this.qy, z = (pos.getZ() - 2 >> 2) - this.qz;
        if (x < 0 || x >= CELLS || z < 0 || z >= CELLS || y < 0 || y >= this.ny) return this.biomes.getBiome(pos);
        int i = (y * CELLS + z) * CELLS + x;
        Object b = this.cells[i];
        if (b == null) this.cells[i] = b = this.look(x, y, z);
        return b == MIXED ? this.biomes.getBiome(pos) : (Holder<Biome>) b;
    }

    private Object look(int x, int y, int z) {
        Holder<Biome> first = this.corner(x, y, z);
        for (int k = 1; k < 8; k++) {
            if (this.corner(x + (k & 1), y + (k >> 2), z + (k >> 1 & 1)) != first) return MIXED;
        }
        return first;
    }

    private Holder<Biome> corner(int x, int y, int z) {
        int i = (y * CORNERS + z) * CORNERS + x;
        Holder<Biome> b = this.corners[i];
        if (b == null) this.corners[i] = b = this.biomes.getNoiseBiomeAtQuart(this.qx + x, this.qy + y, this.qz + z);
        return b;
    }
}
