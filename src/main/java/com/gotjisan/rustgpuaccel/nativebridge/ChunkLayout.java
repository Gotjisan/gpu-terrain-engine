package com.gotjisan.rustgpuaccel.nativebridge;

import java.util.concurrent.ConcurrentHashMap;

/**
 * Every block of a chunk in doFill's loop order (cell x, cell z, cell y top-down, y in cell
 * top-down, x in cell, z in cell), as offsets from (chunk min x, minCellY * cellH, chunk min z).
 * Shared and read-only: one per geometry.
 */
public final class ChunkLayout {
    public final int cellW, cellH, cellCountY, total;
    public final int[] rx, ry, rz;

    private static final ConcurrentHashMap<Long, ChunkLayout> CACHE = new ConcurrentHashMap<>();

    private ChunkLayout(int cellW, int cellH, int cellCountY) {
        this.cellW = cellW;
        this.cellH = cellH;
        this.cellCountY = cellCountY;
        this.total = 16 * 16 * cellCountY * cellH;
        this.rx = new int[this.total];
        this.ry = new int[this.total];
        this.rz = new int[this.total];
        int cellsXZ = 16 / cellW;
        int k = 0;
        for (int cx = 0; cx < cellsXZ; cx++) {
            for (int cz = 0; cz < cellsXZ; cz++) {
                for (int cy = cellCountY - 1; cy >= 0; cy--) {
                    for (int iy = cellH - 1; iy >= 0; iy--) {
                        for (int ix = 0; ix < cellW; ix++) {
                            for (int iz = 0; iz < cellW; iz++) {
                                this.rx[k] = cx * cellW + ix;
                                this.ry[k] = cy * cellH + iy;
                                this.rz[k] = cz * cellW + iz;
                                k++;
                            }
                        }
                    }
                }
            }
        }
    }

    public static ChunkLayout of(int cellW, int cellH, int cellCountY) {
        long key = ((long) cellW << 40) | ((long) cellH << 20) | cellCountY;
        return CACHE.computeIfAbsent(key, k -> new ChunkLayout(cellW, cellH, cellCountY));
    }
}
