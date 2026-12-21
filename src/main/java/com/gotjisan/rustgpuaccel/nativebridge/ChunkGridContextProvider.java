package com.gotjisan.rustgpuaccel.nativebridge;

import net.minecraft.world.level.levelgen.DensityFunction;
import net.minecraft.world.level.levelgen.blending.Blender;

import java.util.IdentityHashMap;

/**
 * Evaluates an entire 3D chunk noise grid (sizeX * sizeZ * sizeY = 1,225 points in Overworld)
 * in a single flat batch while sharing CacheOnce sub-trees across all NoiseInterpolators.
 */
public final class ChunkGridContextProvider implements DensityFunction.ContextProvider, DensityFunction.FunctionContext {
    private final int firstBlockX;
    private final int firstBlockY;
    private final int firstBlockZ;
    private final int cellWidth;
    private final int cellHeight;
    private final int sizeY;
    private final int strideX;
    private final IdentityHashMap<Object, double[]> cacheOnceMap = new IdentityHashMap<>();

    /**
     * The owning NoiseChunk's blender. FunctionContext.getBlender() defaults to Blender.empty();
     * blend_density in the overworld final_density reads it, so without this override chunks
     * next to old/upgraded chunks lost terrain blending (hard seams) whenever the grid was used.
     */
    private final Blender blender;

    private int curX;
    private int curY;
    private int curZ;

    public ChunkGridContextProvider(
            int firstCellX,
            int firstCellZ,
            int cellNoiseMinY,
            int cellWidth,
            int cellHeight,
            int sizeZ,
            int sizeY,
            Blender blender
    ) {
        this.blender = blender == null ? Blender.empty() : blender;
        this.firstBlockX = firstCellX * cellWidth;
        this.firstBlockY = cellNoiseMinY * cellHeight;
        this.firstBlockZ = firstCellZ * cellWidth;
        this.cellWidth = cellWidth;
        this.cellHeight = cellHeight;
        this.sizeY = sizeY;
        this.strideX = sizeZ * sizeY;
    }

    public double[] getCached(Object marker) {
        return this.cacheOnceMap.get(marker);
    }

    public void putCached(Object marker, double[] values) {
        this.cacheOnceMap.put(marker, values);
    }

    @Override
    public DensityFunction.FunctionContext forIndex(int index) {
        int xIdx = index / this.strideX;
        int rem = index - xIdx * this.strideX;
        int zIdx = rem / this.sizeY;
        int yIdx = rem - zIdx * this.sizeY;
        this.curX = this.firstBlockX + xIdx * this.cellWidth;
        this.curY = this.firstBlockY + yIdx * this.cellHeight;
        this.curZ = this.firstBlockZ + zIdx * this.cellWidth;
        return this;
    }

    @Override
    public void fillAllDirectly(double[] array, DensityFunction function) {
        for (int i = 0; i < array.length; i++) {
            array[i] = function.compute(this.forIndex(i));
        }
    }

    @Override
    public Blender getBlender() {
        return this.blender;
    }

    @Override
    public int blockX() {
        return this.curX;
    }

    @Override
    public int blockY() {
        return this.curY;
    }

    @Override
    public int blockZ() {
        return this.curZ;
    }
}