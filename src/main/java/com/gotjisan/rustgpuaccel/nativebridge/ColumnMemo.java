package com.gotjisan.rustgpuaccel.nativebridge;

import net.minecraft.util.KeyDispatchDataCodec;
import net.minecraft.world.level.levelgen.DensityFunction;
import net.minecraft.world.level.levelgen.DensityFunctions;

import java.util.HashMap;
import java.util.Map;

/**
 * A flat_cache or cache_2d marker outside a NoiseChunk: remembers the value of the last column.
 * Terrain splines ask for the same few noises many times per column. For one thread only.
 */
final class ColumnMemo implements DensityFunction {
    private final DensityFunction wrapped;
    private int x, z;
    private boolean known;
    private double value;

    private ColumnMemo(DensityFunction wrapped) {
        this.wrapped = wrapped;
    }

    /** Copies of the functions that remember; equal markers share one memory. Points must have y = 0. */
    static DensityFunction[] remember(DensityFunction... functions) {
        Map<DensityFunction, ColumnMemo> memos = new HashMap<>();
        DensityFunction[] out = new DensityFunction[functions.length];
        for (int i = 0; i < out.length; i++) {
            out[i] = functions[i].mapAll(f -> {
                if (f instanceof RustGpuDensityFunction gpu) return gpu.original();
                if (f instanceof MarkerInfo m && (m.rustgpu$markerKind() == MarkerInfo.FLAT_CACHE
                        || m.rustgpu$markerKind() == MarkerInfo.CACHE_2D)) {
                    return memos.computeIfAbsent(f, k -> new ColumnMemo(m.rustgpu$markerWrapped()));
                }
                return f;
            });
        }
        return out;
    }

    @Override
    public double compute(FunctionContext c) {
        if (!this.known || this.x != c.blockX() || this.z != c.blockZ()) {
            this.value = this.wrapped.compute(c);
            this.x = c.blockX();
            this.z = c.blockZ();
            this.known = true;
        }
        return this.value;
    }

    @Override
    public void fillArray(double[] array, ContextProvider provider) {
        provider.fillAllDirectly(array, this);
    }

    @Override
    public DensityFunction mapAll(Visitor visitor) {
        return visitor.apply(this);
    }

    @Override
    public double minValue() {
        return this.wrapped.minValue();
    }

    @Override
    public double maxValue() {
        return this.wrapped.maxValue();
    }

    @Override
    public KeyDispatchDataCodec<? extends DensityFunction> codec() {
        return DensityFunctions.zero().codec();
    }
}
