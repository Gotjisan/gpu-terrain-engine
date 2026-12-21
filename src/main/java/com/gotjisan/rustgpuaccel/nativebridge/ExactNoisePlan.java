package com.gotjisan.rustgpuaccel.nativebridge;

import com.gotjisan.rustgpuaccel.mixin.ImprovedNoiseAccessor;
import com.gotjisan.rustgpuaccel.mixin.NormalNoiseAccessor;
import com.gotjisan.rustgpuaccel.mixin.PerlinNoiseAccessor;
import it.unimi.dsi.fastutil.doubles.DoubleList;
import net.minecraft.world.level.levelgen.synth.ImprovedNoise;
import net.minecraft.world.level.levelgen.synth.NormalNoise;
import net.minecraft.world.level.levelgen.synth.PerlinNoise;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Map;
import java.util.WeakHashMap;

/**
 * A NormalNoise described exactly the way vanilla evaluates it, for the double-precision router
 * kernel (router64.wgsl):
 * <pre>
 *   NormalNoise.getValue(x,y,z) = (first.getValue(x,y,z) + second.getValue(x*F, y*F, z*F)) * valueFactor
 *   PerlinNoise.getValue(x,y,z) = sum over present levels i of  amp[i] * noise_i(wrap(x*e_i), ...) * f_i
 * </pre>
 * Every factor is kept separately (no pre-multiplied weights), so the GPU performs the same double
 * operations in the same order as the JVM.
 */
public final class ExactNoisePlan {
    /** One present octave level: ImprovedNoise offsets, its input factor e, amplitude, value factor f. */
    public record Level(double xo, double yo, double zo, double e, double amp, double f, int table) {}

    public final Level[] first;
    public final Level[] second;
    public final double valueFactor;
    /** Permutation tables of all levels (first then second), 256 bytes each; Level.table indexes it. */
    public final byte[] packedTables;
    public final int tableCount;

    private ExactNoisePlan(Level[] first, Level[] second, double valueFactor, byte[] packedTables, int tableCount) {
        this.first = first;
        this.second = second;
        this.valueFactor = valueFactor;
        this.packedTables = packedTables;
        this.tableCount = tableCount;
    }

    public int levels() {
        return this.first.length + this.second.length;
    }

    private static final Map<NormalNoise, ExactNoisePlan> CACHE = Collections.synchronizedMap(new WeakHashMap<>());

    public static ExactNoisePlan of(NormalNoise noise) {
        ExactNoisePlan p = CACHE.get(noise);
        if (p == null) {
            p = build(noise);
            CACHE.put(noise, p);
        }
        return p;
    }

    private static ExactNoisePlan build(NormalNoise noise) {
        NormalNoiseAccessor acc = (NormalNoiseAccessor) (Object) noise;
        List<byte[]> tables = new ArrayList<>();
        Level[] a = collect(acc.getFirst(), tables);
        Level[] b = collect(acc.getSecond(), tables);
        byte[] packed = new byte[tables.size() * 256];
        for (int i = 0; i < tables.size(); i++) {
            System.arraycopy(tables.get(i), 0, packed, i * 256, 256);
        }
        return new ExactNoisePlan(a, b, acc.getValueFactor(), packed, tables.size());
    }

    private static Level[] collect(PerlinNoise perlin, List<byte[]> tables) {
        PerlinNoiseAccessor p = (PerlinNoiseAccessor) (Object) perlin;
        ImprovedNoise[] levels = p.getNoiseLevels();
        DoubleList amps = p.getAmplitudes();
        double e = p.getLowestFreqInputFactor();
        double f = p.getLowestFreqValueFactor();
        List<Level> out = new ArrayList<>();
        for (int i = 0; i < levels.length; i++) {
            ImprovedNoise n = levels[i];
            if (n != null) {
                // Same loop as PerlinNoise.getValue: e doubles and f halves for EVERY level,
                // present or not; a level with amplitude 0 only ever adds +-0.
                double amp = amps.getDouble(i);
                if (amp != 0.0) {
                    out.add(new Level(n.xo, n.yo, n.zo, e, amp, f, tables.size()));
                    tables.add(((ImprovedNoiseAccessor) (Object) n).getPermutationTable());
                }
            }
            e *= 2.0;
            f /= 2.0;
        }
        return out.toArray(new Level[0]);
    }
}
