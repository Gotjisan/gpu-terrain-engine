package com.gotjisan.rustgpuaccel.nativebridge;

import java.nio.ByteBuffer;

/**
 * Implemented by BlendedNoise (BlendedNoiseMixin) so router programs can evaluate it inside the
 * kernel (op 19) instead of filling it on the CPU as an input column.
 */
public interface BlendedNoiseInfo {
    /** The 40 octave tables (0..7 main, 8..23 minLimit, 24..39 maxLimit). */
    BlendedNoisePlan rustgpu$blendedPlan();

    /**
     * Writes the 40 octave parameter blocks (48 bytes each, see BlendedOctaveParam in shader.wgsl)
     * for a batch whose origin is (bx, by, bz). {@code permBase} is the atlas slot of table 0.
     */
    void rustgpu$packBlended(ByteBuffer octBuf, int permBase, int bx, int by, int bz);

    /** {xzMultiplier, yMultiplier, xzFactor, yFactor, smearScaleMultiplier} - for the exact f64 kernel. */
    double[] rustgpu$blendedParams();
}
