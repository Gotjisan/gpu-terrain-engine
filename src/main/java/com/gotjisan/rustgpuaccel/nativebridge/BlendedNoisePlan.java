package com.gotjisan.rustgpuaccel.nativebridge;

import net.minecraft.world.level.levelgen.synth.ImprovedNoise;

/**
 * Immutable octave tables of one BlendedNoise instance (0..7 main, 8..23 minLimit, 24..39 maxLimit).
 * Published as a single object: the old code assigned two separate non-volatile fields, so another
 * worker thread could see the packed tables but a still-null octave array (NPE / wrong terrain).
 */
public record BlendedNoisePlan(ImprovedNoise[] octaves, byte[] packedTables, NativeGpuBridge.AtlasKey key) {
}
