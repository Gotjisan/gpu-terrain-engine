package com.gotjisan.rustgpuaccel.nativebridge;

import java.nio.ByteBuffer;
import java.nio.DoubleBuffer;

/**
 * Immutable GPU program for one density-function subtree (see RouterCompiler / main_router64 in
 * router64.wgsl). One program is shared by every per-chunk copy of the subtree: NoiseChunk only
 * re-binds the CPU-side inputs (cache markers etc.), the compiled ops never change.
 *
 * Everything is evaluated in double precision with vanilla's own formulas and operation order;
 * the noise data does not depend on the batch origin (the kernel forms absolute block
 * coordinates itself), so per batch only the 8-double header changes.
 */
public final class RouterProgram {
    /** Header doubles at the start of the data block (see writeData / router64.wgsl). */
    static final int HEADER = 12;
    /** NormalNoise.INPUT_FACTOR */
    private static final double NORMAL_INPUT_FACTOR = 1.0181268882175227;

    final byte[] opBytes;
    final int opCount;
    final NativeGpuBridge.AtlasKey opKey;

    final byte[] permBytes;
    final int permTables;
    final NativeGpuBridge.AtlasKey permKey;          // null when permTables == 0

    final byte[] splineNodeBytes;
    final int splineNodeCount;
    final byte[] splineTableBytes;
    final int splineTableCount;
    final NativeGpuBridge.AtlasKey splineKey;        // null when no splines

    /** f64 data block template (header zeroed). */
    final double[] data;
    /** The ops as {op, arg, p0, p1} quadruples (for RouterCodegen). */
    final int[] ops;
    /** Octave-levels evaluated per point (rough weight; RouterCodegen only specialises big programs). */
    final int octaves;
    /** Cell-corner cache when this is a corner program (see CornerCache), else null. */
    volatile CornerCache corners;
    /** Per-program generated pipeline (RouterCodegen), or -1 to use the interpreter. */
    volatile int pipelineId = -1;
    /** Level-parallel pre-pass jobs (0 = none). */
    final int levelJobs;

    final int inputCount;
    /** Rough CPU work per point, used by AdaptiveDispatch to normalise timings. */
    final int costUnits;
    final String summary;
    /** GPU-vs-CPU chooser for this program only (see AdaptiveDispatch#forProgram). */
    final AdaptiveDispatch adaptive;
    /** GPU-vs-CPU result checks for this program (see RustGpuDensityFunction#verify). */
    final RouterVerifier verifier;

    RouterProgram(int[] ops, int octaves, byte[] opBytes, int opCount,
                  byte[] permBytes, int permTables,
                  byte[] splineNodeBytes, int splineNodeCount, byte[] splineTableBytes, int splineTableCount,
                  double[] data, int levelJobs, int inputCount, int costUnits, String summary) {
        this.levelJobs = levelJobs;
        this.ops = ops;
        this.octaves = octaves;
        this.adaptive = AdaptiveDispatch.forProgram("Router[" + summary + "]");
        this.verifier = new RouterVerifier(summary);
        this.adaptive.extra = () -> this.verifier.describe() + (this.corners != null ? this.corners.describe() : "");
        this.opBytes = opBytes;
        this.opCount = opCount;
        this.opKey = new NativeGpuBridge.AtlasKey(opBytes);
        this.permBytes = permBytes;
        this.permTables = permTables;
        this.permKey = permTables > 0 ? new NativeGpuBridge.AtlasKey(permBytes) : null;
        this.splineNodeBytes = splineNodeBytes;
        this.splineNodeCount = splineNodeCount;
        this.splineTableBytes = splineTableBytes;
        this.splineTableCount = splineTableCount;
        if (splineNodeCount > 0) {
            byte[] key = new byte[4 + splineNodeBytes.length + splineTableBytes.length];
            ByteBuffer.wrap(key).putInt(0, splineNodeCount);
            System.arraycopy(splineNodeBytes, 0, key, 4, splineNodeBytes.length);
            System.arraycopy(splineTableBytes, 0, key, 4 + splineNodeBytes.length, splineTableBytes.length);
            this.splineKey = new NativeGpuBridge.AtlasKey(key);
        } else {
            this.splineKey = null;
        }
        this.data = data;
        this.inputCount = inputCount;
        this.costUnits = Math.max(1, costUnits);
        this.summary = summary;
    }

    /**
     * Writes the data block for a batch whose origin is (bx, by, bz).
     * Header: origin x/y/z, NormalNoise input factor, (double) 1.0E-7F, 2^25 (PerlinNoise.wrap),
     * 2^-25, 0.5.
     */
    void writeData(ByteBuffer buf, int bx, int by, int bz) {
        DoubleBuffer d = buf.asDoubleBuffer();
        d.put(0, this.data, 0, this.data.length);
        d.put(0, bx);
        d.put(1, by);
        d.put(2, bz);
        d.put(3, NORMAL_INPUT_FACTOR);
        d.put(4, (double) 1.0E-7F);
        d.put(5, 3.3554432E7);
        d.put(6, 1.0 / 3.3554432E7); // 2^-25, exact
        d.put(7, 0.5);
    }
}
