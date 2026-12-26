package com.gotjisan.rustgpuaccel.nativebridge;

/**
 * The biome list of a dimension (Climate.ParameterList) as plain integers, in the layout biome.wgsl
 * reads: per entry six (min | max << 16) in the order temperature, humidity, continentalness,
 * erosion, weirdness, depth, then the offset squared and the number of the biome. No Minecraft
 * types in here.
 */
final class ClimateIndex {
    static final int WORDS = 8;
    /** Longs per entry given to {@link #of}: six min/max pairs and the offset. */
    static final int PARAMS = 13;
    /** Climate values the shader can take: with these a squared distance fits 32 bits. */
    static final int LIMIT = Short.MAX_VALUE;
    /** Buffer sizes of lib.rs: answers of one batch, and words of its input. */
    private static final int MAX_QUARTS = 32768, MAX_WORDS = 524288;
    private static final int GROUP = 4;

    final int entries;
    final int[] words;

    private ClimateIndex(int entries, int[] words) {
        this.entries = entries;
        this.words = words;
    }

    /** Null when the list is empty or has values beyond 16 bits. */
    static ClimateIndex of(long[] params, int[] biomes) {
        int n = biomes.length;
        if (n == 0) return null;
        int[] w = new int[n * WORDS];
        for (int e = 0; e < n; e++) {
            for (int d = 0; d < 6; d++) {
                long min = params[e * PARAMS + d * 2], max = params[e * PARAMS + d * 2 + 1];
                if (min < Short.MIN_VALUE || max > Short.MAX_VALUE || min > max) return null;
                w[e * WORDS + d] = (int) min & 0xFFFF | (int) max << 16;
            }
            long offset = params[e * PARAMS + 12];
            if (offset < -65535 || offset > 65535) return null;
            w[e * WORDS + 6] = (int) (offset * offset);
            w[e * WORDS + 7] = biomes[e];
        }
        return new ClimateIndex(n, w);
    }

    /** Are the nearest entries of these two biomes equally far from the point? */
    boolean equallyNear(long[] target, int biomeA, int biomeB) {
        return this.nearest(target, biomeA) == this.nearest(target, biomeB);
    }

    private long nearest(long[] target, int biome) {
        long best = Long.MAX_VALUE;
        for (int w = 0; w < this.words.length; w += WORDS) {
            if (this.words[w + 7] != biome) continue;
            long sum = Integer.toUnsignedLong(this.words[w + 6]);
            for (int d = 0; d < 6; d++) {
                int box = this.words[w + d];
                long gap = Math.max(Math.max(target[d] - (box >> 16), (short) box - target[d]), 0L);
                sum += gap * gap;
            }
            best = Math.min(best, sum);
        }
        return best;
    }

    /** Chunks per side of a group done in one batch (4, 2 or 1), 0 if not even one chunk fits. */
    static int groupSide(int quartsHigh, int entries) {
        for (int g = GROUP; g > 0; g >>= 1) {
            long columns = 16L * g * g;
            long quarts = columns * quartsHigh;
            if (quarts <= MAX_QUARTS && (long) entries * WORDS + columns * 5 + quarts <= MAX_WORDS) return g;
        }
        return 0;
    }

    static long groupKey(int chunkX, int chunkZ, int side) {
        return (long) Math.floorDiv(chunkX, side) << 32 | Math.floorDiv(chunkZ, side) & 0xFFFFFFFFL;
    }
}
