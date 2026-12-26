package com.gotjisan.rustgpuaccel.nativebridge;

import com.gotjisan.rustgpuaccel.mixin.SurfaceBlockAccessor;
import com.gotjisan.rustgpuaccel.mixin.SurfaceGradientAccessor;
import com.gotjisan.rustgpuaccel.mixin.SurfaceNotAccessor;
import com.gotjisan.rustgpuaccel.mixin.SurfaceSequenceAccessor;
import com.gotjisan.rustgpuaccel.mixin.SurfaceTestAccessor;
import com.gotjisan.rustgpuaccel.mixin.SurfaceYAccessor;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.levelgen.SurfaceRules;
import net.minecraft.world.level.levelgen.WorldGenerationContext;

/**
 * What a dimension's surface rules give for blocks below the surface zone ("above preliminary
 * surface" is false there), worked out once per height by reading the rule tree. Conditions that
 * only depend on the height are decided; anything else (biomes, noise, water, stone depth, rules
 * of other mods) counts as "don't know", and a height whose answer depends on it is {@link #ASK}.
 */
final class SurfacePlan {
    /** The rules give nothing at this height: the block stays. */
    static final Object KEEP = new Object();
    /** The rules have to be asked. */
    static final Object ASK = new Object();

    private static final int NO = 0, YES = 1, UNKNOWN = 2;

    final SurfaceRules.RuleSource source;
    final int minY, height;
    /** Per y - minY: KEEP, ASK or the BlockState the rules give. */
    final Object[] deep;
    final int answered;

    private SurfacePlan(SurfaceRules.RuleSource source, WorldGenerationContext ctx, int minY, int height) {
        this.source = source;
        this.minY = minY;
        this.height = height;
        this.deep = new Object[height];
        int n = 0;
        for (int i = 0; i < height; i++) {
            this.deep[i] = rule(source, ctx, minY + i);
            if (this.deep[i] != ASK) n++;
        }
        this.answered = n;
    }

    private static final SurfacePlan[] RECENT = new SurfacePlan[8];
    private static int next;
    private static int built;

    /** Null when no usable plan exists (something creates new rule objects all the time). */
    static SurfacePlan of(SurfaceRules.RuleSource source, WorldGenerationContext ctx, int minY, int height) {
        for (SurfacePlan p : RECENT) {
            if (p != null && p.source == source && p.minY == minY && p.height == height) return p;
        }
        synchronized (RECENT) {
            for (SurfacePlan p : RECENT) {
                if (p != null && p.source == source && p.minY == minY && p.height == height) return p;
            }
            if (built >= 256) return null;
            built++;
            SurfacePlan p = new SurfacePlan(source, ctx, minY, height);
            RECENT[next] = p;
            next = (next + 1) % RECENT.length;
            SurfaceFill.LOGGER.info("[RustGPU] Surface rules: below the surface zone, {} of {} heights have a fixed answer", p.answered, height);
            return p;
        }
    }

    private static Object rule(SurfaceRules.RuleSource r, WorldGenerationContext ctx, int y) {
        Object o = r;
        if (o instanceof SurfaceBlockAccessor b) return b.rustgpu$resultState();
        if (o instanceof SurfaceSequenceAccessor s) {
            for (SurfaceRules.RuleSource part : s.rustgpu$sequence()) {
                Object a = rule(part, ctx, y);
                if (a != KEEP) return a;
            }
            return KEEP;
        }
        if (o instanceof SurfaceTestAccessor t) {
            int c = condition(t.rustgpu$ifTrue(), ctx, y);
            if (c == NO) return KEEP;
            Object then = rule(t.rustgpu$thenRun(), ctx, y);
            return c == YES || then == KEEP ? then : ASK;
        }
        return ASK;
    }

    private static int condition(SurfaceRules.ConditionSource c, WorldGenerationContext ctx, int y) {
        if (c == SurfaceRules.abovePreliminarySurface()) return NO;
        Object o = c;
        if (o instanceof SurfaceNotAccessor n) {
            int t = condition(n.rustgpu$target(), ctx, y);
            return t == UNKNOWN ? UNKNOWN : YES - t;
        }
        if (o instanceof SurfaceGradientAccessor g) {
            if (y <= g.rustgpu$trueAtAndBelow().resolveY(ctx)) return YES;
            return y >= g.rustgpu$falseAtAndAbove().resolveY(ctx) ? NO : UNKNOWN;
        }
        if (o instanceof SurfaceYAccessor a && a.rustgpu$surfaceDepthMultiplier() == 0 && !a.rustgpu$addStoneDepth()) {
            return y >= a.rustgpu$anchor().resolveY(ctx) ? YES : NO;
        }
        return UNKNOWN;
    }
}
