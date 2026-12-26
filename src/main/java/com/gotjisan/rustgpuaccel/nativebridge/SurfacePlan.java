package com.gotjisan.rustgpuaccel.nativebridge;

import com.gotjisan.rustgpuaccel.mixin.SurfaceBiomeAccessor;
import com.gotjisan.rustgpuaccel.mixin.SurfaceBlockAccessor;
import com.gotjisan.rustgpuaccel.mixin.SurfaceGradientAccessor;
import com.gotjisan.rustgpuaccel.mixin.SurfaceNotAccessor;
import com.gotjisan.rustgpuaccel.mixin.SurfaceSequenceAccessor;
import com.gotjisan.rustgpuaccel.mixin.SurfaceTestAccessor;
import com.gotjisan.rustgpuaccel.mixin.SurfaceYAccessor;
import net.minecraft.core.Holder;
import net.minecraft.world.level.biome.Biome;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.levelgen.SurfaceRules;
import net.minecraft.world.level.levelgen.WorldGenerationContext;

import java.util.List;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;

/**
 * What a dimension's surface rules give for blocks below the surface zone ("above preliminary
 * surface" is false there), worked out once per height by reading the rule tree. Conditions that
 * only depend on the height are decided; anything else (noise, water, stone depth, rules of other
 * mods) counts as "don't know", and a height whose answer depends on it is {@link #ASK}. Where
 * knowing the biome can settle it, the height is {@link #PER_BIOME} and {@link #inBiome} has the
 * answers of each biome (mods often add "in this biome, ..." rules in front of the game's own).
 */
final class SurfacePlan {
    /** The rules give nothing at this height: the block stays. */
    static final Object KEEP = new Object();
    /** The rules have to be asked. */
    static final Object ASK = new Object();

    /** The answer depends on the biome of the block: see {@link #inBiome}. */
    static final Object PER_BIOME = new Object();

    private static final int NO = 0, YES = 1, UNKNOWN = 2;

    final SurfaceRules.RuleSource source;
    final int minY, height;
    /** Per y - minY: KEEP, ASK, PER_BIOME or the BlockState the rules give. */
    final Object[] deep;
    final int answered, perBiome;
    private final WorldGenerationContext ctx;
    private final Map<Holder<Biome>, Object[]> biomes = new ConcurrentHashMap<>();

    private SurfacePlan(SurfaceRules.RuleSource source, WorldGenerationContext ctx, int minY, int height) {
        this.source = source;
        this.minY = minY;
        this.height = height;
        this.deep = new Object[height];
        this.ctx = ctx;
        int n = 0, b = 0;
        for (int i = 0; i < height; i++) {
            Object a = rule(source, ctx, minY + i, ANY_BIOME);
            if (a != ASK) {
                n++;
            } else if (rule(source, ctx, minY + i, NO_LISTED_BIOME) != ASK) {
                a = PER_BIOME;
                b++;
            }
            this.deep[i] = a;
        }
        this.answered = n;
        this.perBiome = b;
    }

    /** The answers for blocks in this biome: KEEP, ASK or a BlockState per y - minY. */
    Object[] inBiome(Holder<Biome> biome) {
        Object[] a = this.biomes.get(biome);
        if (a == null) {
            a = new Object[this.height];
            for (int i = 0; i < a.length; i++) {
                a[i] = this.deep[i] == PER_BIOME ? rule(this.source, this.ctx, this.minY + i, biome) : this.deep[i];
            }
            this.biomes.put(biome, a);
        }
        return a;
    }

    /** Instead of a biome: not known / one that no rule names. */
    private static final Object ANY_BIOME = new Object(), NO_LISTED_BIOME = new Object();

    private static final SurfacePlan[] RECENT = new SurfacePlan[8];
    private static int next;
    private static int built;

    /** Null when no usable plan exists (something creates new rule objects all the time). */
    static SurfacePlan of(SurfaceRules.RuleSource source, WorldGenerationContext ctx, int minY, int height) {
        for (SurfacePlan p : RECENT) {
            if (p != null && p.source == source && p.minY == minY && p.height == height) return p;
        }
        // Some mods put the same rules together again for every chunk (VanillaBackport does).
        for (SurfacePlan p : RECENT) {
            if (p != null && p.minY == minY && p.height == height && sameRule(p.source, source)) return p;
        }
        synchronized (RECENT) {
            for (SurfacePlan p : RECENT) {
                if (p != null && p.minY == minY && p.height == height && sameRule(p.source, source)) return p;
            }
            if (built >= 256) return null;
            built++;
            SurfacePlan p = new SurfacePlan(source, ctx, minY, height);
            RECENT[next] = p;
            next = (next + 1) % RECENT.length;
            if (built <= 4) {
                SurfaceFill.LOGGER.info("[RustGPU] Surface rules: below the surface zone, {} of {} heights have a fixed answer, {} more once the biome is known",
                        p.answered, height, p.perBiome);
                if (p.answered + p.perBiome == 0) logOutline(source);
            } else if (built == 256) {
                SurfaceFill.LOGGER.info("[RustGPU] Surface rules: a mod keeps creating new rule objects, so the rules are asked for every block from now on");
                logOutline(source);
            }
            return p;
        }
    }

    /**
     * True if a plan made from a is right for b too. Parts the plan does not understand only have to
     * be not understood in both: it never uses their content, and the rules that are asked are
     * always the chunk's own.
     */
    private static boolean sameRule(SurfaceRules.RuleSource a, SurfaceRules.RuleSource b) {
        if (a == b) return true;
        Object x = a, y = b;
        if (x instanceof SurfaceBlockAccessor p) {
            return y instanceof SurfaceBlockAccessor q && p.rustgpu$resultState() == q.rustgpu$resultState();
        }
        if (x instanceof SurfaceSequenceAccessor p) {
            if (!(y instanceof SurfaceSequenceAccessor q)) return false;
            List<SurfaceRules.RuleSource> m = p.rustgpu$sequence(), n = q.rustgpu$sequence();
            if (m.size() != n.size()) return false;
            for (int i = 0; i < m.size(); i++) {
                if (!sameRule(m.get(i), n.get(i))) return false;
            }
            return true;
        }
        if (x instanceof SurfaceTestAccessor p) {
            return y instanceof SurfaceTestAccessor q && sameCondition(p.rustgpu$ifTrue(), q.rustgpu$ifTrue())
                    && sameRule(p.rustgpu$thenRun(), q.rustgpu$thenRun());
        }
        return !(y instanceof SurfaceBlockAccessor || y instanceof SurfaceSequenceAccessor || y instanceof SurfaceTestAccessor);
    }

    private static boolean sameCondition(SurfaceRules.ConditionSource a, SurfaceRules.ConditionSource b) {
        if (a == b) return true;
        Object x = a, y = b;
        if (x instanceof SurfaceNotAccessor p && y instanceof SurfaceNotAccessor q) {
            return sameCondition(p.rustgpu$target(), q.rustgpu$target());
        }
        return understood(a) || understood(b) ? a.equals(b) : true;
    }

    /** The conditions {@link #condition} looks into. */
    private static boolean understood(SurfaceRules.ConditionSource c) {
        Object o = c;
        return c == SurfaceRules.abovePreliminarySurface() || o instanceof SurfaceNotAccessor || o instanceof SurfaceBiomeAccessor
                || o instanceof SurfaceGradientAccessor || o instanceof SurfaceYAccessor;
    }

    /** Which rule objects a dimension has (top levels only), to find out what a mod changed. Log only. */
    private static void logOutline(SurfaceRules.RuleSource source) {
        try {
            StringBuilder b = new StringBuilder();
            outline(source, 0, b);
            SurfaceFill.LOGGER.info("[RustGPU] Surface rules outline: {}", b);
        } catch (Throwable t) {
            SurfaceFill.LOGGER.info("[RustGPU] Surface rules outline: {} ({})", source.getClass().getName(), t.toString());
        }
    }

    private static void outline(Object o, int depth, StringBuilder b) throws IllegalAccessException {
        if (b.length() > 1500) return;
        if (o == null) {
            b.append("null");
            return;
        }
        b.append(o.getClass().getName()).append('@').append(Integer.toHexString(System.identityHashCode(o)));
        if (depth >= 6) return;
        if (o instanceof SurfaceSequenceAccessor s) {
            outlineAll(s.rustgpu$sequence(), depth, b);
        } else if (o instanceof Iterable<?> list) {
            outlineAll(list, depth, b);
        } else if (o instanceof SurfaceRules.RuleSource || o instanceof SurfaceRules.ConditionSource) {
            b.append('{');
            for (java.lang.reflect.Field f : o.getClass().getDeclaredFields()) {
                if (java.lang.reflect.Modifier.isStatic(f.getModifiers()) || f.getType().isPrimitive()) continue;
                b.append(' ').append(f.getName()).append('=');
                f.setAccessible(true);
                outline(f.get(o), depth + 1, b);
            }
            b.append(" }");
        }
    }

    private static void outlineAll(Iterable<?> parts, int depth, StringBuilder b) throws IllegalAccessException {
        b.append('[');
        int n = 0;
        for (Object part : parts) {
            if (n++ == 6) {
                b.append(" ...");
                break;
            }
            b.append(' ');
            outline(part, depth + 1, b);
        }
        b.append(" ]");
    }

    private static Object rule(SurfaceRules.RuleSource r, WorldGenerationContext ctx, int y, Object biome) {
        Object o = r;
        if (o instanceof SurfaceBlockAccessor b) return b.rustgpu$resultState();
        if (o instanceof SurfaceSequenceAccessor s) {
            for (SurfaceRules.RuleSource part : s.rustgpu$sequence()) {
                Object a = rule(part, ctx, y, biome);
                if (a != KEEP) return a;
            }
            return KEEP;
        }
        if (o instanceof SurfaceTestAccessor t) {
            int c = condition(t.rustgpu$ifTrue(), ctx, y, biome);
            if (c == NO) return KEEP;
            Object then = rule(t.rustgpu$thenRun(), ctx, y, biome);
            return c == YES || then == KEEP ? then : ASK;
        }
        return ASK;
    }

    private static int condition(SurfaceRules.ConditionSource c, WorldGenerationContext ctx, int y, Object biome) {
        if (c == SurfaceRules.abovePreliminarySurface()) return NO;
        Object o = c;
        if (o instanceof SurfaceNotAccessor n) {
            int t = condition(n.rustgpu$target(), ctx, y, biome);
            return t == UNKNOWN ? UNKNOWN : YES - t;
        }
        if (o instanceof SurfaceBiomeAccessor b) {
            if (biome == ANY_BIOME) return UNKNOWN;
            if (biome == NO_LISTED_BIOME) return NO;
            return isOneOf(biome, b) ? YES : NO;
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

    @SuppressWarnings("unchecked")
    private static boolean isOneOf(Object biome, SurfaceBiomeAccessor condition) {
        return ((Holder<Biome>) biome).is(condition.rustgpu$biomeNameTest());
    }
}
