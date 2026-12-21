package com.gotjisan.rustgpuaccel.nativebridge;

import net.minecraft.world.level.levelgen.DensityFunction;
import net.minecraft.world.level.levelgen.DensityFunctions;
import net.minecraft.world.level.levelgen.NoiseRouter;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Map;
import java.util.TreeMap;

/**
 * Replaces the largest GPU-compilable subtrees of a NoiseRouter with {@link RustGpuDensityFunction}.
 * Runs once per RandomState (per dimension / seed), not per chunk.
 *
 * Disable with -Drustgpuaccel.router=false (the older per-node GPU paths keep working).
 * -Drustgpuaccel.routerDebug=true logs every failure reason, not just the top ones.
 */
public final class RouterInstaller {
    private static final Logger LOGGER = LoggerFactory.getLogger("rust_gpu_accel");
    public static final boolean ENABLED =
            Boolean.parseBoolean(System.getProperty("rustgpuaccel.router", "true"));
    private static final boolean DEBUG = Boolean.getBoolean("rustgpuaccel.routerDebug");

    private RouterInstaller() {}

    /**
     * C2ME's density function compiler (DFC) turns the whole router into bytecode. A router
     * program is opaque to it, so the subtree inside stops being compiled - measured with C2ME
     * 0.4.0-alpha.0.30: 50 s instead of 33 s for 16k chunks. With DFC present the router is
     * therefore not installed unless -Drustgpuaccel.routerWithDfc=true.
     */
    private static volatile boolean dfcPresent = false;
    private static final boolean ROUTER_WITH_DFC = Boolean.getBoolean("rustgpuaccel.routerWithDfc");

    public static void setDfcPresent(boolean present) {
        dfcPresent = present;
    }

    /**
     * With DFC only "corner programs" are installed (see CornerCache): DFC keeps compiling
     * everything else to bytecode, and the terrain corners come from batched GPU groups.
     */
    static boolean cornersOnly() {
        return dfcPresent && !ROUTER_WITH_DFC;
    }

    /** Whether router programs will be installed in this game instance. */
    public static boolean activeWithCurrentMods() {
        return ENABLED && (!dfcPresent || ROUTER_WITH_DFC || CornerCache.ENABLED);
    }

    /** The visitor used while installing; PureTransformer mixins recognise it (see isInstallVisitor). */
    private static final class InstallVisitor implements DensityFunction.Visitor {
        private final Map<String, Integer> failures;
        int biggestRejectedOps;
        String biggestRejected = "";

        InstallVisitor(Map<String, Integer> failures) {
            this.failures = failures;
        }

        @Override
        public DensityFunction apply(DensityFunction df) {
            DensityFunction r = tryWrap(df, this.failures);
            if (r == df && !(df instanceof DensityFunctions.MarkerOrMarked) && RouterCompiler.lastSize() > this.biggestRejectedOps) {
                this.biggestRejectedOps = RouterCompiler.lastSize();
                this.biggestRejected = RouterCompiler.name(df) + " -> " + RouterCompiler.lastReason() + " | " + RouterCompiler.lastStats();
            }
            return r;
        }
    }

    public static boolean isInstallVisitor(Object visitor) {
        return visitor instanceof InstallVisitor;
    }

    public static NoiseRouter install(NoiseRouter router) {
        return install(router, 0, 0, 0, 0);
    }

    /**
     * @param minY   noise settings of the dimension (NoiseSettings.minY/height/cell size); with
     *               height 0 no corner caches are set up
     */
    public static NoiseRouter install(NoiseRouter router, int minY, int height, int cellW, int cellH) {
        if (!activeWithCurrentMods() || !NativeGpuBridge.routerReady()) return router;
        if (cornersOnly() && height <= 0) return router;
        long t0 = System.nanoTime();
        Map<String, Integer> failures = new HashMap<>();
        try {
            // mapAll visits bottom-up: children are offered first, then the rebuilt parent. If the
            // parent (with any wrapped children unwrapped again) compiles as a whole, it replaces
            // them - so the result keeps only the MAXIMAL compilable subtrees.
            InstallVisitor visitor = new InstallVisitor(failures);
            NoiseRouter result = router.mapAll(visitor);
            result = setupCorners(result, minY, height, cellW, cellH);
            logSummary(result, failures, (System.nanoTime() - t0) / 1_000_000L);
            if (!visitor.biggestRejected.isEmpty()) {
                LOGGER.info("[RustGPU]   biggest rejected subtree: {}", visitor.biggestRejected);
            }
            attachCodegen(result);
            try {
                RouterDump.dump(result);
            } catch (Throwable t) {
                LOGGER.debug("[RustGPU] router dump failed", t);
            }
            return result;
        } catch (Throwable t) {
            LOGGER.warn("[RustGPU] Router GPU install failed, keeping the CPU router", t);
            return router;
        }
    }

    private static DensityFunction tryWrap(DensityFunction df, Map<String, Integer> failures) {
        // Never hide a marker: NoiseChunk/C2ME must see it to bind per-chunk caches/interpolation.
        if (df instanceof DensityFunctions.MarkerOrMarked) return df;

        // A wrapper offered again (router already installed): keep it.
        if (df instanceof RustGpuDensityFunction) return df;

        // Compile the subtree as offered. Smaller wrappers created for its children are seen
        // through by the compiler (inlined into this program); wrappers below an input leaf
        // (e.g. the terrain program inside an interpolated marker) stay where they are. The old
        // approach unwrapped the WHOLE subtree first, which silently discarded those inner
        // programs whenever an outer layer got wrapped.
        RouterCompiler.Result r = RouterCompiler.compile(df);
        if (r == null) {
            // Only count nodes the compiler is supposed to handle; plain CPU leaves (BlendedNoise,
            // WeirdScaledSampler, ...) always "fail" as a root and would drown the signal.
            if (df instanceof GraphNodeAccessor || df instanceof NoiseNodeAccessor
                    || df instanceof DensityFunctions.Spline || df instanceof DensityFunctions.HolderHolder) {
                String reason = RouterCompiler.lastReason();
                if (reason.startsWith("small(")) reason = "small";
                failures.merge(RouterCompiler.name(df) + " -> " + reason, 1, Integer::sum);
            }
            return df;
        }
        return new RustGpuDensityFunction(r.program(), stripInlined(df, r.inlined()), r.inputs());
    }

    /**
     * Replaces the wrappers this program inlined by their CPU subtrees, so they don't pile up as
     * GPU -> GPU -> GPU chains (264 programs instead of ~10, and every chunk's mapAll walking all
     * of them). Wrappers below the program's inputs have other programs and are kept. The copy is
     * only the CPU fallback; the inputs stay the original nodes (NoiseChunk de-duplicates markers
     * by equality, and the markers are unchanged).
     */
    private static DensityFunction stripInlined(DensityFunction df, java.util.Set<RouterProgram> inlined) {
        if (inlined.isEmpty()) return df;
        if (df instanceof RustGpuDensityFunction w && inlined.contains(w.program())) {
            return stripInlined(w.original(), inlined);
        }
        return df.mapAll(f -> f instanceof RustGpuDensityFunction w && inlined.contains(w.program()) ? w.original() : f);
    }

    /**
     * Finds the corner programs (wrappers inside an interpolated marker whose inputs are all
     * flat_cache markers) and gives them a CornerCache. In DFC mode every other wrapper is
     * removed again so DFC compiles that part itself.
     */
    private static NoiseRouter setupCorners(NoiseRouter router, int minY, int height, int cellW, int cellH) {
        Map<RouterProgram, Boolean> corner = new IdentityHashMap<>();
        if (height > 0 && CornerCache.ENABLED && (cornersOnly() || CornerCache.FORCED)) {
            // Candidates: wrappers anywhere below an interpolated marker. Excluded: wrappers below
            // another marker inside it (e.g. flat_cache inputs - those are evaluated at y = 0 per
            // column and must stay ordinary programs / DFC code).
            Map<RustGpuDensityFunction, Boolean> candidates = new IdentityHashMap<>();
            Map<RouterProgram, Boolean> excluded = new IdentityHashMap<>();
            router.mapAll(f -> {
                if (f instanceof MarkerInfo m && m.rustgpu$markerKind() == MarkerInfo.INTERPOLATED) {
                    m.rustgpu$markerWrapped().mapAll(g -> {
                        if (g instanceof RustGpuDensityFunction w) candidates.put(w, Boolean.TRUE);
                        if (g instanceof MarkerInfo inner) {
                            inner.rustgpu$markerWrapped().mapAll(h -> {
                                if (h instanceof RustGpuDensityFunction w) excluded.put(w.program(), Boolean.TRUE);
                                return h;
                            });
                        }
                        return g;
                    });
                }
                return f;
            });
            for (RustGpuDensityFunction w : candidates.keySet()) {
                RouterProgram p = w.program();
                if (excluded.containsKey(p) || corner.containsKey(p) || !allFlatCache(w.inputs())) continue;
                if (p.corners == null) {
                    p.corners = CornerCache.create(p, w.original(), w.inputs(), minY, height, cellW, cellH);
                }
                if (p.corners != null) corner.put(p, Boolean.TRUE);
            }
        }
        for (RouterProgram p : corner.keySet()) {
            LOGGER.info("[RustGPU]   corner program: {} (groups of {}x{} chunks)", p.summary, CornerCache.GROUP, CornerCache.GROUP);
        }
        if (!cornersOnly()) return router;
        if (corner.isEmpty()) {
            LOGGER.info("[RustGPU] C2ME DFC: no corner program found, leaving the router to DFC");
        }
        return router.mapAll(f -> f instanceof RustGpuDensityFunction w && !corner.containsKey(w.program()) ? w.original() : f);
    }

    private static boolean allFlatCache(DensityFunction[] inputs) {
        for (DensityFunction in : inputs) {
            if (!(in instanceof MarkerInfo m) || m.rustgpu$markerKind() != MarkerInfo.FLAT_CACHE) return false;
        }
        return true;
    }

    /** Per-program shader pipelines for the big programs that ended up installed. */
    private static void attachCodegen(NoiseRouter router) {
        try {
            Map<RouterProgram, Boolean> seen = new IdentityHashMap<>();
            router.mapAll(f -> {
                if (f instanceof RustGpuDensityFunction w && seen.put(w.program(), Boolean.TRUE) == null) {
                    RouterCodegen.attach(w.program());
                }
                return f;
            });
        } catch (Throwable t) {
            LOGGER.warn("[RustGPU] Codegen skipped: {}", t.toString());
        }
    }

    private static void logSummary(NoiseRouter router, Map<String, Integer> failures, long millis) {
        // Distinct programs (mapAll copies shared subtrees, so wrappers may repeat).
        Map<RouterProgram, RustGpuDensityFunction> programs = new IdentityHashMap<>();
        router.mapAll(f -> {
            if (f instanceof RustGpuDensityFunction w) programs.putIfAbsent(w.program(), w);
            return f;
        });
        List<RustGpuDensityFunction> sorted = new ArrayList<>(programs.values());
        sorted.sort((a, b) -> Integer.compare(b.program().costUnits, a.program().costUnits));
        LOGGER.info("[RustGPU] Router: {} GPU program(s) installed in {} ms", sorted.size(), millis);
        for (int i = 0; i < Math.min(6, sorted.size()); i++) {
            RustGpuDensityFunction w = sorted.get(i);
            Map<String, Integer> inputTypes = new TreeMap<>();
            for (DensityFunction in : w.inputs()) {
                String n = in instanceof MarkerInfo m ? "Marker#" + m.rustgpu$markerKind() : RouterCompiler.name(in);
                inputTypes.merge(n, 1, Integer::sum);
            }
            LOGGER.info("[RustGPU]   #{} {} inputs={}", i + 1, w.program().summary, inputTypes);
        }

        if (!failures.isEmpty()) {
            // Real failures (limits, unsupported shapes) are rare but are what matters: always
            // print all of them. "small" only means "not worth a GPU dispatch" - print a summary.
            List<Map.Entry<String, Integer>> real = new ArrayList<>();
            int small = 0;
            for (Map.Entry<String, Integer> e : failures.entrySet()) {
                if (e.getKey().endsWith("-> small")) small += e.getValue();
                else real.add(e);
            }
            real.sort((a, b) -> Integer.compare(b.getValue(), a.getValue()));
            StringBuilder sb = new StringBuilder();
            for (Map.Entry<String, Integer> e : real) {
                sb.append("\n[RustGPU]     ").append(e.getValue()).append("x  ").append(e.getKey());
            }
            LOGGER.info("[RustGPU]   not compiled: {} small subtree(s) (below GPU threshold){}", small,
                    real.isEmpty() ? "" : ", failures:" + sb);
            if (DEBUG) {
                failures.forEach((k, v) -> LOGGER.info("[RustGPU]     {}x {}", v, k));
            }
        }
    }
}
