package com.gotjisan.rustgpuaccel.nativebridge;

import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.ConcurrentLinkedQueue;
import java.util.concurrent.atomic.AtomicLong;

/**
 * Runtime GPU-vs-CPU chooser. Static thresholds (minNoiseWork, ...) are a guess that depends on
 * the GPU, driver, CPU, thread count and how many workers are queueing on the GPU at the moment.
 * This measures both paths while the game runs and sends each batch where it is actually cheaper,
 * so the mod should never end up slower than plain CPU generation on any machine.
 *
 * Model: GPU cost ~ fixed per-batch latency (sync round-trip dominates for chunk-sized batches),
 *        CPU cost ~ ns per unit of work (points * octaves).
 * Use GPU when work * cpuNsPerUnit > gpuNsPerBatch * MARGIN. About 1 batch in 64 goes the other
 * way so both estimates stay fresh (e.g. when GPU contention changes).
 *
 * Disable with -Drustgpuaccel.adaptive=false (then only the static thresholds are used).
 */
public final class AdaptiveDispatch {
    public static final boolean ENABLED =
            Boolean.parseBoolean(System.getProperty("rustgpuaccel.adaptive", "true"));

    // Exploration (running the currently losing side to keep its estimate fresh) costs the
    // difference between the two paths. Explore often only while the paths are close; a path that
    // is 10x worse is re-checked rarely (the old fixed 1/64 cost ~11 s of thread time per minute
    // on the 17-op top-level router program, whose GPU path is ~15x slower than its CPU path).
    private static final int EXPLORE_MASK_CLOSE = 63;     // losing side within 2x
    private static final int EXPLORE_MASK_FAR = 1023;     // within 10x
    private static final int EXPLORE_MASK_VERY_FAR = 8191;
    private static final long MIN_SAMPLES = 128;
    /** The first samples of each side are JIT/pipeline warm-up and are not used for estimates. */
    private static final long WARMUP_SAMPLES = 8;
    private static final double GPU_MARGIN = 1.10;
    private static final double MIN_ALPHA = 0.05;

    public static final AdaptiveDispatch NORMAL_NOISE = new AdaptiveDispatch("NormalNoise");
    public static final AdaptiveDispatch BLENDED_NOISE = new AdaptiveDispatch("BlendedNoise");
    public static final AdaptiveDispatch ROUTER = new AdaptiveDispatch("Router");

    /** Per-program dispatchers (one per router GPU program), for the stats log. */
    private static final ConcurrentLinkedQueue<AdaptiveDispatch> PROGRAMS = new ConcurrentLinkedQueue<>();
    private static final int MAX_TRACKED_PROGRAMS = 512;

    /**
     * A dispatcher for one router program. Programs differ a lot in CPU cost per point and the
     * shared ROUTER estimate mixed a 17-op wrapper with the 160-octave terrain program, so each
     * program learns its own break-even. ROUTER still receives every sample as the aggregate.
     */
    static AdaptiveDispatch forProgram(String name) {
        AdaptiveDispatch d = new AdaptiveDispatch(name);
        d.tracked = true; // registered for the stats log on its first decision (most compiled programs never run)
        return d;
    }

    private boolean tracked;
    private final java.util.concurrent.atomic.AtomicBoolean listed = new java.util.concurrent.atomic.AtomicBoolean();

    /** Makes a per-program dispatcher appear in the stats log even if it never makes a decision. */
    void markUsed() {
        if (this.tracked && this.decisions.get() == 0 && this.listed.compareAndSet(false, true)
                && PROGRAMS.size() < MAX_TRACKED_PROGRAMS) {
            PROGRAMS.add(this);
        }
    }

    /** The busiest per-program dispatchers, most decisions first. */
    static List<AdaptiveDispatch> busiestPrograms(int max) {
        List<AdaptiveDispatch> all = new ArrayList<>();
        for (AdaptiveDispatch d : PROGRAMS) {
            all.add(d);
        }
        // Programs served only through their corner cache make no decisions: list them first.
        all.sort((a, b) -> Long.compare(a.decisions.get() == 0 ? Long.MAX_VALUE : a.decisions.get(),
                b.decisions.get() == 0 ? Long.MAX_VALUE : b.decisions.get()) * -1);
        return all.size() > max ? all.subList(0, max) : all;
    }

    public final String name;
    /** Optional extra text for describe() (router programs append their verification stats). */
    volatile java.util.function.Supplier<String> extra;
    // Races on these doubles only lose an occasional EWMA update – harmless.
    private volatile double gpuNsPerBatch = -1;
    private volatile double cpuNsPerUnit = -1;
    private final AtomicLong gpuSamples = new AtomicLong();
    private final AtomicLong cpuSamples = new AtomicLong();
    private final AtomicLong decisions = new AtomicLong();
    public final AtomicLong gpuChosen = new AtomicLong();
    public final AtomicLong cpuChosen = new AtomicLong();

    private AdaptiveDispatch(String name) {
        this.name = name;
    }

    /** Decide for one batch. Callers must time whichever path ran and report it back. */
    public boolean preferGpu(long work) {
        if (!ENABLED) return true;
        double gpu = this.gpuNsPerBatch;
        double cpu = this.cpuNsPerUnit;
        long n = this.decisions.incrementAndGet();
        if (n == 1 && this.tracked && this.listed.compareAndSet(false, true) && PROGRAMS.size() < MAX_TRACKED_PROGRAMS) PROGRAMS.add(this);

        boolean useGpu;
        if (cpu < 0) {
            useGpu = false;          // need one CPU measurement first
        } else if (gpu < 0) {
            useGpu = true;           // then one GPU measurement
        } else {
            double cpuCost = work * cpu;
            double gpuCost = gpu * GPU_MARGIN;
            useGpu = cpuCost > gpuCost;
            double ratio = useGpu ? cpuCost / Math.max(1.0, gpuCost) : gpuCost / Math.max(1.0, cpuCost);
            // Throttle only once both sides have real estimates (a single cold-JIT sample said
            // CPU = 529 ns/unit for the terrain program and then was hardly ever re-measured).
            boolean young = this.cpuSamples.get() < MIN_SAMPLES || this.gpuSamples.get() < MIN_SAMPLES;
            int mask = young || ratio < 2.0 ? EXPLORE_MASK_CLOSE : ratio < 10.0 ? EXPLORE_MASK_FAR : EXPLORE_MASK_VERY_FAR;
            if ((n & mask) == 0) useGpu = !useGpu; // keep the losing side measured
        }
        (useGpu ? this.gpuChosen : this.cpuChosen).incrementAndGet();
        return useGpu;
    }

    // GPU-path breakdown (router programs): where the time of a GPU batch goes.
    private final AtomicLong bdBatches = new AtomicLong();
    private final AtomicLong bdPoints = new AtomicLong();
    private final AtomicLong bdInputsNs = new AtomicLong();
    private final AtomicLong bdLockNs = new AtomicLong();
    private final AtomicLong bdDispatchNs = new AtomicLong();

    /** inputs = CPU leaves evaluated for the kernel, lock = atlas acquire/upload, dispatch = GPU round trip. */
    void recordBreakdown(int points, long inputsNs, long lockNs, long dispatchNs) {
        this.bdBatches.incrementAndGet();
        this.bdPoints.addAndGet(points);
        this.bdInputsNs.addAndGet(inputsNs);
        this.bdLockNs.addAndGet(lockNs);
        this.bdDispatchNs.addAndGet(dispatchNs);
    }

    public void recordGpu(long nanos) {
        long n = this.gpuSamples.incrementAndGet();
        // During warm-up keep only a provisional estimate (needed to leave the "measure GPU
        // once" state) and restart averaging afterwards.
        if (n <= WARMUP_SAMPLES) {
            this.gpuNsPerBatch = this.gpuNsPerBatch < 0 ? nanos : this.gpuNsPerBatch;
            return;
        }
        this.gpuNsPerBatch = update(n == WARMUP_SAMPLES + 1 ? -1 : this.gpuNsPerBatch, nanos, n - WARMUP_SAMPLES);
    }

    public void recordCpu(long nanos, long work) {
        if (work <= 0) return;
        long n = this.cpuSamples.incrementAndGet();
        double sample = (double) nanos / work;
        if (n <= WARMUP_SAMPLES) {
            this.cpuNsPerUnit = this.cpuNsPerUnit < 0 ? sample : this.cpuNsPerUnit;
            return;
        }
        this.cpuNsPerUnit = update(n == WARMUP_SAMPLES + 1 ? -1 : this.cpuNsPerUnit, sample, n - WARMUP_SAMPLES);
    }

    private static double update(double old, double sample, long count) {
        if (old < 0) return sample;
        // Clip outliers (GC pause, driver hiccup, first-dispatch warm-up) to 4x the estimate.
        double clipped = Math.min(sample, old * 4.0);
        // Average fast while there are few samples, then settle to a slow EWMA.
        double alpha = Math.max(MIN_ALPHA, 1.0 / count);
        return old + alpha * (clipped - old);
    }

    /** Work size above which the GPU currently wins, or -1 while still measuring. */
    public long breakEvenWork() {
        double gpu = this.gpuNsPerBatch;
        double cpu = this.cpuNsPerUnit;
        if (gpu < 0 || cpu <= 0) return -1;
        return (long) (gpu * GPU_MARGIN / cpu);
    }

    /** One-line summary, e.g. for the F3 overlay or logs. */
    public String describe() {
        double gpu = this.gpuNsPerBatch;
        double cpu = this.cpuNsPerUnit;
        return String.format("%s: GPU %.1f us/batch | CPU %.1f ns/unit | break-even %,d | GPU %,d / CPU %,d",
                this.name,
                gpu < 0 ? Double.NaN : gpu / 1000.0,
                cpu < 0 ? Double.NaN : cpu,
                breakEvenWork(),
                this.gpuChosen.get(),
                this.cpuChosen.get())
                + breakdown()
                + (this.extra != null ? this.extra.get() : "");
    }

    private String breakdown() {
        long b = this.bdBatches.get();
        if (b == 0) return "";
        return String.format(" | GPU batch avg: %d pts, inputs %.0f us, lock %.0f us, dispatch %.0f us",
                this.bdPoints.get() / b,
                this.bdInputsNs.get() / 1000.0 / b,
                this.bdLockNs.get() / 1000.0 / b,
                this.bdDispatchNs.get() / 1000.0 / b);
    }
}
