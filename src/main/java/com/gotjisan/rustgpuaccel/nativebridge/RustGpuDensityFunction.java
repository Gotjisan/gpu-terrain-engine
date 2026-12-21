package com.gotjisan.rustgpuaccel.nativebridge;

import net.minecraft.util.KeyDispatchDataCodec;
import net.minecraft.world.level.levelgen.DensityFunction;

import java.nio.ByteBuffer;
import java.nio.DoubleBuffer;
import java.util.Arrays;

/**
 * A density-function subtree evaluated by one GPU kernel ({@code main_router}).
 *
 * Installed into the NoiseRouter when RandomState is built (see RandomStateMixin), BEFORE C2ME's
 * density function compiler runs. C2ME/DFC does not know this class, so it keeps it as a
 * DelegateNode and calls {@link #fillArray} with whole coordinate batches - the GPU path therefore
 * works both on vanilla and together with C2ME.
 *
 * {@link #original} is the subtree as it was offered to the installer (exact vanilla behaviour:
 * used for single points, small batches, and whenever the GPU is slower or unavailable). It may
 * contain smaller wrappers that were inlined into this program; while this wrapper runs its CPU
 * path those evaluate on the CPU too (see {@link #CPU_ONLY}), so the CPU timing stays pure.
 * {@link #inputs} are the leaves (cache markers, blending, ...) the kernel reads as columns. They
 * are nodes of {@link #original} and keep their own nested GPU programs (e.g. the terrain program
 * inside an interpolated marker).
 */
public final class RustGpuDensityFunction implements DensityFunction {
    private final RouterProgram program;
    private final DensityFunction original;
    private final DensityFunction[] inputs;
    private int hash; // lazily computed, 0 = not yet
    /** original.hashCode(), cached: records hash their whole subtree on every call. 0 = not yet */
    private int originalHash;

    private int originalHash() {
        int h = this.originalHash;
        if (h == 0) {
            h = this.original.hashCode();
            if (h == 0) h = 1;
            this.originalHash = h;
        }
        return h;
    }

    /**
     * > 0 while some wrapper on this thread evaluates its CPU fallback: nested wrappers that were
     * inlined into that program must not dispatch on their own (and must not skew the timing).
     */
    private static final ThreadLocal<int[]> CPU_ONLY = ThreadLocal.withInitial(() -> new int[1]);

    public RustGpuDensityFunction(RouterProgram program, DensityFunction original, DensityFunction[] inputs) {
        this.program = program;
        this.original = original;
        this.inputs = inputs;
    }

    public DensityFunction original() {
        return this.original;
    }

    public RouterProgram program() {
        return this.program;
    }

    /** CPU leaves fed to the kernel (diagnostics). */
    public DensityFunction[] inputs() {
        return this.inputs.clone();
    }

    @Override
    public double compute(FunctionContext context) {
        CornerCache cc = this.program.corners;
        if (cc != null && !this.program.verifier.disabled()) {
            double v = cc.get(context.blockX(), context.blockY(), context.blockZ());
            if (!Double.isNaN(v)) return v;
        }
        return this.original.compute(context);
    }

    @Override
    public void fillArray(double[] array, ContextProvider contextProvider) {
        int len = array.length;
        int[] cpuOnly = CPU_ONLY.get();
        if (cpuOnly[0] > 0) {
            this.original.fillArray(array, contextProvider);
            return;
        }
        CornerCache cc = this.program.corners;
        if (cc != null && NativeGpuBridge.routerReady() && !this.program.verifier.disabled()
                && cc.tryFill(array, contextProvider)) {
            this.program.adaptive.markUsed();
            return;
        }
        if (!NativeGpuBridge.routerReady()
                || this.program.verifier.disabled()
                || len < NativeGpuBridge.MIN_ROUTER_POINTS
                || len > NativeGpuBridge.MAX_BATCH_ELEMENTS) {
            this.original.fillArray(array, contextProvider);
            return;
        }

        long work = (long) len * this.program.costUnits;
        AdaptiveDispatch ad = this.program.adaptive;
        AdaptiveDispatch all = AdaptiveDispatch.ROUTER;
        boolean gpu = ad.preferGpu(work);
        (gpu ? all.gpuChosen : all.cpuChosen).incrementAndGet();
        if (gpu) {
            long t0 = System.nanoTime();
            if (this.tryGpu(array, contextProvider)) {
                long dt = System.nanoTime() - t0;
                ad.recordGpu(dt);
                all.recordGpu(dt);
                if (this.program.verifier.shouldCheck()) this.verify(array, contextProvider);
                return;
            }
        }
        long t0 = System.nanoTime();
        this.fillCpu(array, contextProvider);
        long dt = System.nanoTime() - t0;
        ad.recordCpu(dt, work);
        all.recordCpu(dt, work);
    }

    private void fillCpu(double[] array, ContextProvider contextProvider) {
        int[] cpuOnly = CPU_ONLY.get();
        cpuOnly[0]++;
        try {
            this.original.fillArray(array, contextProvider);
        } finally {
            cpuOnly[0]--;
        }
    }

    /** Re-evaluates a GPU batch on the CPU; on any mismatch the CPU values replace the GPU ones. */
    private void verify(double[] gpu, ContextProvider cp) {
        int len = gpu.length;
        double[] cpu = new double[len];
        this.fillCpu(cpu, cp);
        FunctionContext first = cp.forIndex(0);
        if (!this.program.verifier.compare(gpu, cpu, len, first.blockX(), first.blockY(), first.blockZ())) {
            System.arraycopy(cpu, 0, gpu, 0, len);
        }
    }

    /**
     * Evaluates {@code program} on a regular corner grid (n x n columns, ny corners each) with
     * per-column input values; out[(ix * n + iz) * ny + iy]. Used by CornerCache.
     */
    static boolean runCornerBatch(RouterProgram program, int bx, int by, int bz, int n, int ny,
                                  int cellW, int cellH, double[] colInputs, double[] out) {
        int len = n * n * ny;
        if (len > NativeGpuBridge.MAX_BATCH_ELEMENTS || !NativeGpuBridge.routerReady()) return false;
        NativeGpuBridge.Frame frame = NativeGpuBridge.enterFrame();
        if (frame == null) return false;
        try {
            float[] tmp = frame.floats(len * 4);
            int stride = program.inputCount;
            ByteBuffer inputBuf = frame.coords(Math.max(8, len * stride * 8));
            DoubleBuffer in = inputBuf.asDoubleBuffer();
            int p = 0;
            for (int ix = 0; ix < n; ix++) {
                for (int iz = 0; iz < n; iz++) {
                    int col = (ix * n + iz) * stride;
                    for (int iy = 0; iy < ny; iy++, p++) {
                        int j = p * 4;
                        tmp[j] = ix * cellW;
                        tmp[j + 1] = iy * cellH;
                        tmp[j + 2] = iz * cellW;
                        tmp[j + 3] = 0.0f;
                        for (int c = 0; c < stride; c++) in.put(p * stride + c, colInputs[col + c]);
                    }
                }
            }
            frame.pointsF(len * 16).put(0, tmp, 0, len * 4);
            ByteBuffer ptBuf = frame.points(len * 16);
            ByteBuffer outBuf = frame.out(len * 8);
            ByteBuffer dataBuf = frame.routerData();
            program.writeData(dataBuf, bx, by, bz);

            int[] bases = NativeGpuBridge.acquireRouter(frame, program);
            if (bases == null) return false;
            boolean ok;
            try {
                ok = NativeGpuBridge.dispatchRouterBatch(ptBuf, len, inputBuf, stride,
                        dataBuf, program.data.length, bases[0],
                        bases[1], program.opCount, bases[2], bases[3], program.levelJobs,
                        program.pipelineId,
                        outBuf, (long) len * program.costUnits);
            } finally {
                NativeGpuBridge.releaseAtlas();
            }
            if (!ok) return false;
            outBuf.asDoubleBuffer().get(0, out, 0, len);
            return true;
        } finally {
            NativeGpuBridge.exitFrame();
        }
    }

    private boolean tryGpu(double[] out, ContextProvider cp) {
        int len = out.length;
        long tStart = System.nanoTime();
        NativeGpuBridge.Frame frame = NativeGpuBridge.enterFrame();
        if (frame == null) return false;
        try {
            FunctionContext first = cp.forIndex(0);
            int bx = first.blockX();
            int by = first.blockY();
            int bz = first.blockZ();

            // Points relative to the batch origin (small exact integers in f32); the kernel adds
            // them to the f64 origin, so every coordinate is the exact vanilla block position.
            float[] tmp = frame.floats(len * 4);
            for (int i = 0, j = 0; i < len; i++, j += 4) {
                FunctionContext ctx = cp.forIndex(i);
                tmp[j] = (float) (ctx.blockX() - bx);
                tmp[j + 1] = (float) (ctx.blockY() - by);
                tmp[j + 2] = (float) (ctx.blockZ() - bz);
                tmp[j + 3] = 0.0f;
            }
            frame.pointsF(len * 16).put(0, tmp, 0, len * 4);
            ByteBuffer ptBuf = frame.points(len * 16);

            // CPU leaves -> interleaved f64 input columns. Done BEFORE taking the atlas lock: a
            // leaf may itself run GPU work (nested frames) that needs to upload to the atlases.
            int stride = this.inputs.length;
            ByteBuffer inputBuf = frame.coords(Math.max(8, len * stride * 8));
            if (stride > 0) {
                DoubleBuffer in = inputBuf.asDoubleBuffer();
                double[] scratch = frame.doubles(0, len); // exact length: fillArray uses array.length
                for (int col = 0; col < stride; col++) {
                    this.inputs[col].fillArray(scratch, cp);
                    for (int i = 0, j = col; i < len; i++, j += stride) {
                        in.put(j, scratch[i]);
                    }
                }
            }
            long tInputs = System.nanoTime();
            ByteBuffer outBuf = frame.out(len * 8);
            ByteBuffer dataBuf = frame.routerData();
            this.program.writeData(dataBuf, bx, by, bz);

            int[] bases = NativeGpuBridge.acquireRouter(frame, this.program);
            if (bases == null) return false;
            long tLocked = System.nanoTime();
            boolean ok;
            try {
                ok = NativeGpuBridge.dispatchRouterBatch(ptBuf, len, inputBuf, stride,
                        dataBuf, this.program.data.length, bases[0],
                        bases[1], this.program.opCount, bases[2], bases[3], this.program.levelJobs,
                        this.program.pipelineId,
                        outBuf, (long) len * this.program.costUnits);
            } finally {
                NativeGpuBridge.releaseAtlas();
            }
            if (!ok) return false;

            outBuf.asDoubleBuffer().get(0, out, 0, len);
            long tEnd = System.nanoTime();
            this.program.adaptive.recordBreakdown(len, tInputs - tStart, tLocked - tInputs, tEnd - tLocked);
            return true;
        } finally {
            NativeGpuBridge.exitFrame();
        }
    }

    @Override
    public DensityFunction mapAll(Visitor visitor) {
        // NoiseChunk (and C2ME) bind cache markers per chunk through this visitor. Both the CPU
        // copy and the input leaves are mapped; NoiseChunk de-duplicates equal markers, so each
        // marker still gets exactly one per-chunk cache/interpolator.
        // Corner programs in DFC mode are served from their CornerCache; the CPU copy is only a
        // rare fallback. Mapping it per NoiseChunk made DFC process thousands of nodes for every
        // chunk (measured: biomes step 2.3 -> 6.6 ms per chunk). It stays un-mapped instead: its
        // markers then compute their wrapped functions directly - same values, just uncached.
        // The same holds for the inputs: CornerCache reads its own un-bound copies, so per-chunk
        // flat caches for them (each one fills a 5x5 grid of columns when the NoiseChunk is built,
        // in the biomes step) were pure extra work.
        long t0 = WorldgenProfiler.ENABLED ? System.nanoTime() : 0L;
        boolean cornerOnly = this.program.corners != null && RouterInstaller.cornersOnly();
        DensityFunction mappedOriginal = cornerOnly ? this.original : this.original.mapAll(visitor);
        DensityFunction[] mappedInputs;
        if (cornerOnly) {
            mappedInputs = this.inputs;
        } else {
            mappedInputs = new DensityFunction[this.inputs.length];
            for (int i = 0; i < this.inputs.length; i++) {
                mappedInputs[i] = this.inputs[i].mapAll(visitor);
            }
        }
        RustGpuDensityFunction copy = new RustGpuDensityFunction(this.program, mappedOriginal, mappedInputs);
        if (mappedOriginal == this.original) copy.originalHash = this.originalHash();
        DensityFunction result = visitor.apply(copy);
        if (t0 != 0L) WorldgenProfiler.add(WorldgenProfiler.MAPALL, System.nanoTime() - t0);
        return result;
    }

    @Override
    public double minValue() {
        return this.original.minValue();
    }

    @Override
    public double maxValue() {
        return this.original.maxValue();
    }

    @Override
    public KeyDispatchDataCodec<? extends DensityFunction> codec() {
        return this.original.codec();
    }

    // Structural equality (like the vanilla records): NoiseChunk caches wrapped functions in a
    // HashMap, and mapAll() above may produce two equal copies of the same subtree.
    @Override
    public boolean equals(Object o) {
        if (this == o) return true;
        return o instanceof RustGpuDensityFunction w
                && w.program == this.program
                && (w.original == this.original || w.original.equals(this.original))
                && (w.inputs == this.inputs || Arrays.equals(w.inputs, this.inputs));
    }

    @Override
    public int hashCode() {
        int h = this.hash;
        if (h == 0) {
            h = 31 * System.identityHashCode(this.program) + this.originalHash();
            if (h == 0) h = 1;
            this.hash = h;
        }
        return h;
    }

    @Override
    public String toString() {
        return "RustGpuDensityFunction[" + this.program.summary + "]";
    }
}
