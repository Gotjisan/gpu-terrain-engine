package com.gotjisan.rustgpuaccel.nativebridge;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.io.IOException;
import java.io.InputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.security.MessageDigest;
import java.util.Arrays;
import java.util.HashMap;
import java.util.HexFormat;
import java.util.Locale;
import java.util.concurrent.atomic.AtomicLong;
import java.util.concurrent.locks.ReentrantReadWriteLock;

public class NativeGpuBridge {
    private static final Logger LOGGER = LoggerFactory.getLogger("rust_gpu_accel");

    public static final int MAX_BATCH_ELEMENTS = 16384; // keep in sync with lib.rs
    public static final int MAX_PERM_TABLES = 8192; // keep in sync with lib.rs
    public static final int MAX_FUSED_OCTAVES = 64;
    public static final int MAX_ROUTER_OCTAVE_ENTRIES = 1024; // keep in sync with lib.rs
    /** Doubles in a router program's data block (the 32 KB octave buffer); keep in sync with lib.rs. */
    public static final int MAX_ROUTER_DATA = 8192;
    /** Level-parallel pre-pass limits (keep in sync with lib.rs). */
    public static final int LEVEL_MAX_JOBS = 512;
    public static final int LEVEL_MAX_POINTS = 2048;
    public static final int MAX_SPLINE_COORDS = 32;
    public static final int MAX_TOTAL_SPLINE_NODES = 65536;
    public static final int MAX_TOTAL_SPLINE_TABLES = 262144;
    public static final int MAX_TOTAL_GRAPH_NODES = 65536;
    public static final int BLENDED_OCTAVES = 40;

    // ---- Tunables (JVM flags, e.g. -Drustgpuaccel.minNoiseWork=1500) ------------------
    public static final boolean DISABLED = Boolean.getBoolean("rustgpuaccel.disable");
    public static final int MIN_NOISE_POINTS = Math.max(1, Integer.getInteger("rustgpuaccel.minNoisePoints", 48));
    public static final long MIN_NOISE_WORK = Math.max(1, Long.getLong("rustgpuaccel.minNoiseWork", 1500L));
    public static final int MIN_SPLINE_POINTS = Math.max(1, Integer.getInteger("rustgpuaccel.minSplinePoints", 48));
    public static final long MIN_SPLINE_WORK = Math.max(1, Long.getLong("rustgpuaccel.minSplineWork", 2048L));
    /** Counted in ARITHMETIC ops (loads/constants excluded) * points. */
    /** Smallest batch the fused router kernel accepts (C2ME also asks for single points). */
    public static final int MIN_ROUTER_POINTS = Math.max(2, Integer.getInteger("rustgpuaccel.minRouterPoints", 32));
    public static final long MIN_GRAPH_WORK = Math.max(1, Long.getLong("rustgpuaccel.minGraphWork", 2400L));
    /**
     * A graph needs at least this many arithmetic ops before a GPU round-trip is worth it.
     * Without it a lone Clamp/MulOrAdd over 1225 points (~1 us on the CPU) was sent to the GPU.
     */
    public static final int MIN_GRAPH_ARITH_OPS = Math.max(1, Integer.getInteger("rustgpuaccel.minGraphArithOps", 4));

    private static volatile boolean loaded = false;
    private static volatile boolean gpuReady = false;
    /** The double-precision router kernel exists (adapter supports SHADER_F64). */
    private static volatile boolean routerF64 = false;
    /**
     * The old per-node GPU paths (NormalNoise, BlendedNoise, Spline, Graph) compute in f32 and so
     * do not reproduce vanilla terrain exactly. Off unless -Drustgpuaccel.legacyF32=true.
     */
    public static final boolean LEGACY_F32 = Boolean.getBoolean("rustgpuaccel.legacyF32");

    // ---------------------------------------------------------------------------------------
    // VRAM atlases
    // ---------------------------------------------------------------------------------------

    private static final ReentrantReadWriteLock ATLAS_LOCK = new ReentrantReadWriteLock();

    private static int nextPermSlot = 0;
    private static final HashMap<AtlasKey, Integer> PERM_ALLOC = new HashMap<>();

    public record SplineAllocation(int nodeOffset, int tableOffset) {}

    private static int nextSplineNodeSlot = 0;
    private static int nextSplineTableSlot = 0;
    private static final HashMap<AtlasKey, SplineAllocation> SPLINE_ALLOC = new HashMap<>();

    private static int nextGraphNodeSlot = 0;
    private static final HashMap<AtlasKey, Integer> GRAPH_ALLOC = new HashMap<>();

    public static final AtomicLong ATLAS_EVICTIONS = new AtomicLong(0);

    public static final class AtlasKey {
        private final byte[] data;
        private final int hash;

        public AtlasKey(byte[] data) {
            this.data = data;
            this.hash = Arrays.hashCode(data);
        }

        public static AtlasKey of(ByteBuffer... buffers) {
            int total = 0;
            for (ByteBuffer b : buffers) total += b.capacity();
            byte[] all = new byte[total];
            int pos = 0;
            for (ByteBuffer b : buffers) {
                int cap = b.capacity();
                b.get(0, all, pos, cap);
                pos += cap;
            }
            return new AtlasKey(all);
        }

        @Override
        public boolean equals(Object o) {
            if (this == o) return true;
            return o instanceof AtlasKey k && k.hash == hash && Arrays.equals(k.data, data);
        }

        @Override
        public int hashCode() {
            return hash;
        }
    }

    // ---------------------------------------------------------------------------------------
    // Per-thread scratch frames
    // ---------------------------------------------------------------------------------------

    private static final int MAX_FRAME_DEPTH = 24;

    public static final class Frame {
        private ByteBuffer points, octaves, coords, out, uploadA, uploadB, routerOctaves;
        private FloatBuffer pointsF, coordsF, outF;
        private float[] floats = new float[0];
        private final double[][] doubles = new double[4][];

        private static ByteBuffer grow(ByteBuffer cur, int bytes) {
            if (cur != null && cur.capacity() >= bytes) return cur;
            int cap = Math.max(4096, Integer.highestOneBit(Math.max(1, bytes - 1)) << 1);
            return ByteBuffer.allocateDirect(cap).order(ByteOrder.nativeOrder());
        }

        public ByteBuffer points(int bytes) {
            ByteBuffer b = grow(points, bytes);
            if (b != points) { points = b; pointsF = b.asFloatBuffer(); }
            return b;
        }

        public FloatBuffer pointsF(int bytes) {
            points(bytes);
            return pointsF;
        }

        private ByteBuffer routerData;

        /** f64 data block of a router program (32 KB, allocated once). */
        public ByteBuffer routerData() {
            if (routerData == null) {
                routerData = ByteBuffer.allocateDirect(MAX_ROUTER_DATA * 8).order(ByteOrder.nativeOrder());
            }
            return routerData;
        }

        /** Noise descriptors + octave entries for router programs (32 KB, allocated once). */
        public ByteBuffer routerOctaves() {
            if (routerOctaves == null) {
                routerOctaves = ByteBuffer.allocateDirect(MAX_ROUTER_OCTAVE_ENTRIES * 32).order(ByteOrder.nativeOrder());
            }
            return routerOctaves;
        }

        public ByteBuffer octaves() {
            if (octaves == null) {
                octaves = ByteBuffer.allocateDirect(MAX_FUSED_OCTAVES * 48).order(ByteOrder.nativeOrder());
            }
            return octaves;
        }

        public ByteBuffer coords(int bytes) {
            ByteBuffer b = grow(coords, bytes);
            if (b != coords) { coords = b; coordsF = b.asFloatBuffer(); }
            return b;
        }

        public FloatBuffer coordsF(int bytes) {
            coords(bytes);
            return coordsF;
        }

        public ByteBuffer out(int bytes) {
            ByteBuffer b = grow(out, bytes);
            if (b != out) { out = b; outF = b.asFloatBuffer(); }
            return b;
        }

        public ByteBuffer uploadA(byte[] src) {
            uploadA = grow(uploadA, src.length);
            uploadA.put(0, src, 0, src.length);
            return uploadA;
        }

        public ByteBuffer uploadB(byte[] src) {
            uploadB = grow(uploadB, src.length);
            uploadB.put(0, src, 0, src.length);
            return uploadB;
        }

        public float[] floats(int n) {
            if (floats.length < n) floats = new float[Math.max(n, 256)];
            return floats;
        }

        public double[] doubles(int slot, int len) {
            double[] d = doubles[slot];
            if (d == null || d.length != len) {
                d = new double[len];
                doubles[slot] = d;
            }
            return d;
        }

        public void readOut(double[] dst, int len) {
            float[] tmp = floats(len);
            outF.get(0, tmp, 0, len);
            for (int i = 0; i < len; i++) {
                dst[i] = tmp[i];
            }
        }
    }

    private static final class FrameStack {
        final Frame[] frames = new Frame[MAX_FRAME_DEPTH];
        int depth;
    }

    private static final ThreadLocal<FrameStack> FRAMES = ThreadLocal.withInitial(FrameStack::new);

    public static Frame enterFrame() {
        FrameStack s = FRAMES.get();
        if (s.depth >= MAX_FRAME_DEPTH) return null;
        Frame f = s.frames[s.depth];
        if (f == null) {
            f = new Frame();
            s.frames[s.depth] = f;
        }
        s.depth++;
        return f;
    }

    public static void exitFrame() {
        FrameStack s = FRAMES.get();
        if (s.depth > 0) s.depth--;
    }

    // ---------------------------------------------------------------------------------------
    // Stats (read by the F3 overlay)
    // ---------------------------------------------------------------------------------------

    public static final AtomicLong TOTAL_BATCHES = new AtomicLong(0);
    public static final AtomicLong TOTAL_SAMPLES = new AtomicLong(0);
    public static final AtomicLong FAILED_BATCHES = new AtomicLong(0);
    public static final AtomicLong CPU_SKIPPED_BATCHES = new AtomicLong(0);
    public static final AtomicLong CHUNK_GRID_BATCHES = new AtomicLong(0);
    public static volatile long lastBatchMicros = 0;
    public static volatile String cachedGpuName = "Unknown";

    // ---------------------------------------------------------------------------------------
    // Init
    // ---------------------------------------------------------------------------------------

    public static synchronized void init() {
        if (loaded) return;
        if (DISABLED) {
            LOGGER.info("[RustGPU] Disabled via -Drustgpuaccel.disable=true");
            return;
        }
        try {
            String os = System.getProperty("os.name", "").toLowerCase(Locale.ROOT);
            String libFileName = os.contains("win") ? "rust_gpu_accel.dll"
                    : os.contains("mac") ? "librust_gpu_accel.dylib"
                    : "librust_gpu_accel.so";

            byte[] libBytes;
            try (InputStream in = NativeGpuBridge.class.getResourceAsStream("/natives/" + libFileName)) {
                if (in == null) {
                    LOGGER.warn("[RustGPU] Native library /natives/{} not bundled for this OS", libFileName);
                    return;
                }
                libBytes = in.readAllBytes();
            }

            Path libPath = extractLibrary(libFileName, libBytes);
            System.load(libPath.toAbsolutePath().toString());
            loaded = true;
            if (isGpuAvailable()) {
                cachedGpuName = getGpuName();
                gpuReady = true;
                try {
                    routerF64 = supportsRouterF64();
                } catch (UnsatisfiedLinkError e) {
                    routerF64 = false;
                }
            }
        } catch (Throwable t) {
            gpuReady = false;
            LOGGER.warn("[RustGPU] Failed to load native library, using CPU fallback", t);
        }
    }

    private static Path extractLibrary(String libFileName, byte[] libBytes) throws Exception {
        String hash = HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256").digest(libBytes)).substring(0, 16);
        Path dir = Path.of(System.getProperty("java.io.tmpdir"), "rust_gpu_accel", hash);
        Files.createDirectories(dir);
        Path target = dir.resolve(libFileName);
        if (Files.isRegularFile(target) && Files.size(target) == libBytes.length) {
            return target;
        }
        Path tmp = Files.createTempFile(dir, "lib", ".tmp");
        try {
            Files.write(tmp, libBytes);
            try {
                Files.move(tmp, target, StandardCopyOption.ATOMIC_MOVE, StandardCopyOption.REPLACE_EXISTING);
            } catch (IOException e) {
                if (!Files.isRegularFile(target)) throw e;
            }
        } finally {
            Files.deleteIfExists(tmp);
        }
        return target;
    }

    public static boolean isReady() {
        return gpuReady;
    }

    /** GPU router programs can run (double-precision kernel available and GPU healthy). */
    public static boolean routerReady() {
        return gpuReady && routerF64;
    }

    public static boolean routerF64Supported() {
        return routerF64;
    }

    /** The old f32 per-node paths may run (see {@link #LEGACY_F32}). */
    public static boolean legacyReady() {
        return gpuReady && LEGACY_F32;
    }

    private static void onNativeFailure() {
        FAILED_BATCHES.incrementAndGet();
        try {
            if (gpuReady && !isGpuAvailable()) {
                gpuReady = false;
                String reason;
                try {
                    reason = getLastError();
                } catch (Throwable t) {
                    reason = null;
                }
                LOGGER.error("[RustGPU] GPU device reported an error; switching permanently to CPU fallback. Reason: {}",
                        reason == null || reason.isEmpty() ? "<unknown>" : reason);
            }
        } catch (Throwable t) {
            gpuReady = false;
        }
    }

    // ---------------------------------------------------------------------------------------
    // Atlas acquire / release
    // ---------------------------------------------------------------------------------------

    private static boolean canTakeWriteLock() {
        return ATLAS_LOCK.getReadHoldCount() == 0 && !ATLAS_LOCK.isWriteLockedByCurrentThread();
    }

    public static void releaseAtlas() {
        ATLAS_LOCK.readLock().unlock();
    }

    public static int acquirePermTables(AtlasKey key, byte[] packedTables, int tableCount) {
        if (!gpuReady || tableCount <= 0 || tableCount > MAX_PERM_TABLES || packedTables.length < tableCount * 256) {
            return -1;
        }

        ATLAS_LOCK.readLock().lock();
        Integer existing = PERM_ALLOC.get(key);
        if (existing != null) return existing;
        ATLAS_LOCK.readLock().unlock();

        if (!canTakeWriteLock()) return -1;
        ATLAS_LOCK.writeLock().lock();
        try {
            Integer slot = PERM_ALLOC.get(key);
            if (slot == null) {
                if (nextPermSlot + tableCount > MAX_PERM_TABLES) {
                    PERM_ALLOC.clear();
                    nextPermSlot = 0;
                    ATLAS_EVICTIONS.incrementAndGet();
                }
                int assigned = nextPermSlot;
                if (!uploadPermutationSlice(packedTables, assigned, tableCount)) {
                    onNativeFailure();
                    return -1;
                }
                nextPermSlot += tableCount;
                PERM_ALLOC.put(key, assigned);
                slot = assigned;
            }
            ATLAS_LOCK.readLock().lock();
            return slot;
        } finally {
            ATLAS_LOCK.writeLock().unlock();
        }
    }

    public static SplineAllocation acquireSpline(
            Frame frame,
            AtlasKey key,
            byte[] nodeBytes,
            int nodeCount,
            byte[] tableBytes,
            int tableCount
    ) {
        if (!gpuReady || nodeCount <= 0 || tableCount <= 0
                || nodeCount > MAX_TOTAL_SPLINE_NODES || tableCount > MAX_TOTAL_SPLINE_TABLES) {
            return null;
        }

        ATLAS_LOCK.readLock().lock();
        SplineAllocation existing = SPLINE_ALLOC.get(key);
        if (existing != null) return existing;
        ATLAS_LOCK.readLock().unlock();

        if (!canTakeWriteLock()) return null;
        ATLAS_LOCK.writeLock().lock();
        try {
            SplineAllocation alloc = SPLINE_ALLOC.get(key);
            if (alloc == null) {
                if (nextSplineNodeSlot + nodeCount > MAX_TOTAL_SPLINE_NODES
                        || nextSplineTableSlot + tableCount > MAX_TOTAL_SPLINE_TABLES) {
                    SPLINE_ALLOC.clear();
                    nextSplineNodeSlot = 0;
                    nextSplineTableSlot = 0;
                    ATLAS_EVICTIONS.incrementAndGet();
                }
                int nodeOff = nextSplineNodeSlot;
                int tableOff = nextSplineTableSlot;
                ByteBuffer nodeBuf = frame.uploadA(nodeBytes);
                ByteBuffer tableBuf = frame.uploadB(tableBytes);
                if (!uploadSplineSlice(nodeBuf, nodeOff, nodeCount, tableBuf, tableOff, tableCount)) {
                    onNativeFailure();
                    return null;
                }
                nextSplineNodeSlot += nodeCount;
                nextSplineTableSlot += tableCount;
                alloc = new SplineAllocation(nodeOff, tableOff);
                SPLINE_ALLOC.put(key, alloc);
            }
            ATLAS_LOCK.readLock().lock();
            return alloc;
        } finally {
            ATLAS_LOCK.writeLock().unlock();
        }
    }

    public static int acquireGraph(Frame frame, AtlasKey key, byte[] nodeBytes, int nodeCount) {
        if (!gpuReady || nodeCount <= 0 || nodeCount > MAX_TOTAL_GRAPH_NODES) {
            return -1;
        }

        ATLAS_LOCK.readLock().lock();
        Integer existing = GRAPH_ALLOC.get(key);
        if (existing != null) return existing;
        ATLAS_LOCK.readLock().unlock();

        if (!canTakeWriteLock()) return -1;
        ATLAS_LOCK.writeLock().lock();
        try {
            Integer off = GRAPH_ALLOC.get(key);
            if (off == null) {
                if (nextGraphNodeSlot + nodeCount > MAX_TOTAL_GRAPH_NODES) {
                    GRAPH_ALLOC.clear();
                    nextGraphNodeSlot = 0;
                    ATLAS_EVICTIONS.incrementAndGet();
                }
                int assigned = nextGraphNodeSlot;
                ByteBuffer nodeBuf = frame.uploadA(nodeBytes);
                if (!uploadGraphSlice(nodeBuf, assigned, nodeCount)) {
                    onNativeFailure();
                    return -1;
                }
                nextGraphNodeSlot += nodeCount;
                GRAPH_ALLOC.put(key, assigned);
                off = assigned;
            }
            ATLAS_LOCK.readLock().lock();
            return off;
        } finally {
            ATLAS_LOCK.writeLock().unlock();
        }
    }

    // ---------------------------------------------------------------------------------------
    // Dispatch wrappers
    // ---------------------------------------------------------------------------------------

    private static final long STATS_LOG_INTERVAL_NS = 60_000_000_000L;
    private static final AtomicLong NEXT_STATS_LOG = new AtomicLong(System.nanoTime() + STATS_LOG_INTERVAL_NS);

    /** Logs the adaptive GPU/CPU measurements once a minute (only while batches are running). */
    private static void maybeLogStats(long now) {
        long due = NEXT_STATS_LOG.get();
        if (now < due || !NEXT_STATS_LOG.compareAndSet(due, now + STATS_LOG_INTERVAL_NS)) return;
        LOGGER.info("[RustGPU] {}", AdaptiveDispatch.NORMAL_NOISE.describe());
        LOGGER.info("[RustGPU] {}", AdaptiveDispatch.BLENDED_NOISE.describe());
        LOGGER.info("[RustGPU] {}", AdaptiveDispatch.ROUTER.describe());
        for (AdaptiveDispatch d : AdaptiveDispatch.busiestPrograms(4)) {
            LOGGER.info("[RustGPU]   {}", d.describe());
        }
        try {
            long v = getCoalesceStats();
            long submits = v >>> 32;
            long jobs = v & 0xFFFFFFFFL;
            if (submits > 0) {
                LOGGER.info("[RustGPU] Coalescing: {} jobs in {} submits ({} jobs/submit)",
                        jobs, submits, String.format("%.2f", (double) jobs / submits));
            }
        } catch (UnsatisfiedLinkError ignored) {
            // older native library
        }
    }

    private static boolean finish(boolean ok, long start, long samples) {
        if (!ok) {
            onNativeFailure();
            return false;
        }
        maybeLogStats(System.nanoTime());
        lastBatchMicros = (System.nanoTime() - start) / 1000L;
        TOTAL_BATCHES.incrementAndGet();
        TOTAL_SAMPLES.addAndGet(samples);
        return true;
    }

    /**
     * Makes sure a router program's perm tables, ops and spline data are all resident, then
     * returns {permBase, opBase, splineNodeBase, splineTableBase} with the atlas read lock HELD
     * (call {@link #releaseAtlas()}), or null with no lock held. All three parts are acquired
     * under ONE lock: acquiring them one by one would mean asking for the write lock while
     * already holding a read lock.
     */
    public static int[] acquireRouter(Frame frame, RouterProgram p) {
        if (!gpuReady) return null;

        ATLAS_LOCK.readLock().lock();
        int[] found = lookupRouter(p);
        if (found != null) return found;
        ATLAS_LOCK.readLock().unlock();

        if (!canTakeWriteLock()) return null;
        ATLAS_LOCK.writeLock().lock();
        try {
            if (p.permTables > 0 && !PERM_ALLOC.containsKey(p.permKey)) {
                if (p.permTables > MAX_PERM_TABLES) return null;
                if (nextPermSlot + p.permTables > MAX_PERM_TABLES) {
                    PERM_ALLOC.clear();
                    nextPermSlot = 0;
                    ATLAS_EVICTIONS.incrementAndGet();
                }
                if (!uploadPermutationSlice(p.permBytes, nextPermSlot, p.permTables)) {
                    onNativeFailure();
                    return null;
                }
                PERM_ALLOC.put(p.permKey, nextPermSlot);
                nextPermSlot += p.permTables;
            }

            if (!GRAPH_ALLOC.containsKey(p.opKey)) {
                if (p.opCount > MAX_TOTAL_GRAPH_NODES) return null;
                if (nextGraphNodeSlot + p.opCount > MAX_TOTAL_GRAPH_NODES) {
                    GRAPH_ALLOC.clear();
                    nextGraphNodeSlot = 0;
                    ATLAS_EVICTIONS.incrementAndGet();
                }
                if (!uploadGraphSlice(frame.uploadA(p.opBytes), nextGraphNodeSlot, p.opCount)) {
                    onNativeFailure();
                    return null;
                }
                GRAPH_ALLOC.put(p.opKey, nextGraphNodeSlot);
                nextGraphNodeSlot += p.opCount;
            }

            if (p.splineKey != null && !SPLINE_ALLOC.containsKey(p.splineKey)) {
                if (p.splineNodeCount > MAX_TOTAL_SPLINE_NODES || p.splineTableCount > MAX_TOTAL_SPLINE_TABLES) return null;
                if (nextSplineNodeSlot + p.splineNodeCount > MAX_TOTAL_SPLINE_NODES
                        || nextSplineTableSlot + p.splineTableCount > MAX_TOTAL_SPLINE_TABLES) {
                    SPLINE_ALLOC.clear();
                    nextSplineNodeSlot = 0;
                    nextSplineTableSlot = 0;
                    ATLAS_EVICTIONS.incrementAndGet();
                }
                if (!uploadSplineSlice(frame.uploadA(p.splineNodeBytes), nextSplineNodeSlot, p.splineNodeCount,
                        frame.uploadB(p.splineTableBytes), nextSplineTableSlot, p.splineTableCount)) {
                    onNativeFailure();
                    return null;
                }
                SPLINE_ALLOC.put(p.splineKey, new SplineAllocation(nextSplineNodeSlot, nextSplineTableSlot));
                nextSplineNodeSlot += p.splineNodeCount;
                nextSplineTableSlot += p.splineTableCount;
            }

            int[] result = lookupRouter(p);
            if (result == null) return null; // cannot happen unless a part did not fit at all
            ATLAS_LOCK.readLock().lock(); // downgrade: keep the slots valid until dispatch completes
            return result;
        } finally {
            ATLAS_LOCK.writeLock().unlock();
        }
    }

    /** Caller holds the read or write lock. */
    private static int[] lookupRouter(RouterProgram p) {
        int permBase = 0;
        if (p.permTables > 0) {
            Integer v = PERM_ALLOC.get(p.permKey);
            if (v == null) return null;
            permBase = v;
        }
        Integer opBase = GRAPH_ALLOC.get(p.opKey);
        if (opBase == null) return null;
        int splineNode = 0;
        int splineTable = 0;
        if (p.splineKey != null) {
            SplineAllocation a = SPLINE_ALLOC.get(p.splineKey);
            if (a == null) return null;
            splineNode = a.nodeOffset();
            splineTable = a.tableOffset();
        }
        return new int[]{permBase, opBase, splineNode, splineTable};
    }

    public static boolean dispatchRouterBatch(
            ByteBuffer pointBuffer, int pointCount, ByteBuffer inputBuffer, int inputStride,
            ByteBuffer dataBuffer, int dataLen, int permBase,
            int opOffset, int opCount, int splineNodeBase, int splineTableBase, int levelJobs, int pipelineId,
            ByteBuffer outputBuffer, long samples) {
        long start = System.nanoTime();
        boolean ok = computeRouterBatch(pointBuffer, pointCount, inputBuffer, inputStride, dataBuffer, dataLen, permBase,
                opOffset, opCount, splineNodeBase, splineTableBase, levelJobs, pipelineId, outputBuffer);
        return finish(ok, start, samples);
    }

    private static volatile boolean gridNative = true;

    /**
     * Block program of BlockFill (router64.wgsl, op 22): like {@link #dispatchRouterBatch}, but the
     * f64 input block is the chunk's cell-corner grids ({@code gridLen} doubles), not columns.
     */
    public static boolean dispatchRouterGridBatch(
            ByteBuffer pointBuffer, int pointCount, ByteBuffer gridBuffer, int gridLen,
            ByteBuffer dataBuffer, int dataLen, int permBase,
            int opOffset, int opCount, int splineNodeBase, int splineTableBase, int levelJobs,
            ByteBuffer outputBuffer) {
        if (!gpuReady || !gridNative) return false;
        long start = System.nanoTime();
        boolean ok;
        try {
            ok = computeRouterGridBatch(pointBuffer, pointCount, gridBuffer, gridLen, dataBuffer, dataLen, permBase,
                    opOffset, opCount, splineNodeBase, splineTableBase, levelJobs, outputBuffer);
        } catch (UnsatisfiedLinkError e) {
            gridNative = false;
            LOGGER.warn("[RustGPU] GPU block densities need the rebuilt native library (cargo build); using the CPU");
            return false;
        }
        return finish(ok, start, pointCount);
    }

    private static native boolean computeRouterGridBatch(
            ByteBuffer pointBuffer, int pointCount, ByteBuffer gridBuffer, int gridLen,
            ByteBuffer dataBuffer, int dataLen, int permBase,
            int opOffset, int opCount, int splineNodeBase, int splineTableBase, int levelJobs,
            ByteBuffer outputBuffer);

    private static volatile boolean aquiferNative = true;

    /**
     * Aquifer nearest-cell search (aquifer.wgsl). points: x, y, z, 0 (i32) per block; cells:
     * header + locations as i32 x4; out: packed p1..p4 (i32) per block. At most
     * MAX_BATCH_ELEMENTS / 2 blocks per call.
     */
    public static boolean dispatchAquiferNearest(ByteBuffer points, int count, ByteBuffer cells, int cellVecs, ByteBuffer out) {
        if (!gpuReady || !aquiferNative) return false;
        long start = System.nanoTime();
        boolean ok;
        try {
            ok = computeAquiferNearest(points, count, cells, cellVecs, out);
        } catch (UnsatisfiedLinkError e) {
            aquiferNative = false;
            LOGGER.warn("[RustGPU] Aquifer GPU search needs the rebuilt native library (cargo build); using the CPU");
            return false;
        }
        if (!ok) {
            aquiferNative = false;
            String why;
            try {
                why = getCodegenError();
            } catch (Throwable t) {
                why = "";
            }
            LOGGER.warn("[RustGPU] Aquifer GPU search failed, using the CPU from now on {}", why == null ? "" : why);
            return finish(false, start, count);
        }
        return finish(true, start, count);
    }

    private static volatile boolean aquiferLayoutNative = true;

    /** False once the native library turned out not to have the layout search (old build). */
    public static boolean aquiferLayoutAvailable() {
        return aquiferLayoutNative;
    }

    /**
     * Aquifer search over a chunk layout (ChunkLayout order, no points buffer): blocks
     * offset..offset+count at origin (ox, oy, oz); geometry = cellW | cellH << 8 | cellCountY << 16.
     */
    public static boolean dispatchAquiferLayout(ByteBuffer cells, int cellVecs, int ox, int oy, int oz,
                                                int geometry, int offset, int count, ByteBuffer out) {
        if (!gpuReady || !aquiferLayoutNative) return false;
        long start = System.nanoTime();
        boolean ok;
        try {
            ok = computeAquiferLayout(cells, cellVecs, ox, oy, oz, geometry, offset, count, out);
        } catch (UnsatisfiedLinkError e) {
            aquiferLayoutNative = false;
            LOGGER.warn("[RustGPU] Aquifer layout search needs the rebuilt native library (cargo build); using the CPU");
            return false;
        }
        if (!ok) {
            aquiferLayoutNative = false;
            LOGGER.warn("[RustGPU] Aquifer layout search failed, using the CPU from now on");
            return finish(false, start, count);
        }
        return finish(true, start, count);
    }

    private static native boolean computeAquiferLayout(ByteBuffer cells, int cellVecs, int ox, int oy, int oz,
                                                       int geometry, int offset, int count, ByteBuffer out);

    private static native boolean computeAquiferNearest(ByteBuffer points, int count, ByteBuffer cells, int cellVecs, ByteBuffer out);

    public static boolean dispatchNoiseBatch(ByteBuffer inputBuffer, ByteBuffer outputBuffer, int elementCount) {
        long start = System.nanoTime();
        return finish(computeImprovedNoiseBatch(inputBuffer, outputBuffer, elementCount), start, elementCount);
    }

    public static boolean dispatchFusedNormalNoiseBatch(
            ByteBuffer pointBuffer, int pointCount, ByteBuffer octaveBuffer, int octaveCount,
            float valueFactor, ByteBuffer outputBuffer) {
        long start = System.nanoTime();
        boolean ok = computeFusedNormalNoiseBatch(pointBuffer, pointCount, octaveBuffer, octaveCount, valueFactor, outputBuffer);
        return finish(ok, start, (long) pointCount * octaveCount);
    }

    public static boolean dispatchFusedBlendedNoiseBatch(
            ByteBuffer pointBuffer, int pointCount, ByteBuffer octaveBuffer, ByteBuffer outputBuffer) {
        long start = System.nanoTime();
        boolean ok = computeFusedBlendedNoiseBatch(pointBuffer, pointCount, octaveBuffer, outputBuffer);
        return finish(ok, start, (long) pointCount * BLENDED_OCTAVES);
    }

    public static boolean dispatchFusedSplineBatch(
            ByteBuffer coordBuffer, int pointCount, int coordCount, int nodeOffset, int nodeCount,
            int tableOffset, ByteBuffer outputBuffer) {
        long start = System.nanoTime();
        boolean ok = computeFusedSplineBatch(coordBuffer, pointCount, coordCount, nodeOffset, nodeCount, tableOffset, outputBuffer);
        return finish(ok, start, (long) pointCount * nodeCount);
    }

    public static boolean dispatchFusedGraphBatch(
            ByteBuffer inputBuffer, int pointCount, int inputStride, int nodeOffset, int opCount,
            int yColOffset, ByteBuffer outputBuffer) {
        long start = System.nanoTime();
        boolean ok = computeFusedGraphBatch(inputBuffer, pointCount, inputStride, nodeOffset, opCount, yColOffset, outputBuffer);
        return finish(ok, start, (long) pointCount * opCount);
    }

    // ---------------------------------------------------------------------------------------
    // Natives
    // ---------------------------------------------------------------------------------------

    public static native boolean isGpuAvailable();

    public static native String getGpuName();

    public static native long getTotalQueueWaitMicros();

    /** Cross-thread coalescing counters: submits << 32 | jobs (see run_batch in lib.rs). */
    private static native long getCoalesceStats();

    /** First fatal native error message (wgpu writes to stderr, which never reaches latest.log). */
    private static native String getLastError();

    private static native boolean uploadPermutationSlice(byte[] packedTables, int startSlot, int tableCount);

    private static native boolean uploadSplineSlice(
            ByteBuffer nodeBuf, int nodeStart, int nodeCount, ByteBuffer tableBuf, int tableStart, int tableCount);

    private static native boolean uploadGraphSlice(ByteBuffer nodeBuf, int nodeStart, int nodeCount);

    private static native boolean computeImprovedNoiseBatch(ByteBuffer inputBuffer, ByteBuffer outputBuffer, int elementCount);

    private static native boolean computeFusedNormalNoiseBatch(
            ByteBuffer pointBuffer, int pointCount, ByteBuffer octaveBuffer, int octaveCount,
            float valueFactor, ByteBuffer outputBuffer);

    private static native boolean computeFusedBlendedNoiseBatch(
            ByteBuffer pointBuffer, int pointCount, ByteBuffer octaveBuffer, ByteBuffer outputBuffer);

    private static native boolean computeFusedSplineBatch(
            ByteBuffer coordBuffer, int pointCount, int coordCount, int nodeOffset, int nodeCount,
            int tableOffset, ByteBuffer outputBuffer);

    /** Double-precision router kernel (router64.wgsl). Inputs and outputs are f64. */
    private static native boolean computeRouterBatch(
            ByteBuffer pointBuffer, int pointCount, ByteBuffer inputBuffer, int inputStride,
            ByteBuffer dataBuffer, int dataLen, int permBase,
            int opOffset, int opCount, int splineNodeBase, int splineTableBase, int levelJobs, int pipelineId,
            ByteBuffer outputBuffer);

    /** Builds a per-program pipeline from generated WGSL (RouterCodegen); returns its id or -1. */
    private static native int nativeCreateRouterPipeline(String entryWgsl);

    private static native String getCodegenError();

    static int createRouterPipeline(String entryWgsl) {
        try {
            return nativeCreateRouterPipeline(entryWgsl);
        } catch (UnsatisfiedLinkError e) {
            return -1;
        }
    }

    static String codegenError() {
        try {
            String s = getCodegenError();
            return s == null || s.isEmpty() ? "unknown" : s;
        } catch (UnsatisfiedLinkError e) {
            return "native library too old";
        }
    }

    private static native boolean supportsRouterF64();

    private static native boolean computeFusedGraphBatch(
            ByteBuffer inputBuffer, int pointCount, int inputStride, int nodeOffset, int opCount,
            int yColOffset, ByteBuffer outputBuffer);
}