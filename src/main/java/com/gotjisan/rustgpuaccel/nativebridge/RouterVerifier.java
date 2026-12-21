package com.gotjisan.rustgpuaccel.nativebridge;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.util.concurrent.atomic.AtomicLong;

/**
 * Runtime check that a router program reproduces vanilla: the first {@link #WARMUP} GPU batches
 * of every program and then one in {@link #EVERY} are ALSO evaluated on the CPU and compared.
 * The CPU result is what gets used for a checked batch, so a mismatch never reaches the world.
 * After {@link #MAX_BAD_BATCHES} mismatching batches the program is switched to CPU for good.
 *
 * -Drustgpuaccel.verify=false disables the checks, -Drustgpuaccel.verifyEvery=N sets the rate.
 */
final class RouterVerifier {
    private static final Logger LOGGER = LoggerFactory.getLogger("rust_gpu_accel");

    static final boolean ENABLED = !"false".equalsIgnoreCase(System.getProperty("rustgpuaccel.verify"));
    static final int WARMUP = 16;
    static final int EVERY = Math.max(1, Integer.getInteger("rustgpuaccel.verifyEvery", 64));
    /**
     * Allowed difference relative to max(1, |cpu|). Double precision with possible FMA contraction
     * on the GPU differs from the JVM by ~1e-15; anything above 1e-9 means the maths differs.
     */
    static final double TOLERANCE = 1e-9;
    static final int MAX_BAD_BATCHES = 3;

    private final String name;
    private final AtomicLong gpuBatches = new AtomicLong();
    private final AtomicLong checkedBatches = new AtomicLong();
    private final AtomicLong checkedPoints = new AtomicLong();
    private final AtomicLong badPoints = new AtomicLong();
    private final AtomicLong badBatches = new AtomicLong();
    private volatile double maxDiff;
    private volatile boolean disabled;

    RouterVerifier(String name) {
        this.name = name;
    }

    boolean disabled() {
        return this.disabled;
    }

    /** Called once per GPU batch; true if this one must be cross-checked on the CPU. */
    boolean shouldCheck() {
        long n = this.gpuBatches.incrementAndGet();
        return ENABLED && (n <= WARMUP || n % EVERY == 0);
    }

    /** Compares; returns true when the GPU values are acceptable. */
    boolean compare(double[] gpu, double[] cpu, int len, int bx, int by, int bz) {
        long bad = 0;
        double worst = 0.0;
        int worstIdx = -1;
        for (int i = 0; i < len; i++) {
            double c = cpu[i];
            double g = gpu[i];
            double diff = Math.abs(g - c);
            boolean nanMismatch = Double.isNaN(g) != Double.isNaN(c);
            if (nanMismatch || diff > TOLERANCE * Math.max(1.0, Math.abs(c))) bad++;
            if (nanMismatch || diff > worst) {
                worst = nanMismatch ? Double.POSITIVE_INFINITY : diff;
                worstIdx = i;
            }
        }
        this.checkedBatches.incrementAndGet();
        this.checkedPoints.addAndGet(len);
        if (worst > this.maxDiff) this.maxDiff = worst;
        if (bad == 0) return true;

        this.badPoints.addAndGet(bad);
        long badB = this.badBatches.incrementAndGet();
        LOGGER.warn("[RustGPU] Verify MISMATCH {}: {} of {} points differ from vanilla (max diff {} at #{}: gpu={} cpu={}, batch origin {} {} {})",
                this.name, bad, len, worst, worstIdx,
                worstIdx >= 0 ? gpu[worstIdx] : Double.NaN, worstIdx >= 0 ? cpu[worstIdx] : Double.NaN, bx, by, bz);
        if (badB >= MAX_BAD_BATCHES && !this.disabled) {
            this.disabled = true;
            LOGGER.warn("[RustGPU] {} disabled: GPU results do not match vanilla, using the CPU for it from now on", this.name);
        }
        return false;
    }

    String describe() {
        long checked = this.checkedBatches.get();
        if (checked == 0) return "";
        return String.format(" | verified %d batches / %d pts, max diff %.3g, bad pts %d%s",
                checked, this.checkedPoints.get(), this.maxDiff, this.badPoints.get(), this.disabled ? " [DISABLED]" : "");
    }
}
