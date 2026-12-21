package com.gotjisan.rustgpuaccel.nativebridge;

import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.levelgen.Aquifer;
import net.minecraft.world.level.levelgen.DensityFunction;

/**
 * Stand-in aquifer for pass 1 of the two-pass fill: records the final density the block state rule
 * hands it (into density[idx], set by the walk before each block) and answers null ("no aquifer
 * decision"), so the rule list falls through to the ore veinifier exactly as vanilla does whenever
 * the real aquifer returns null. Pass 2 then makes the real decisions.
 *
 * (Deciding here instead, as soon as a block's GPU result arrived, was measured: it skips most vein
 * evaluations but made pass 1 slower overall - 12.2-13 -> 17.2 ms per chunk - so it was removed.)
 */
public final class RecordingAquifer implements Aquifer {
    public int idx;
    public boolean called;
    private final double[] density;

    public RecordingAquifer(double[] density) {
        this.density = density;
    }

    @Override
    public BlockState computeSubstance(DensityFunction.FunctionContext context, double d) {
        this.density[this.idx] = d;
        this.called = true;
        return null;
    }

    @Override
    public boolean shouldScheduleFluidUpdate() {
        return false;
    }
}
