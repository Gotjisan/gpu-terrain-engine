package com.gotjisan.rustgpuaccel.nativebridge;

import net.minecraft.world.level.levelgen.DensityFunction;

public interface GraphNodeAccessor {
    int KIND_CLAMP = 1;
    int KIND_MAPPED = 2;
    int KIND_Y_GRADIENT = 3;
    int KIND_RANGE_CHOICE = 4;
    int KIND_CONSTANT = 5;
    int KIND_AP2 = 6;
    int KIND_MUL_OR_ADD = 7;

    int rustgpu$nodeKind();

    default int rustgpu$subOp() {
        return 0;
    }

    default DensityFunction rustgpu$child0() {
        return null;
    }

    default DensityFunction rustgpu$child1() {
        return null;
    }

    default DensityFunction rustgpu$child2() {
        return null;
    }

    default double rustgpu$param0() {
        return 0.0;
    }

    default double rustgpu$param1() {
        return 0.0;
    }

    default double rustgpu$param2() {
        return 0.0;
    }

    default double rustgpu$param3() {
        return 0.0;
    }
}