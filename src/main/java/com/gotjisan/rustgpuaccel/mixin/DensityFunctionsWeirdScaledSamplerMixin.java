package com.gotjisan.rustgpuaccel.mixin;

import com.gotjisan.rustgpuaccel.nativebridge.WeirdSamplerInfo;
import net.minecraft.util.StringRepresentable;
import net.minecraft.world.level.levelgen.DensityFunction;
import org.spongepowered.asm.mixin.Final;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Shadow;
import org.spongepowered.asm.mixin.Unique;

import java.lang.reflect.Field;
import java.lang.reflect.Modifier;

/**
 * record WeirdScaledSampler(DensityFunction input, NoiseHolder noise, RarityValueMapper rarityValueMapper)
 * - read-only, no injections. The mapper enum is not accessible from here, so it is read
 * reflectively and identified by its serialized name ("type_1"/"type_2"), which - unlike enum
 * constant names - is the same in dev and in production (intermediary) environments.
 */
@Mixin(targets = "net.minecraft.world.level.levelgen.DensityFunctions$WeirdScaledSampler")
public abstract class DensityFunctionsWeirdScaledSamplerMixin implements WeirdSamplerInfo {

    @Shadow @Final private DensityFunction input;
    @Shadow @Final private DensityFunction.NoiseHolder noise;

    @Unique
    private static volatile Field rustgpu$mapperField;
    @Unique
    private static volatile boolean rustgpu$mapperResolved = false;

    @Override
    public DensityFunction rustgpu$weirdInput() {
        return this.input;
    }

    @Override
    public DensityFunction.NoiseHolder rustgpu$weirdNoise() {
        return this.noise;
    }

    @Override
    public int rustgpu$weirdType() {
        try {
            if (!rustgpu$mapperResolved) {
                Field found = null;
                for (Field f : this.getClass().getDeclaredFields()) {
                    if (!Modifier.isStatic(f.getModifiers()) && f.getType().isEnum()) {
                        f.setAccessible(true);
                        found = f;
                        break;
                    }
                }
                rustgpu$mapperField = found;
                rustgpu$mapperResolved = true;
            }
            Field mf = rustgpu$mapperField;
            if (mf != null && mf.get(this) instanceof StringRepresentable sr) {
                return switch (sr.getSerializedName()) {
                    case "type_1" -> TYPE_1;
                    case "type_2" -> TYPE_2;
                    default -> TYPE_UNKNOWN;
                };
            }
        } catch (Throwable ignored) {
        }
        return TYPE_UNKNOWN;
    }
}
