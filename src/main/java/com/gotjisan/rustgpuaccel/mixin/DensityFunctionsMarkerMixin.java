package com.gotjisan.rustgpuaccel.mixin;

import com.gotjisan.rustgpuaccel.nativebridge.MarkerInfo;
import net.minecraft.world.level.levelgen.DensityFunction;
import org.spongepowered.asm.mixin.Final;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Shadow;
import org.spongepowered.asm.mixin.Unique;

import java.lang.reflect.Field;
import java.lang.reflect.Modifier;

/** record Marker(Marker.Type type, DensityFunction wrapped) - read-only, no injections. */
@Mixin(targets = "net.minecraft.world.level.levelgen.DensityFunctions$Marker")
public abstract class DensityFunctionsMarkerMixin implements MarkerInfo {

    @Shadow @Final private DensityFunction wrapped;

    @Unique
    private static volatile Field rustgpu$typeField;
    @Unique
    private static volatile boolean rustgpu$typeResolved = false;

    @Override
    public DensityFunction rustgpu$markerWrapped() {
        return this.wrapped;
    }

    @Override
    public int rustgpu$markerKind() {
        try {
            if (!rustgpu$typeResolved) {
                Field found = null;
                for (Field f : this.getClass().getDeclaredFields()) {
                    if (!Modifier.isStatic(f.getModifiers()) && f.getType().isEnum()) {
                        f.setAccessible(true);
                        found = f;
                        break;
                    }
                }
                rustgpu$typeField = found;
                rustgpu$typeResolved = true;
            }
            Field tf = rustgpu$typeField;
            if (tf != null) {
                Object type = tf.get(this);
                // Serialized names ("interpolated", ...) are identical in dev and production;
                // enum constant names are remapped (intermediary) in a production environment.
                String key = type instanceof net.minecraft.util.StringRepresentable sr
                        ? sr.getSerializedName() : ((Enum<?>) type).name();
                return switch (key) {
                    case "interpolated", "Interpolated" -> INTERPOLATED;
                    case "flat_cache", "FlatCache" -> FLAT_CACHE;
                    case "cache_2d", "Cache2D" -> CACHE_2D;
                    case "cache_once", "CacheOnce" -> CACHE_ONCE;
                    case "cache_all_in_cell", "CacheAllInCell" -> CACHE_ALL_IN_CELL;
                    default -> UNKNOWN;
                };
            }
        } catch (Throwable ignored) {
        }
        return UNKNOWN;
    }
}
