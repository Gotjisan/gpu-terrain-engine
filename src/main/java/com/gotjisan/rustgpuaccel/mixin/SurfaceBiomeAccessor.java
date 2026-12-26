package com.gotjisan.rustgpuaccel.mixin;

import net.minecraft.resources.ResourceKey;
import net.minecraft.world.level.biome.Biome;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.gen.Accessor;

import java.util.function.Predicate;

/** Surface condition: biome is one of ... (read by SurfacePlan / SurfaceFill). */
@Mixin(targets = "net.minecraft.world.level.levelgen.SurfaceRules$BiomeConditionSource")
public interface SurfaceBiomeAccessor {
    @Accessor("biomeNameTest")
    Predicate<ResourceKey<Biome>> rustgpu$biomeNameTest();
}
