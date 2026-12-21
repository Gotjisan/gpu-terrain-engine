package com.gotjisan.rustgpuaccel.mixin;

import net.fabricmc.loader.api.FabricLoader;
import org.objectweb.asm.tree.ClassNode;
import org.spongepowered.asm.mixin.extensibility.IMixinConfigPlugin;
import org.spongepowered.asm.mixin.extensibility.IMixinInfo;

import java.util.List;
import java.util.Set;

public class RustGpuMixinPlugin implements IMixinConfigPlugin {
    private boolean hasCpuCoreMod;

    @Override
    public void onLoad(String mixinPackage) {
        // เช็กกับ FabricLoader ตั้งแต่ก่อนเกมโหลดคลาส ว่ามีมอด rust_cpu_accel อยู่ไหม
        this.hasCpuCoreMod = FabricLoader.getInstance().isModLoaded("rust_cpu_accel");
    }

    @Override
    public boolean shouldApplyMixin(String targetClassName, String mixinClassName) {
        // คืนค่า true = เปิดใช้งาน Mixin นี้เสมอ (หน้าจอ F3)
        if (mixinClassName.endsWith("DebugScreenOverlayMixin")) {
            return true;
        }

        // ถ้ามี rust_cpu_accel อยู่ (hasCpuCoreMod == true) ให้คืนค่า false เพื่อปิด Mixin คำนวณ Noise ของตัวนี้
        return !this.hasCpuCoreMod;
    }

    @Override public String getRefMapperConfig() { return null; }
    @Override public void acceptTargets(Set<String> myTargets, Set<String> otherTargets) {}
    @Override public List<String> getMixins() { return null; }
    @Override public void preApply(String targetClassName, ClassNode targetClass, String mixinClassName, IMixinInfo mixinInfo) {}
    @Override public void postApply(String targetClassName, ClassNode targetClass, String mixinClassName, IMixinInfo mixinInfo) {}
}