# GPU Biomes Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Do the biome search of the biomes step on the GPU, started ahead of time, with results identical to the game.

**Architecture:** When a chunk finishes structure starts, a helper thread works out the climate of its 4x4-chunk group (256 columns, once per column) with the game's own functions and hands the quantised integers to an integer-only compute shader that compares them with every biome entry. The biomes step reads the finished answers; if they are not there it never waits and uses a CPU path that computes the height-independent climate values once per column.

**Tech Stack:** Java 21, Fabric mixins, Rust, wgpu 23, WGSL.

**Spec:** docs/superpowers/specs/2026-12-26-gpu-biomes-design.md

**Change from the spec (steps 2-3):** the climate is computed on helper threads, not on the GPU. Only 16 columns per chunk are needed, so it is cheap there, the values are the game's own doubles (no rounding doubt), and the RX 6600 gets no extra f64 work. The GPU does the expensive part: 1,536 searches per chunk over the whole biome list.

## Global Constraints
- A worldgen thread never waits for the GPU in this step.
- No code copied from C2ME or its OpenCL module.
- Nether, End, blended chunks and other biome sources: the game's own code.
- Options: `-Drustgpuaccel.biomes=false`, `-Drustgpuaccel.biomesGpu=false`, `-Drustgpuaccel.biomeVerifyEvery=N`.
- At most 8 groups in flight, 256 groups kept.

## Review Focus
1. Two different biomes at equal distance: the game decides, not a mismatch (Task 1, Task 3 verify).
2. Climate values or biome lists outside 16 bits: marked / list refused, never wrapped (Task 1).
3. World heights other than 384: smaller groups, still inside the buffers (Task 2 `groupSide`).
4. Negative chunk coordinates: floorDiv/floorMod for groups (Task 2).
5. Old native library without the new entry point: CPU path, one log line (Task 2).

### Task 1: Shader and native entry
**Files:** create `native-rust/src/biome.wgsl`; modify `native-rust/src/lib.rs` (pipeline, JNI `computeBiomeBatch`, tests).
**Produces:** `computeBiomeBatch(ByteBuffer words, int wordCount, int quarts, int entries, int ny, int columnsAt, int depthsAt, ByteBuffer out) -> boolean`. Entry = 8 words: 6 x (min | max << 16) in order temperature, humidity, continentalness, erosion, weirdness, depth; offset squared; value id. Column = 5 words, depth = 1 word per quart, both i32. Output per quart: value id, or `0xFFFFFFFF` = undecided (tie between values, or distance above 32 bits).
- [ ] Test `biome_shader_matches_reference`: random entries and targets (some equal-distance pairs, some far away) against a u64 reference in Rust; every decided quart equal, every tie undecided.
- [ ] Run with a software Vulkan driver: fails (no pipeline). Implement. Passes.
- [ ] Mutation check: change one comparison in the shader, the test must fail.

### Task 2: Java search data and groups
**Files:** create `nativebridge/ClimateIndex.java` (no Minecraft types), `nativebridge/BiomePlan.java`, `nativebridge/ColumnMemo.java`; modify `NativeGpuBridge.java`.
**Produces:** `ClimateIndex.of(long[] params, int[] ids)` (13 longs per entry; null when out of range), `long distance(int entry, long[] target)`, `boolean tie(long[] target, int idA, int idB)`; `BiomePlan.of(RandomState, MultiNoiseBiomeSource)`; `void start(int chunkX, int chunkZ, int qy0, int ny)`; `short[] ready(...)`, `static int groupSide(int ny, int entries)`.
- [ ] Harness: packing round-trips, out-of-range refused, `groupSide(96)=4`, larger heights fit 32768 quarts.

### Task 3: Biomes step
**Files:** create `nativebridge/BiomeFill.java`, `mixin/BiomeStepMixin.java`, `mixin/ChunkBiomesMixin.java`, `mixin/StructureStartsMixin.java`, `mixin/MultiNoiseSourceInvoker.java`; modify the mixin config, `TwoPassFill.java` (log).
**Produces:** `BiomeFill.fill(...)`, `BiomeFill.structuresDone(...)`; self-check (first 32 chunks, then 1 in N; the game's result is used), time split of the game's own step when `profileWorldgen=true` and `biomes=false`.
- [ ] Compile all sources; check every injected method and descriptor against the 1.21.1 jar.

### Task 4: Docs and in-game runs
- [ ] README/MODRINTH: options and self-check. Numbers only after the runs.
- [ ] Runs by the user: verify every chunk; then `biomes=false`, `biomesGpu=false`, default, each with `profileWorldgen=true`.
- [ ] Decide the default from the numbers (spec: at least 50% less CPU time in this step, no machine slower).
