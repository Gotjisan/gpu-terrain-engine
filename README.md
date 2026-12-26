# GPU Terrain Engine

**GPU-accelerated world generation for Minecraft 1.21.1 (Fabric, Java 21).**
Moves the heaviest parts of terrain generation to your graphics card and keeps the result **block-identical** to what you would get without it.

Built as a Java 21 alternative for servers that cannot run the Java 25-only C2ME OpenCL module.

---

## What it does

During the **noise** step of chunk generation (the step that decides stone, air, water and lava), the work moves to the GPU:

- **Block densities** – the final density of every block in the chunk, interpolated on the GPU from the cell-corner values in vanilla's exact order. The CPU no longer walks the chunk block by block.
- **Terrain density corners** – the expensive noise maths at the corners of each cell, batched for groups of 3×3 chunks.
- **Started early** – a chunk's GPU work starts as soon as the chunk reaches the biomes step, so the results are usually ready before the noise step needs them.

The rest of the noise step stays on the CPU, but does far less work:

- **Aquifers** – whole groups of blocks (up to 16×12×16) are recognised as plain air or still water from the fluid levels around them. In testing, only about 2 500 of the 68 000 non-solid blocks in a chunk still needed the full aquifer calculation.
- **Ore veins and structure terrain (beardifier)** – vanilla's own code, asked only for blocks where it can change something.

The **surface** step (stone to grass, sand, deepslate, bedrock…) is faster too, on the CPU and with or without a GPU. It uses the game's own surface rules, including those of datapacks, but asks them only where the answer is not already known:

- Deep blocks whose rules always give the same block at that height are filled in directly.
- The biome of a block is looked up once per 4×4×4 group instead of for every block; biome borders still use the game's exact calculation.

The **biomes** step can use the GPU as well, but this is **off by default** (`-Drustgpuaccel.biomes=true`): it makes that step about 80 % cheaper, but it competes with the noise step for the GPU, and in testing the whole run was not faster (RX 6600: 54–56 s instead of 52–53 s).

Densities on the GPU are computed in **double precision** in the same order as vanilla / C2ME; the biome search uses whole numbers only, so it is exact.

## Measured results

Chunky pre-generation, radius 1000 (16 129 chunks), same seed, new world each run.

| Machine | C2ME only | C2ME + GPU Terrain Engine |
|---|---|---|
| Desktop: RTX 5070, 16-thread CPU, Chunky at 200 chunks at once (see tip) | 32 s (504 chunks/s) | **19 s** (849 chunks/s, about 1.7× as fast) |
| Same desktop, Chunky's default settings | 34–38 s | **24 s** |
| Same desktop, 371-mod Cobblemon server pack, 8 worldgen threads, Chunky at 200 | about 65 s | **40 s** (403 chunks/s, about −38 %; one run each) |
| Server: i5-13500 + RX 6600, 341-mod Cobblemon pack, 10 worldgen threads, Chunky at 200 | 69 s (one run) | **52–53 s** (two runs, about −24 %) |

The mod speeds up the noise and surface steps (features, structures, carvers and, by default, biomes are not touched), so the gain is smaller in big modpacks that spend most of their time on features and structures. How much you gain depends on your GPU – mainly its 64-bit float speed and whether it is also busy rendering the game – and on your CPU.

**Tips for pre-generation:**

- Start the server with `-Dchunky.maxWorkingCount=200`. By default Chunky asks for too few chunks at once to keep a fast setup busy: with this mod the desktop went from 24 s to 19 s (one run each; the 24 s run also had this mod's profiling switched on, so part of the gap may come from that). It needs more memory, and players will notice more lag while Chunky runs.
- C2ME's `globalExecutorParallelism` setting matters a lot too. On the test server, raising it from 8 to 14 took the same pre-generation from 86 s to 61 s.

## Terrain stays identical

- With **C2ME** installed, the aquifer gives exactly C2ME's results (C2ME changes a few tie-break and fluid-update details compared to vanilla), so adding this mod never changes your world.
- Without C2ME it follows vanilla 1.21.1 exactly.
- The GPU and the CPU can round the very last digit of a density value differently (about 1 in 10¹⁵). This has not changed a single block in any test, and the checks below would catch it if it ever did.
- **Built-in self-checks:**
  - One chunk in 64 is regenerated the normal way and compared block by block.
  - For the first chunks of every session, every block's density and ore vein are compared with the normal generator.
  - The GPU biomes step, if you turn it on, is checked too: the first 32 chunks and then 1 in 64 are also done by the game's own code. Where two biomes are exactly equally near, the game's own choice depends on what it searched before, so those are left to it.
  - The surface step is checked the same way: the first 32 chunks and then 1 in 64 are redone by the game's own code and compared (blocks, heightmaps, fluid updates).
  - On any block difference, the part that caused it turns itself off and the normal generator is used. The chunk is never written wrong.
- **Tested** with C2ME and every single chunk verified (16 129 chunks): 0 block differences. The aquifer rules were also checked separately on 47 million randomly generated blocks, for both the vanilla and the C2ME variant.

## Requirements

- Minecraft **1.21.1**, Fabric Loader, **Java 21+**
- **Windows x64** (Linux / macOS: not yet – the mod loads but stays on the CPU)
- A GPU with **64-bit float (f64) support** through Vulkan or DirectX 12 – most NVIDIA and AMD desktop GPUs.
- Recommended: **C2ME** (works without it too)

No GPU, unsupported GPU, or a GPU that fails? The mod falls back to normal generation automatically. It is server-side: clients do not need it.

### Windows blocks the GPU library ("An Application Control policy has blocked this file")

The GPU code ships as a native library (`rust_gpu_accel.dll`) that the mod unpacks to the temp folder at startup. On some Windows 11 machines **Smart App Control** (or an App Control / WDAC policy on managed PCs) refuses to load it because it is not code-signed. You will see this in the log:

```
[RustGPU] Failed to load native library, using CPU fallback
java.lang.UnsatisfiedLinkError: ...\rust_gpu_accel.dll: An Application Control policy has blocked this file
```

The server keeps running normally, just without the GPU. To use the GPU:

1. Open **Windows Security → App & browser control → Smart App Control settings** and set it to **Off**.
   (Windows does not let you turn Smart App Control back on without resetting Windows – decide whether that is acceptable for your machine.)
2. On a managed PC with an App Control / WDAC policy instead, ask the administrator to allow the file (or the folder it is unpacked to).
3. Restart the server. The log should now show `[RustGPU] Initialized compute pipeline on GPU: <your GPU>`.

Antivirus software can also quarantine the DLL; if the log shows a different load error, check your antivirus history and add an exception.

## Compatibility

- ✅ C2ME (including its DFC compiler), Noisium, Lithium, ScalableLux
- ✅ Datapacks / mods that change the vanilla noise router (they still go through the same checks)
- ⚠️ Mods that inject code into `NoiseBasedChunkGenerator.doFill` itself would be skipped by the faster fill. If terrain looks different with such a mod, disable the fill with `-Drustgpuaccel.twoPass=false`.
- ❌ Not useful with Terra (PolyhedralDev) or other generators that replace the vanilla noise generator – nothing to accelerate there. Not affiliated with Terra.

## Options (JVM flags)

Add these to your server's start command, before `-jar`. The defaults are fine for most setups.

| Flag | Effect |
|---|---|
| `-Drustgpuaccel.disable=true` | Turn the whole mod off |
| `-Drustgpuaccel.gpuSmallCorners=true` | Also compute the small corner grids (noodle caves, ore veins) on the GPU. **Recommended for dedicated servers** whose GPU does not render a game; slower on a desktop that plays and generates at the same time. Default: off |
| `-Drustgpuaccel.gpuDensity=false` | Keep block densities on the CPU and use the GPU only for the terrain corners. Lightest GPU load. Use it if your GPU is weak at 64-bit floats or busy with other work |
| `-Drustgpuaccel.prefetch=false` | Do not start GPU work early in the biomes step. Saves a little memory and gives up some speed |
| `-Drustgpuaccel.prefetchMax=N` | How many chunks may have early GPU work waiting at once. Each one holds about 1.6 MB. Default: 64. Higher values were slower in testing |
| `-Drustgpuaccel.twoPass=false` | Keep only corner acceleration; turn off the faster noise fill (GPU densities and the new aquifer code) |
| `-Drustgpuaccel.surface=false` | Use the game's own surface step |
| `-Drustgpuaccel.biomes=true` | Search biomes on the GPU (experimental, default off). For dimensions built like the overworld only; not with TerraBlender |
| `-Drustgpuaccel.biomesGpu=false` | With `biomes=true`: stay on the CPU and only skip the repeated climate work |
| `-Drustgpuaccel.twoPassVerifyEvery=N` | Self-check one chunk in N, for the biomes, noise and surface steps (default 64; 1 = every chunk, slow) |
| `-Drustgpuaccel.profileWorldgen=true` | Log per-step timings every 30 s (for testing) |
| `-Drustgpuaccel.aquiferTimeoutMs=N` | Longest wait for the GPU per chunk before using the CPU (default 10000) |

Example (Windows `.bat`):

```
java -Xms16G -Xmx16G -Drustgpuaccel.gpuSmallCorners=true -jar fabric-server-launch.jar nogui
```

## Credits

- With C2ME installed, the aquifer reproduces the behaviour of **[C2ME](https://github.com/RelativityMC/C2ME-fabric)** by ishland; an earlier version of that code was derived from C2ME (MIT). Full notice in `THIRD_PARTY_NOTICES.txt` inside the jar.
- GPU code uses **wgpu** (Rust).

License: **MIT**.
