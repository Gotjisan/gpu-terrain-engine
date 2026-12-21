# GPU Terrain Engine

**GPU-accelerated world generation for Minecraft 1.21.1 (Fabric, Java 21).**
Moves the heaviest parts of terrain generation to your graphics card and keeps the result **block-identical** to what you would get without it.

Built as a Java 21 alternative for servers that cannot run the Java 25-only C2ME OpenCL module.

---

## What it does

During the **noise** step of chunk generation (the step that decides stone, air, water and lava), the work moves to the GPU:

- **Block densities** – the final density of every block in the chunk, interpolated on the GPU from the cell-corner values in vanilla's exact order. The CPU no longer walks the chunk block by block.
- **Terrain density corners** – the expensive noise maths at the corners of each cell, batched for groups of 3×3 chunks.
- **Aquifer search** – for every block that is not solid, finding the nearest underground water/lava cells.
- **Started early** – a chunk's GPU work starts as soon as the chunk reaches the biomes step, so the results are usually ready before the noise step needs them.

Ore veins and structure terrain adaptation (beardifier) still run on the CPU with vanilla's own code. Everything on the GPU is computed in **double precision** in the same order as vanilla / C2ME.

## Measured results

Chunky pre-generation, radius 1000 (16 129 chunks), same seed, new world each run.

| Machine | C2ME only | C2ME + GPU Terrain Engine |
|---|---|---|
| Desktop: RTX 5070, 16 worldgen threads | 34–38 s | **31–32 s** (about −10 to −18 %) |
| Server: i5-13500 + RX 6600, ~340-mod Cobblemon pack, 14 worldgen threads | 64 s | **61 s** with `gpuSmallCorners=true` (about −5 %) |

The mod speeds up the noise step only, which is less than half of the total chunk generation time in a big modpack (surface, features, structures and biomes are not touched). How much you gain depends on your GPU – mainly its 64-bit float speed and whether it is also busy rendering the game – and on your CPU.

**Tip:** C2ME's `globalExecutorParallelism` setting matters more than anything else. On the test server, raising it from 8 to 14 took the same pre-generation from 86 s to 61 s.

## Terrain stays identical

- With **C2ME** installed, the aquifer follows C2ME's own algorithm exactly (C2ME changes a few tie-break and fluid-update details compared to vanilla), so adding this mod never changes your world.
- Without C2ME it follows vanilla 1.21.1 exactly.
- The GPU and the CPU can round the very last digit of a density value differently (about 1 in 10¹⁵). This has not changed a single block in any test, and the checks below would catch it if it ever did.
- **Built-in self-checks:**
  - One chunk in 64 is regenerated the normal way and compared block by block.
  - For the first chunks of every session, every block's density and ore vein are compared with the normal generator, and the GPU aquifer search is compared with the CPU.
  - On any block difference, the GPU path turns itself off and the normal generator is used. The chunk is never written wrong.
- **Tested** with every chunk verified on both machines and with and without C2ME (about 15 000–30 000 chunks per configuration): 0 block differences.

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
| `-Drustgpuaccel.gpuDensity=false` | Keep block densities on the CPU and use the GPU only for the terrain corners and the aquifer search. Lightest GPU load. Use it if your GPU is weak at 64-bit floats or busy with other work |
| `-Drustgpuaccel.prefetch=false` | Do not start GPU work early in the biomes step. Saves a little memory and gives up some speed |
| `-Drustgpuaccel.prefetchMax=N` | How many chunks may have early GPU work waiting at once. Each one holds about 1.6 MB. Default: 64. Higher values were slower in testing |
| `-Drustgpuaccel.twoPass=false` | Keep only corner acceleration; turn off the GPU noise fill (densities and aquifer) |
| `-Drustgpuaccel.twoPassVerifyEvery=N` | Self-check one chunk in N (default 64; 1 = every chunk, slow) |
| `-Drustgpuaccel.profileWorldgen=true` | Log per-step timings every 30 s (for testing) |
| `-Drustgpuaccel.aquiferTimeoutMs=N` | Longest wait for the GPU per chunk before using the CPU (default 10000) |

Example (Windows `.bat`):

```
java -Xms16G -Xmx16G -Drustgpuaccel.gpuSmallCorners=true -jar fabric-server-launch.jar nogui
```

## Credits

- Aquifer logic in "C2ME mode" is derived from **[C2ME](https://github.com/RelativityMC/C2ME-fabric)** by ishland (MIT). Full notice in `THIRD_PARTY_NOTICES.txt` inside the jar.
- GPU code uses **wgpu** (Rust).

License: **MIT**.
