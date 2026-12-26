//! Rust GPU Accel - native side (wgpu compute + JNI).

use jni::objects::{JByteArray, JByteBuffer, JClass, JString};
use jni::sys::{jboolean, jfloat, jint, jlong, jstring, JNI_FALSE, JNI_TRUE};
use jni::JNIEnv;
use std::cell::RefCell;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock, RwLock};
use std::time::{Duration, Instant};

// 16384 covers a full chunk grid even for 4064-block-tall worlds (5*5*509 = 12725).
// Was 65536: 16 slots then reserved ~185 MB of VRAM for batches that never exceed ~1.2k points.
const MAX_BATCH_ELEMENTS: usize = 16384; // keep in sync with NativeGpuBridge.java
                                         // NOTE: keep in sync with NativeGpuBridge.java
const MAX_PERM_TABLES: usize = 8192; // 8192 * 512 * 4 B = 16 MB VRAM
const MAX_FUSED_OCTAVES: usize = 64;
/// Router programs: noise descriptors + their octave entries share the octave buffer.
const MAX_ROUTER_OCTAVE_ENTRIES: usize = 1024; // keep in sync with NativeGpuBridge.java
/// Doubles in a router program's f64 data block (lives in the 32 KB octave buffer).
const MAX_ROUTER_DATA: usize = 8192; // keep in sync with NativeGpuBridge.java
/// Level-parallel noise pre-pass (router64_levels): the per-slot level buffer holds
/// jobs * points f64 values. 2M entries = 16 MB per slot: a 3x3-chunk corner group
/// (8281 points) with ~150 jobs fits.
const LEVEL_BUFFER_ENTRIES: usize = 2 * 1024 * 1024;
const LEVEL_MAX_JOBS: usize = 512; // keep in sync with NativeGpuBridge.java
/// @workgroup_size of main_router64 (router64.wgsl).
const ROUTER64_WORKGROUP_SIZE: u32 = 16;
const MAX_SPLINE_COORDS: usize = 32;
const MAX_TOTAL_SPLINE_NODES: usize = 65536; // 1 MB VRAM
const MAX_TOTAL_SPLINE_TABLES: usize = 262144; // 2 MB VRAM
const MAX_TOTAL_GRAPH_NODES: usize = 65536; // 1 MB VRAM
const BLENDED_OCTAVES: usize = 40;

const INPUT_STRIDE: usize = 32;
const FUSED_POINT_STRIDE: usize = 16;
const FUSED_OCTAVE_STRIDE: usize = 32;
const BLENDED_OCTAVE_STRIDE: usize = 48;
const SPLINE_NODE_STRIDE: usize = 16;
const SPLINE_TABLE_STRIDE: usize = 8;
const GRAPH_NODE_STRIDE: usize = 16;
const PERM_ENTRIES: usize = 512;
const NUM_BUFFER_SLOTS: usize = 16;
const WORKGROUP_SIZE: u32 = 64;
const REQUIRED_STORAGE_BUFFERS: u32 = 11;

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct FusedUniforms {
    point_count: u32,
    octave_count: u32,
    value_factor: f32,
    extra_count: u32,
    node_offset: u32,
    table_offset: u32,
    spline_node_base: u32,
    spline_table_base: u32,
}

impl FusedUniforms {
    fn new(point_count: usize) -> Self {
        Self {
            point_count: point_count as u32,
            octave_count: 0,
            value_factor: 1.0,
            extra_count: 0,
            node_offset: 0,
            table_offset: 0,
            spline_node_base: 0,
            spline_table_base: 0,
        }
    }
}

struct BufferSlot {
    input_buffer: wgpu::Buffer,
    output_buffer: wgpu::Buffer,
    staging_buffer: wgpu::Buffer,
    fused_point_buffer: wgpu::Buffer,
    fused_octave_buffer: wgpu::Buffer,
    fused_uniform_buffer: wgpu::Buffer,
    blended_octave_buffer: wgpu::Buffer,
    spline_coord_buffer: wgpu::Buffer,
    /// f64 noise level values written by router64_levels and summed by main_router64.
    level_buffer: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    map_state: Arc<AtomicU8>,
    lock: Mutex<()>,
}

struct GpuContext {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    fused_pipeline: wgpu::ComputePipeline,
    blended_pipeline: wgpu::ComputePipeline,
    spline_pipeline: wgpu::ComputePipeline,
    graph_pipeline: wgpu::ComputePipeline,
    /// Double-precision router kernel (router64.wgsl); None when the adapter lacks SHADER_F64.
    router_pipeline: Option<wgpu::ComputePipeline>,
    /// Level-parallel noise pre-pass for router programs (same module).
    router_levels_pipeline: Option<wgpu::ComputePipeline>,
    /// Nearest biome entry per 4x4x4 group (biome.wgsl).
    biome_pipeline: wgpu::ComputePipeline,
    perm_buffer: wgpu::Buffer,
    perm_lock: Mutex<()>,
    spline_node_atlas: wgpu::Buffer,
    spline_table_atlas: wgpu::Buffer,
    spline_atlas_lock: Mutex<()>,
    graph_node_atlas: wgpu::Buffer,
    graph_atlas_lock: Mutex<()>,
    slots: [BufferSlot; NUM_BUFFER_SLOTS],
    next_slot: AtomicUsize,
    adapter_name: String,
    /// Shared layout, kept for per-program pipelines built later (RouterCodegen).
    pipeline_layout: wgpu::PipelineLayout,
}

static GPU_CONTEXT: OnceLock<Option<GpuContext>> = OnceLock::new();
static TOTAL_QUEUE_WAIT_NANOS: AtomicU64 = AtomicU64::new(0);
static GPU_FAILED: AtomicBool = AtomicBool::new(false);
/// Human-readable reason for the last fatal failure (wgpu stderr never reaches latest.log).
static LAST_ERROR: Mutex<String> = Mutex::new(String::new());
/// Per-program router pipelines generated from Java (RouterCodegen); index = pipeline id.
/// Leaked on purpose: there are only a handful and they must be &'static for queued jobs.
static PROGRAM_PIPELINES: RwLock<Vec<&'static wgpu::ComputePipeline>> = RwLock::new(Vec::new());
static PIPELINE_CREATE_LOCK: Mutex<()> = Mutex::new(());
static CODEGEN_ERROR: Mutex<String> = Mutex::new(String::new());

fn fail(msg: impl Into<String>) {
    let msg = msg.into();
    eprintln!("[RustGPU] {msg}");
    let mut g = LAST_ERROR.lock().unwrap_or_else(|e| e.into_inner());
    if g.is_empty() {
        *g = msg; // keep the FIRST error – later ones are usually consequences
    }
    GPU_FAILED.store(true, Ordering::SeqCst);
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

fn guarded<R>(default: R, f: impl FnOnce() -> R) -> R {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(v) => v,
        Err(payload) => {
            let msg = payload
                .downcast_ref::<&str>()
                .map(|s| s.to_string())
                .or_else(|| payload.downcast_ref::<String>().cloned())
                .unwrap_or_else(|| "unknown panic".to_string());
            fail(format!("panic in native call: {msg}"));
            default
        }
    }
}

fn to_usize(v: jint) -> Option<usize> {
    if v < 0 {
        None
    } else {
        Some(v as usize)
    }
}

fn jbool(b: bool) -> jboolean {
    if b {
        JNI_TRUE
    } else {
        JNI_FALSE
    }
}

fn direct_bytes<'a>(env: &JNIEnv, buf: &JByteBuffer, len: usize) -> Option<&'a [u8]> {
    if len == 0 {
        return None;
    }
    let cap = env.get_direct_buffer_capacity(buf).ok()?;
    if cap < len {
        return None;
    }
    let ptr = env.get_direct_buffer_address(buf).ok()?;
    if ptr.is_null() {
        return None;
    }
    Some(unsafe { std::slice::from_raw_parts(ptr, len) })
}

fn direct_bytes_mut<'a>(env: &JNIEnv, buf: &JByteBuffer, len: usize) -> Option<&'a mut [u8]> {
    if len == 0 {
        return None;
    }
    let cap = env.get_direct_buffer_capacity(buf).ok()?;
    if cap < len {
        return None;
    }
    let ptr = env.get_direct_buffer_address(buf).ok()?;
    if ptr.is_null() {
        return None;
    }
    Some(unsafe { std::slice::from_raw_parts_mut(ptr, len) })
}

fn healthy_gpu() -> Option<&'static GpuContext> {
    if GPU_FAILED.load(Ordering::Acquire) {
        return None;
    }
    get_gpu()
}

fn storage_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn uniform_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn make_buffer(
    device: &wgpu::Device,
    label: &str,
    size: usize,
    usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: size as u64,
        usage,
        mapped_at_creation: false,
    })
}

fn get_gpu() -> Option<&'static GpuContext> {
    GPU_CONTEXT
        .get_or_init(|| match catch_unwind(create_context) {
            Ok(ctx) => ctx,
            Err(_) => {
                eprintln!("[RustGPU] Panic occurred during wgpu context initialization");
                None
            }
        })
        .as_ref()
}

fn create_context() -> Option<GpuContext> {
    pollster::block_on(async {
        let instance = wgpu::Instance::default();
        let adapter = match instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
            })
            .await
        {
            Some(a) => a,
            None => {
                eprintln!("[RustGPU] No suitable GPU adapter found");
                return None;
            }
        };

        if !adapter
            .get_downlevel_capabilities()
            .flags
            .contains(wgpu::DownlevelFlags::COMPUTE_SHADERS)
        {
            eprintln!("[RustGPU] Adapter does not support compute shaders");
            return None;
        }

        let adapter_limits = adapter.limits();
        let perm_buffer_bytes = (MAX_PERM_TABLES * PERM_ENTRIES * 4) as u32;
        let spline_coord_bytes = (MAX_BATCH_ELEMENTS * MAX_SPLINE_COORDS * 4) as u32;
        let needed_binding = perm_buffer_bytes.max(spline_coord_bytes);

        if adapter_limits.max_storage_buffers_per_shader_stage < REQUIRED_STORAGE_BUFFERS
            || adapter_limits.max_storage_buffer_binding_size < needed_binding
        {
            eprintln!(
                "[RustGPU] Adapter limits too low: storage_buffers={}, max_binding_size={} (need {}, {})",
                adapter_limits.max_storage_buffers_per_shader_stage,
                adapter_limits.max_storage_buffer_binding_size,
                REQUIRED_STORAGE_BUFFERS,
                needed_binding
            );
            return None;
        }

        let adapter_name = adapter.get_info().name;
        // Start from the downlevel baseline: Limits::default() over-requests many unrelated
        // limits and makes request_device fail on weaker / integrated adapters.
        let mut limits =
            wgpu::Limits::downlevel_defaults().using_resolution(adapter_limits.clone());
        limits.max_storage_buffers_per_shader_stage = REQUIRED_STORAGE_BUFFERS;
        limits.max_storage_buffer_binding_size = needed_binding;
        limits.max_buffer_size = limits.max_buffer_size.max(needed_binding as u64);

        let (device, queue) = match adapter
            .request_device(
                &wgpu::DeviceDescriptor {
                    label: Some("RustGPU Accel Device"),
                    // f64 is needed for vanilla-exact router programs; request it when available.
                    required_features: adapter.features() & wgpu::Features::SHADER_F64,
                    required_limits: limits,
                    ..Default::default()
                },
                None,
            )
            .await
        {
            Ok(pair) => pair,
            Err(e) => {
                eprintln!("[RustGPU] Failed to request wgpu device: {e}");
                return None;
            }
        };

        device.on_uncaptured_error(Box::new(|err: wgpu::Error| {
            fail(format!("wgpu error, disabling GPU path: {err}"));
        }));

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Minecraft Multi-Octave, Spline & Graph Shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shader.wgsl").into()),
        });

        let storage_dst = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;

        let perm_buffer = make_buffer(
            &device,
            "VRAM Permutation Atlas",
            MAX_PERM_TABLES * PERM_ENTRIES * 4,
            storage_dst,
        );
        let spline_node_atlas = make_buffer(
            &device,
            "VRAM Spline Node Atlas",
            MAX_TOTAL_SPLINE_NODES * SPLINE_NODE_STRIDE,
            storage_dst,
        );
        let spline_table_atlas = make_buffer(
            &device,
            "VRAM Spline Table Atlas",
            MAX_TOTAL_SPLINE_TABLES * SPLINE_TABLE_STRIDE,
            storage_dst,
        );
        let graph_node_atlas = make_buffer(
            &device,
            "VRAM Graph Node Atlas",
            MAX_TOTAL_GRAPH_NODES * GRAPH_NODE_STRIDE,
            storage_dst,
        );

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Noise, Spline & Graph Bind Group Layout"),
            entries: &[
                storage_entry(0, true),
                storage_entry(1, true),
                storage_entry(2, false),
                storage_entry(3, true),
                storage_entry(4, true),
                uniform_entry(5),
                storage_entry(6, true),
                storage_entry(7, true),
                storage_entry(8, true),
                storage_entry(9, true),
                storage_entry(10, true),
                storage_entry(11, false),
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Noise, Spline & Graph Pipeline Layout"),
            bind_group_layouts: &[&bind_group_layout],
            push_constant_ranges: &[],
        });

        let make_pipeline = |label: &str, entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&pipeline_layout),
                module: &shader,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };

        let pipeline = make_pipeline("Single-Octave Compute Pipeline", "main");
        let fused_pipeline =
            make_pipeline("Fused NormalNoise Compute Pipeline", "main_fused_normal");
        let blended_pipeline =
            make_pipeline("Fused BlendedNoise Compute Pipeline", "main_fused_blended");
        let spline_pipeline =
            make_pipeline("Fused CubicSpline Compute Pipeline", "main_fused_spline");
        let graph_pipeline =
            make_pipeline("Fused DensityGraph Compute Pipeline", "main_fused_graph");
        let (router_pipeline, router_levels_pipeline) =
            if device.features().contains(wgpu::Features::SHADER_F64) {
                let module64 = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("Router f64 Shader"),
                    source: wgpu::ShaderSource::Wgsl(include_str!("router64.wgsl").into()),
                });
                let make64 = |label: &str, entry: &str| {
                    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                        label: Some(label),
                        layout: Some(&pipeline_layout),
                        module: &module64,
                        entry_point: Some(entry),
                        compilation_options: Default::default(),
                        cache: None,
                    })
                };
                (
                    Some(make64("Router f64 Program Pipeline", "main_router64")),
                    Some(make64("Router f64 Level Pre-pass Pipeline", "router64_levels")),
                )
            } else {
                eprintln!("[RustGPU] SHADER_F64 not supported: router programs disabled");
                (None, None)
            };

        let biome_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Biome Shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("biome.wgsl").into()),
        });
        let biome_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Biome Pipeline"),
            layout: Some(&pipeline_layout),
            module: &biome_module,
            entry_point: Some("main_biomes"),
            compilation_options: Default::default(),
            cache: None,
        });

        let slots = std::array::from_fn(|i| {
            let input_buffer = make_buffer(
                &device,
                &format!("Input Buffer Slot {i}"),
                MAX_BATCH_ELEMENTS * INPUT_STRIDE,
                storage_dst,
            );
            let output_buffer = make_buffer(
                &device,
                &format!("Output Buffer Slot {i}"),
                MAX_BATCH_ELEMENTS * 8, // f64 results for router programs
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            );
            let staging_buffer = make_buffer(
                &device,
                &format!("Staging Buffer Slot {i}"),
                MAX_BATCH_ELEMENTS * 8,
                wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            );
            let fused_point_buffer = make_buffer(
                &device,
                &format!("Fused Point Buffer Slot {i}"),
                MAX_BATCH_ELEMENTS * FUSED_POINT_STRIDE,
                storage_dst,
            );
            let fused_octave_buffer = make_buffer(
                &device,
                &format!("Fused Octave Buffer Slot {i}"),
                (MAX_FUSED_OCTAVES.max(MAX_ROUTER_OCTAVE_ENTRIES) * FUSED_OCTAVE_STRIDE)
                    .max(MAX_ROUTER_DATA * 8),
                storage_dst,
            );
            let fused_uniform_buffer = make_buffer(
                &device,
                &format!("Fused Uniform Buffer Slot {i}"),
                std::mem::size_of::<FusedUniforms>(),
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            );
            let blended_octave_buffer = make_buffer(
                &device,
                &format!("Blended Octave Buffer Slot {i}"),
                BLENDED_OCTAVES * BLENDED_OCTAVE_STRIDE,
                storage_dst,
            );
            let spline_coord_buffer = make_buffer(
                &device,
                &format!("Spline/Graph Input Buffer Slot {i}"),
                MAX_BATCH_ELEMENTS * MAX_SPLINE_COORDS * 4,
                storage_dst,
            );

            let level_buffer = make_buffer(
                &device,
                &format!("Router Level Buffer Slot {i}"),
                LEVEL_BUFFER_ENTRIES * 8,
                wgpu::BufferUsages::STORAGE,
            );

            let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(&format!("Bind Group Slot {i}")),
                layout: &bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: perm_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: input_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: output_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: fused_point_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: fused_octave_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: fused_uniform_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: blended_octave_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: spline_coord_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 8,
                        resource: spline_node_atlas.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 9,
                        resource: spline_table_atlas.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 10,
                        resource: graph_node_atlas.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 11,
                        resource: level_buffer.as_entire_binding(),
                    },
                ],
            });

            BufferSlot {
                input_buffer,
                output_buffer,
                staging_buffer,
                fused_point_buffer,
                fused_octave_buffer,
                fused_uniform_buffer,
                blended_octave_buffer,
                spline_coord_buffer,
                level_buffer,
                bind_group,
                map_state: Arc::new(AtomicU8::new(MAP_PENDING)),
                lock: Mutex::new(()),
            }
        });

        if GPU_FAILED.load(Ordering::Acquire) {
            return None;
        }

        Some(GpuContext {
            device,
            queue,
            pipeline,
            fused_pipeline,
            blended_pipeline,
            spline_pipeline,
            graph_pipeline,
            router_pipeline,
            router_levels_pipeline,
            biome_pipeline,
            perm_buffer,
            perm_lock: Mutex::new(()),
            spline_node_atlas,
            spline_table_atlas,
            spline_atlas_lock: Mutex::new(()),
            graph_node_atlas,
            graph_atlas_lock: Mutex::new(()),
            slots,
            next_slot: AtomicUsize::new(0),
            adapter_name,
            pipeline_layout,
        })
    })
}

fn acquire_slot(gpu: &GpuContext) -> (usize, MutexGuard<'_, ()>) {
    let wait_start = Instant::now();
    let base_idx = gpu.next_slot.fetch_add(1, Ordering::Relaxed);

    for offset in 0..NUM_BUFFER_SLOTS {
        let idx = (base_idx + offset) % NUM_BUFFER_SLOTS;
        if let Ok(guard) = gpu.slots[idx].lock.try_lock() {
            return (idx, guard);
        }
    }

    let fallback_idx = base_idx % NUM_BUFFER_SLOTS;
    let guard = lock(&gpu.slots[fallback_idx].lock);
    TOTAL_QUEUE_WAIT_NANOS.fetch_add(wait_start.elapsed().as_nanos() as u64, Ordering::Relaxed);
    (fallback_idx, guard)
}

const MAP_PENDING: u8 = 0;
const MAP_OK: u8 = 1;
const MAP_ERR: u8 = 2;

// ---------------------------------------------------------------------------------------
// Cross-thread batch coalescing
// ---------------------------------------------------------------------------------------
//
// Every batch used to do its own submit + map_async + poll(wait). With many worldgen threads
// that round trip cost ~1 ms even for a 128-point batch: the GPU work itself is tiny, the time
// is spent in submission/synchronisation, serialised inside wgpu. Now each worker only fills its
// slot and queues a job; ONE submitter thread takes every job that is waiting, records them all
// into a single command buffer, submits once, maps all staging buffers and polls once. While it
// waits for the GPU new jobs pile up and go out together in the next round - no artificial delay
// when the GPU is idle, natural batching when it is busy.
//
// Set the environment variable RUSTGPU_NO_COALESCE=1 to use the old per-thread path.

const JOB_PENDING: u8 = 0;
const JOB_OK: u8 = 1;
const JOB_ERR: u8 = 2;

struct JobState {
    state: Mutex<u8>,
    cv: Condvar,
}

impl JobState {
    fn finish(&self, v: u8) {
        *lock(&self.state) = v;
        self.cv.notify_all();
    }
}

/// Optional pre-pass dispatched before the main kernel of the same job (level-parallel noise).
type PrePass = Option<(&'static wgpu::ComputePipeline, u32)>;

struct Job {
    slot_idx: usize,
    pipeline: &'static wgpu::ComputePipeline,
    groups: u32,
    pre: PrePass,
    out_len: u64,
    done: Arc<JobState>,
}

struct Submitter {
    queue: Mutex<Vec<Job>>,
    cv: Condvar,
}

static SUBMITTER: OnceLock<Option<Arc<Submitter>>> = OnceLock::new();
static COALESCE_SUBMITS: AtomicU64 = AtomicU64::new(0);
static COALESCE_JOBS: AtomicU64 = AtomicU64::new(0);

fn submitter(gpu: &'static GpuContext) -> Option<&'static Arc<Submitter>> {
    SUBMITTER
        .get_or_init(|| {
            if std::env::var_os("RUSTGPU_NO_COALESCE").is_some() {
                return None;
            }
            let sub = Arc::new(Submitter {
                queue: Mutex::new(Vec::new()),
                cv: Condvar::new(),
            });
            let worker = sub.clone();
            std::thread::Builder::new()
                .name("RustGPU-submit".into())
                .spawn(move || submitter_loop(gpu, &worker))
                .ok()
                .map(|_| sub)
        })
        .as_ref()
}

fn submitter_loop(gpu: &'static GpuContext, sub: &Submitter) {
    loop {
        let jobs: Vec<Job> = {
            let mut q = lock(&sub.queue);
            while q.is_empty() {
                q = sub.cv.wait(q).unwrap_or_else(|e| e.into_inner());
            }
            std::mem::take(&mut *q)
        };
        COALESCE_SUBMITS.fetch_add(1, Ordering::Relaxed);
        COALESCE_JOBS.fetch_add(jobs.len() as u64, Ordering::Relaxed);

        let ok = matches!(
            catch_unwind(AssertUnwindSafe(|| execute_jobs(gpu, &jobs))),
            Ok(true)
        );
        if !ok && !GPU_FAILED.load(Ordering::Acquire) {
            fail("coalesced submit failed (panic or map error)");
        }
        for job in &jobs {
            let mapped = gpu.slots[job.slot_idx].map_state.load(Ordering::Acquire) == MAP_OK;
            job.done.finish(if ok && mapped { JOB_OK } else { JOB_ERR });
        }
    }
}

fn execute_jobs(gpu: &'static GpuContext, jobs: &[Job]) -> bool {
    let mut encoder = gpu
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    // Pass 1: every job's pre-pass (writes its slot's level buffer); pass 2: the main kernels.
    // Separate passes, so the level buffer writes are ordered before the reads.
    if jobs.iter().any(|j| j.pre.is_some()) {
        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: None,
            timestamp_writes: None,
        });
        for job in jobs {
            if let Some((pre, pre_groups)) = job.pre {
                cpass.set_pipeline(pre);
                cpass.set_bind_group(0, &gpu.slots[job.slot_idx].bind_group, &[]);
                cpass.dispatch_workgroups(pre_groups, 1, 1);
            }
        }
    }
    {
        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: None,
            timestamp_writes: None,
        });
        for job in jobs {
            cpass.set_pipeline(job.pipeline);
            cpass.set_bind_group(0, &gpu.slots[job.slot_idx].bind_group, &[]);
            cpass.dispatch_workgroups(job.groups, 1, 1);
        }
    }
    for job in jobs {
        let slot = &gpu.slots[job.slot_idx];
        encoder.copy_buffer_to_buffer(&slot.output_buffer, 0, &slot.staging_buffer, 0, job.out_len);
    }
    let submission = gpu.queue.submit(Some(encoder.finish()));

    for job in jobs {
        let slot = &gpu.slots[job.slot_idx];
        slot.map_state.store(MAP_PENDING, Ordering::Release);
        let cb_state = slot.map_state.clone();
        slot.staging_buffer
            .slice(0..job.out_len)
            .map_async(wgpu::MapMode::Read, move |r| {
                cb_state.store(if r.is_ok() { MAP_OK } else { MAP_ERR }, Ordering::Release);
            });
    }

    gpu.device.poll(wgpu::Maintain::wait_for(submission));
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        let pending = jobs
            .iter()
            .any(|j| gpu.slots[j.slot_idx].map_state.load(Ordering::Acquire) == MAP_PENDING);
        if !pending {
            return true;
        }
        if Instant::now() >= deadline {
            fail("staging buffer map timed out (device hung or lost?)");
            return false;
        }
        gpu.device.poll(wgpu::Maintain::Poll);
        std::thread::yield_now();
    }
}

fn run_batch(
    gpu: &'static GpuContext,
    pipeline: &'static wgpu::ComputePipeline,
    uniforms: &FusedUniforms,
    point_count: usize,
    out_stride: usize,
    pre: PrePass,
    out: &mut [u8],
    fill: impl FnOnce(&BufferSlot),
) -> bool {
    let out_len = point_count * out_stride;
    if out.len() < out_len || point_count == 0 || point_count > MAX_BATCH_ELEMENTS {
        return false;
    }
    // f64 router programs (out_stride 8) use @workgroup_size(16), see router64.wgsl.
    let wg = if out_stride == 8 { ROUTER64_WORKGROUP_SIZE } else { WORKGROUP_SIZE };
    let groups = (point_count as u32).div_ceil(wg);
    run_groups(gpu, pipeline, uniforms, groups, out_len, pre, out, fill)
}

/// One dispatch of `groups` workgroups; the first `out_len` bytes of the output buffer come back.
fn run_groups(
    gpu: &'static GpuContext,
    pipeline: &'static wgpu::ComputePipeline,
    uniforms: &FusedUniforms,
    groups: u32,
    out_len: usize,
    pre: PrePass,
    out: &mut [u8],
    fill: impl FnOnce(&BufferSlot),
) -> bool {
    let (slot_idx, _guard) = acquire_slot(gpu);
    let slot = &gpu.slots[slot_idx];

    fill(slot);
    gpu.queue
        .write_buffer(&slot.fused_uniform_buffer, 0, bytemuck::bytes_of(uniforms));

    let Some(sub) = submitter(gpu) else {
        return run_direct(gpu, pipeline, slot, groups, pre, out, out_len);
    };

    // The queued writes above are flushed by whichever submit comes next on this queue, which is
    // always the submitter's submit that carries this job (it can only take the job after this
    // push, and a submit flushes every write issued before it).
    let done = Arc::new(JobState {
        state: Mutex::new(JOB_PENDING),
        cv: Condvar::new(),
    });
    slot.map_state.store(MAP_PENDING, Ordering::Release);
    {
        let mut q = lock(&sub.queue);
        q.push(Job {
            slot_idx,
            pipeline,
            groups,
            pre,
            out_len: out_len as u64,
            done: done.clone(),
        });
    }
    sub.cv.notify_one();

    let deadline = Instant::now() + Duration::from_secs(10);
    let mut st = lock(&done.state);
    while *st == JOB_PENDING {
        let now = Instant::now();
        if now >= deadline {
            drop(st);
            fail("coalesced GPU job timed out");
            return false;
        }
        st = done
            .cv
            .wait_timeout(st, deadline - now)
            .map(|(g, _)| g)
            .unwrap_or_else(|e| e.into_inner().0);
    }
    let result = *st;
    drop(st);

    if result != JOB_OK {
        // Map failed or the submit panicked: the staging buffer may or may not be mapped.
        if slot.map_state.load(Ordering::Acquire) == MAP_OK {
            slot.staging_buffer.unmap();
        }
        return false;
    }
    let ok = !GPU_FAILED.load(Ordering::Acquire);
    if ok {
        let data = slot.staging_buffer.slice(0..out_len as u64).get_mapped_range();
        out[..out_len].copy_from_slice(&data);
    }
    slot.staging_buffer.unmap();
    ok
}

/// The old per-thread path: own submit, own map, own poll.
fn run_direct(
    gpu: &'static GpuContext,
    pipeline: &'static wgpu::ComputePipeline,
    slot: &BufferSlot,
    groups: u32,
    pre: PrePass,
    out: &mut [u8],
    out_len: usize,
) -> bool {
    let mut encoder = gpu
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    if let Some((pre_pipeline, pre_groups)) = pre {
        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: None,
            timestamp_writes: None,
        });
        cpass.set_pipeline(pre_pipeline);
        cpass.set_bind_group(0, &slot.bind_group, &[]);
        cpass.dispatch_workgroups(pre_groups, 1, 1);
    }
    {
        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: None,
            timestamp_writes: None,
        });
        cpass.set_pipeline(pipeline);
        cpass.set_bind_group(0, &slot.bind_group, &[]);
        cpass.dispatch_workgroups(groups, 1, 1);
    }
    encoder.copy_buffer_to_buffer(
        &slot.output_buffer,
        0,
        &slot.staging_buffer,
        0,
        out_len as u64,
    );
    let submission = gpu.queue.submit(Some(encoder.finish()));

    let slice = slot.staging_buffer.slice(0..out_len as u64);
    slot.map_state.store(MAP_PENDING, Ordering::Release);
    let cb_state = slot.map_state.clone();
    slice.map_async(wgpu::MapMode::Read, move |r| {
        cb_state.store(if r.is_ok() { MAP_OK } else { MAP_ERR }, Ordering::Release);
    });

    // poll(wait_for) only guarantees the GPU work is DONE. When several threads poll at the
    // same time, the map callback for THIS slot can be delivered by ANOTHER thread's poll a
    // moment later: wait (bounded) until the callback lands before touching the mapping.
    gpu.device.poll(wgpu::Maintain::wait_for(submission));
    let deadline = Instant::now() + Duration::from_secs(5);
    while slot.map_state.load(Ordering::Acquire) == MAP_PENDING {
        if Instant::now() >= deadline {
            fail("staging buffer map timed out (device hung or lost?)");
            return false;
        }
        gpu.device.poll(wgpu::Maintain::Poll);
        std::thread::yield_now();
    }

    match slot.map_state.load(Ordering::Acquire) {
        MAP_OK => {
            let ok = !GPU_FAILED.load(Ordering::Acquire);
            if ok {
                let data = slice.get_mapped_range();
                out[..out_len].copy_from_slice(&data);
            }
            slot.staging_buffer.unmap();
            ok
        }
        _ => {
            fail("staging buffer map_async failed");
            false
        }
    }
}

// ---------------------------------------------------------------------------------------
// JNI: info
// ---------------------------------------------------------------------------------------

#[no_mangle]
pub extern "system" fn Java_com_gotjisan_rustgpuaccel_nativebridge_NativeGpuBridge_isGpuAvailable<
    'local,
>(
    _env: JNIEnv<'local>,
    _class: JClass<'local>,
) -> jboolean {
    guarded(JNI_FALSE, || jbool(healthy_gpu().is_some()))
}

#[no_mangle]
pub extern "system" fn Java_com_gotjisan_rustgpuaccel_nativebridge_NativeGpuBridge_getGpuName<
    'local,
>(
    env: JNIEnv<'local>,
    _class: JClass<'local>,
) -> jstring {
    guarded(std::ptr::null_mut(), || {
        let name = get_gpu()
            .map(|g| g.adapter_name.as_str())
            .unwrap_or("None (CPU Fallback)");
        env.new_string(name)
            .map(|s| s.into_raw())
            .unwrap_or(std::ptr::null_mut())
    })
}

/// Coalescing stats: {submits, jobs} packed as submits << 32 | jobs (each saturating at u32).
#[no_mangle]
pub extern "system" fn Java_com_gotjisan_rustgpuaccel_nativebridge_NativeGpuBridge_getCoalesceStats<
    'local,
>(
    _env: JNIEnv<'local>,
    _class: JClass<'local>,
) -> jlong {
    let s = COALESCE_SUBMITS.load(Ordering::Relaxed).min(u32::MAX as u64);
    let j = COALESCE_JOBS.load(Ordering::Relaxed).min(u32::MAX as u64);
    ((s << 32) | j) as jlong
}

#[no_mangle]
pub extern "system" fn Java_com_gotjisan_rustgpuaccel_nativebridge_NativeGpuBridge_getTotalQueueWaitMicros<
    'local,
>(
    _env: JNIEnv<'local>,
    _class: JClass<'local>,
) -> jlong {
    (TOTAL_QUEUE_WAIT_NANOS.load(Ordering::Relaxed) / 1000) as jlong
}

#[no_mangle]
pub extern "system" fn Java_com_gotjisan_rustgpuaccel_nativebridge_NativeGpuBridge_getLastError<
    'local,
>(
    env: JNIEnv<'local>,
    _class: JClass<'local>,
) -> jstring {
    guarded(std::ptr::null_mut(), || {
        let msg = LAST_ERROR.lock().unwrap_or_else(|e| e.into_inner()).clone();
        env.new_string(msg)
            .map(|s| s.into_raw())
            .unwrap_or(std::ptr::null_mut())
    })
}

// ---------------------------------------------------------------------------------------
// JNI: atlas uploads
// ---------------------------------------------------------------------------------------

#[no_mangle]
pub extern "system" fn Java_com_gotjisan_rustgpuaccel_nativebridge_NativeGpuBridge_uploadPermutationSlice<
    'local,
>(
    env: JNIEnv<'local>,
    _class: JClass<'local>,
    packed_perms: JByteArray<'local>,
    start_slot: jint,
    table_count: jint,
) -> jboolean {
    guarded(JNI_FALSE, || {
        let ok = (|| -> Option<()> {
            let gpu = healthy_gpu()?;
            let start = to_usize(start_slot)?;
            let count = to_usize(table_count)?;
            if count == 0 || start.checked_add(count)? > MAX_PERM_TABLES {
                return None;
            }

            let raw = env.convert_byte_array(&packed_perms).ok()?;
            if raw.len() < count * 256 {
                return None;
            }

            thread_local! {
                static EXPANDED_SCRATCH: RefCell<Vec<u32>> = RefCell::new(Vec::new());
            }

            let _guard = lock(&gpu.perm_lock);
            let byte_offset = (start * PERM_ENTRIES * 4) as u64;
            EXPANDED_SCRATCH.with(|cell| {
                let mut expanded = cell.borrow_mut();
                let needed = count * PERM_ENTRIES;
                if expanded.len() < needed {
                    expanded.resize(needed, 0);
                }
                for (t, dst) in expanded[..needed]
                    .chunks_exact_mut(PERM_ENTRIES)
                    .enumerate()
                {
                    let src = &raw[t * 256..t * 256 + 256];
                    for (i, d) in dst.iter_mut().enumerate() {
                        *d = src[i & 255] as u32;
                    }
                }
                gpu.queue.write_buffer(
                    &gpu.perm_buffer,
                    byte_offset,
                    bytemuck::cast_slice(&expanded[..needed]),
                );
            });
            Some(())
        })();
        jbool(ok.is_some())
    })
}

#[no_mangle]
pub extern "system" fn Java_com_gotjisan_rustgpuaccel_nativebridge_NativeGpuBridge_uploadSplineSlice<
    'local,
>(
    env: JNIEnv<'local>,
    _class: JClass<'local>,
    node_buf: JByteBuffer<'local>,
    node_start: jint,
    node_count: jint,
    table_buf: JByteBuffer<'local>,
    table_start: jint,
    table_count: jint,
) -> jboolean {
    guarded(JNI_FALSE, || {
        let ok = (|| -> Option<()> {
            let gpu = healthy_gpu()?;
            let n_start = to_usize(node_start)?;
            let n_count = to_usize(node_count)?;
            let t_start = to_usize(table_start)?;
            let t_count = to_usize(table_count)?;
            if n_start.checked_add(n_count)? > MAX_TOTAL_SPLINE_NODES
                || t_start.checked_add(t_count)? > MAX_TOTAL_SPLINE_TABLES
            {
                return None;
            }

            let n_bytes = direct_bytes(&env, &node_buf, n_count * SPLINE_NODE_STRIDE)?;
            let t_bytes = direct_bytes(&env, &table_buf, t_count * SPLINE_TABLE_STRIDE)?;

            let _guard = lock(&gpu.spline_atlas_lock);
            gpu.queue.write_buffer(
                &gpu.spline_node_atlas,
                (n_start * SPLINE_NODE_STRIDE) as u64,
                n_bytes,
            );
            gpu.queue.write_buffer(
                &gpu.spline_table_atlas,
                (t_start * SPLINE_TABLE_STRIDE) as u64,
                t_bytes,
            );
            Some(())
        })();
        jbool(ok.is_some())
    })
}

#[no_mangle]
pub extern "system" fn Java_com_gotjisan_rustgpuaccel_nativebridge_NativeGpuBridge_uploadGraphSlice<
    'local,
>(
    env: JNIEnv<'local>,
    _class: JClass<'local>,
    node_buf: JByteBuffer<'local>,
    node_start: jint,
    node_count: jint,
) -> jboolean {
    guarded(JNI_FALSE, || {
        let ok = (|| -> Option<()> {
            let gpu = healthy_gpu()?;
            let n_start = to_usize(node_start)?;
            let n_count = to_usize(node_count)?;
            if n_start.checked_add(n_count)? > MAX_TOTAL_GRAPH_NODES {
                return None;
            }
            let n_bytes = direct_bytes(&env, &node_buf, n_count * GRAPH_NODE_STRIDE)?;

            let _guard = lock(&gpu.graph_atlas_lock);
            gpu.queue.write_buffer(
                &gpu.graph_node_atlas,
                (n_start * GRAPH_NODE_STRIDE) as u64,
                n_bytes,
            );
            Some(())
        })();
        jbool(ok.is_some())
    })
}

// ---------------------------------------------------------------------------------------
// JNI: compute
// ---------------------------------------------------------------------------------------

#[no_mangle]
pub extern "system" fn Java_com_gotjisan_rustgpuaccel_nativebridge_NativeGpuBridge_computeImprovedNoiseBatch<
    'local,
>(
    env: JNIEnv<'local>,
    _class: JClass<'local>,
    input_buf: JByteBuffer<'local>,
    output_buf: JByteBuffer<'local>,
    element_count: jint,
) -> jboolean {
    guarded(JNI_FALSE, || {
        let ok = (|| -> Option<bool> {
            let gpu = healthy_gpu()?;
            let count = to_usize(element_count)?;
            if count == 0 || count > MAX_BATCH_ELEMENTS {
                return None;
            }
            let input = direct_bytes(&env, &input_buf, count * INPUT_STRIDE)?;
            let out = direct_bytes_mut(&env, &output_buf, count * 4)?;

            let uniforms = FusedUniforms::new(count);
            Some(run_batch(
                gpu,
                &gpu.pipeline,
                &uniforms,
                count,
                4,
                None,
                out,
                |slot| {
                    gpu.queue.write_buffer(&slot.input_buffer, 0, input);
                },
            ))
        })();
        jbool(ok == Some(true))
    })
}

#[no_mangle]
pub extern "system" fn Java_com_gotjisan_rustgpuaccel_nativebridge_NativeGpuBridge_computeFusedNormalNoiseBatch<
    'local,
>(
    env: JNIEnv<'local>,
    _class: JClass<'local>,
    point_buf: JByteBuffer<'local>,
    point_count: jint,
    octave_buf: JByteBuffer<'local>,
    octave_count: jint,
    value_factor: jfloat,
    output_buf: JByteBuffer<'local>,
) -> jboolean {
    guarded(JNI_FALSE, || {
        let ok = (|| -> Option<bool> {
            let gpu = healthy_gpu()?;
            let p_count = to_usize(point_count)?;
            let o_count = to_usize(octave_count)?;
            if p_count == 0
                || p_count > MAX_BATCH_ELEMENTS
                || o_count == 0
                || o_count > MAX_FUSED_OCTAVES
            {
                return None;
            }
            let pts = direct_bytes(&env, &point_buf, p_count * FUSED_POINT_STRIDE)?;
            let octs = direct_bytes(&env, &octave_buf, o_count * FUSED_OCTAVE_STRIDE)?;
            let out = direct_bytes_mut(&env, &output_buf, p_count * 4)?;

            let mut uniforms = FusedUniforms::new(p_count);
            uniforms.octave_count = o_count as u32;
            uniforms.value_factor = value_factor;

            Some(run_batch(
                gpu,
                &gpu.fused_pipeline,
                &uniforms,
                p_count,
                4,
                None,
                out,
                |slot| {
                    gpu.queue.write_buffer(&slot.fused_point_buffer, 0, pts);
                    gpu.queue.write_buffer(&slot.fused_octave_buffer, 0, octs);
                },
            ))
        })();
        jbool(ok == Some(true))
    })
}

#[no_mangle]
pub extern "system" fn Java_com_gotjisan_rustgpuaccel_nativebridge_NativeGpuBridge_computeFusedBlendedNoiseBatch<
    'local,
>(
    env: JNIEnv<'local>,
    _class: JClass<'local>,
    point_buf: JByteBuffer<'local>,
    point_count: jint,
    octave_buf: JByteBuffer<'local>,
    output_buf: JByteBuffer<'local>,
) -> jboolean {
    guarded(JNI_FALSE, || {
        let ok = (|| -> Option<bool> {
            let gpu = healthy_gpu()?;
            let p_count = to_usize(point_count)?;
            if p_count == 0 || p_count > MAX_BATCH_ELEMENTS {
                return None;
            }
            let pts = direct_bytes(&env, &point_buf, p_count * FUSED_POINT_STRIDE)?;
            let octs = direct_bytes(&env, &octave_buf, BLENDED_OCTAVES * BLENDED_OCTAVE_STRIDE)?;
            let out = direct_bytes_mut(&env, &output_buf, p_count * 4)?;

            let mut uniforms = FusedUniforms::new(p_count);
            uniforms.octave_count = BLENDED_OCTAVES as u32;

            Some(run_batch(
                gpu,
                &gpu.blended_pipeline,
                &uniforms,
                p_count,
                4,
                None,
                out,
                |slot| {
                    gpu.queue.write_buffer(&slot.fused_point_buffer, 0, pts);
                    gpu.queue.write_buffer(&slot.blended_octave_buffer, 0, octs);
                },
            ))
        })();
        jbool(ok == Some(true))
    })
}

#[no_mangle]
pub extern "system" fn Java_com_gotjisan_rustgpuaccel_nativebridge_NativeGpuBridge_computeFusedSplineBatch<
    'local,
>(
    env: JNIEnv<'local>,
    _class: JClass<'local>,
    coord_buf: JByteBuffer<'local>,
    point_count: jint,
    coord_count: jint,
    node_offset: jint,
    node_count: jint,
    table_offset: jint,
    output_buf: JByteBuffer<'local>,
) -> jboolean {
    guarded(JNI_FALSE, || {
        let ok = (|| -> Option<bool> {
            let gpu = healthy_gpu()?;
            let p_count = to_usize(point_count)?;
            let c_count = to_usize(coord_count)?;
            let n_off = to_usize(node_offset)?;
            let n_count = to_usize(node_count)?;
            let t_off = to_usize(table_offset)?;
            if p_count == 0
                || p_count > MAX_BATCH_ELEMENTS
                || c_count == 0
                || c_count > MAX_SPLINE_COORDS
                || n_count == 0
                || n_off.checked_add(n_count)? > MAX_TOTAL_SPLINE_NODES
                || t_off >= MAX_TOTAL_SPLINE_TABLES
            {
                return None;
            }
            let coords = direct_bytes(&env, &coord_buf, p_count * c_count * 4)?;
            let out = direct_bytes_mut(&env, &output_buf, p_count * 4)?;

            let mut uniforms = FusedUniforms::new(p_count);
            uniforms.octave_count = n_count as u32;
            uniforms.extra_count = c_count as u32;
            uniforms.node_offset = n_off as u32;
            uniforms.table_offset = t_off as u32;

            Some(run_batch(
                gpu,
                &gpu.spline_pipeline,
                &uniforms,
                p_count,
                4,
                None,
                out,
                |slot| {
                    gpu.queue.write_buffer(&slot.spline_coord_buffer, 0, coords);
                },
            ))
        })();
        jbool(ok == Some(true))
    })
}

#[no_mangle]
pub extern "system" fn Java_com_gotjisan_rustgpuaccel_nativebridge_NativeGpuBridge_computeFusedGraphBatch<
    'local,
>(
    env: JNIEnv<'local>,
    _class: JClass<'local>,
    input_buf: JByteBuffer<'local>,
    point_count: jint,
    input_stride: jint,
    node_offset: jint,
    op_count: jint,
    y_col_offset: jint,
    output_buf: JByteBuffer<'local>,
) -> jboolean {
    guarded(JNI_FALSE, || {
        let ok = (|| -> Option<bool> {
            let gpu = healthy_gpu()?;
            let p_count = to_usize(point_count)?;
            let stride = to_usize(input_stride)?;
            let n_off = to_usize(node_offset)?;
            let n_count = to_usize(op_count)?;
            let y_col = if y_col_offset == -1 {
                u32::MAX
            } else {
                let y = to_usize(y_col_offset)?;
                if y >= stride {
                    return None;
                }
                y as u32
            };
            if p_count == 0
                || p_count > MAX_BATCH_ELEMENTS
                || stride == 0
                || stride > MAX_SPLINE_COORDS
                || n_count == 0
                || n_off.checked_add(n_count)? > MAX_TOTAL_GRAPH_NODES
            {
                return None;
            }
            let input = direct_bytes(&env, &input_buf, p_count * stride * 4)?;
            let out = direct_bytes_mut(&env, &output_buf, p_count * 4)?;

            let mut uniforms = FusedUniforms::new(p_count);
            uniforms.octave_count = n_count as u32;
            uniforms.extra_count = stride as u32;
            uniforms.node_offset = n_off as u32;
            uniforms.table_offset = y_col;

            Some(run_batch(
                gpu,
                &gpu.graph_pipeline,
                &uniforms,
                p_count,
                4,
                None,
                out,
                |slot| {
                    gpu.queue.write_buffer(&slot.spline_coord_buffer, 0, input);
                },
            ))
        })();
        jbool(ok == Some(true))
    })
}

/// Builds a pipeline for one router program: router64.wgsl + the generated `main_prog` entry
/// point. Shader errors are caught in an error scope (they must not disable the GPU path); the
/// message is kept for getCodegenError. Returns the pipeline id, or -1.
#[no_mangle]
pub extern "system" fn Java_com_gotjisan_rustgpuaccel_nativebridge_NativeGpuBridge_nativeCreateRouterPipeline<
    'local,
>(
    mut env: JNIEnv<'local>,
    _class: JClass<'local>,
    entry_src: JString<'local>,
) -> jint {
    guarded(-1, || {
        let Some(gpu) = healthy_gpu() else {
            return -1;
        };
        if gpu.router_pipeline.is_none() {
            return -1;
        }
        let entry: String = match env.get_string(&entry_src) {
            Ok(s) => s.into(),
            Err(e) => {
                *lock(&CODEGEN_ERROR) = format!("bad source string: {e}");
                return -1;
            }
        };
        let full = format!("{}\n{}", include_str!("router64.wgsl"), entry);

        let _g = lock(&PIPELINE_CREATE_LOCK);
        gpu.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = gpu.device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Router generated program"),
            source: wgpu::ShaderSource::Wgsl(full.into()),
        });
        let pipeline = gpu.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Router generated program pipeline"),
            layout: Some(&gpu.pipeline_layout),
            module: &module,
            entry_point: Some("main_prog"),
            compilation_options: Default::default(),
            cache: None,
        });
        if let Some(err) = pollster::block_on(gpu.device.pop_error_scope()) {
            *lock(&CODEGEN_ERROR) = err.to_string();
            return -1;
        }
        let leaked: &'static wgpu::ComputePipeline = Box::leak(Box::new(pipeline));
        let mut v = PROGRAM_PIPELINES.write().unwrap_or_else(|e| e.into_inner());
        v.push(leaked);
        (v.len() - 1) as jint
    })
}

#[no_mangle]
pub extern "system" fn Java_com_gotjisan_rustgpuaccel_nativebridge_NativeGpuBridge_getCodegenError<
    'local,
>(
    env: JNIEnv<'local>,
    _class: JClass<'local>,
) -> jstring {
    guarded(std::ptr::null_mut(), || {
        let msg = lock(&CODEGEN_ERROR).clone();
        env.new_string(msg)
            .map(|s| s.into_raw())
            .unwrap_or(std::ptr::null_mut())
    })
}

#[no_mangle]
pub extern "system" fn Java_com_gotjisan_rustgpuaccel_nativebridge_NativeGpuBridge_supportsRouterF64<
    'local,
>(
    _env: JNIEnv<'local>,
    _class: JClass<'local>,
) -> jboolean {
    guarded(JNI_FALSE, || {
        jbool(healthy_gpu().map_or(false, |g| g.router_pipeline.is_some()))
    })
}

/// Double-precision router program (router64.wgsl). Inputs (f64 columns), the program's f64 data
/// block and the results (f64) are all doubles; points are small f32 offsets from the origin
/// stored in the data header.
#[no_mangle]
pub extern "system" fn Java_com_gotjisan_rustgpuaccel_nativebridge_NativeGpuBridge_computeRouterBatch<
    'local,
>(
    env: JNIEnv<'local>,
    _class: JClass<'local>,
    point_buf: JByteBuffer<'local>,
    point_count: jint,
    input_buf: JByteBuffer<'local>,
    input_stride: jint,
    data_buf: JByteBuffer<'local>,
    data_len: jint,
    perm_base: jint,
    op_offset: jint,
    op_count: jint,
    spline_node_base: jint,
    spline_table_base: jint,
    level_jobs: jint,
    pipeline_id: jint,
    output_buf: JByteBuffer<'local>,
) -> jboolean {
    guarded(JNI_FALSE, || {
        let ok = (|| -> Option<bool> {
            let gpu = healthy_gpu()?;
            let interpreter = gpu.router_pipeline.as_ref()?;
            // A generated per-program pipeline if Java has one, else the interpreter.
            let pipeline: &'static wgpu::ComputePipeline = if pipeline_id >= 0 {
                PROGRAM_PIPELINES
                    .read()
                    .unwrap_or_else(|e| e.into_inner())
                    .get(pipeline_id as usize)
                    .copied()
                    .unwrap_or(interpreter)
            } else {
                interpreter
            };
            let jobs = to_usize(level_jobs)?;
            let p_count = to_usize(point_count)?;
            let stride = to_usize(input_stride)?;
            let d_len = to_usize(data_len)?;
            let p_base = to_usize(perm_base)?;
            let o_off = to_usize(op_offset)?;
            let o_count = to_usize(op_count)?;
            let sn_base = to_usize(spline_node_base)?;
            let st_base = to_usize(spline_table_base)?;
            if p_count == 0
                || p_count > MAX_BATCH_ELEMENTS
                || stride > MAX_SPLINE_COORDS
                || p_count * stride * 8 > MAX_BATCH_ELEMENTS * MAX_SPLINE_COORDS * 4
                || d_len < 8
                || d_len > MAX_ROUTER_DATA
                || p_base >= MAX_PERM_TABLES
                || o_count == 0
                || o_off.checked_add(o_count)? > MAX_TOTAL_GRAPH_NODES
                || sn_base > MAX_TOTAL_SPLINE_NODES
                || st_base > MAX_TOTAL_SPLINE_TABLES
            {
                return None;
            }
            let pts = direct_bytes(&env, &point_buf, p_count * FUSED_POINT_STRIDE)?;
            let inputs = if stride > 0 {
                Some(direct_bytes(&env, &input_buf, p_count * stride * 8)?)
            } else {
                None
            };
            let data = direct_bytes(&env, &data_buf, d_len * 8)?;
            let out = direct_bytes_mut(&env, &output_buf, p_count * 8)?;

            let mut uniforms = FusedUniforms::new(p_count);
            uniforms.octave_count = o_count as u32;
            uniforms.extra_count = stride as u32;
            uniforms.node_offset = o_off as u32;
            uniforms.table_offset = p_base as u32; // perm atlas slot of the program's table 0
            uniforms.spline_node_base = sn_base as u32;
            uniforms.spline_table_base = st_base as u32;

            // Level-parallel pre-pass when the batch fits the level buffer; value_factor tells
            // the main kernel whether the precomputed levels are valid (1) or not (0).
            let pre: PrePass = match gpu.router_levels_pipeline.as_ref() {
                Some(lp) if jobs > 0 && jobs <= LEVEL_MAX_JOBS && jobs * p_count <= LEVEL_BUFFER_ENTRIES => {
                    Some((lp, ((jobs * p_count) as u32).div_ceil(WORKGROUP_SIZE)))
                }
                _ => None,
            };
            uniforms.value_factor = if pre.is_some() { 1.0 } else { 0.0 };

            Some(run_batch(
                gpu,
                pipeline,
                &uniforms,
                p_count,
                8,
                pre,
                out,
                |slot| {
                    gpu.queue.write_buffer(&slot.fused_point_buffer, 0, pts);
                    if let Some(inp) = inputs {
                        gpu.queue.write_buffer(&slot.spline_coord_buffer, 0, inp);
                    }
                    gpu.queue.write_buffer(&slot.fused_octave_buffer, 0, data);
                },
            ))
        })();
        jbool(ok == Some(true))
    })
}

/// Block program (BlockFill): like computeRouterBatch, but binding 7 holds the chunk's cell-corner
/// grids (f64, read by op 22 at any index) instead of per-point input columns, and there is no
/// points buffer (point_buf is ignored): the kernel computes each block from its index.
#[no_mangle]
pub extern "system" fn Java_com_gotjisan_rustgpuaccel_nativebridge_NativeGpuBridge_computeRouterGridBatch<
    'local,
>(
    env: JNIEnv<'local>,
    _class: JClass<'local>,
    point_buf: JByteBuffer<'local>,
    point_count: jint,
    grid_buf: JByteBuffer<'local>,
    grid_len: jint,
    data_buf: JByteBuffer<'local>,
    data_len: jint,
    perm_base: jint,
    op_offset: jint,
    op_count: jint,
    spline_node_base: jint,
    spline_table_base: jint,
    level_jobs: jint,
    output_buf: JByteBuffer<'local>,
) -> jboolean {
    guarded(JNI_FALSE, || {
        let ok = (|| -> Option<bool> {
            let gpu = healthy_gpu()?;
            let pipeline: &'static wgpu::ComputePipeline = gpu.router_pipeline.as_ref()?;
            let jobs = to_usize(level_jobs)?;
            let p_count = to_usize(point_count)?;
            let g_len = to_usize(grid_len)?;
            let d_len = to_usize(data_len)?;
            let p_base = to_usize(perm_base)?;
            let o_off = to_usize(op_offset)?;
            let o_count = to_usize(op_count)?;
            let sn_base = to_usize(spline_node_base)?;
            let st_base = to_usize(spline_table_base)?;
            if p_count == 0
                || p_count > MAX_BATCH_ELEMENTS
                || g_len == 0
                || g_len * 8 > MAX_BATCH_ELEMENTS * MAX_SPLINE_COORDS * 4
                || d_len < 8
                || d_len > MAX_ROUTER_DATA
                || p_base >= MAX_PERM_TABLES
                || o_count == 0
                || o_off.checked_add(o_count)? > MAX_TOTAL_GRAPH_NODES
                || sn_base > MAX_TOTAL_SPLINE_NODES
                || st_base > MAX_TOTAL_SPLINE_TABLES
            {
                return None;
            }
            // No points: the kernel derives every block from its index (rdata[10..11], layout_point).
            let _ = &point_buf;
            let grid = direct_bytes(&env, &grid_buf, g_len * 8)?;
            let data = direct_bytes(&env, &data_buf, d_len * 8)?;
            let out = direct_bytes_mut(&env, &output_buf, p_count * 8)?;

            let mut uniforms = FusedUniforms::new(p_count);
            uniforms.octave_count = o_count as u32;
            uniforms.extra_count = 0;
            uniforms.node_offset = o_off as u32;
            uniforms.table_offset = p_base as u32;
            uniforms.spline_node_base = sn_base as u32;
            uniforms.spline_table_base = st_base as u32;

            let pre: PrePass = match gpu.router_levels_pipeline.as_ref() {
                Some(lp) if jobs > 0 && jobs <= LEVEL_MAX_JOBS && jobs * p_count <= LEVEL_BUFFER_ENTRIES => {
                    Some((lp, ((jobs * p_count) as u32).div_ceil(WORKGROUP_SIZE)))
                }
                _ => None,
            };
            uniforms.value_factor = if pre.is_some() { 1.0 } else { 0.0 };

            Some(run_batch(
                gpu,
                pipeline,
                &uniforms,
                p_count,
                8,
                pre,
                out,
                |slot| {
                    gpu.queue.write_buffer(&slot.spline_coord_buffer, 0, grid);
                    gpu.queue.write_buffer(&slot.fused_octave_buffer, 0, data);
                },
            ))
        })();
        jbool(ok == Some(true))
    })
}

/// Nearest biomes (biome.wgsl): `words` holds the entries, then the columns, then the depths;
/// one u32 per quart comes back. None = the sizes do not fit.
fn biome_batch(
    gpu: &'static GpuContext,
    words: &[u8],
    quarts: usize,
    entries: usize,
    ny: usize,
    columns_at: usize,
    depths_at: usize,
    out: &mut [u8],
) -> Option<bool> {
    if quarts == 0
        || ny == 0
        || quarts % ny != 0
        || quarts * 4 > MAX_BATCH_ELEMENTS * 8
        || out.len() < quarts * 4
        || words.len() > MAX_BATCH_ELEMENTS * MAX_SPLINE_COORDS * 4
        || entries == 0
        || entries.checked_mul(8)? > columns_at
        || columns_at.checked_add(quarts / ny * 5)? > depths_at
        || depths_at.checked_add(quarts)?.checked_mul(4)? > words.len()
    {
        return None;
    }
    let mut uniforms = FusedUniforms::new(quarts);
    uniforms.octave_count = entries as u32;
    uniforms.extra_count = ny as u32;
    uniforms.node_offset = columns_at as u32;
    uniforms.table_offset = depths_at as u32;
    let groups = ((quarts / ny * ny.div_ceil(8)) as u32).div_ceil(WORKGROUP_SIZE);
    Some(run_groups(gpu, &gpu.biome_pipeline, &uniforms, groups, quarts * 4, None, out, |slot| {
        gpu.queue.write_buffer(&slot.spline_coord_buffer, 0, words);
    }))
}

#[no_mangle]
pub extern "system" fn Java_com_gotjisan_rustgpuaccel_nativebridge_NativeGpuBridge_computeBiomeBatch<
    'local,
>(
    env: JNIEnv<'local>,
    _class: JClass<'local>,
    words_buf: JByteBuffer<'local>,
    word_count: jint,
    quarts: jint,
    entries: jint,
    ny: jint,
    columns_at: jint,
    depths_at: jint,
    output_buf: JByteBuffer<'local>,
) -> jboolean {
    guarded(JNI_FALSE, || {
        let ok = (|| -> Option<bool> {
            let gpu = healthy_gpu()?;
            let quarts = to_usize(quarts)?;
            let words = direct_bytes(&env, &words_buf, to_usize(word_count)?.checked_mul(4)?)?;
            let out = direct_bytes_mut(&env, &output_buf, quarts.checked_mul(4)?)?;
            biome_batch(
                gpu,
                words,
                quarts,
                to_usize(entries)?,
                to_usize(ny)?,
                to_usize(columns_at)?,
                to_usize(depths_at)?,
                out,
            )
        })();
        jbool(ok == Some(true))
    })
}

// ---------------------------------------------------------------------------------------
// Tests (need a Vulkan driver; a software one is enough, the biome shader is integer-only)
// ---------------------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        fn range(&mut self, lo: i32, hi: i32) -> i32 {
            lo + (self.next() % (hi - lo + 1) as u64) as i32
        }
    }

    struct Entry {
        lo: [i32; 6],
        hi: [i32; 6],
        off: i32,
        id: u32,
    }

    fn pack(entries: &[Entry], columns: &[[i32; 5]], depths: &[i32]) -> Vec<u32> {
        let mut w = Vec::new();
        for e in entries {
            for d in 0..6 {
                w.push((e.lo[d] as u32 & 0xffff) | ((e.hi[d] as u32) << 16));
            }
            w.push((e.off as i64 * e.off as i64) as u32);
            w.push(e.id);
        }
        w.extend(columns.iter().flatten().map(|v| *v as u32));
        w.extend(depths.iter().map(|v| *v as u32));
        w
    }

    /// The definition: smallest sum of squared distances; two values at that distance, or a
    /// distance that needs more than 32 bits, are left to the game.
    fn reference(entries: &[Entry], target: [i32; 6]) -> u32 {
        let dist = |e: &Entry| -> u64 {
            let mut s = (e.off as i64 * e.off as i64) as u64;
            for d in 0..6 {
                let v = target[d];
                let x = (v - e.hi[d]).max(e.lo[d] - v).max(0) as u64;
                s += x * x;
            }
            s
        };
        let best = entries.iter().map(dist).min().unwrap();
        let mut ids: Vec<u32> = entries.iter().filter(|e| dist(e) == best).map(|e| e.id).collect();
        ids.dedup();
        if best >= u32::MAX as u64 || ids.iter().any(|i| *i != ids[0]) {
            u32::MAX
        } else {
            ids[0]
        }
    }

    /// Runs the shader on random data and compares every quart; returns (undecided, decided).
    fn check(seed: u64, n: usize, cols: usize, ny: usize, span: i32, step: i32) -> (usize, usize) {
        let mut r = Rng(seed);
        let entries: Vec<Entry> = (0..n)
            .map(|_| {
                let mut lo = [0; 6];
                let mut hi = [0; 6];
                for d in 0..6 {
                    let a = r.range(-span, span) / step * step;
                    let b = r.range(-span, span) / step * step;
                    lo[d] = a.min(b);
                    // every other dimension narrow, like the depth of a surface biome
                    hi[d] = if r.next() % 2 == 0 { lo[d] } else { a.max(b) };
                }
                Entry { lo, hi, off: r.range(0, 3) * step, id: (r.next() % 50) as u32 }
            })
            .collect();
        let columns: Vec<[i32; 5]> =
            (0..cols).map(|_| std::array::from_fn(|_| r.range(-span, span) / step * step)).collect();
        let depths: Vec<i32> = (0..cols * ny).map(|_| r.range(-span, span) / step * step).collect();
        let words = pack(&entries, &columns, &depths);
        let mut out = vec![0u8; cols * ny * 4];
        let ok = biome_batch(
            get_gpu().expect("needs a Vulkan driver"),
            bytemuck::cast_slice(&words),
            cols * ny,
            n,
            ny,
            n * 8,
            n * 8 + cols * 5,
            &mut out,
        );
        assert_eq!(ok, Some(true), "{}", lock(&LAST_ERROR));
        let got: &[u32] = bytemuck::cast_slice(&out);
        let mut undecided = 0;
        for c in 0..cols {
            for y in 0..ny {
                let t = columns[c];
                let want = reference(&entries, [t[0], t[1], t[2], t[3], t[4], depths[c * ny + y]]);
                assert_eq!(got[c * ny + y], want, "seed {seed} column {c} y {y}");
                undecided += (want == u32::MAX) as usize;
            }
        }
        (undecided, cols * ny - undecided)
    }

    #[test]
    fn biome_shader_finds_the_nearest_biome() {
        // The size of a real group: 256 columns of 96 quarts, 7,600 entries.
        let (_, decided) = check(1, 7600, 256, 96, 20000, 1);
        assert!(decided > 24000);
    }

    #[test]
    fn biome_shader_leaves_ties_to_the_game() {
        // Coarse values: many different biomes at exactly the same distance.
        let (undecided, decided) = check(2, 300, 64, 96, 20, 10);
        assert!(undecided > 100 && decided > 100, "{undecided} {decided}");
    }

    #[test]
    fn biome_shader_leaves_distances_over_32_bits_to_the_game() {
        let (undecided, decided) = check(3, 2, 64, 96, 32767, 1);
        assert!(undecided > 100 && decided > 100, "{undecided} {decided}");
    }

    #[test]
    fn biome_shader_handles_heights_that_are_not_a_multiple_of_eight() {
        check(4, 500, 16, 129, 20000, 1);
        check(5, 500, 16, 4, 20000, 1);
    }

    #[test]
    fn biome_batch_refuses_sizes_that_do_not_fit() {
        let gpu = get_gpu().expect("needs a Vulkan driver");
        let words = vec![0u8; 64];
        let mut out = vec![0u8; 64];
        assert_eq!(biome_batch(gpu, &words, 40000, 1, 8, 8, 13, &mut out), None);
        assert_eq!(biome_batch(gpu, &words, 8, 1, 8, 8, 13, &mut out), None); // depths past the end
        assert_eq!(biome_batch(gpu, &words, 9, 1, 8, 8, 13, &mut out), None); // half a column
    }
}
