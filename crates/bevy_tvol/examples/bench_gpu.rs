//! Headless `wgpu` GPU benchmark for the `.tvol` WGSL sampler.
//!
//! This example runs the real `shaders/tvol_sample.wgsl` sampling functions on
//! the GPU (Tucker and tensor-train, 3D and 4D, `f32` and `f16` payloads),
//! compares them with a hardware-filtered dense `Texture3D` baseline for VRAM
//! and dispatch latency, and checks the GPU readback against CPU `tvol-core`
//! sampling. No window is opened and nothing blocks on user input.
//!
//! Run it from the workspace root:
//!
//! ```text
//! cargo run --release -p bevy_tvol --example bench_gpu
//! cargo run --release -p bevy_tvol --example bench_gpu -- --backend vulkan
//! cargo run --release -p bevy_tvol --example bench_gpu -- --samples 4194304
//! ```

use std::time::Instant;

use bevy_tvol::decompress::{
    passes_for, GpuDecompressHeader, TvolDecompressPass, TVOL_DECOMPRESS_WGSL,
};
use bevy_tvol::{pack_gpu_words, GpuTvolHeader, TvolAsset};
use futures_lite::future::block_on;
use half::f16;
use tvol_core::dense::{axis_lerp, lerp, DenseVolume, DenseVolume4};
use tvol_core::fields::{animated_smoke, cloud_density, sdf_smooth_scene};
use tvol_core::{
    compress_tt, compress_tt4, compress_tucker, compress_tucker4, deserialize_tvol, serialize_tvol,
    CompressTarget, CompressTarget4, CompressedVolume, DecompressLayout, StorageDtype,
    TvolAssetData, VoxelSource,
};

const WORKGROUP: u32 = 64;
const VERIFY_SAMPLES: usize = 16_384;
const POINT_ITERS: u32 = 12;
const DENSE_ITERS: u32 = 40;
const RAYMARCH_TVOL_ITERS: u32 = 2;
const RAYMARCH_DENSE_ITERS: u32 = 10;

/// Benchmark entry points appended to the real `tvol_sample.wgsl` at runtime.
const BENCH_WGSL: &str = r#"
// ---------------------------------------------------------------------------
// Benchmark entry points (appended after tvol_sample.wgsl).
// ---------------------------------------------------------------------------

struct BenchParams {
    sample_count: u32,
    channel: u32,
    is_4d: u32,
    steps: u32,
    time01: f32,
    width: u32,
    height: u32,
    _pad0: u32,
    dims: vec4<u32>,   // dense x, y, z, frames
}

@group(0) @binding(0) var<uniform> params: BenchParams;
@group(0) @binding(1) var<uniform> tvol_header: TvolHeader;
@group(0) @binding(2) var<storage, read> tvol_data: array<u32>;
@group(0) @binding(3) var<storage, read> positions: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> out_values: array<f32>;
@group(0) @binding(5) var dense_tex: texture_3d<f32>;
@group(0) @binding(6) var dense_sampler: sampler;

// Hardware-filtered trilinear fetch of the dense baseline. Time slices are
// stacked along z; the fractional z never crosses a frame boundary because
// grid.z is clamped to nz - 1.
fn dense_sample(p: vec4<f32>) -> f32 {
    let n = vec3<f32>(f32(params.dims.x), f32(params.dims.y), f32(params.dims.z));
    let frames = f32(params.dims.w);
    let uvw = clamp((p.xyz + vec3<f32>(0.5)) / n, vec3<f32>(0.0), vec3<f32>(1.0));
    if (params.dims.w <= 1u) {
        return textureSampleLevel(dense_tex, dense_sampler, uvw, 0.0).x;
    }
    let t = clamp(p.w, 0.0, frames - 1.0);
    let t0 = floor(t);
    let t1 = min(t0 + 1.0, frames - 1.0);
    let z_span = f32(params.dims.z) * frames;
    let za = (p.z + 0.5 + t0 * f32(params.dims.z)) / z_span;
    let zb = (p.z + 0.5 + t1 * f32(params.dims.z)) / z_span;
    let a = textureSampleLevel(dense_tex, dense_sampler, vec3<f32>(uvw.x, uvw.y, za), 0.0).x;
    let b = textureSampleLevel(dense_tex, dense_sampler, vec3<f32>(uvw.x, uvw.y, zb), 0.0).x;
    return mix(a, b, t - t0);
}

@compute @workgroup_size(64)
fn tvol_points(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.sample_count) { return; }
    let p = positions[gid.x];
    var v = 0.0;
    if (params.is_4d == 1u) {
        v = tvol_sample_grid4(tvol_header, p, params.channel);
    } else {
        v = tvol_sample_grid(tvol_header, p.xyz, params.channel);
    }
    out_values[gid.x] = v;
}

@compute @workgroup_size(64)
fn dense_points(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.sample_count) { return; }
    out_values[gid.x] = dense_sample(positions[gid.x]);
}

struct CameraRay {
    origin: vec3<f32>,
    dir: vec3<f32>,
}

fn camera_ray(px: u32, py: u32) -> CameraRay {
    let res = vec2<f32>(f32(params.width), f32(params.height));
    let uv = (vec2<f32>(f32(px), f32(py)) + vec2<f32>(0.5)) / res * 2.0 - vec2<f32>(1.0);
    let aspect = res.x / res.y;
    var ray: CameraRay;
    ray.origin = vec3<f32>(0.0, 0.0, 2.2);
    ray.dir = normalize(vec3<f32>(uv.x * aspect * 0.8, uv.y * 0.8, -1.0));
    return ray;
}

@compute @workgroup_size(8, 8)
fn raymarch_tvol(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) { return; }
    let ray = camera_ray(gid.x, gid.y);
    let dt = 3.0 / f32(params.steps);
    var t = 0.0;
    var acc = 0.0;
    let gt = params.time01 * f32(max(tvol_header.nt, 1u) - 1u);
    for (var s = 0u; s < params.steps; s = s + 1u) {
        let pos = ray.origin + ray.dir * t;
        var d = 0.0;
        if (params.is_4d == 1u) {
            d = tvol_sample_grid4(tvol_header, vec4<f32>(tvol_world_to_grid(pos, tvol_header), gt), 0u);
        } else {
            d = tvol_sample_grid(tvol_header, tvol_world_to_grid(pos, tvol_header), 0u);
        }
        acc = acc + max(d, 0.0);
        t = t + dt;
    }
    out_values[gid.y * params.width + gid.x] = acc * dt;
}

@compute @workgroup_size(8, 8)
fn raymarch_dense(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) { return; }
    let ray = camera_ray(gid.x, gid.y);
    let dt = 3.0 / f32(params.steps);
    var t = 0.0;
    var acc = 0.0;
    let gt = params.time01 * f32(max(params.dims.w, 1u) - 1u);
    let maxg = vec3<f32>(f32(params.dims.x), f32(params.dims.y), f32(params.dims.z)) - vec3<f32>(1.0);
    for (var s = 0u; s < params.steps; s = s + 1u) {
        let pos = ray.origin + ray.dir * t;
        let g = clamp((pos + vec3<f32>(1.0)) * 0.5, vec3<f32>(0.0), vec3<f32>(1.0)) * maxg;
        acc = acc + max(dense_sample(vec4<f32>(g, gt)), 0.0);
        t = t + dt;
    }
    out_values[gid.y * params.width + gid.x] = acc * dt;
}

// ---------------------------------------------------------------------------
// Two-frame dense baseline (all frames resident, two bound and blended).
// ---------------------------------------------------------------------------

@group(0) @binding(7) var dense_tex_b: texture_3d<f32>;

fn dense_sample2(p: vec4<f32>) -> f32 {
    let n = vec3<f32>(f32(params.dims.x), f32(params.dims.y), f32(params.dims.z));
    let uvw = clamp((p.xyz + vec3<f32>(0.5)) / n, vec3<f32>(0.0), vec3<f32>(1.0));
    let a = textureSampleLevel(dense_tex, dense_sampler, uvw, 0.0).x;
    let b = textureSampleLevel(dense_tex_b, dense_sampler, uvw, 0.0).x;
    let t = clamp(p.w, 0.0, f32(max(params.dims.w, 1u) - 1u));
    return mix(a, b, t - floor(t));
}

@compute @workgroup_size(8, 8)
fn raymarch_dense2(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) { return; }
    let ray = camera_ray(gid.x, gid.y);
    let dt = 3.0 / f32(params.steps);
    var t = 0.0;
    var acc = 0.0;
    let gt = params.time01 * f32(max(params.dims.w, 1u) - 1u);
    let maxg = vec3<f32>(f32(params.dims.x), f32(params.dims.y), f32(params.dims.z)) - vec3<f32>(1.0);
    for (var s = 0u; s < params.steps; s = s + 1u) {
        let pos = ray.origin + ray.dir * t;
        let g = clamp((pos + vec3<f32>(1.0)) * 0.5, vec3<f32>(0.0), vec3<f32>(1.0)) * maxg;
        acc = acc + max(dense_sample2(vec4<f32>(g, gt)), 0.0);
        t = t + dt;
    }
    out_values[gid.y * params.width + gid.x] = acc * dt;
}

// ---------------------------------------------------------------------------
// Streaming Texture3D cache: raymarch one decompressed frame.
// ---------------------------------------------------------------------------

fn cache_sample(p: vec3<f32>) -> f32 {
    let n = vec3<f32>(f32(params.dims.x), f32(params.dims.y), f32(params.dims.z));
    let uvw = clamp((p + vec3<f32>(0.5)) / n, vec3<f32>(0.0), vec3<f32>(1.0));
    return textureSampleLevel(dense_tex, dense_sampler, uvw, 0.0).x;
}

@compute @workgroup_size(8, 8)
fn raymarch_cache(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) { return; }
    let ray = camera_ray(gid.x, gid.y);
    let dt = 3.0 / f32(params.steps);
    var t = 0.0;
    var acc = 0.0;
    let maxg = vec3<f32>(f32(params.dims.x), f32(params.dims.y), f32(params.dims.z)) - vec3<f32>(1.0);
    for (var s = 0u; s < params.steps; s = s + 1u) {
        let pos = ray.origin + ray.dir * t;
        let g = clamp((pos + vec3<f32>(1.0)) * 0.5, vec3<f32>(0.0), vec3<f32>(1.0)) * maxg;
        acc = acc + max(cache_sample(g), 0.0);
        t = t + dt;
    }
    out_values[gid.y * params.width + gid.x] = acc * dt;
}
"#;

// ---------------------------------------------------------------------------
// Options
// ---------------------------------------------------------------------------

struct Options {
    samples: usize,
    backend: wgpu::Backends,
    width: u32,
    height: u32,
    steps: u32,
    only_cache: bool,
}

impl Options {
    fn parse() -> Self {
        let mut opts = Self {
            samples: 1 << 20,
            backend: wgpu::Backends::PRIMARY,
            width: 1920,
            height: 1080,
            steps: 16,
            only_cache: false,
        };
        let mut args = std::env::args().skip(1);
        while let Some(arg) = args.next() {
            let mut value = |flag: &str| {
                args.next()
                    .unwrap_or_else(|| panic!("{flag} needs a value"))
            };
            match arg.as_str() {
                "--samples" => {
                    opts.samples = value("--samples").parse().expect("invalid --samples")
                }
                "--backend" => {
                    opts.backend = match value("--backend").as_str() {
                        "dx12" => wgpu::Backends::DX12,
                        "vulkan" => wgpu::Backends::VULKAN,
                        "gl" => wgpu::Backends::GL,
                        other => panic!("unknown backend {other} (use dx12, vulkan or gl)"),
                    }
                }
                "--width" => opts.width = value("--width").parse().expect("invalid --width"),
                "--height" => opts.height = value("--height").parse().expect("invalid --height"),
                "--steps" => opts.steps = value("--steps").parse().expect("invalid --steps"),
                "--quick" => {
                    opts.samples = opts.samples.min(1 << 16);
                    opts.width = opts.width.min(320);
                    opts.height = opts.height.min(180);
                    opts.steps = opts.steps.min(4);
                }
                "--only-cache" => opts.only_cache = true,
                other => panic!("unknown argument {other}"),
            }
        }
        opts
    }
}

// ---------------------------------------------------------------------------
// GPU setup
// ---------------------------------------------------------------------------

struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    info: wgpu::AdapterInfo,
    timestamps: bool,
    timestamp_period: f32,
    float32_filterable: bool,
}

impl Gpu {
    fn new(backends: wgpu::Backends) -> Self {
        let mut instance_desc = wgpu::InstanceDescriptor::new_without_display_handle();
        instance_desc.backends = backends;
        let instance = wgpu::Instance::new(instance_desc);
        let mut adapters = block_on(instance.enumerate_adapters(backends));
        println!("adapters discovered:");
        for adapter in &adapters {
            let info = adapter.get_info();
            println!(
                "  - {:<12} {:<30} ({:?})",
                format!("{:?}", info.backend),
                info.name,
                info.device_type
            );
        }
        // Stable sort: prefer a discrete GPU, then integrated, then anything.
        adapters.sort_by_key(|adapter| match adapter.get_info().device_type {
            wgpu::DeviceType::DiscreteGpu => 0u8,
            wgpu::DeviceType::IntegratedGpu => 1,
            wgpu::DeviceType::VirtualGpu => 2,
            wgpu::DeviceType::Other => 3,
            wgpu::DeviceType::Cpu => 4,
        });
        let adapter = adapters.into_iter().next().expect("no wgpu adapter found");

        let info = adapter.get_info();
        let features = adapter.features();
        let timestamps = features.contains(wgpu::Features::TIMESTAMP_QUERY);
        let float32_filterable = features.contains(wgpu::Features::FLOAT32_FILTERABLE);
        let mut required = wgpu::Features::empty();
        if timestamps {
            required |= wgpu::Features::TIMESTAMP_QUERY;
        }
        if float32_filterable {
            required |= wgpu::Features::FLOAT32_FILTERABLE;
        }
        let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("bench_gpu"),
            required_features: required,
            required_limits: adapter.limits(),
            ..Default::default()
        }))
        .expect("failed to create GPU device");
        let timestamp_period = if timestamps {
            queue.get_timestamp_period()
        } else {
            0.0
        };
        Self {
            device,
            queue,
            info,
            timestamps,
            timestamp_period,
            float32_filterable,
        }
    }

    fn buffer_init(&self, label: &str, contents: &[u8], usage: wgpu::BufferUsages) -> wgpu::Buffer {
        use wgpu::util::DeviceExt;
        self.device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents,
                usage,
            })
    }

    fn uniform(&self, label: &str, contents: &[u8]) -> wgpu::Buffer {
        self.buffer_init(
            label,
            contents,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        )
    }

    fn storage(&self, label: &str, size: u64) -> wgpu::Buffer {
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        })
    }

    fn sampler(&self) -> wgpu::Sampler {
        self.device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("dense_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        })
    }

    fn poll(&self) {
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("device poll failed");
    }
}

// ---------------------------------------------------------------------------
// Pipelines
// ---------------------------------------------------------------------------

struct Pipelines {
    tvol_points: wgpu::ComputePipeline,
    dense_points: wgpu::ComputePipeline,
    raymarch_tvol: wgpu::ComputePipeline,
    raymarch_dense: wgpu::ComputePipeline,
    raymarch_dense2: wgpu::ComputePipeline,
    raymarch_cache: wgpu::ComputePipeline,
    tvol_layout: wgpu::BindGroupLayout,
    dense_layout: wgpu::BindGroupLayout,
    dense2_layout: wgpu::BindGroupLayout,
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

fn storage_entry(binding: u32, read_write: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage {
                read_only: !read_write,
            },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn texture_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D3,
            multisampled: false,
        },
        count: None,
    }
}

fn sampler_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
        count: None,
    }
}

impl Pipelines {
    fn new(gpu: &Gpu) -> Self {
        let source = format!(
            "{}\n{}",
            include_str!("../shaders/tvol_sample.wgsl"),
            BENCH_WGSL
        );
        let module = gpu
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("tvol_bench"),
                source: wgpu::ShaderSource::Wgsl(source.into()),
            });
        let tvol_layout = gpu
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("tvol_bench_tvol"),
                entries: &[
                    uniform_entry(0),
                    uniform_entry(1),
                    storage_entry(2, false),
                    storage_entry(3, false),
                    storage_entry(4, true),
                ],
            });
        let dense_layout = gpu
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("tvol_bench_dense"),
                entries: &[
                    uniform_entry(0),
                    storage_entry(3, false),
                    storage_entry(4, true),
                    texture_entry(5),
                    sampler_entry(6),
                ],
            });
        let dense2_layout = gpu
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("tvol_bench_dense2"),
                entries: &[
                    uniform_entry(0),
                    storage_entry(3, false),
                    storage_entry(4, true),
                    texture_entry(5),
                    sampler_entry(6),
                    texture_entry(7),
                ],
            });
        let pipeline = |layout: &wgpu::BindGroupLayout, entry: &str| {
            let pipeline_layout =
                gpu.device
                    .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                        label: Some(entry),
                        bind_group_layouts: &[Some(layout)],
                        immediate_size: 0,
                    });
            gpu.device
                .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(entry),
                    layout: Some(&pipeline_layout),
                    module: &module,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    cache: None,
                })
        };
        Self {
            tvol_points: pipeline(&tvol_layout, "tvol_points"),
            dense_points: pipeline(&dense_layout, "dense_points"),
            raymarch_tvol: pipeline(&tvol_layout, "raymarch_tvol"),
            raymarch_dense: pipeline(&dense_layout, "raymarch_dense"),
            raymarch_dense2: pipeline(&dense2_layout, "raymarch_dense2"),
            raymarch_cache: pipeline(&dense_layout, "raymarch_cache"),
            tvol_layout,
            dense_layout,
            dense2_layout,
        }
    }
}

// ---------------------------------------------------------------------------
// Separable decompression pipelines (tvol_decompress.wgsl)
// ---------------------------------------------------------------------------

fn storage_texture_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::StorageTexture {
            access: wgpu::StorageTextureAccess::WriteOnly,
            format: wgpu::TextureFormat::R32Float,
            view_dimension: wgpu::TextureViewDimension::D3,
        },
        count: None,
    }
}

struct DecompressPipelines {
    prepare: wgpu::ComputePipeline,
    stage_z: wgpu::ComputePipeline,
    stage_y: wgpu::ComputePipeline,
    write_out: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
}

impl DecompressPipelines {
    fn new(gpu: &Gpu) -> Self {
        let module = gpu
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("tvol_decompress"),
                source: wgpu::ShaderSource::Wgsl(TVOL_DECOMPRESS_WGSL.into()),
            });
        let layout = gpu
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("tvol_decompress"),
                entries: &[
                    uniform_entry(0),
                    storage_entry(1, false),
                    storage_entry(2, true),
                    storage_entry(3, true),
                    storage_entry(4, true),
                    storage_texture_entry(5),
                ],
            });
        let pipeline = |entry: &str| {
            let pipeline_layout =
                gpu.device
                    .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                        label: Some(entry),
                        bind_group_layouts: &[Some(&layout)],
                        immediate_size: 0,
                    });
            gpu.device
                .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(entry),
                    layout: Some(&pipeline_layout),
                    module: &module,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    cache: None,
                })
        };
        Self {
            prepare: pipeline("prepare"),
            stage_z: pipeline("stage_z"),
            stage_y: pipeline("stage_y"),
            write_out: pipeline("write_out"),
            layout,
        }
    }

    fn pipeline(&self, pass: TvolDecompressPass) -> &wgpu::ComputePipeline {
        match pass {
            TvolDecompressPass::Prepare => &self.prepare,
            TvolDecompressPass::StageZ => &self.stage_z,
            TvolDecompressPass::StageY => &self.stage_y,
            TvolDecompressPass::WriteOut => &self.write_out,
        }
    }
}

/// GPU resources for decompressing one `.tvol` asset into one R32Float
/// Texture3D: the packed payload, three intermediate buffers, the uniform
/// header and the bind group shared by every pass.
struct CacheTarget {
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    _data: wgpu::Buffer,
    _stage0: wgpu::Buffer,
    _stage1: wgpu::Buffer,
    _stage2: wgpu::Buffer,
    _header: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
}

#[allow(clippy::too_many_arguments)]
fn cache_target(
    gpu: &Gpu,
    dpipes: &DecompressPipelines,
    words: &[u32],
    header: &GpuDecompressHeader,
    layout: DecompressLayout,
) -> CacheTarget {
    let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("tvol_cache_texture"),
        size: wgpu::Extent3d {
            width: header.nx,
            height: header.ny,
            depth_or_array_layers: header.nz,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D3,
        format: wgpu::TextureFormat::R32Float,
        usage: wgpu::TextureUsages::STORAGE_BINDING
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    let data = gpu.buffer_init(
        "tvol_decompress_data",
        bytemuck::cast_slice(words),
        wgpu::BufferUsages::STORAGE,
    );
    let storage = |label: &str, count: usize| {
        gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: (count.max(4) * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        })
    };
    let stage0 = storage("tvol_stage0", layout.prepare);
    let stage1 = storage("tvol_stage1", layout.stage1);
    let stage2 = storage("tvol_stage2", layout.stage2);
    let header_buf = gpu.uniform("tvol_decompress_header", bytemuck::bytes_of(header));
    let bind_group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("tvol_decompress"),
        layout: &dpipes.layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: header_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: data.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: stage0.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: stage1.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: stage2.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: wgpu::BindingResource::TextureView(&view),
            },
        ],
    });
    CacheTarget {
        texture,
        view,
        _data: data,
        _stage0: stage0,
        _stage1: stage1,
        _stage2: stage2,
        _header: header_buf,
        bind_group,
    }
}

/// Time one full decompression pass sequence (one frame) with GPU timestamps.
fn dispatch_decompress_timed(
    gpu: &Gpu,
    dpipes: &DecompressPipelines,
    target: &CacheTarget,
    header: &GpuDecompressHeader,
    passes: &[TvolDecompressPass],
) -> Timed {
    let query_set = gpu.timestamps.then(|| {
        gpu.device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("decompress_timestamps"),
            ty: wgpu::QueryType::Timestamp,
            count: 2,
        })
    });
    let resolve = gpu.timestamps.then(|| {
        gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("decompress_timestamp_resolve"),
            size: 16,
            usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        })
    });
    let readback = gpu.timestamps.then(|| {
        gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("decompress_timestamp_readback"),
            size: 16,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    });

    let mut encoder = gpu
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("decompress_encoder"),
        });
    {
        let last = passes.len() - 1;
        for (i, pass) in passes.iter().enumerate() {
            let timestamp_writes = query_set.as_ref().and_then(|query_set| {
                let begin = (i == 0).then_some(0);
                let end = (i == last).then_some(1);
                if begin.is_none() && end.is_none() {
                    return None;
                }
                Some(wgpu::ComputePassTimestampWrites {
                    query_set,
                    beginning_of_pass_write_index: begin,
                    end_of_pass_write_index: end,
                })
            });
            let mut compute_pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(pass.entry_point()),
                timestamp_writes,
            });
            compute_pass.set_pipeline(dpipes.pipeline(*pass));
            compute_pass.set_bind_group(0, &target.bind_group, &[]);
            compute_pass.dispatch_workgroups(pass.workgroups(header), 1, 1);
        }
    }
    if let (Some(query_set), Some(resolve), Some(readback)) = (&query_set, &resolve, &readback) {
        encoder.resolve_query_set(query_set, 0..2, resolve, 0);
        encoder.copy_buffer_to_buffer(resolve, 0, readback, 0, 16);
    }
    let start = Instant::now();
    gpu.queue.submit(Some(encoder.finish()));
    gpu.poll();
    let wall_ms = start.elapsed().as_secs_f64() * 1e3;
    let gpu_ms = readback.map(|readback| {
        let slice = readback.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        gpu.poll();
        let ticks = {
            let view = slice.get_mapped_range().expect("map timestamp buffer");
            let stamps: &[u64] = bytemuck::cast_slice(&view);
            stamps[1].wrapping_sub(stamps[0]) as f64
        };
        readback.unmap();
        ticks * gpu.timestamp_period as f64 / 1e6
    });
    Timed { gpu_ms, wall_ms }
}

fn dispatch_decompress_median(
    gpu: &Gpu,
    dpipes: &DecompressPipelines,
    target: &CacheTarget,
    header: &GpuDecompressHeader,
    passes: &[TvolDecompressPass],
    reps: u32,
) -> Timed {
    let mut runs: Vec<Timed> = (0..reps)
        .map(|_| dispatch_decompress_timed(gpu, dpipes, target, header, passes))
        .collect();
    runs.sort_by(|a, b| a.ms().total_cmp(&b.ms()));
    runs.swap_remove(runs.len() / 2)
}

// ---------------------------------------------------------------------------
// Dispatch timing
// ---------------------------------------------------------------------------

struct Timed {
    gpu_ms: Option<f64>,
    wall_ms: f64,
}

impl Timed {
    fn ms(&self) -> f64 {
        self.gpu_ms.unwrap_or(self.wall_ms)
    }
}

fn dispatch_timed(
    gpu: &Gpu,
    pipeline: &wgpu::ComputePipeline,
    bind_group: &wgpu::BindGroup,
    workgroups: (u32, u32),
    iters: u32,
) -> Timed {
    let query_set = gpu.timestamps.then(|| {
        gpu.device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("timestamps"),
            ty: wgpu::QueryType::Timestamp,
            count: 2,
        })
    });
    let resolve = gpu.timestamps.then(|| {
        gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("timestamp_resolve"),
            size: 16,
            usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        })
    });
    let readback = gpu.timestamps.then(|| {
        gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("timestamp_readback"),
            size: 16,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    });

    let mut encoder = gpu
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("bench_dispatch"),
        });
    {
        let timestamp_writes =
            query_set
                .as_ref()
                .map(|query_set| wgpu::ComputePassTimestampWrites {
                    query_set,
                    beginning_of_pass_write_index: Some(0),
                    end_of_pass_write_index: Some(1),
                });
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("bench_pass"),
            timestamp_writes,
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, bind_group, &[]);
        for _ in 0..iters {
            pass.dispatch_workgroups(workgroups.0, workgroups.1, 1);
        }
    }
    if let (Some(query_set), Some(resolve), Some(readback)) = (&query_set, &resolve, &readback) {
        encoder.resolve_query_set(query_set, 0..2, resolve, 0);
        encoder.copy_buffer_to_buffer(resolve, 0, readback, 0, 16);
    }

    let start = Instant::now();
    gpu.queue.submit(Some(encoder.finish()));
    gpu.poll();
    let wall_ms = start.elapsed().as_secs_f64() * 1e3 / iters as f64;

    let gpu_ms = readback.map(|readback| {
        let slice = readback.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        gpu.poll();
        let ticks = {
            let view = slice.get_mapped_range().expect("map timestamp buffer");
            let stamps: &[u64] = bytemuck::cast_slice(&view);
            stamps[1].wrapping_sub(stamps[0]) as f64
        };
        readback.unmap();
        ticks * gpu.timestamp_period as f64 / 1e6 / iters as f64
    });

    Timed { gpu_ms, wall_ms }
}

fn dispatch_median(
    gpu: &Gpu,
    pipeline: &wgpu::ComputePipeline,
    bind_group: &wgpu::BindGroup,
    workgroups: (u32, u32),
    iters: u32,
    reps: u32,
) -> Timed {
    let mut runs: Vec<Timed> = (0..reps)
        .map(|_| dispatch_timed(gpu, pipeline, bind_group, workgroups, iters))
        .collect();
    runs.sort_by(|a, b| a.ms().total_cmp(&b.ms()));
    runs.swap_remove(runs.len() / 2)
}

fn read_bytes(gpu: &Gpu, source: &wgpu::Buffer, size: u64) -> Vec<u8> {
    let readback = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("readback"),
        size,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = gpu
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("readback_encoder"),
        });
    encoder.copy_buffer_to_buffer(source, 0, &readback, 0, size);
    gpu.queue.submit(Some(encoder.finish()));
    let slice = readback.slice(..);
    slice.map_async(wgpu::MapMode::Read, |_| {});
    gpu.poll();
    let bytes = slice.get_mapped_range().expect("map readback").to_vec();
    readback.unmap();
    bytes
}

fn read_f32(gpu: &Gpu, source: &wgpu::Buffer, count: usize) -> Vec<f32> {
    read_bytes(gpu, source, (count * 4) as u64)
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| f32::from_le_bytes(*chunk))
        .collect()
}

// ---------------------------------------------------------------------------
// Bind groups
// ---------------------------------------------------------------------------

fn tvol_bind_group(
    gpu: &Gpu,
    layout: &wgpu::BindGroupLayout,
    params: &wgpu::Buffer,
    header: &wgpu::Buffer,
    data: &wgpu::Buffer,
    positions: &wgpu::Buffer,
    out: &wgpu::Buffer,
) -> wgpu::BindGroup {
    gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("tvol_bind_group"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: params.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: header.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: data.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: positions.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: out.as_entire_binding(),
            },
        ],
    })
}

fn dense_bind_group(
    gpu: &Gpu,
    layout: &wgpu::BindGroupLayout,
    params: &wgpu::Buffer,
    positions: &wgpu::Buffer,
    out: &wgpu::Buffer,
    view: &wgpu::TextureView,
    sampler: &wgpu::Sampler,
) -> wgpu::BindGroup {
    gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("dense_bind_group"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: params.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: positions.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: out.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: wgpu::BindingResource::TextureView(view),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
        ],
    })
}

#[allow(clippy::too_many_arguments)]
fn dense2_bind_group(
    gpu: &Gpu,
    layout: &wgpu::BindGroupLayout,
    params: &wgpu::Buffer,
    positions: &wgpu::Buffer,
    out: &wgpu::Buffer,
    view_a: &wgpu::TextureView,
    view_b: &wgpu::TextureView,
    sampler: &wgpu::Sampler,
) -> wgpu::BindGroup {
    gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("dense2_bind_group"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: params.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: positions.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: out.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: wgpu::BindingResource::TextureView(view_a),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
            wgpu::BindGroupEntry {
                binding: 7,
                resource: wgpu::BindingResource::TextureView(view_b),
            },
        ],
    })
}

// ---------------------------------------------------------------------------
// Dense baseline data
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct DenseField {
    dims: [u32; 4],
    values: Vec<f32>,
}

impl DenseField {
    fn from_volume(volume: &DenseVolume) -> Self {
        assert_eq!(
            volume.channels, 1,
            "benchmark assumes single-channel volumes"
        );
        Self {
            dims: [
                volume.dims[0] as u32,
                volume.dims[1] as u32,
                volume.dims[2] as u32,
                1,
            ],
            values: volume.data.clone(),
        }
    }

    fn from_volume4(volume: &DenseVolume4) -> Self {
        assert_eq!(
            volume.channels, 1,
            "benchmark assumes single-channel volumes"
        );
        let [x, y, z, t] = volume.dims;
        Self {
            dims: [x as u32, y as u32, z as u32, t as u32],
            values: volume.data.clone(),
        }
    }

    fn bytes(&self, bytes_per_voxel: usize) -> usize {
        self.values.len() * bytes_per_voxel
    }

    /// CPU reference with the same convention as the GPU texture fetch:
    /// grid coordinates, trilinear in xyz, linear between time slices.
    fn sample(&self, p: [f32; 4]) -> f32 {
        let [nx, ny, nz, nt] = self.dims.map(|d| d as usize);
        let (x0, x1, tx) = axis_lerp(p[0], nx);
        let (y0, y1, ty) = axis_lerp(p[1], ny);
        let (z0, z1, tz) = axis_lerp(p[2], nz);
        let (t0, t1, tt) = axis_lerp(p[3], nt);
        let get = |x: usize, y: usize, z: usize, t: usize| -> f32 {
            self.values[x + nx * (y + ny * (z + nz * t))]
        };
        let mut plane = [0.0f32; 2];
        for (i, ts) in [t0, t1].into_iter().enumerate() {
            let c000 = get(x0, y0, z0, ts);
            let c100 = get(x1, y0, z0, ts);
            let c010 = get(x0, y1, z0, ts);
            let c110 = get(x1, y1, z0, ts);
            let c001 = get(x0, y0, z1, ts);
            let c101 = get(x1, y0, z1, ts);
            let c011 = get(x0, y1, z1, ts);
            let c111 = get(x1, y1, z1, ts);
            let c00 = lerp(c000, c100, tx);
            let c10 = lerp(c010, c110, tx);
            let c01 = lerp(c001, c101, tx);
            let c11 = lerp(c011, c111, tx);
            let c0 = lerp(c00, c10, ty);
            let c1 = lerp(c01, c11, ty);
            plane[i] = lerp(c0, c1, tz);
        }
        lerp(plane[0], plane[1], tt)
    }
}

fn encode_dense(values: &[f32], format: wgpu::TextureFormat) -> Vec<u8> {
    match format {
        wgpu::TextureFormat::R16Float => values
            .iter()
            .flat_map(|v| f16::from_f32(*v).to_le_bytes())
            .collect(),
        wgpu::TextureFormat::R32Float => values.iter().flat_map(|v| v.to_le_bytes()).collect(),
        other => unreachable!("unsupported dense format {other:?}"),
    }
}

fn dense_texture(
    gpu: &Gpu,
    field: &DenseField,
    format: wgpu::TextureFormat,
) -> (wgpu::Texture, wgpu::TextureView) {
    let [nx, ny, nz, nt] = field.dims;
    let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("dense_baseline"),
        size: wgpu::Extent3d {
            width: nx,
            height: ny,
            depth_or_array_layers: nz * nt,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D3,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });

    let encoded = encode_dense(&field.values, format);
    let bytes_per_voxel = if format == wgpu::TextureFormat::R16Float {
        2
    } else {
        4
    };
    let row_bytes = nx as usize * bytes_per_voxel;
    let rows = (ny * nz * nt) as usize;
    let padded_row_bytes = row_bytes.div_ceil(256) * 256;
    let mut padded = vec![0u8; padded_row_bytes * rows];
    for (row, chunk) in encoded.chunks(row_bytes).enumerate() {
        padded[row * padded_row_bytes..row * padded_row_bytes + row_bytes].copy_from_slice(chunk);
    }
    gpu.queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &padded,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(padded_row_bytes as u32),
            rows_per_image: Some(ny),
        },
        wgpu::Extent3d {
            width: nx,
            height: ny,
            depth_or_array_layers: nz * nt,
        },
    );
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    (texture, view)
}

// ---------------------------------------------------------------------------
// Cases
// ---------------------------------------------------------------------------

struct TvolCase {
    name: &'static str,
    volume: CompressedVolume,
    dense: DenseField,
    dims: [u32; 4],
    is_4d: bool,
}

struct RayCase {
    name: &'static str,
    volume: CompressedVolume,
    dense: DenseField,
    dims: [u32; 4],
    is_4d: bool,
}

struct Scene {
    point_cases: Vec<TvolCase>,
    ray_cases: Vec<RayCase>,
}

fn build_scene() -> Scene {
    let sdf = sdf_smooth_scene([128, 128, 128]);
    let smoke = animated_smoke([64, 64, 64], 16);
    let tucker3 = compress_tucker(&sdf, CompressTarget::Ranks([12, 12, 12])).expect("tucker 3d");
    let tt3 = compress_tt(&sdf, CompressTarget::Ranks([16, 16, 0])).expect("tt 3d");
    let tucker4 =
        compress_tucker4(&smoke, CompressTarget4::Ranks([8, 8, 8, 6])).expect("tucker 4d");
    let tt4 = compress_tt4(&smoke, CompressTarget4::Ranks([10, 10, 8, 0])).expect("tt 4d");
    let dense3 = DenseField::from_volume(&sdf);
    let dense4 = DenseField::from_volume4(&smoke);
    let dims3 = [128, 128, 128, 1];
    let dims4 = [64, 64, 64, 16];

    let cloud = cloud_density([64, 64, 64]);
    let ray_tucker3 =
        compress_tucker(&cloud, CompressTarget::Ranks([8, 8, 8])).expect("raymarch tucker 3d");
    let ray_tt3 = compress_tt(&cloud, CompressTarget::Ranks([12, 12, 0])).expect("raymarch tt 3d");
    let ray_tucker4 =
        compress_tucker4(&smoke, CompressTarget4::Ranks([6, 6, 6, 4])).expect("raymarch tucker 4d");
    let ray_tt4 =
        compress_tt4(&smoke, CompressTarget4::Ranks([8, 8, 6, 0])).expect("raymarch tt 4d");
    let ray_dims3 = [64, 64, 64, 1];

    Scene {
        point_cases: vec![
            TvolCase {
                name: "Tucker 3D",
                volume: CompressedVolume::Tucker(tucker3),
                dense: dense3.clone(),
                dims: dims3,
                is_4d: false,
            },
            TvolCase {
                name: "TT 3D",
                volume: CompressedVolume::TensorTrain(tt3),
                dense: dense3,
                dims: dims3,
                is_4d: false,
            },
            TvolCase {
                name: "Tucker 4D",
                volume: CompressedVolume::Tucker4(tucker4),
                dense: dense4.clone(),
                dims: dims4,
                is_4d: true,
            },
            TvolCase {
                name: "TT 4D",
                volume: CompressedVolume::TensorTrain4(tt4),
                dense: dense4,
                dims: dims4,
                is_4d: true,
            },
        ],
        ray_cases: vec![
            RayCase {
                name: "Tucker 3D",
                volume: CompressedVolume::Tucker(ray_tucker3),
                dense: DenseField::from_volume(&cloud),
                dims: ray_dims3,
                is_4d: false,
            },
            RayCase {
                name: "TT 3D",
                volume: CompressedVolume::TensorTrain(ray_tt3),
                dense: DenseField::from_volume(&cloud),
                dims: ray_dims3,
                is_4d: false,
            },
            RayCase {
                name: "Tucker 4D",
                volume: CompressedVolume::Tucker4(ray_tucker4),
                dense: DenseField::from_volume4(&smoke),
                dims: dims4,
                is_4d: true,
            },
            RayCase {
                name: "TT 4D",
                volume: CompressedVolume::TensorTrain4(ray_tt4),
                dense: DenseField::from_volume4(&smoke),
                dims: dims4,
                is_4d: true,
            },
        ],
    }
}

fn gpu_payload(
    volume: &CompressedVolume,
    dtype: StorageDtype,
) -> (GpuTvolHeader, Vec<u32>, TvolAssetData) {
    let data = TvolAssetData::new(volume.clone(), dtype).with_domain([-1.0; 3], [1.0; 3]);
    let bytes = serialize_tvol(&data);
    let loaded = deserialize_tvol(&bytes).expect("reload serialized .tvol");
    let asset = TvolAsset::new(loaded.clone());
    let header = GpuTvolHeader::from_asset(&asset);
    let words = pack_gpu_words(&asset);
    (header, words, loaded)
}

// ---------------------------------------------------------------------------
// Inputs and metrics
// ---------------------------------------------------------------------------

struct Rng(u64);

impl Rng {
    fn unit(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 33) as u32) as f32 / (1u64 << 31) as f32
    }

    fn range(&mut self, max: f32) -> f32 {
        self.unit() * max
    }
}

fn random_positions(dims: [u32; 4], count: usize, seed: u64) -> Vec<[f32; 4]> {
    let mut rng = Rng(seed);
    let max = [
        (dims[0] - 1) as f32,
        (dims[1] - 1) as f32,
        (dims[2] - 1) as f32,
        (dims[3].max(1) - 1) as f32,
    ];
    (0..count)
        .map(|_| {
            [
                rng.range(max[0]),
                rng.range(max[1]),
                rng.range(max[2]),
                rng.range(max[3]),
            ]
        })
        .collect()
}

fn cpu_tvol_sample(volume: &CompressedVolume, p: [f32; 4]) -> f32 {
    let mut out = [0.0f32];
    if volume.is_4d() {
        volume.sample_quadlinear(p[0], p[1], p[2], p[3], &mut out);
    } else {
        volume.sample_trilinear(p[0], p[1], p[2], &mut out);
    }
    out[0]
}

fn error_metrics(gpu: &[f32], cpu: &[f32]) -> (f64, f64) {
    let mut sum_sq = 0.0f64;
    let mut max_abs = 0.0f64;
    for (a, b) in gpu.iter().zip(cpu) {
        let d = *a as f64 - *b as f64;
        sum_sq += d * d;
        max_abs = max_abs.max(d.abs());
    }
    ((sum_sq / gpu.len() as f64).sqrt(), max_abs)
}

// ---------------------------------------------------------------------------
// Row output
// ---------------------------------------------------------------------------

struct MemRow {
    case: String,
    samples: usize,
    tvol_bytes: usize,
    dense_bytes_16: usize,
    dense_bytes_32: usize,
    tvol_ms: f64,
    dense_ms_16: f64,
    dense_ms_32: Option<f64>,
}

struct NumRow {
    case: String,
    tvol_rmse: f64,
    tvol_max: f64,
    dense_rmse_16: f64,
    dense_max_16: f64,
    dense_32: Option<(f64, f64)>,
}

struct RayRow {
    case: String,
    steps: u32,
    pixels: u32,
    tvol_ms: f64,
    dense_ms: f64,
}

fn dtype_label(dtype: StorageDtype) -> &'static str {
    match dtype {
        StorageDtype::F32 => "f32",
        StorageDtype::F16 => "f16",
    }
}

fn with_commas(n: usize) -> String {
    let digits = n.to_string();
    let mut out = String::with_capacity(digits.len() + digits.len() / 3);
    for (i, ch) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(ch);
    }
    out
}

fn opt_ms(value: Option<f64>) -> String {
    match value {
        Some(ms) => format!("{ms:.3}"),
        None => "-".to_string(),
    }
}

fn opt_ratio(dense: usize, tvol: usize) -> String {
    format!("{:.1}x", dense as f64 / tvol as f64)
}

fn print_mem_table(rows: &[MemRow]) {
    let samples = rows.first().map(|r| r.samples).unwrap_or(0);
    println!();
    println!(
        "Point sampling, {} samples per dispatch, .tvol vs hardware-filtered dense Texture3D",
        with_commas(samples)
    );
    println!(
        "{:<12} {:>11} {:>11} {:>11} {:>8} {:>8} {:>9} {:>11} {:>11}",
        "case",
        "tvol B",
        "dense16 B",
        "dense32 B",
        "ratio16",
        "ratio32",
        "tvol ms",
        "dense16 ms",
        "dense32 ms"
    );
    for row in rows {
        println!(
            "{:<12} {:>11} {:>11} {:>11} {:>8} {:>8} {:>9.3} {:>11.3} {:>11}",
            row.case,
            with_commas(row.tvol_bytes),
            with_commas(row.dense_bytes_16),
            with_commas(row.dense_bytes_32),
            opt_ratio(row.dense_bytes_16, row.tvol_bytes),
            opt_ratio(row.dense_bytes_32, row.tvol_bytes),
            row.tvol_ms,
            row.dense_ms_16,
            opt_ms(row.dense_ms_32),
        );
    }
    println!(
        "note: dense baseline is a hardware-filtered Texture3D fetch (R16/R32Float); 4D stacks time slices on z and blends two fetches."
    );
}

fn print_num_table(rows: &[NumRow]) {
    println!();
    println!(
        "Numerical verification, GPU readback vs CPU tvol-core ({} samples)",
        with_commas(VERIFY_SAMPLES)
    );
    println!(
        "{:<12} {:>12} {:>12} {:>14} {:>14} {:>14} {:>14}",
        "case",
        "tvol RMSE",
        "tvol max",
        "dense16 RMSE",
        "dense16 max",
        "dense32 RMSE",
        "dense32 max"
    );
    for row in rows {
        let (d32_rmse, d32_max) = match row.dense_32 {
            Some((rmse, max)) => (format!("{rmse:.6e}"), format!("{max:.6e}")),
            None => ("-".to_string(), "-".to_string()),
        };
        println!(
            "{:<12} {:>12.6e} {:>12.6e} {:>14.6e} {:>14.6e} {:>14} {:>14}",
            row.case,
            row.tvol_rmse,
            row.tvol_max,
            row.dense_rmse_16,
            row.dense_max_16,
            d32_rmse,
            d32_max
        );
    }
}

fn print_ray_table(rows: &[RayRow], width: u32, height: u32) {
    println!();
    println!("Volumetric raymarch {width}x{height} (one dispatch = one frame)");
    println!(
        "{:<12} {:>6} {:>10} {:>11} {:>10} {:>11} {:>10} {:>9}",
        "case", "steps", "pixels", "tvol ms", "tvol FPS", "dense ms", "dense FPS", "slowdown"
    );
    for row in rows {
        println!(
            "{:<12} {:>6} {:>10} {:>11.3} {:>10.1} {:>11.3} {:>10.1} {:>8.0}x",
            row.case,
            row.steps,
            with_commas(row.pixels as usize),
            row.tvol_ms,
            1000.0 / row.tvol_ms,
            row.dense_ms,
            1000.0 / row.dense_ms,
            row.tvol_ms / row.dense_ms
        );
    }
}

// ---------------------------------------------------------------------------
// Point-sampling benchmark
// ---------------------------------------------------------------------------

fn run_point_case(
    gpu: &Gpu,
    pipes: &Pipelines,
    case: &TvolCase,
    dtype: StorageDtype,
    opts: &Options,
) -> (MemRow, NumRow) {
    let label = format!("{} {}", case.name, dtype_label(dtype));
    let (header, words, loaded) = gpu_payload(&case.volume, dtype);
    let tvol_bytes = std::mem::size_of::<GpuTvolHeader>() + words.len() * 4;

    let samples = opts.samples;
    let verify = VERIFY_SAMPLES.min(samples);
    let positions = random_positions(case.dims, samples, 0x5EED_1234);

    let positions_buf = gpu.buffer_init(
        "positions",
        bytemuck::cast_slice(&positions),
        wgpu::BufferUsages::STORAGE,
    );
    let out_buf = gpu.storage("out_values", (samples * 4) as u64);
    let header_buf = gpu.uniform("tvol_header", bytemuck::bytes_of(&header));
    let data_buf = gpu.buffer_init(
        "tvol_data",
        bytemuck::cast_slice(&words),
        wgpu::BufferUsages::STORAGE,
    );
    let params = BenchParams {
        sample_count: samples as u32,
        channel: 0,
        is_4d: u32::from(case.is_4d),
        steps: 0,
        time01: 0.25,
        width: 0,
        height: 0,
        _pad0: 0,
        dims: case.dims,
    };
    let params_buf = gpu.uniform("params", bytemuck::bytes_of(&params));

    let tvol_bg = tvol_bind_group(
        gpu,
        &pipes.tvol_layout,
        &params_buf,
        &header_buf,
        &data_buf,
        &positions_buf,
        &out_buf,
    );
    let workgroups = ((samples as u32).div_ceil(WORKGROUP), 1);
    let _ = dispatch_timed(gpu, &pipes.tvol_points, &tvol_bg, workgroups, 1);
    let tvol_timed = dispatch_median(
        gpu,
        &pipes.tvol_points,
        &tvol_bg,
        workgroups,
        POINT_ITERS,
        3,
    );

    let gpu_values = read_f32(gpu, &out_buf, verify);
    let cpu_values: Vec<f32> = positions[..verify]
        .iter()
        .map(|p| cpu_tvol_sample(&loaded.volume, *p))
        .collect();
    let (tvol_rmse, tvol_max) = error_metrics(&gpu_values, &cpu_values);

    let dense_ctx = DenseCtx {
        gpu,
        pipes,
        dense: &case.dense,
        positions: &positions,
        positions_buf: &positions_buf,
        out_buf: &out_buf,
        params_buf: &params_buf,
        verify,
    };
    let dense16 = run_dense(&dense_ctx, wgpu::TextureFormat::R16Float).expect("R16Float baseline");
    let dense32 = run_dense(&dense_ctx, wgpu::TextureFormat::R32Float);

    let mem = MemRow {
        case: label.clone(),
        samples,
        tvol_bytes,
        dense_bytes_16: case.dense.bytes(2),
        dense_bytes_32: case.dense.bytes(4),
        tvol_ms: tvol_timed.ms(),
        dense_ms_16: dense16.ms,
        dense_ms_32: dense32.as_ref().map(|d| d.ms),
    };
    let num = NumRow {
        case: label,
        tvol_rmse,
        tvol_max,
        dense_rmse_16: dense16.rmse,
        dense_max_16: dense16.max_abs,
        dense_32: dense32.map(|d| (d.rmse, d.max_abs)),
    };
    (mem, num)
}

struct DenseResult {
    ms: f64,
    rmse: f64,
    max_abs: f64,
}

struct DenseCtx<'a> {
    gpu: &'a Gpu,
    pipes: &'a Pipelines,
    dense: &'a DenseField,
    positions: &'a [[f32; 4]],
    positions_buf: &'a wgpu::Buffer,
    out_buf: &'a wgpu::Buffer,
    params_buf: &'a wgpu::Buffer,
    verify: usize,
}

fn run_dense(ctx: &DenseCtx<'_>, format: wgpu::TextureFormat) -> Option<DenseResult> {
    if format == wgpu::TextureFormat::R32Float && !ctx.gpu.float32_filterable {
        return None;
    }
    let (_texture, view) = dense_texture(ctx.gpu, ctx.dense, format);
    let sampler = ctx.gpu.sampler();
    let bind_group = dense_bind_group(
        ctx.gpu,
        &ctx.pipes.dense_layout,
        ctx.params_buf,
        ctx.positions_buf,
        ctx.out_buf,
        &view,
        &sampler,
    );
    let workgroups = ((ctx.positions.len() as u32).div_ceil(WORKGROUP), 1);
    let _ = dispatch_timed(ctx.gpu, &ctx.pipes.dense_points, &bind_group, workgroups, 1);
    let timed = dispatch_median(
        ctx.gpu,
        &ctx.pipes.dense_points,
        &bind_group,
        workgroups,
        DENSE_ITERS,
        3,
    );
    let gpu_values = read_f32(ctx.gpu, ctx.out_buf, ctx.verify);
    let cpu_values: Vec<f32> = ctx.positions[..ctx.verify]
        .iter()
        .map(|p| ctx.dense.sample(*p))
        .collect();
    let (rmse, max_abs) = error_metrics(&gpu_values, &cpu_values);
    Some(DenseResult {
        ms: timed.ms(),
        rmse,
        max_abs,
    })
}

// ---------------------------------------------------------------------------
// Raymarch benchmark
// ---------------------------------------------------------------------------

fn run_raymarch(
    gpu: &Gpu,
    pipes: &Pipelines,
    case: &RayCase,
    dtype: StorageDtype,
    opts: &Options,
) -> RayRow {
    let (header, words, _) = gpu_payload(&case.volume, dtype);
    let header_buf = gpu.uniform("tvol_header", bytemuck::bytes_of(&header));
    let data_buf = gpu.buffer_init(
        "tvol_data",
        bytemuck::cast_slice(&words),
        wgpu::BufferUsages::STORAGE,
    );

    let pixels = opts.width * opts.height;
    let params = BenchParams {
        sample_count: pixels,
        channel: 0,
        is_4d: u32::from(case.is_4d),
        steps: opts.steps,
        time01: 0.3,
        width: opts.width,
        height: opts.height,
        _pad0: 0,
        dims: case.dims,
    };
    let params_buf = gpu.uniform("params", bytemuck::bytes_of(&params));
    let out_buf = gpu.storage("raymarch_out", (pixels * 4) as u64);
    let dummy_positions = gpu.storage("dummy_positions", 16);

    let tvol_bg = tvol_bind_group(
        gpu,
        &pipes.tvol_layout,
        &params_buf,
        &header_buf,
        &data_buf,
        &dummy_positions,
        &out_buf,
    );
    let (_texture, view) = dense_texture(gpu, &case.dense, wgpu::TextureFormat::R16Float);
    let sampler = gpu.sampler();
    let dense_bg = dense_bind_group(
        gpu,
        &pipes.dense_layout,
        &params_buf,
        &dummy_positions,
        &out_buf,
        &view,
        &sampler,
    );

    let workgroups = (opts.width.div_ceil(8), opts.height.div_ceil(8));
    let _ = dispatch_timed(gpu, &pipes.raymarch_tvol, &tvol_bg, workgroups, 1);
    let tvol_ms = dispatch_median(
        gpu,
        &pipes.raymarch_tvol,
        &tvol_bg,
        workgroups,
        RAYMARCH_TVOL_ITERS,
        3,
    )
    .ms();
    let _ = dispatch_timed(gpu, &pipes.raymarch_dense, &dense_bg, workgroups, 1);
    let dense_ms = dispatch_median(
        gpu,
        &pipes.raymarch_dense,
        &dense_bg,
        workgroups,
        RAYMARCH_DENSE_ITERS,
        3,
    )
    .ms();

    RayRow {
        case: format!("{} {}", case.name, dtype_label(dtype)),
        steps: opts.steps,
        pixels,
        tvol_ms,
        dense_ms,
    }
}

// ---------------------------------------------------------------------------
// Separable GPU decompression verification
// ---------------------------------------------------------------------------

/// One hardware-filtered 3D texture per time slice (all frames resident).
fn dense_frame_textures(
    gpu: &Gpu,
    field: &DenseField,
    format: wgpu::TextureFormat,
) -> Vec<(wgpu::Texture, wgpu::TextureView)> {
    let [nx, ny, nz, nt] = field.dims;
    let plane = (nx * ny * nz) as usize;
    (0..nt)
        .map(|t| {
            let slice = DenseField {
                dims: [nx, ny, nz, 1],
                values: field.values[t as usize * plane..(t as usize + 1) * plane].to_vec(),
            };
            dense_texture(gpu, &slice, format)
        })
        .collect()
}

fn read_texture_r32(gpu: &Gpu, texture: &wgpu::Texture, dims: [u32; 3]) -> Vec<f32> {
    let [nx, ny, nz] = dims;
    let row_bytes = (nx * 4) as usize;
    let padded = row_bytes.div_ceil(256) * 256;
    let size = (padded * ny as usize * nz as usize) as u64;
    let buffer = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("texture_readback"),
        size,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = gpu
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("texture_readback"),
        });
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded as u32),
                rows_per_image: Some(ny),
            },
        },
        wgpu::Extent3d {
            width: nx,
            height: ny,
            depth_or_array_layers: nz,
        },
    );
    gpu.queue.submit(Some(encoder.finish()));
    let slice = buffer.slice(..);
    slice.map_async(wgpu::MapMode::Read, |_| {});
    gpu.poll();
    let data = slice.get_mapped_range().expect("map texture readback");
    let mut out = Vec::with_capacity((nx * ny * nz) as usize);
    for z in 0..nz as usize {
        for y in 0..ny as usize {
            let row = z * padded * ny as usize + y * padded;
            for x in 0..nx as usize {
                let o = row + x * 4;
                out.push(f32::from_le_bytes(data[o..o + 4].try_into().unwrap()));
            }
        }
    }
    drop(data);
    buffer.unmap();
    out
}

/// CPU reference for one frame of the cached texture: trilinear in the
/// temporal factor, exact per voxel (the naive `O(N^3 r^3)` path).
fn cpu_frame(source: &dyn VoxelSource, header: &GpuDecompressHeader) -> Vec<f32> {
    let mut out = Vec::with_capacity((header.nx * header.ny * header.nz) as usize);
    let mut tmp = vec![0.0f32; 1];
    for z in 0..header.nz as usize {
        for y in 0..header.ny as usize {
            for x in 0..header.nx as usize {
                source.voxel_lerp_t(
                    x,
                    y,
                    z,
                    header.t0 as usize,
                    header.t1 as usize,
                    header.ft,
                    &mut tmp,
                );
                out.push(tmp[0]);
            }
        }
    }
    out
}

/// Verify every decompression variant (Tucker 3D/4D, TT 3D/4D, f32 and f16
/// payloads) against the CPU `tvol-core` voxel reconstruction.
fn run_decompress_verify(gpu: &Gpu, dpipes: &DecompressPipelines) {
    println!();
    println!(
        "Separable GPU decompression: R32Float Texture3D readback vs CPU tvol-core voxel reconstruction"
    );
    println!(
        "{:<10} {:>5} {:>12} {:>12} {:>12} {:>8}",
        "variant", "dtype", "voxels", "RMSE", "max abs", "status"
    );

    let sdf = sdf_smooth_scene([24, 20, 18]);
    let smoke = animated_smoke([20, 18, 16], 6);
    let cases: [(&str, CompressedVolume); 4] = [
        (
            "Tucker 3D",
            CompressedVolume::Tucker(
                compress_tucker(&sdf, CompressTarget::Ranks([6, 5, 4])).expect("verify tucker 3d"),
            ),
        ),
        (
            "TT 3D",
            CompressedVolume::TensorTrain(
                compress_tt(&sdf, CompressTarget::Ranks([8, 6, 0])).expect("verify tt 3d"),
            ),
        ),
        (
            "Tucker 4D",
            CompressedVolume::Tucker4(
                compress_tucker4(&smoke, CompressTarget4::Ranks([5, 4, 4, 3]))
                    .expect("verify tucker 4d"),
            ),
        ),
        (
            "TT 4D",
            CompressedVolume::TensorTrain4(
                compress_tt4(&smoke, CompressTarget4::Ranks([6, 5, 4, 0])).expect("verify tt 4d"),
            ),
        ),
    ];

    for (name, volume) in cases {
        for dtype in [StorageDtype::F32, StorageDtype::F16] {
            let data = TvolAssetData::new(volume.clone(), dtype).with_domain([-1.0; 3], [1.0; 3]);
            let bytes = serialize_tvol(&data);
            let loaded = deserialize_tvol(&bytes).expect("verify reload");
            let asset = TvolAsset::new(loaded.clone());
            let gpu_header = GpuTvolHeader::from_asset(&asset);
            let header = GpuDecompressHeader::new(&gpu_header, 0.42, 0);
            let words = pack_gpu_words(&asset);
            let layout = loaded.volume.decompress_layout();
            let target = cache_target(gpu, dpipes, &words, &header, layout);
            let passes = passes_for(&loaded.volume);
            let _ = dispatch_decompress_timed(gpu, dpipes, &target, &header, passes);

            let gpu_values =
                read_texture_r32(gpu, &target.texture, [header.nx, header.ny, header.nz]);
            let cpu_values = cpu_frame(loaded.volume.as_voxel_source(), &header);
            let (rmse, max_abs) = error_metrics(&gpu_values, &cpu_values);
            let status = if rmse < 1e-5 { "OK" } else { "FAIL" };
            println!(
                "{:<10} {:>5} {:>12} {:>12.3e} {:>12.3e} {:>8}",
                name,
                dtype_label(dtype),
                with_commas(gpu_values.len()),
                rmse,
                max_abs,
                status
            );
            if rmse >= 1e-5 {
                let (worst, diff) = gpu_values
                    .iter()
                    .zip(&cpu_values)
                    .enumerate()
                    .map(|(i, (g, c))| (i, (*g as f64 - *c as f64).abs()))
                    .fold((0usize, 0.0f64), |acc, v| if v.1 > acc.1 { v } else { acc });
                let nx = header.nx as usize;
                let ny = header.ny as usize;
                println!(
                    "  worst voxel ({}, {}, {}): gpu {} cpu {} abs {:.3e}",
                    worst % nx,
                    (worst / nx) % ny,
                    worst / (nx * ny),
                    gpu_values[worst],
                    cpu_values[worst],
                    diff
                );
            }
            assert!(
                rmse < 1e-5,
                "{name} {} decompression RMSE {rmse} >= 1e-5",
                dtype_label(dtype)
            );
        }
    }
    println!("note: RMSE compares Texture3D voxels against the naive per-voxel CPU reconstruction of the same serialized payload.");
}

// ---------------------------------------------------------------------------
// Three-way 4D benchmark: dense vs on-the-fly vs streaming cache
// ---------------------------------------------------------------------------

struct ThreeWayRow {
    mode: &'static str,
    decompress_ms: Option<f64>,
    raymarch_ms: f64,
    vram_bytes: usize,
    tvol_bytes: Option<usize>,
    voxel_rmse: Option<f64>,
}

fn run_three_way_case(
    gpu: &Gpu,
    pipes: &Pipelines,
    dpipes: &DecompressPipelines,
    opts: &Options,
    n: u32,
    frames: u32,
    ranks: [usize; 4],
) {
    let dims = [n, n, n, frames];
    let time01 = 0.3f32;
    println!();
    println!(
        "3-way 4D raymarch: {}^3 x {} frames, Tucker4 ranks {:?}, .tvol f16, {}x{} {}-step raymarch, time01={:.2}",
        n,
        frames,
        ranks,
        opts.width,
        opts.height,
        opts.steps,
        time01
    );

    let smoke = animated_smoke([n as usize, n as usize, n as usize], frames as usize);
    let tucker = compress_tucker4(&smoke, CompressTarget4::Ranks(ranks)).expect("3-way compress");
    let volume = CompressedVolume::Tucker4(tucker);
    let data =
        TvolAssetData::new(volume.clone(), StorageDtype::F16).with_domain([-1.0; 3], [1.0; 3]);
    let bytes = serialize_tvol(&data);
    let loaded = deserialize_tvol(&bytes).expect("3-way reload");
    let asset = TvolAsset::new(loaded.clone());
    let gpu_header = GpuTvolHeader::from_asset(&asset);
    let words = pack_gpu_words(&asset);
    let layout = loaded.volume.decompress_layout();
    let header = GpuDecompressHeader::new(&gpu_header, time01, 0);

    let pixels = opts.width * opts.height;
    let params = BenchParams {
        sample_count: pixels,
        channel: 0,
        is_4d: 1,
        steps: opts.steps,
        time01,
        width: opts.width,
        height: opts.height,
        _pad0: 0,
        dims,
    };
    let params_buf = gpu.uniform("params", bytemuck::bytes_of(&params));
    let out_buf = gpu.storage("raymarch_out", (pixels * 4) as u64);
    let dummy_positions = gpu.storage("dummy_positions", 16);
    let workgroups = (opts.width.div_ceil(8), opts.height.div_ceil(8));
    let sampler = gpu.sampler();

    // 1. Full dense 4D: every frame resident, two bound and blended.
    let dense = DenseField::from_volume4(&smoke);
    let frame_textures = dense_frame_textures(gpu, &dense, wgpu::TextureFormat::R16Float);
    let t = time01 * (frames - 1) as f32;
    let t0 = t.floor() as usize;
    let t1 = (t0 + 1).min(frames as usize - 1);
    let dense_bg = dense2_bind_group(
        gpu,
        &pipes.dense2_layout,
        &params_buf,
        &dummy_positions,
        &out_buf,
        &frame_textures[t0].1,
        &frame_textures[t1].1,
        &sampler,
    );
    let _ = dispatch_timed(gpu, &pipes.raymarch_dense2, &dense_bg, workgroups, 1);
    let dense_ms = dispatch_median(
        gpu,
        &pipes.raymarch_dense2,
        &dense_bg,
        workgroups,
        RAYMARCH_DENSE_ITERS,
        3,
    )
    .ms();
    let dense_vram = (n as usize * n as usize * n as usize * frames as usize) * 2;
    // R16 storage quantization of the current frame (CPU-side, exact f16 round).
    let mut quant_sq = 0.0f64;
    let plane = (n * n * n) as usize;
    for v in &dense.values[t0 * plane..(t0 + 1) * plane] {
        let q = f16::from_f32(*v).to_f32();
        quant_sq += (*v as f64 - q as f64) * (*v as f64 - q as f64);
    }
    let dense_voxel_rmse = (quant_sq / plane as f64).sqrt();

    // 2. v0.4 on-the-fly factor-space sampling.
    let header_buf = gpu.uniform("tvol_header", bytemuck::bytes_of(&gpu_header));
    let data_buf = gpu.buffer_init(
        "tvol_data",
        bytemuck::cast_slice(&words),
        wgpu::BufferUsages::STORAGE,
    );
    let otf_bg = tvol_bind_group(
        gpu,
        &pipes.tvol_layout,
        &params_buf,
        &header_buf,
        &data_buf,
        &dummy_positions,
        &out_buf,
    );
    let _ = dispatch_timed(gpu, &pipes.raymarch_tvol, &otf_bg, workgroups, 1);
    let otf_ms = dispatch_median(
        gpu,
        &pipes.raymarch_tvol,
        &otf_bg,
        workgroups,
        RAYMARCH_TVOL_ITERS,
        3,
    )
    .ms();
    let tvol_vram = std::mem::size_of::<GpuTvolHeader>() + words.len() * 4;

    // 3. v0.5 streaming cache: decompress one frame, then raymarch the Texture3D.
    let target = cache_target(gpu, dpipes, &words, &header, layout);
    let passes = passes_for(&loaded.volume);
    let _ = dispatch_decompress_timed(gpu, dpipes, &target, &header, passes);
    let decompress_ms = dispatch_decompress_median(gpu, dpipes, &target, &header, passes, 5).ms();
    let cache_bg = dense_bind_group(
        gpu,
        &pipes.dense_layout,
        &params_buf,
        &dummy_positions,
        &out_buf,
        &target.view,
        &sampler,
    );
    let _ = dispatch_timed(gpu, &pipes.raymarch_cache, &cache_bg, workgroups, 1);
    let cache_ray_ms = dispatch_median(
        gpu,
        &pipes.raymarch_cache,
        &cache_bg,
        workgroups,
        RAYMARCH_DENSE_ITERS,
        3,
    )
    .ms();
    let gpu_frame = read_texture_r32(gpu, &target.texture, [n, n, n]);
    // Separable CPU reference: O(N^3 * r), itself verified against the naive
    // per-voxel reconstruction in tvol-core's tests.
    let mut cpu = vec![0.0f32; plane];
    loaded.volume.decompress_frame(t, &mut cpu);
    let (cache_rmse, _) = error_metrics(&gpu_frame, &cpu);
    let cache_vram = tvol_vram
        + (n as usize * n as usize * n as usize) * 4
        + (layout.prepare + layout.stage1 + layout.stage2) * 4
        + std::mem::size_of::<GpuDecompressHeader>();

    let rows = [
        ThreeWayRow {
            mode: "Full dense 4D",
            decompress_ms: None,
            raymarch_ms: dense_ms,
            vram_bytes: dense_vram,
            tvol_bytes: None,
            voxel_rmse: Some(dense_voxel_rmse),
        },
        ThreeWayRow {
            mode: "On-the-fly v0.4",
            decompress_ms: None,
            raymarch_ms: otf_ms,
            vram_bytes: tvol_vram,
            tvol_bytes: Some(bytes.len()),
            voxel_rmse: None,
        },
        ThreeWayRow {
            mode: "Streaming cache",
            decompress_ms: Some(decompress_ms),
            raymarch_ms: cache_ray_ms,
            vram_bytes: cache_vram,
            tvol_bytes: Some(bytes.len()),
            voxel_rmse: Some(cache_rmse),
        },
    ];

    println!(
        "{:<17} {:>13} {:>12} {:>10} {:>8} {:>13} {:>8} {:>12} {:>9} {:>11}",
        "mode",
        "decompress ms",
        "raymarch ms",
        "total ms",
        "FPS",
        "VRAM B",
        "VRAM red",
        ".tvol B",
        ".tvol red",
        "voxel RMSE"
    );
    for row in &rows {
        let total = row.decompress_ms.unwrap_or(0.0) + row.raymarch_ms;
        println!(
            "{:<17} {:>13} {:>12.3} {:>10.3} {:>8.1} {:>13} {:>8} {:>12} {:>9} {:>11}",
            row.mode,
            row.decompress_ms
                .map(|v| format!("{v:.3}"))
                .unwrap_or_else(|| "-".to_string()),
            row.raymarch_ms,
            total,
            1000.0 / total,
            with_commas(row.vram_bytes),
            format!("{:.1}x", dense_vram as f64 / row.vram_bytes as f64),
            row.tvol_bytes
                .map(with_commas)
                .unwrap_or_else(|| "-".to_string()),
            row.tvol_bytes
                .map(|b| format!("{:.1}x", dense_vram as f64 / b as f64))
                .unwrap_or_else(|| "-".to_string()),
            row.voxel_rmse
                .map(|v| format!("{v:.3e}"))
                .unwrap_or_else(|| "-".to_string()),
        );
    }
    println!(
        "note: dense baseline raymarches R16Float frame textures (all {} frames resident, two blended); the cache raymarches one R32Float Texture3D. VRAM red = dense f16 bytes / row VRAM; .tvol red = dense f16 bytes / serialized .tvol bytes. voxel RMSE: dense = f16 storage round, cache = GPU texture vs CPU tvol-core frame.",
        frames
    );
}

fn run_three_way(gpu: &Gpu, pipes: &Pipelines, dpipes: &DecompressPipelines, opts: &Options) {
    run_three_way_case(gpu, pipes, dpipes, opts, 64, 32, [8, 8, 8, 6]);
    run_three_way_case(gpu, pipes, dpipes, opts, 128, 32, [10, 10, 10, 6]);
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------

fn main() {
    let opts = Options::parse();
    let gpu = Gpu::new(opts.backend);
    println!();
    println!("bevy-tvol GPU benchmark (headless wgpu, no window)");
    println!("adapter   : {}", gpu.info.name);
    println!("backend   : {:?}", gpu.info.backend);
    println!("device    : {:?}", gpu.info.device_type);
    println!("driver    : {} {}", gpu.info.driver, gpu.info.driver_info);
    println!(
        "timestamp : {}",
        if gpu.timestamps {
            format!("yes (period {:.2} ns)", gpu.timestamp_period)
        } else {
            "no (wall-clock timing)".to_string()
        }
    );
    println!(
        "r32filter : {}",
        if gpu.float32_filterable { "yes" } else { "no" }
    );
    println!(
        "samples   : {} per dispatch, {} verified against CPU",
        with_commas(opts.samples),
        with_commas(VERIFY_SAMPLES.min(opts.samples))
    );

    let pipes = Pipelines::new(&gpu);
    if !opts.only_cache {
        let scene = build_scene();
        let mut mem_rows = Vec::new();
        let mut num_rows = Vec::new();
        for case in &scene.point_cases {
            for dtype in [StorageDtype::F32, StorageDtype::F16] {
                let (mem, num) = run_point_case(&gpu, &pipes, case, dtype, &opts);
                mem_rows.push(mem);
                num_rows.push(num);
            }
        }
        print_mem_table(&mem_rows);
        print_num_table(&num_rows);

        let ray_rows: Vec<RayRow> = scene
            .ray_cases
            .iter()
            .flat_map(|case| {
                [StorageDtype::F32, StorageDtype::F16]
                    .into_iter()
                    .map(|dtype| run_raymarch(&gpu, &pipes, case, dtype, &opts))
            })
            .collect();
        print_ray_table(&ray_rows, opts.width, opts.height);
    }

    let dpipes = DecompressPipelines::new(&gpu);
    run_decompress_verify(&gpu, &dpipes);
    if !opts.only_cache {
        run_three_way(&gpu, &pipes, &dpipes, &opts);
    }
}

// BenchParams mirrors the WGSL struct.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct BenchParams {
    sample_count: u32,
    channel: u32,
    is_4d: u32,
    steps: u32,
    time01: f32,
    width: u32,
    height: u32,
    _pad0: u32,
    dims: [u32; 4],
}
