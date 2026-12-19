//! Streaming Texture3D cache: decompress ONE frame of a `.tvol` volume into a
//! reusable `R32Float` `Texture3D` with separable compute passes, and expose it
//! as an ordinary Bevy `Handle<Image>` that any material can bind.
//!
//! The compressed payload stays resident (it is 100x-1000x smaller than the
//! dense 4D volume). The cache texture holds a single frame; static 3D volumes
//! decompress once, 4D volumes decompress again only when [`TvolStreamingCache::time`]
//! changes.

use std::collections::{HashMap, HashSet};

use bevy::asset::AssetId;
use bevy::image::{Image, ImageAddressMode, ImageFilterMode, ImageSampler, ImageSamplerDescriptor};
use bevy::prelude::*;
use bevy::render::extract_component::{ExtractComponent, ExtractComponentPlugin};
use bevy::render::render_asset::RenderAssets;
use bevy::render::render_resource::{
    BindGroup, BindGroupEntry, BindGroupLayout, BindingResource, Buffer, BufferDescriptor,
    BufferUsages, CommandEncoderDescriptor, ComputePassDescriptor, ComputePipeline, Extent3d,
    PipelineLayoutDescriptor, RawComputePipelineDescriptor, ShaderStages, StorageTextureAccess,
    TextureDimension, TextureFormat, TextureUsages,
};
use bevy::render::renderer::{
    PendingCommandBuffers, RenderDevice, RenderGraph, RenderGraphSystems, RenderQueue,
};
use bevy::render::sync_component::SyncComponent;
use bevy::render::texture::GpuImage;
use bevy::render::{Render, RenderApp, RenderStartup, RenderSystems};

use crate::asset::TvolAsset;
use crate::decompress::{passes_for_method, GpuDecompressHeader, TvolDecompressPass};
use crate::gpu::GpuTvol;

/// Component that streams one frame of a `.tvol` volume into a single
/// `R32Float` `Texture3D` on the GPU.
///
/// Add it to an entity together with a [`Handle<TvolAsset>`](TvolAsset). The
/// plugin creates the cache [`Image`] once the asset loads; read it with
/// [`TvolStreamingCache::image`] and bind it to any material as a normal
/// `texture_3d<f32>`.
///
/// The cache is single-channel: [`channel`](Self::channel) selects which
/// channel of a multi-channel volume is copied into the texture.
///
/// For 4D volumes, set [`time`](Self::time) (normalized `[0, 1]`) every frame
/// from your animation clock. The GPU decompression only reruns when it
/// changes. Static 3D volumes decompress exactly once.
#[derive(Component, Clone, Debug)]
pub struct TvolStreamingCache {
    /// Compressed volume to stream.
    pub asset: Handle<TvolAsset>,
    /// Normalized time in `[0, 1]`; ignored by static 3D volumes.
    pub time: f32,
    /// Channel copied into the single-channel cache texture.
    pub channel: u32,
    image: Option<Handle<Image>>,
    generation: u64,
    last_time: f32,
}

impl TvolStreamingCache {
    pub fn new(asset: Handle<TvolAsset>) -> Self {
        Self {
            asset,
            time: 0.0,
            channel: 0,
            image: None,
            generation: 0,
            last_time: 0.0,
        }
    }

    /// Set the normalized time before spawning.
    pub fn with_time(mut self, time: f32) -> Self {
        self.time = time.clamp(0.0, 1.0);
        self
    }

    /// Set the normalized time of the frame to stream.
    pub fn set_time(&mut self, time: f32) {
        self.time = time.clamp(0.0, 1.0);
    }

    /// The cache `Texture3D`, available once the `.tvol` asset has loaded.
    pub fn image(&self) -> Option<&Handle<Image>> {
        self.image.as_ref()
    }

    /// Monotonic request counter; the render world decompresses when it grows.
    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// Decompressed frame as a fraction of the animation: `(t0, t1, ft)`.
    pub fn time_slices(&self, frames: usize) -> (usize, usize, f32) {
        let frames = frames.max(1);
        let t = self.time.clamp(0.0, 1.0) * (frames - 1) as f32;
        let t0 = t.floor() as usize;
        let t1 = (t0 + 1).min(frames - 1);
        (t0, t1, t - t0 as f32)
    }
}

/// Render-world snapshot of one [`TvolStreamingCache`].
#[derive(Component, Clone, Debug)]
pub struct ExtractedTvolCache {
    pub asset: AssetId<TvolAsset>,
    pub image: AssetId<Image>,
    pub channel: u32,
    pub time: f32,
    pub generation: u64,
}

impl SyncComponent<RenderApp> for TvolStreamingCache {
    type Target = ExtractedTvolCache;
}

impl ExtractComponent<RenderApp> for TvolStreamingCache {
    type QueryData = &'static TvolStreamingCache;
    type QueryFilter = ();
    type Out = ExtractedTvolCache;

    fn extract_component(
        item: bevy::ecs::query::QueryItem<'_, '_, Self::QueryData>,
    ) -> Option<Self::Out> {
        let image = item.image.clone()?;
        Some(ExtractedTvolCache {
            asset: item.asset.id(),
            image: image.id(),
            channel: item.channel,
            time: item.time,
            generation: item.generation,
        })
    }
}

/// Registers the streaming cache: main-world image creation and render-world
/// compute dispatch of `shaders/tvol_decompress.wgsl`.
///
/// [`crate::TvolPlugin`] adds this plugin automatically.
pub struct TvolCachePlugin;

impl Plugin for TvolCachePlugin {
    fn build(&self, app: &mut App) {
        app.add_plugins(ExtractComponentPlugin::<TvolStreamingCache>::default())
            .add_systems(
                Update,
                (create_cache_images, sync_cache_generations).chain(),
            );
        let Some(render_app) = app.get_sub_app_mut(RenderApp) else {
            return;
        };
        render_app
            .init_resource::<TvolCacheGpuStates>()
            .init_resource::<PendingCacheDispatches>()
            .add_systems(RenderStartup, init_cache_pipelines)
            .add_systems(
                Render,
                prepare_cache_dispatches.in_set(RenderSystems::PrepareBindGroups),
            )
            .add_systems(
                RenderGraph,
                dispatch_cache_decompression.in_set(RenderGraphSystems::Begin),
            );
    }
}

/// Allocate the `Texture3D` cache image once the `.tvol` asset is loaded.
fn create_cache_images(
    mut caches: Query<&mut TvolStreamingCache>,
    assets: Res<Assets<TvolAsset>>,
    mut images: ResMut<Assets<Image>>,
) {
    for mut cache in &mut caches {
        if cache.image.is_some() {
            continue;
        }
        let Some(asset) = assets.get(&cache.asset) else {
            continue;
        };
        let [nx, ny, nz] = asset.data.volume.dims();
        let mut image = Image::new_uninit(
            Extent3d {
                width: nx as u32,
                height: ny as u32,
                depth_or_array_layers: nz as u32,
            },
            TextureDimension::D3,
            TextureFormat::R32Float,
            bevy::asset::RenderAssetUsages::default(),
        );
        image.texture_descriptor.usage |= TextureUsages::STORAGE_BINDING
            | TextureUsages::TEXTURE_BINDING
            | TextureUsages::COPY_DST;
        image.sampler = ImageSampler::Descriptor(ImageSamplerDescriptor {
            label: Some("tvol_cache_sampler".into()),
            address_mode_u: ImageAddressMode::ClampToEdge,
            address_mode_v: ImageAddressMode::ClampToEdge,
            address_mode_w: ImageAddressMode::ClampToEdge,
            mag_filter: ImageFilterMode::Linear,
            min_filter: ImageFilterMode::Linear,
            mipmap_filter: ImageFilterMode::Nearest,
            ..default()
        });
        cache.image = Some(images.add(image));
        cache.generation = 1;
        cache.last_time = cache.time;
    }
}

/// Bump the generation when the requested time changes on a 4D volume.
/// Static 3D volumes keep generation 1 and decompress only once.
fn sync_cache_generations(
    mut caches: Query<&mut TvolStreamingCache>,
    assets: Res<Assets<TvolAsset>>,
) {
    for mut cache in &mut caches {
        if cache.time == cache.last_time {
            continue;
        }
        let Some(asset) = assets.get(&cache.asset) else {
            continue;
        };
        cache.last_time = cache.time;
        if asset.data.volume.is_4d() {
            cache.generation += 1;
        }
    }
}

// ---------------------------------------------------------------------------
// Render world
// ---------------------------------------------------------------------------

/// Compute pipelines for the four separable passes.
#[derive(Resource)]
struct TvolCachePipelines {
    prepare: ComputePipeline,
    stage_z: ComputePipeline,
    stage_y: ComputePipeline,
    write_out: ComputePipeline,
    layout: BindGroupLayout,
}

impl TvolCachePipelines {
    fn pipeline(&self, pass: TvolDecompressPass) -> &ComputePipeline {
        match pass {
            TvolDecompressPass::Prepare => &self.prepare,
            TvolDecompressPass::StageZ => &self.stage_z,
            TvolDecompressPass::StageY => &self.stage_y,
            TvolDecompressPass::WriteOut => &self.write_out,
        }
    }
}

fn init_cache_pipelines(mut commands: Commands, render_device: Res<RenderDevice>) {
    use bevy::render::render_resource::{
        binding_types, BindGroupLayoutEntries, ShaderModuleDescriptor, ShaderSource,
    };

    let module = render_device.create_and_validate_shader_module(ShaderModuleDescriptor {
        label: Some("tvol_decompress"),
        source: ShaderSource::Wgsl(crate::decompress::TVOL_DECOMPRESS_WGSL.into()),
    });
    let layout = render_device.create_bind_group_layout(
        "tvol_decompress",
        &BindGroupLayoutEntries::sequential(
            ShaderStages::COMPUTE,
            (
                binding_types::uniform_buffer::<GpuDecompressHeader>(false),
                binding_types::storage_buffer_read_only::<u32>(false),
                binding_types::storage_buffer::<f32>(false),
                binding_types::storage_buffer::<f32>(false),
                binding_types::storage_buffer::<f32>(false),
                binding_types::texture_storage_3d(
                    TextureFormat::R32Float,
                    StorageTextureAccess::WriteOnly,
                ),
            ),
        ),
    );
    let pipeline = |entry: &str| {
        render_device.create_compute_pipeline(&RawComputePipelineDescriptor {
            label: Some(entry),
            layout: Some(
                &render_device.create_pipeline_layout(&PipelineLayoutDescriptor {
                    label: Some(entry),
                    bind_group_layouts: &[Some(&layout)],
                    immediate_size: 0,
                }),
            ),
            module: &module,
            entry_point: Some(entry),
            compilation_options: Default::default(),
            cache: None,
        })
    };
    commands.insert_resource(TvolCachePipelines {
        prepare: pipeline("prepare"),
        stage_z: pipeline("stage_z"),
        stage_y: pipeline("stage_y"),
        write_out: pipeline("write_out"),
        layout,
    });
}

/// Persistent GPU resources per `(asset, image)` cache.
#[derive(Resource, Default)]
struct TvolCacheGpuStates {
    entries: HashMap<(AssetId<TvolAsset>, AssetId<Image>), CacheEntry>,
}

struct CacheEntry {
    bind_group: BindGroup,
    header: Buffer,
    completed_generation: u64,
    // Stage buffers and the payload buffer are kept alive by the bind group,
    // but hold the handles so they live as long as this entry.
    _stages: [Buffer; 3],
}

/// Work queued for this frame's render graph.
#[derive(Resource, Default)]
struct PendingCacheDispatches(Vec<CacheDispatch>);

struct CacheDispatch {
    bind_group: BindGroup,
    header: GpuDecompressHeader,
    passes: &'static [TvolDecompressPass],
}

/// Create/update bind groups for every cache whose generation is pending.
#[allow(clippy::too_many_arguments)]
fn prepare_cache_dispatches(
    caches: Query<&ExtractedTvolCache>,
    gpu_tvols: Res<RenderAssets<GpuTvol>>,
    gpu_images: Res<RenderAssets<GpuImage>>,
    pipelines: Res<TvolCachePipelines>,
    render_device: Res<RenderDevice>,
    render_queue: Res<RenderQueue>,
    mut states: ResMut<TvolCacheGpuStates>,
    mut pending: ResMut<PendingCacheDispatches>,
) {
    pending.0.clear();
    let mut live: HashSet<(AssetId<TvolAsset>, AssetId<Image>)> = Default::default();
    for cache in &caches {
        let Some(gpu_tvol) = gpu_tvols.get(cache.asset) else {
            continue;
        };
        let Some(gpu_image) = gpu_images.get(cache.image) else {
            continue;
        };
        let key = (cache.asset, cache.image);
        live.insert(key);
        let header = GpuDecompressHeader::new(&gpu_tvol.header, cache.time, cache.channel);
        let entry = states.entries.entry(key).or_insert_with(|| {
            let stages = header.stage_sizes().map(|count| {
                render_device.create_buffer(&BufferDescriptor {
                    label: Some("tvol_decompress_stage"),
                    size: (count.max(4) * 4) as u64,
                    usage: BufferUsages::STORAGE,
                    mapped_at_creation: false,
                })
            });
            let header_buffer = render_device.create_buffer(&BufferDescriptor {
                label: Some("tvol_decompress_header"),
                size: std::mem::size_of::<GpuDecompressHeader>() as u64,
                usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let bind_group = render_device.create_bind_group(
                "tvol_decompress",
                &pipelines.layout,
                &[
                    BindGroupEntry {
                        binding: 0,
                        resource: header_buffer.as_entire_binding(),
                    },
                    BindGroupEntry {
                        binding: 1,
                        resource: gpu_tvol.data_buffer.as_entire_binding(),
                    },
                    BindGroupEntry {
                        binding: 2,
                        resource: stages[0].as_entire_binding(),
                    },
                    BindGroupEntry {
                        binding: 3,
                        resource: stages[1].as_entire_binding(),
                    },
                    BindGroupEntry {
                        binding: 4,
                        resource: stages[2].as_entire_binding(),
                    },
                    BindGroupEntry {
                        binding: 5,
                        resource: BindingResource::TextureView(&gpu_image.texture_view),
                    },
                ],
            );
            CacheEntry {
                bind_group,
                header: header_buffer,
                completed_generation: 0,
                _stages: stages,
            }
        });
        if cache.generation <= entry.completed_generation {
            continue;
        }
        render_queue.write_buffer(&entry.header, 0, bytemuck::bytes_of(&header));
        pending.0.push(CacheDispatch {
            bind_group: entry.bind_group.clone(),
            header,
            passes: passes_for_method(gpu_tvol.header.method == 2),
        });
        entry.completed_generation = cache.generation;
    }
    states.entries.retain(|key, _| live.contains(key));
}

/// Record the separable compute passes before the camera render passes.
fn dispatch_cache_decompression(
    pending: Res<PendingCacheDispatches>,
    pipelines: Res<TvolCachePipelines>,
    render_device: Res<RenderDevice>,
    mut command_buffers: ResMut<PendingCommandBuffers>,
) {
    if pending.0.is_empty() {
        return;
    }
    let mut encoder = render_device.create_command_encoder(&CommandEncoderDescriptor {
        label: Some("tvol_cache_decompress"),
    });
    for dispatch in &pending.0 {
        for pass in dispatch.passes {
            let mut compute_pass = encoder.begin_compute_pass(&ComputePassDescriptor {
                label: Some(pass.entry_point()),
                timestamp_writes: None,
            });
            compute_pass.set_pipeline(pipelines.pipeline(*pass));
            compute_pass.set_bind_group(0, &dispatch.bind_group, &[]);
            compute_pass.dispatch_workgroups(pass.workgroups(&dispatch.header), 1, 1);
        }
    }
    command_buffers.push_encoder(encoder, "tvol_cache_decompress");
}

#[cfg(test)]
mod tests {
    use super::*;
    use tvol_core::{CompressedVolume, StorageDtype, TvolAssetData};

    fn header_for(volume: &CompressedVolume) -> crate::gpu::GpuTvolHeader {
        let asset = TvolAsset::new(TvolAssetData::new(volume.clone(), StorageDtype::F32));
        crate::gpu::GpuTvolHeader::from_asset(&asset)
    }

    #[test]
    fn stage_sizes_match_tvol_core_layout() {
        let sdf = tvol_core::fields::sdf_smooth_scene([16, 12, 10]);
        let smoke = tvol_core::fields::animated_smoke([12, 10, 8], 5);
        let volumes = [
            CompressedVolume::Tucker(
                tvol_core::compress_tucker(&sdf, tvol_core::CompressTarget::Ranks([4, 3, 2]))
                    .unwrap(),
            ),
            CompressedVolume::TensorTrain(
                tvol_core::compress_tt(&sdf, tvol_core::CompressTarget::Ranks([5, 4, 0])).unwrap(),
            ),
            CompressedVolume::Tucker4(
                tvol_core::compress_tucker4(
                    &smoke,
                    tvol_core::CompressTarget4::Ranks([3, 3, 2, 2]),
                )
                .unwrap(),
            ),
            CompressedVolume::TensorTrain4(
                tvol_core::compress_tt4(&smoke, tvol_core::CompressTarget4::Ranks([4, 3, 2, 0]))
                    .unwrap(),
            ),
        ];
        for volume in &volumes {
            let header = header_for(volume);
            let decompress = GpuDecompressHeader::new(&header, 0.4, 0);
            let layout = volume.decompress_layout();
            assert_eq!(
                decompress.stage_sizes(),
                [layout.prepare, layout.stage1, layout.stage2],
                "{volume:?}"
            );
        }
    }
}
