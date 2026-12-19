use bevy::asset::RenderAssetUsages;
use bevy::prelude::*;
use bevy::reflect::TypePath;
use bevy::render::render_resource::{AsBindGroup, ShaderType};
use bevy::render::storage::ShaderBuffer;
use bevy::shader::ShaderRef;

use crate::asset::TvolAsset;
use crate::gpu::{pack_gpu_words, GpuTvolHeader};

/// Per-draw parameters for the volumetric SDF material.
#[derive(Clone, Copy, Debug, ShaderType)]
pub struct TvolDrawParams {
    pub view_proj: Mat4,
    pub camera_pos: Vec4,
    pub model: Mat4,
    pub inv_model: Mat4,
    pub albedo: Vec4,
}

/// Material that raymarches a compressed `.tvol` SDF from GPU storage buffers.
#[derive(Asset, TypePath, AsBindGroup, Debug, Clone)]
pub struct TvolMaterial {
    #[storage(0, read_only)]
    pub header: Handle<ShaderBuffer>,
    #[storage(1, read_only)]
    pub data: Handle<ShaderBuffer>,
    #[uniform(2)]
    pub params: TvolDrawParams,
}

impl bevy::pbr::Material for TvolMaterial {
    fn vertex_shader() -> ShaderRef {
        "shaders/volumetric_sdf.wesl".into()
    }

    fn fragment_shader() -> ShaderRef {
        "shaders/volumetric_sdf.wesl".into()
    }
}

/// Build the two `ShaderBuffer`s consumed by [`TvolMaterial`] from a loaded asset.
pub fn shader_buffers_from_asset(
    asset: &TvolAsset,
    buffers: &mut Assets<ShaderBuffer>,
) -> (Handle<ShaderBuffer>, Handle<ShaderBuffer>) {
    let header = GpuTvolHeader::from_asset(asset);
    let header_words: Vec<u32> = bytemuck::bytes_of(&header)
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect();
    let words = pack_gpu_words(asset);
    let mut header_buf = ShaderBuffer::from(header_words);
    header_buf.asset_usage = RenderAssetUsages::RENDER_WORLD;
    let mut data_buf = ShaderBuffer::from(words);
    data_buf.asset_usage = RenderAssetUsages::RENDER_WORLD;
    (buffers.add(header_buf), buffers.add(data_buf))
}
