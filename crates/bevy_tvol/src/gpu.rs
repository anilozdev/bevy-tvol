use bevy::asset::AssetId;
use bevy::prelude::*;
use bevy::render::render_asset::{PrepareAssetError, RenderAsset};
use bevy::render::render_resource::{Buffer, BufferInitDescriptor, BufferUsages};
use bevy::render::renderer::RenderDevice;
use bytemuck::{Pod, Zeroable};
use tvol_core::format::{collect_payload, CompressionMethod, StorageDtype};
use tvol_core::CompressedVolume;

use crate::asset::TvolAsset;

/// GPU-side header matching `TvolHeader` in `tvol_sample.wgsl`.
///
/// Word layout: `[method, dtype, channels, nx, ny, nz, r0, r1, r2, r3, nt, pad,
/// domain_min.xyz, 0, domain_max.xyz, 0]`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct GpuTvolHeader {
    pub method: u32,
    pub dtype: u32,
    pub channels: u32,
    pub nx: u32,
    pub ny: u32,
    pub nz: u32,
    pub r0: u32,
    pub r1: u32,
    pub r2: u32,
    pub r3: u32,
    pub nt: u32,
    pub pad: u32,
    pub domain_min: [f32; 4],
    pub domain_max: [f32; 4],
}

impl GpuTvolHeader {
    pub fn from_asset(asset: &TvolAsset) -> Self {
        let (method, ranks, nt) = match &asset.data.volume {
            CompressedVolume::Tucker(v) => (
                CompressionMethod::Tucker as u32,
                [v.ranks[0] as u32, v.ranks[1] as u32, v.ranks[2] as u32, 0],
                1,
            ),
            CompressedVolume::TensorTrain(v) => (
                CompressionMethod::TensorTrain as u32,
                [v.ranks[0] as u32, v.ranks[1] as u32, 0, 0],
                1,
            ),
            CompressedVolume::Tucker4(v) => (
                CompressionMethod::Tucker as u32,
                [
                    v.ranks[0] as u32,
                    v.ranks[1] as u32,
                    v.ranks[2] as u32,
                    v.ranks[3] as u32,
                ],
                v.dims[3] as u32,
            ),
            CompressedVolume::TensorTrain4(v) => (
                CompressionMethod::TensorTrain as u32,
                [v.ranks[0] as u32, v.ranks[1] as u32, v.ranks[2] as u32, 0],
                v.dims[3] as u32,
            ),
        };
        let dims = asset.data.volume.dims();
        Self {
            method,
            dtype: asset.data.dtype as u32,
            channels: asset.data.volume.channels() as u32,
            nx: dims[0] as u32,
            ny: dims[1] as u32,
            nz: dims[2] as u32,
            r0: ranks[0],
            r1: ranks[1],
            r2: ranks[2],
            r3: ranks[3],
            nt,
            pad: 0,
            domain_min: [
                asset.data.domain_min[0],
                asset.data.domain_min[1],
                asset.data.domain_min[2],
                0.0,
            ],
            domain_max: [
                asset.data.domain_max[0],
                asset.data.domain_max[1],
                asset.data.domain_max[2],
                0.0,
            ],
        }
    }
}

/// Packed GPU payload: f32 bit patterns or packed f16 pairs stored as `u32` words.
pub fn pack_gpu_words(asset: &TvolAsset) -> Vec<u32> {
    let values = collect_payload(&asset.data.volume);
    match asset.data.dtype {
        StorageDtype::F32 => values.iter().map(|v| v.to_bits()).collect(),
        StorageDtype::F16 => {
            let mut words = Vec::with_capacity(values.len().div_ceil(2));
            let mut i = 0;
            while i < values.len() {
                let lo = half::f16::from_f32(values[i]).to_bits() as u32;
                let hi = if i + 1 < values.len() {
                    half::f16::from_f32(values[i + 1]).to_bits() as u32
                } else {
                    0
                };
                words.push(lo | (hi << 16));
                i += 2;
            }
            words
        }
    }
}

/// Render-world representation of a `.tvol` asset: header + compressed storage buffers.
#[derive(Debug)]
pub struct GpuTvol {
    pub header: GpuTvolHeader,
    pub header_buffer: Buffer,
    pub data_buffer: Buffer,
    pub word_count: usize,
}

impl RenderAsset for GpuTvol {
    type SourceAsset = TvolAsset;
    type Param = (bevy::ecs::system::lifetimeless::SRes<RenderDevice>,);

    fn prepare_asset(
        source_asset: Self::SourceAsset,
        _asset_id: AssetId<Self::SourceAsset>,
        render_device: &mut bevy::ecs::system::SystemParamItem<Self::Param>,
        _previous_asset: Option<&Self>,
    ) -> Result<Self, PrepareAssetError<Self::SourceAsset>> {
        let header = GpuTvolHeader::from_asset(&source_asset);
        let words = pack_gpu_words(&source_asset);
        let header_buffer = render_device
            .0
            .create_buffer_with_data(&BufferInitDescriptor {
                label: Some("tvol_header"),
                contents: bytemuck::bytes_of(&header),
                usage: BufferUsages::UNIFORM | BufferUsages::STORAGE | BufferUsages::COPY_DST,
            });
        let data_buffer = render_device
            .0
            .create_buffer_with_data(&BufferInitDescriptor {
                label: Some("tvol_data"),
                contents: bytemuck::cast_slice(&words),
                usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
            });
        Ok(Self {
            header,
            header_buffer,
            data_buffer,
            word_count: words.len(),
        })
    }

    fn byte_len(source_asset: &Self::SourceAsset) -> Option<usize> {
        Some(std::mem::size_of::<GpuTvolHeader>() + pack_gpu_words(source_asset).len() * 4)
    }
}
