//! Bevy plugin for Tucker / Tensor-Train compressed volumetric assets.
//!
//! Load a `.tvol` file as [`TvolAsset`], upload the compressed cores and factors
//! into GPU storage buffers through [`GpuTvol`] (`RenderAsset`), and sample the
//! field in WGSL with `shaders/tvol_sample.wgsl` without expanding a dense 3D
//! texture.

pub mod asset;
pub mod cache;
pub mod decompress;
pub mod gpu;
pub mod loader;
pub mod material;
pub mod plugin;

pub use asset::TvolAsset;
pub use cache::{TvolCachePlugin, TvolStreamingCache};
pub use gpu::{pack_gpu_words, GpuTvol, GpuTvolHeader};
pub use loader::{TvolLoader, TvolLoaderError};
pub use material::{shader_buffers_from_asset, TvolDrawParams, TvolMaterial};
pub use plugin::TvolPlugin;
pub use tvol_core;
