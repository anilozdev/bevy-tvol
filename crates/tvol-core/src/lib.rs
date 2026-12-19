//! Tucker (HOSVD) and Tensor-Train compression for 3D volumetric fields.
//!
//! `tvol-core` compresses dense 3D grids (SDFs, fog density, irradiance-like
//! multi-channel volumes) and evaluates them with trilinear interpolation
//! directly from the compressed factors. No dense 3D texture is required at
//! sample time.

pub mod dense;
pub mod error;
pub mod fields;
pub mod format;
pub mod linalg;
pub mod metrics;
pub mod sample;
pub mod tt;
pub mod tucker;

pub use dense::{world_to_grid, DenseVolume};
pub use error::{Result, TvolError};
pub use format::{
    deserialize_tvol, serialize_tvol, CompressionMethod, StorageDtype, TvolAssetData, TVOL_MAGIC,
    TVOL_VERSION,
};
pub use metrics::{compare_volumes, ErrorMetrics};
pub use sample::CompressedVolume;
pub use tt::{compress_tt, TtVolume};
pub use tucker::{compress_tucker, CompressTarget, TuckerVolume};

/// Compress with Tucker/HOSVD and wrap the result as a [`CompressedVolume`].
pub fn compress_tucker_volume(
    volume: &DenseVolume,
    target: CompressTarget,
) -> Result<CompressedVolume> {
    Ok(CompressedVolume::Tucker(compress_tucker(volume, target)?))
}

/// Compress with TT-SVD and wrap the result as a [`CompressedVolume`].
pub fn compress_tt_volume(
    volume: &DenseVolume,
    target: CompressTarget,
) -> Result<CompressedVolume> {
    Ok(CompressedVolume::TensorTrain(compress_tt(volume, target)?))
}
