//! Tucker (HOSVD) and Tensor-Train compression for 3D volumetric fields.
//!
//! `tvol-core` compresses dense 3D grids (SDFs, fog density, irradiance-like
//! multi-channel volumes) and evaluates them with trilinear interpolation
//! directly from the compressed factors. No dense 3D texture is required at
//! sample time.

pub mod decompress;
pub mod dense;
pub mod error;
pub mod fields;
pub mod format;
pub mod linalg;
pub mod metrics;
pub mod sample;
pub mod tt;
pub mod tucker;

pub use decompress::DecompressLayout;
pub use dense::{world_to_grid, DenseVolume, DenseVolume4};
pub use error::{Result, TvolError};
pub use format::{
    deserialize_tvol, serialize_tvol, CompressionMethod, StorageDtype, TvolAssetData, TVOL_MAGIC,
    TVOL_VERSION,
};
pub use linalg::{RandomizedSvd, SvdPlan};
pub use metrics::{compare_volumes, compare_volumes4, ErrorMetrics};
pub use sample::{CompressedVolume, VoxelSource};
pub use tt::{
    compress_tt, compress_tt4, compress_tt4_exact, compress_tt4_with, compress_tt_exact,
    compress_tt_with, TtVolume, TtVolume4,
};
pub use tucker::{
    compress_tucker, compress_tucker4, compress_tucker4_exact, compress_tucker4_with,
    compress_tucker_exact, compress_tucker_with, CompressOptions, CompressTarget, CompressTarget4,
    TuckerVolume, TuckerVolume4,
};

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
