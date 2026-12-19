//! CPU-side checks for the GPU header/payload packing (no GPU required).

use bevy_tvol::{pack_gpu_words, GpuTvolHeader, TvolAsset};
use tvol_core::dense::DenseVolume4;
use tvol_core::{
    compress_tucker, compress_tucker4, CompressTarget, CompressTarget4, CompressedVolume,
    StorageDtype, TvolAssetData,
};

#[test]
fn header_is_80_bytes() {
    assert_eq!(std::mem::size_of::<GpuTvolHeader>(), 80);
}

#[test]
fn header_3d_reports_no_temporal_mode() {
    let vol = tvol_core::fields::sdf_smooth_scene([8, 8, 8]);
    let tucker = compress_tucker(&vol, CompressTarget::Ranks([2, 2, 2])).unwrap();
    let asset = TvolAsset::new(TvolAssetData::new(
        CompressedVolume::Tucker(tucker),
        StorageDtype::F32,
    ));
    let header = GpuTvolHeader::from_asset(&asset);
    assert_eq!(header.nt, 1);
    assert_eq!(header.r3, 0);
    assert_eq!((header.nx, header.ny, header.nz), (8, 8, 8));
    assert_eq!(header.r0, 2);
    let words = pack_gpu_words(&asset);
    assert_eq!(words.len(), asset.data.volume.compressed_param_count());
}

#[test]
fn header_4d_reports_temporal_mode() {
    let vol =
        DenseVolume4::from_fn([6, 6, 6, 4], 1, |x, y, z, t, _| (x + y + z + t) as f32).unwrap();
    let tucker = compress_tucker4(&vol, CompressTarget4::Ranks([2, 2, 2, 2])).unwrap();
    let asset = TvolAsset::new(TvolAssetData::new(
        CompressedVolume::Tucker4(tucker),
        StorageDtype::F16,
    ));
    let header = GpuTvolHeader::from_asset(&asset);
    assert_eq!(header.nt, 4);
    assert_eq!(header.r3, 2);
    // f16 payload packs two values per u32 word (rounding up).
    let words = pack_gpu_words(&asset);
    assert_eq!(
        words.len(),
        asset.data.volume.compressed_param_count().div_ceil(2)
    );
}
