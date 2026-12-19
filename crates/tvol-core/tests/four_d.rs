//! 4D (animated) volumetric compression: Tucker4, TT4, sampling and `.tvol` v2.

use tvol_core::dense::DenseVolume4;
use tvol_core::fields::animated_smoke;
use tvol_core::{
    compare_volumes4, compress_tt4, compress_tt4_exact, compress_tucker4, compress_tucker4_exact,
    deserialize_tvol, serialize_tvol, CompressTarget4, CompressedVolume, StorageDtype,
    TvolAssetData,
};

fn rank1_volume(dims: [usize; 4]) -> DenseVolume4 {
    DenseVolume4::from_fn(dims, 1, |x, y, z, t, _| {
        (x as f32 + 1.0) * (y as f32 + 0.5) * (z as f32 + 0.25) * (t as f32 + 0.125)
    })
    .unwrap()
}

#[test]
fn tucker4_reconstructs_rank1_outer_product() {
    let vol = rank1_volume([10, 9, 8, 6]);
    let tucker = compress_tucker4(&vol, CompressTarget4::Ranks([1, 1, 1, 1])).unwrap();
    let metrics = compare_volumes4(&vol, &tucker.reconstruct_dense());
    assert!(metrics.rmse < 1e-4, "rmse={}", metrics.rmse);
}

#[test]
fn tt4_reconstructs_rank1_outer_product() {
    let vol = rank1_volume([10, 9, 8, 6]);
    let tt = compress_tt4(&vol, CompressTarget4::Ranks([1, 1, 1, 1])).unwrap();
    let metrics = compare_volumes4(&vol, &tt.reconstruct_dense());
    assert!(metrics.rmse < 1e-4, "rmse={}", metrics.rmse);
}

#[test]
fn smoke_4d_compresses_with_reasonable_psnr() {
    let vol = animated_smoke([24, 24, 24], 8);
    let tucker = CompressedVolume::Tucker4(
        compress_tucker4(&vol, CompressTarget4::Ranks([6, 6, 6, 5])).unwrap(),
    );
    let tt = CompressedVolume::TensorTrain4(
        compress_tt4(&vol, CompressTarget4::Ranks([10, 10, 8, 8])).unwrap(),
    );
    for (label, compressed) in [("tucker4", &tucker), ("tt4", &tt)] {
        let recon = compressed.reconstruct_dense4().unwrap();
        let m = compare_volumes4(&vol, &recon);
        assert!(m.psnr > 25.0, "{label} PSNR {} dB", m.psnr);
        assert_eq!(compressed.frames(), 8);
        assert!(compressed.is_4d());
    }
}

#[test]
fn temporal_interpolation_matches_dense_quadrilinear() {
    let vol = animated_smoke([16, 16, 16], 6);
    let compressed = CompressedVolume::Tucker4(
        compress_tucker4(&vol, CompressTarget4::Ranks([5, 5, 5, 4])).unwrap(),
    );
    let dense = compressed.reconstruct_dense4().unwrap();
    let mut a = [0.0];
    let mut b = [0.0];
    for i in 0..200 {
        let f = i as f32;
        let gx = (f * 0.37) % 15.0;
        let gy = (f * 0.71) % 15.0;
        let gz = (f * 1.13) % 15.0;
        let gt = (f * 0.29) % 5.0;
        compressed.sample_quadlinear(gx, gy, gz, gt, &mut a);
        dense.sample_quadlinear(gx, gy, gz, gt, &mut b);
        assert!(
            (a[0] - b[0]).abs() < 2e-4,
            "sample at ({gx},{gy},{gz},{gt}): {} vs {}",
            a[0],
            b[0]
        );
    }
}

#[test]
fn randomized_4d_tracks_exact() {
    let vol = animated_smoke([20, 20, 20], 6);
    let target = CompressTarget4::Ranks([5, 5, 5, 4]);
    let exact = compare_volumes4(
        &vol,
        &compress_tucker4_exact(&vol, target)
            .unwrap()
            .reconstruct_dense(),
    );
    let fast = compare_volumes4(
        &vol,
        &compress_tucker4(&vol, target).unwrap().reconstruct_dense(),
    );
    assert!(fast.psnr > 25.0, "randomized tucker4 PSNR {}", fast.psnr);
    assert!(
        fast.psnr > exact.psnr - 1.0,
        "randomized {} dB vs exact {} dB",
        fast.psnr,
        exact.psnr
    );

    let target = CompressTarget4::Ranks([8, 8, 6, 6]);
    let exact = compare_volumes4(
        &vol,
        &compress_tt4_exact(&vol, target)
            .unwrap()
            .reconstruct_dense(),
    );
    let fast = compare_volumes4(
        &vol,
        &compress_tt4(&vol, target).unwrap().reconstruct_dense(),
    );
    assert!(fast.psnr > 25.0, "randomized tt4 PSNR {}", fast.psnr);
    assert!(
        fast.psnr > exact.psnr - 1.0,
        "randomized {} dB vs exact {} dB",
        fast.psnr,
        exact.psnr
    );
}

#[test]
fn tvol_4d_roundtrip_f32_and_f16() {
    let vol = animated_smoke([12, 12, 12], 5);
    let volumes = [
        CompressedVolume::Tucker4(
            compress_tucker4(&vol, CompressTarget4::Ranks([4, 4, 4, 3])).unwrap(),
        ),
        CompressedVolume::TensorTrain4(
            compress_tt4(&vol, CompressTarget4::Ranks([6, 6, 4, 4])).unwrap(),
        ),
    ];
    for compressed in volumes {
        for dtype in [StorageDtype::F32, StorageDtype::F16] {
            let asset = TvolAssetData::new(compressed.clone(), dtype)
                .with_domain([-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]);
            let bytes = serialize_tvol(&asset);
            let loaded = deserialize_tvol(&bytes).unwrap();
            assert_eq!(loaded.dtype, dtype);
            assert_eq!(loaded.frames(), 5);
            assert_eq!(loaded.volume.dims(), [12, 12, 12]);
            let mut a = [0.0];
            let mut b = [0.0];
            for gt in [0.0, 1.5, 3.9, 4.0] {
                compressed.sample_quadlinear(3.2, 4.7, 5.1, gt, &mut a);
                loaded.volume.sample_quadlinear(3.2, 4.7, 5.1, gt, &mut b);
                let tol = if dtype == StorageDtype::F16 {
                    5e-3
                } else {
                    1e-6
                };
                assert!((a[0] - b[0]).abs() < tol, "gt={gt} {} vs {}", a[0], b[0]);
            }
        }
    }
}

#[test]
fn sample_world_time_clamps_time() {
    let vol = animated_smoke([10, 10, 10], 4);
    let compressed = CompressedVolume::Tucker4(
        compress_tucker4(&vol, CompressTarget4::Ranks([4, 4, 4, 3])).unwrap(),
    );
    let mut out = [0.0];
    let mut clamped = [0.0];
    compressed.sample_world_time([0.2, 0.1, -0.3], 2.0, [-1.0; 3], [1.0; 3], &mut out);
    compressed.sample_world_time([0.2, 0.1, -0.3], 1.0, [-1.0; 3], [1.0; 3], &mut clamped);
    assert_eq!(out[0], clamped[0]);
}
