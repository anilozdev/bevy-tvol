use tvol_core::fields::{high_frequency_stress, sdf_smooth_scene};
use tvol_core::{
    compare_volumes, compress_tt, compress_tucker, deserialize_tvol, serialize_tvol,
    CompressTarget, CompressedVolume, DenseVolume, StorageDtype, TvolAssetData,
};

#[test]
fn tucker_reconstructs_rank1_outer_product() {
    let dims = [12, 10, 8];
    let vol = DenseVolume::from_fn(dims, 1, |x, y, z, _| {
        (x as f32 + 1.0) * (y as f32 + 0.5) * (z as f32 + 0.25)
    })
    .unwrap();
    let tucker = compress_tucker(&vol, CompressTarget::Ranks([1, 1, 1])).unwrap();
    let recon = tucker.reconstruct_dense();
    let metrics = compare_volumes(&vol, &recon);
    assert!(metrics.rmse < 1e-4, "rmse={}", metrics.rmse);
}

#[test]
fn tt_reconstructs_rank1_outer_product() {
    let dims = [12, 10, 8];
    let vol = DenseVolume::from_fn(dims, 1, |x, y, z, _| {
        (x as f32 + 1.0) * (y as f32 + 0.5) * (z as f32 + 0.25)
    })
    .unwrap();
    let tt = compress_tt(&vol, CompressTarget::Ranks([1, 1, 0])).unwrap();
    let recon = tt.reconstruct_dense();
    let metrics = compare_volumes(&vol, &recon);
    assert!(metrics.rmse < 1e-4, "rmse={}", metrics.rmse);
}

#[test]
fn tucker_and_tt_compress_smooth_sdf() {
    let vol = sdf_smooth_scene([24, 24, 24]);
    let tucker = compress_tucker(&vol, CompressTarget::Ranks([8, 8, 8])).unwrap();
    let tt = compress_tt(&vol, CompressTarget::Ranks([10, 10, 0])).unwrap();
    let t_metrics = compare_volumes(&vol, &tucker.reconstruct_dense());
    let tt_metrics = compare_volumes(&vol, &tt.reconstruct_dense());
    assert!(t_metrics.rmse < 0.05, "tucker rmse={}", t_metrics.rmse);
    assert!(tt_metrics.rmse < 0.05, "tt rmse={}", tt_metrics.rmse);
}

#[test]
fn relative_error_target_selects_ranks() {
    let vol = sdf_smooth_scene([16, 16, 16]);
    let tucker = compress_tucker(
        &vol,
        CompressTarget::RelativeError {
            tol: 0.05,
            max_rank: 12,
        },
    )
    .unwrap();
    assert!(tucker.ranks.iter().all(|&r| (1..=12).contains(&r)));
}

#[test]
fn trilinear_matches_dense_on_compressed_grid_points() {
    let vol = sdf_smooth_scene([16, 16, 16]);
    let compressed =
        CompressedVolume::Tucker(compress_tucker(&vol, CompressTarget::Ranks([6, 6, 6])).unwrap());
    let recon = compressed.reconstruct_dense();
    let mut a = [0.0];
    let mut b = [0.0];
    for z in 0..16 {
        for y in 0..16 {
            for x in 0..16 {
                compressed.sample_trilinear(x as f32, y as f32, z as f32, &mut a);
                b[0] = recon.get(x, y, z, 0);
                assert!((a[0] - b[0]).abs() < 1e-5);
            }
        }
    }
}

#[test]
fn compressed_trilinear_tracks_dense_ground_truth() {
    let vol = sdf_smooth_scene([20, 20, 20]);
    let compressed = CompressedVolume::TensorTrain(
        compress_tt(&vol, CompressTarget::Ranks([10, 10, 0])).unwrap(),
    );
    let mut dense_s = [0.0];
    let mut comp_s = [0.0];
    let mut sse = 0.0;
    let mut n = 0.0;
    for i in 0..200 {
        let t = i as f32 / 199.0;
        let gx = t * 19.0;
        let gy = (1.0 - t) * 19.0;
        let gz = (0.25 + 0.5 * t) * 19.0;
        vol.sample_trilinear(gx, gy, gz, &mut dense_s);
        compressed.sample_trilinear(gx, gy, gz, &mut comp_s);
        let e = dense_s[0] - comp_s[0];
        sse += e * e;
        n += 1.0;
    }
    let rmse = (sse / n).sqrt();
    assert!(rmse < 0.05, "sample rmse={rmse}");
}

#[test]
fn tvol_roundtrip_f32_and_f16() {
    let vol = sdf_smooth_scene([12, 12, 12]);
    let compressed =
        CompressedVolume::Tucker(compress_tucker(&vol, CompressTarget::Ranks([4, 4, 4])).unwrap());
    for dtype in [StorageDtype::F32, StorageDtype::F16] {
        let asset = TvolAssetData::new(compressed.clone(), dtype)
            .with_domain([-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]);
        let bytes = serialize_tvol(&asset);
        let loaded = deserialize_tvol(&bytes).unwrap();
        assert_eq!(loaded.dtype, dtype);
        assert_eq!(loaded.volume.dims(), [12, 12, 12]);
        let mut a = [0.0];
        let mut b = [0.0];
        compressed.sample_trilinear(3.2, 4.7, 5.1, &mut a);
        loaded.volume.sample_trilinear(3.2, 4.7, 5.1, &mut b);
        let tol = if dtype == StorageDtype::F16 {
            2e-3
        } else {
            1e-6
        };
        assert!(
            (a[0] - b[0]).abs() < tol,
            "dtype={dtype:?} {} vs {}",
            a[0],
            b[0]
        );
    }
}

#[test]
fn tvol_rejects_bad_magic_and_checksum() {
    let vol = sdf_smooth_scene([8, 8, 8]);
    let compressed =
        CompressedVolume::TensorTrain(compress_tt(&vol, CompressTarget::Ranks([3, 3, 0])).unwrap());
    let mut bytes = serialize_tvol(&TvolAssetData::new(compressed, StorageDtype::F32));
    bytes[0] = b'X';
    assert!(deserialize_tvol(&bytes).is_err());

    let vol = sdf_smooth_scene([8, 8, 8]);
    let compressed =
        CompressedVolume::TensorTrain(compress_tt(&vol, CompressTarget::Ranks([3, 3, 0])).unwrap());
    let mut bytes = serialize_tvol(&TvolAssetData::new(compressed, StorageDtype::F32));
    let last = bytes.len() - 1;
    bytes[last] ^= 0xFF;
    assert!(deserialize_tvol(&bytes).is_err());
}

#[test]
fn high_frequency_field_is_hard_for_low_rank() {
    let vol = high_frequency_stress([16, 16, 16]);
    let tucker = compress_tucker(&vol, CompressTarget::Ranks([3, 3, 3])).unwrap();
    let metrics = compare_volumes(&vol, &tucker.reconstruct_dense());
    assert!(
        metrics.rmse > 0.15,
        "expected rank wall, rmse={}",
        metrics.rmse
    );
}

#[test]
fn multi_channel_tucker_roundtrip() {
    let vol = DenseVolume::from_fn([10, 9, 8], 4, |x, y, z, c| {
        (x as f32) * 0.01 + (y as f32) * 0.02 + (z as f32) * 0.03 + c as f32
    })
    .unwrap();
    let tucker = compress_tucker(&vol, CompressTarget::Ranks([3, 3, 3])).unwrap();
    let metrics = compare_volumes(&vol, &tucker.reconstruct_dense());
    assert!(metrics.rmse < 1e-4, "rmse={}", metrics.rmse);
}
