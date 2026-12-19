//! Randomized SVD must track the exact SVD closely on the fields we compress.

use tvol_core::fields::{cloud_density, sdf_smooth_scene};
use tvol_core::{
    compare_volumes, compress_tt, compress_tt_exact, compress_tucker, compress_tucker_exact,
    CompressTarget, CompressedVolume,
};

#[test]
fn randomized_tucker_tracks_exact_psnr() {
    let vol = sdf_smooth_scene([32, 32, 32]);
    let target = CompressTarget::Ranks([6, 6, 6]);
    let exact = compare_volumes(
        &vol,
        &compress_tucker_exact(&vol, target)
            .unwrap()
            .reconstruct_dense(),
    );
    let fast = compare_volumes(
        &vol,
        &compress_tucker(&vol, target).unwrap().reconstruct_dense(),
    );
    assert!(fast.psnr > 35.0, "randomized tucker PSNR {}", fast.psnr);
    assert!(
        fast.psnr > exact.psnr - 1.0,
        "randomized {} dB vs exact {} dB",
        fast.psnr,
        exact.psnr
    );
}

#[test]
fn randomized_tt_tracks_exact_psnr() {
    let vol = cloud_density([32, 32, 32]);
    let target = CompressTarget::Ranks([10, 10, 0]);
    let exact = compare_volumes(
        &vol,
        &compress_tt_exact(&vol, target).unwrap().reconstruct_dense(),
    );
    let fast = compare_volumes(
        &vol,
        &compress_tt(&vol, target).unwrap().reconstruct_dense(),
    );
    assert!(fast.psnr > 25.0, "randomized tt PSNR {}", fast.psnr);
    assert!(
        fast.psnr > exact.psnr - 1.0,
        "randomized {} dB vs exact {} dB",
        fast.psnr,
        exact.psnr
    );
}

#[test]
fn both_svd_paths_track_dense_ground_truth_sampling() {
    let vol = sdf_smooth_scene([24, 24, 24]);
    let exact = CompressedVolume::Tucker(
        compress_tucker_exact(&vol, CompressTarget::Ranks([5, 5, 5])).unwrap(),
    );
    let fast =
        CompressedVolume::Tucker(compress_tucker(&vol, CompressTarget::Ranks([5, 5, 5])).unwrap());
    let mut truth = [0.0];
    let mut a = [0.0];
    let mut b = [0.0];
    let mut sse_exact = 0.0f64;
    let mut sse_fast = 0.0f64;
    let n = 256;
    for i in 0..n {
        let t = (i as f32 + 0.5) / n as f32;
        let gx = t * 23.0;
        let gy = (1.0 - t) * 23.0;
        let gz = (0.5 + 0.5 * (t * 6.0).sin()) * 23.0;
        vol.sample_trilinear(gx, gy, gz, &mut truth);
        exact.sample_trilinear(gx, gy, gz, &mut a);
        fast.sample_trilinear(gx, gy, gz, &mut b);
        sse_exact += (truth[0] - a[0]).powi(2) as f64;
        sse_fast += (truth[0] - b[0]).powi(2) as f64;
    }
    let rmse_exact = (sse_exact / n as f64).sqrt();
    let rmse_fast = (sse_fast / n as f64).sqrt();
    assert!(rmse_fast < 0.05, "randomized sample rmse {rmse_fast}");
    assert!(
        rmse_fast < rmse_exact * 2.0 + 1e-3,
        "randomized {rmse_fast} vs exact {rmse_exact}"
    );
}

#[test]
fn exact_path_is_deterministic() {
    let vol = sdf_smooth_scene([16, 16, 16]);
    let a = compress_tucker_exact(&vol, CompressTarget::Ranks([4, 4, 4])).unwrap();
    let b = compress_tucker_exact(&vol, CompressTarget::Ranks([4, 4, 4])).unwrap();
    assert_eq!(a.ux, b.ux);
    assert_eq!(a.core, b.core);
}

#[test]
fn randomized_path_is_deterministic() {
    let vol = sdf_smooth_scene([16, 16, 16]);
    let a = compress_tucker(&vol, CompressTarget::Ranks([4, 4, 4])).unwrap();
    let b = compress_tucker(&vol, CompressTarget::Ranks([4, 4, 4])).unwrap();
    assert_eq!(a.ux, b.ux);
    assert_eq!(a.core, b.core);
}

#[test]
fn relative_error_target_works_with_both_plans() {
    let vol = sdf_smooth_scene([16, 16, 16]);
    let target = CompressTarget::RelativeError {
        tol: 0.05,
        max_rank: 12,
    };
    let exact = compress_tucker_exact(&vol, target).unwrap();
    let fast = compress_tucker(&vol, target).unwrap();
    assert!(exact.ranks.iter().all(|&r| (1..=12).contains(&r)));
    assert!(fast.ranks.iter().all(|&r| (1..=12).contains(&r)));
}
