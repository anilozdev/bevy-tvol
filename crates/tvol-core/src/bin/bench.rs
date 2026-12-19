//! Reproducible `--release` benchmark for Tucker and TT compression.

use std::time::Instant;

use tvol_core::fields::{cloud_density, high_frequency_stress, irradiance_like, sdf_smooth_scene};
use tvol_core::{
    compare_volumes, compress_tt, compress_tucker, serialize_tvol, CompressTarget,
    CompressedVolume, DenseVolume, StorageDtype, TvolAssetData,
};

struct Case {
    name: &'static str,
    volume: DenseVolume,
    tucker_ranks: [usize; 3],
    tt_ranks: [usize; 3],
}

fn main() {
    println!("bevy-tvol / tvol-core benchmark");
    println!("build: release recommended (`cargo run --release -p tvol-core --bin bench`)");
    println!();

    let cases = vec![
        Case {
            name: "smooth SDF 128^3",
            volume: sdf_smooth_scene([128, 128, 128]),
            tucker_ranks: [12, 12, 12],
            tt_ranks: [16, 16, 0],
        },
        Case {
            name: "smooth SDF 256^3",
            volume: sdf_smooth_scene([256, 256, 256]),
            tucker_ranks: [16, 16, 16],
            tt_ranks: [20, 20, 0],
        },
        Case {
            name: "procedural cloud/fog 128^3",
            volume: cloud_density([128, 128, 128]),
            tucker_ranks: [16, 16, 16],
            tt_ranks: [20, 20, 0],
        },
        Case {
            name: "irradiance-like 64^3 x4",
            volume: irradiance_like([64, 64, 64]),
            tucker_ranks: [8, 8, 8],
            tt_ranks: [12, 12, 0],
        },
        Case {
            name: "high-frequency / discontinuity 64^3",
            volume: high_frequency_stress([64, 64, 64]),
            tucker_ranks: [8, 8, 8],
            tt_ranks: [12, 12, 0],
        },
    ];

    for case in cases {
        run_case(&case);
    }
}

fn run_case(case: &Case) {
    let vol = &case.volume;
    println!("=== {} ===", case.name);
    println!(
        "dims={:?} channels={} voxels={}",
        vol.dims,
        vol.channels,
        vol.voxel_count()
    );
    println!(
        "dense VRAM: f32={} bytes  f16={} bytes",
        vol.dense_bytes_f32(),
        vol.dense_bytes_f16()
    );

    bench_method(
        "Tucker",
        vol,
        CompressTarget::Ranks(case.tucker_ranks),
        true,
    );
    bench_method("TT-SVD", vol, CompressTarget::Ranks(case.tt_ranks), false);
    println!();
}

fn bench_method(label: &str, vol: &DenseVolume, target: CompressTarget, tucker: bool) {
    let t0 = Instant::now();
    let compressed = if tucker {
        CompressedVolume::Tucker(compress_tucker(vol, target).expect("tucker"))
    } else {
        CompressedVolume::TensorTrain(compress_tt(vol, target).expect("tt"))
    };
    let compress_ms = t0.elapsed().as_secs_f64() * 1e3;

    let recon = compressed.reconstruct_dense();
    let metrics = compare_volumes(vol, &recon);

    let asset_f32 = TvolAssetData::new(compressed.clone(), StorageDtype::F32);
    let asset_f16 = TvolAssetData::new(compressed.clone(), StorageDtype::F16);
    let bytes_f32 = serialize_tvol(&asset_f32);
    let bytes_f16 = serialize_tvol(&asset_f16);
    let gpu_f32 = asset_f32.compressed_gpu_bytes();
    let gpu_f16 = asset_f16.compressed_gpu_bytes();
    let ratio_f32 = vol.dense_bytes_f32() as f64 / gpu_f32 as f64;
    let ratio_f16 = vol.dense_bytes_f16() as f64 / gpu_f16 as f64;

    let samples = 200_000usize;
    let mut out = vec![0.0f32; vol.channels];
    let t1 = Instant::now();
    let mut acc = 0.0f32;
    for i in 0..samples {
        let t = (i as f32 + 0.5) / samples as f32;
        let gx = t * (vol.nx() - 1) as f32;
        let gy = ((i * 17) % vol.ny()) as f32 + 0.25;
        let gz = ((i * 13) % vol.nz()) as f32 + 0.75;
        compressed.sample_trilinear(
            gx,
            gy.min((vol.ny() - 1) as f32),
            gz.min((vol.nz() - 1) as f32),
            &mut out,
        );
        acc += out[0];
    }
    let sample_s = t1.elapsed().as_secs_f64();
    let throughput = samples as f64 / sample_s;

    println!("-- {label} --");
    println!("compress_time_ms: {compress_ms:.3}");
    println!(
        ".tvol bytes f32: {}  f16: {}",
        bytes_f32.len(),
        bytes_f16.len()
    );
    println!("compressed VRAM f32: {gpu_f32} bytes  f16: {gpu_f16} bytes");
    println!("compression ratio vs dense f32: {ratio_f32:.3}x   vs dense f16: {ratio_f16:.3}x");
    println!(
        "RMSE: {:.6e}  PSNR: {:.3} dB  max_abs: {:.6e}",
        metrics.rmse, metrics.psnr, metrics.max_abs
    );
    println!(
        "point-sample throughput: {throughput:.1} samples/s  ({samples} samples, checksum={acc:.5})"
    );
}
