//! Reproducible `--release` benchmark for Tucker and TT compression.
//!
//! Default runs both the fast randomized plan and the exact reference plan for
//! every case. Pass `--quick` to skip the expensive exact runs on the largest
//! cases.

use std::time::Instant;

use tvol_core::dense::DenseVolume4;
use tvol_core::fields::{
    animated_smoke, cloud_density, high_frequency_stress, irradiance_like, sdf_smooth_scene,
};
use tvol_core::{
    compare_volumes, compare_volumes4, compress_tt4_with, compress_tt_with, compress_tucker4_with,
    compress_tucker_with, serialize_tvol, CompressOptions, CompressTarget, CompressTarget4,
    CompressedVolume, DenseVolume, ErrorMetrics, StorageDtype, SvdPlan, TvolAssetData,
};

struct Case {
    name: &'static str,
    volume: DenseVolume,
    tucker_ranks: [usize; 3],
    tt_ranks: [usize; 3],
}

struct Case4 {
    name: &'static str,
    volume: DenseVolume4,
    tucker_ranks: [usize; 4],
    tt_ranks: [usize; 4],
}

fn main() {
    let quick = std::env::args().any(|a| a == "--quick");
    println!("bevy-tvol / tvol-core benchmark (v0.2)");
    println!("build: release recommended (`cargo run --release -p tvol-core --bin bench`)");
    if quick {
        println!("mode: --quick (skips exact SVD on the largest cases)");
    }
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
        run_case(&case, quick);
    }

    let case4 = Case4 {
        name: "animated smoke 64^3 x 16",
        volume: animated_smoke([64, 64, 64], 16),
        tucker_ranks: [8, 8, 8, 6],
        tt_ranks: [10, 10, 8, 0],
    };
    run_case4(&case4, quick);

    println!("notes: CPU compression and CPU point-sampling only; not GPU timings.");
}

fn randomized() -> CompressOptions {
    CompressOptions::default()
}

fn exact() -> CompressOptions {
    CompressOptions::exact()
}

fn plan_label(options: CompressOptions) -> &'static str {
    match options.svd {
        SvdPlan::Exact => "exact",
        SvdPlan::Randomized(_) => "randomized",
    }
}

fn run_case(case: &Case, quick: bool) {
    let vol = &case.volume;
    let big = vol.nx() >= 256;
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

    for options in [randomized(), exact()] {
        if quick && big && matches!(options.svd, SvdPlan::Exact) {
            println!(
                "-- Tucker ({}) -- skipped in --quick mode",
                plan_label(options)
            );
            continue;
        }
        bench_3d(
            "Tucker",
            vol,
            CompressTarget::Ranks(case.tucker_ranks),
            options,
            true,
        );
    }
    for options in [randomized(), exact()] {
        if quick && big && matches!(options.svd, SvdPlan::Exact) {
            println!(
                "-- TT-SVD ({}) -- skipped in --quick mode",
                plan_label(options)
            );
            continue;
        }
        bench_3d(
            "TT-SVD",
            vol,
            CompressTarget::Ranks(case.tt_ranks),
            options,
            false,
        );
    }
    println!();
}

fn run_case4(case: &Case4, quick: bool) {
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

    for options in [randomized(), exact()] {
        bench_4d(
            "Tucker4D",
            vol,
            CompressTarget4::Ranks(case.tucker_ranks),
            options,
            true,
        );
    }
    for options in [randomized(), exact()] {
        if quick && matches!(options.svd, SvdPlan::Exact) {
            println!(
                "-- TT-SVD 4D ({}) -- skipped in --quick mode",
                plan_label(options)
            );
            continue;
        }
        bench_4d(
            "TT-SVD 4D",
            vol,
            CompressTarget4::Ranks(case.tt_ranks),
            options,
            false,
        );
    }
    println!();
}

#[allow(clippy::too_many_arguments)]
fn report_common(
    label: &str,
    options: CompressOptions,
    compressed: &CompressedVolume,
    dense_f32: usize,
    dense_f16: usize,
    metrics: ErrorMetrics,
    compress_ms: f64,
    sample_s: f64,
    samples: usize,
) {
    let asset_f32 = TvolAssetData::new(compressed.clone(), StorageDtype::F32);
    let asset_f16 = TvolAssetData::new(compressed.clone(), StorageDtype::F16);
    let bytes_f32 = serialize_tvol(&asset_f32);
    let bytes_f16 = serialize_tvol(&asset_f16);
    let gpu_f32 = asset_f32.compressed_gpu_bytes();
    let gpu_f16 = asset_f16.compressed_gpu_bytes();
    let ratio_f32 = dense_f32 as f64 / gpu_f32 as f64;
    let ratio_f16 = dense_f16 as f64 / gpu_f16 as f64;
    let throughput = samples as f64 / sample_s;

    println!("-- {label} ({}) --", plan_label(options));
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
    println!("point-sample throughput: {throughput:.1} samples/s  ({samples} samples)",);
}

fn bench_3d(
    label: &str,
    vol: &DenseVolume,
    target: CompressTarget,
    options: CompressOptions,
    tucker: bool,
) {
    let t0 = Instant::now();
    let compressed = if tucker {
        CompressedVolume::Tucker(compress_tucker_with(vol, target, options).expect("tucker"))
    } else {
        CompressedVolume::TensorTrain(compress_tt_with(vol, target, options).expect("tt"))
    };
    let compress_ms = t0.elapsed().as_secs_f64() * 1e3;

    let recon = compressed.reconstruct_dense();
    let metrics = compare_volumes(vol, &recon);

    let samples = 200_000usize;
    let mut out = vec![0.0f32; vol.channels];
    let t1 = Instant::now();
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
    }
    let sample_s = t1.elapsed().as_secs_f64();

    report_common(
        label,
        options,
        &compressed,
        vol.dense_bytes_f32(),
        vol.dense_bytes_f16(),
        metrics,
        compress_ms,
        sample_s,
        samples,
    );
}

fn bench_4d(
    label: &str,
    vol: &DenseVolume4,
    target: CompressTarget4,
    options: CompressOptions,
    tucker: bool,
) {
    let t0 = Instant::now();
    let compressed = if tucker {
        CompressedVolume::Tucker4(compress_tucker4_with(vol, target, options).expect("tucker4"))
    } else {
        CompressedVolume::TensorTrain4(compress_tt4_with(vol, target, options).expect("tt4"))
    };
    let compress_ms = t0.elapsed().as_secs_f64() * 1e3;

    let recon = compressed.reconstruct_dense4().expect("4D reconstruction");
    let metrics = compare_volumes4(vol, &recon);

    let samples = 50_000usize;
    let mut out = vec![0.0f32; vol.channels];
    let t1 = Instant::now();
    for i in 0..samples {
        let t = (i as f32 + 0.5) / samples as f32;
        let gx = t * (vol.nx() - 1) as f32;
        let gy = ((i * 17) % vol.ny()) as f32 + 0.25;
        let gz = ((i * 13) % vol.nz()) as f32 + 0.75;
        let gt = ((i * 7) % (vol.nt() * 4)) as f32 * 0.25;
        compressed.sample_quadlinear(
            gx,
            gy.min((vol.ny() - 1) as f32),
            gz.min((vol.nz() - 1) as f32),
            gt.min((vol.nt() - 1) as f32),
            &mut out,
        );
    }
    let sample_s = t1.elapsed().as_secs_f64();

    report_common(
        label,
        options,
        &compressed,
        vol.dense_bytes_f32(),
        vol.dense_bytes_f16(),
        metrics,
        compress_ms,
        sample_s,
        samples,
    );
}
