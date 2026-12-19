//! `tvol` command-line tool: compress procedural or raw volumes to `.tvol`,
//! inspect existing assets, and run quick compression benchmarks.

use std::path::PathBuf;
use std::time::Instant;

use half::f16;
use tvol_core::dense::{DenseVolume, DenseVolume4};
use tvol_core::fields::{
    animated_smoke, cloud_density, high_frequency_stress, irradiance_like, sdf_smooth_scene,
};
use tvol_core::{
    compare_volumes, compare_volumes4, compress_tt4_with, compress_tt_with, compress_tucker4_with,
    compress_tucker_with, deserialize_tvol, serialize_tvol, CompressOptions, CompressTarget,
    CompressTarget4, CompressedVolume, ErrorMetrics, RandomizedSvd, StorageDtype, SvdPlan,
    TvolAssetData,
};

const HELP: &str = "\
tvol - compress, inspect and benchmark .tvol volumes

USAGE:
  tvol compress [source] [options] --out <file.tvol>
  tvol inspect <file.tvol>
  tvol bench [--dims <n>] [--frames <n>] [--exact]

COMPRESS SOURCES:
  --preset <sdf|cloud|irradiance|stress|smoke4d>   procedural field (default: sdf)
  --input <file>                                   raw little-endian f32/f16 voxels
  --dims <n | x,y,z>                               grid size (default: 64)
  --frames <n>                                    time slices for 4D input (default: 1)
  --channels <n>                                  channels per voxel (default: 1)
  --input-dtype <f32|f16>                          raw input element type (default: f32)

COMPRESS OPTIONS:
  --method <tucker|tt>                 compression method (default: tucker)
  --rank <n>                          same rank on every mode
  --ranks <a,b[,c[,d]]>                per-mode ranks (default: 8,8,8[,6])
  --tol <t> --max-rank <n>             relative-error rank selection instead of ranks
  --dtype <f16|f32>                    stored payload type (default: f16)
  --exact                             exact deterministic SVD instead of randomized
  --oversample <n>                    sketch oversampling (default: 8)
  --power-iterations <n>              power iterations (default: 2)
  --domain <min:max>                  sampling domain, e.g. -1:-1:-1:1:1:1 (default: -1..1 presets, 0..1 raw)
  --out <file.tvol>                   output path (default: volume.tvol)

EXAMPLES:
  tvol compress --preset smoke4d --dims 64 --frames 16 --rank 8 --dtype f16 --out smoke.tvol
  tvol compress --preset sdf --dims 128 --method tt --ranks 16,16 --out sdf.tvol
  tvol inspect smoke.tvol
  tvol bench --dims 64 --frames 16
";

fn main() {
    if let Err(e) = run() {
        eprintln!("tvol: error: {e}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let cmd = args
        .next()
        .ok_or_else(|| "missing command (try `tvol --help`)".to_string())?;
    let rest: Vec<String> = args.collect();
    match cmd.as_str() {
        "compress" => cmd_compress(&rest),
        "inspect" => cmd_inspect(&rest),
        "bench" => cmd_bench(&rest),
        "-h" | "--help" | "help" => {
            println!("{HELP}");
            Ok(())
        }
        other => Err(format!("unknown command `{other}` (try `tvol --help`)")),
    }
}

#[derive(Default)]
struct Opts {
    preset: Option<String>,
    input: Option<PathBuf>,
    dims: Option<[usize; 3]>,
    frames: Option<usize>,
    channels: Option<usize>,
    input_dtype: Option<String>,
    method: Option<String>,
    rank: Option<usize>,
    ranks: Option<Vec<usize>>,
    tol: Option<f32>,
    max_rank: Option<usize>,
    dtype: Option<String>,
    exact: bool,
    oversample: Option<usize>,
    power_iterations: Option<usize>,
    domain: Option<([f32; 3], [f32; 3])>,
    out: Option<PathBuf>,
}

fn next_value<'a>(args: &'a [String], i: &mut usize, flag: &str) -> Result<&'a str, String> {
    *i += 1;
    args.get(*i)
        .map(|s| s.as_str())
        .ok_or_else(|| format!("`{flag}` needs a value"))
}

fn parse_opts(args: &[String]) -> Result<Opts, String> {
    let mut o = Opts::default();
    let mut i = 0;
    while i < args.len() {
        let flag = args[i].as_str();
        match flag {
            "--preset" => o.preset = Some(next_value(args, &mut i, flag)?.to_string()),
            "--input" => o.input = Some(PathBuf::from(next_value(args, &mut i, flag)?)),
            "--dims" => o.dims = Some(parse_dims(next_value(args, &mut i, flag)?)?),
            "--frames" => o.frames = Some(parse_usize(next_value(args, &mut i, flag)?, flag)?),
            "--channels" => o.channels = Some(parse_usize(next_value(args, &mut i, flag)?, flag)?),
            "--input-dtype" => o.input_dtype = Some(next_value(args, &mut i, flag)?.to_string()),
            "--method" => o.method = Some(next_value(args, &mut i, flag)?.to_string()),
            "--rank" => o.rank = Some(parse_usize(next_value(args, &mut i, flag)?, flag)?),
            "--ranks" => o.ranks = Some(parse_list(next_value(args, &mut i, flag)?)?),
            "--tol" => {
                o.tol = Some(
                    next_value(args, &mut i, flag)?
                        .parse()
                        .map_err(|_| "`--tol` expects a number".to_string())?,
                )
            }
            "--max-rank" => o.max_rank = Some(parse_usize(next_value(args, &mut i, flag)?, flag)?),
            "--dtype" => o.dtype = Some(next_value(args, &mut i, flag)?.to_string()),
            "--exact" => o.exact = true,
            "--oversample" => {
                o.oversample = Some(parse_usize(next_value(args, &mut i, flag)?, flag)?)
            }
            "--power-iterations" => {
                o.power_iterations = Some(parse_usize(next_value(args, &mut i, flag)?, flag)?)
            }
            "--domain" => o.domain = Some(parse_domain(next_value(args, &mut i, flag)?)?),
            "--out" => o.out = Some(PathBuf::from(next_value(args, &mut i, flag)?)),
            "-h" | "--help" => {
                println!("{HELP}");
                return Ok(o);
            }
            other => return Err(format!("unknown argument `{other}`")),
        }
        i += 1;
    }
    Ok(o)
}

fn parse_usize(s: &str, flag: &str) -> Result<usize, String> {
    s.parse()
        .map_err(|_| format!("`{flag}` expects a positive integer, got `{s}`"))
}

fn parse_list(s: &str) -> Result<Vec<usize>, String> {
    s.split(',')
        .map(|p| {
            p.trim()
                .parse::<usize>()
                .map_err(|_| format!("expected a comma-separated rank list, got `{s}`"))
        })
        .collect()
}

fn parse_dims(s: &str) -> Result<[usize; 3], String> {
    let parts: Vec<usize> = parse_list(s)?;
    match parts.as_slice() {
        [n] => Ok([*n, *n, *n]),
        [x, y, z] => Ok([*x, *y, *z]),
        _ => Err(format!("`--dims` expects `n` or `x,y,z`, got `{s}`")),
    }
}

fn parse_domain(s: &str) -> Result<([f32; 3], [f32; 3]), String> {
    let parts: Vec<f32> = s
        .split(':')
        .map(|p| {
            p.trim()
                .parse::<f32>()
                .map_err(|_| format!("`--domain` expects floats separated by `:`, got `{s}`"))
        })
        .collect::<Result<_, _>>()?;
    match parts.as_slice() {
        [min, max] => Ok(([*min; 3], [*max; 3])),
        [x0, y0, z0, x1, y1, z1] => Ok(([*x0, *y0, *z0], [*x1, *y1, *z1])),
        _ => Err(format!(
            "`--domain` expects `min:max` or `x0:y0:z0:x1:y1:z1`, got `{s}`"
        )),
    }
}

enum Source {
    Vol3(DenseVolume),
    Vol4(DenseVolume4),
}

fn build_source(o: &Opts) -> Result<Source, String> {
    if let Some(input) = &o.input {
        let dims = o
            .dims
            .ok_or_else(|| "`--input` requires `--dims x,y,z`".to_string())?;
        let frames = o.frames.unwrap_or(1);
        let channels = o.channels.unwrap_or(1);
        let bytes = std::fs::read(input)
            .map_err(|e| format!("could not read `{}`: {e}", input.display()))?;
        let values = decode_raw(&bytes, o.input_dtype.as_deref().unwrap_or("f32"))?;
        return if frames > 1 {
            DenseVolume4::new([dims[0], dims[1], dims[2], frames], channels, values)
                .map(Source::Vol4)
                .map_err(|e| e.to_string())
        } else {
            DenseVolume::new(dims, channels, values)
                .map(Source::Vol3)
                .map_err(|e| e.to_string())
        };
    }

    let preset = o.preset.as_deref().unwrap_or("sdf");
    let dims = o.dims.unwrap_or([64, 64, 64]);
    let frames = o.frames.unwrap_or(if preset == "smoke4d" { 16 } else { 1 });
    match preset {
        "sdf" => Ok(Source::Vol3(sdf_smooth_scene(dims))),
        "cloud" => Ok(Source::Vol3(cloud_density(dims))),
        "irradiance" => Ok(Source::Vol3(irradiance_like(dims))),
        "stress" => Ok(Source::Vol3(high_frequency_stress(dims))),
        "smoke4d" => Ok(Source::Vol4(animated_smoke(dims, frames))),
        other => Err(format!(
            "unknown preset `{other}` (sdf, cloud, irradiance, stress, smoke4d)"
        )),
    }
}

fn decode_raw(bytes: &[u8], dtype: &str) -> Result<Vec<f32>, String> {
    match dtype {
        "f32" => {
            if !bytes.len().is_multiple_of(4) {
                return Err("raw f32 input length is not a multiple of 4".into());
            }
            Ok(bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect())
        }
        "f16" => {
            if !bytes.len().is_multiple_of(2) {
                return Err("raw f16 input length is not a multiple of 2".into());
            }
            Ok(bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| f16::from_bits(u16::from_le_bytes(*c)).to_f32())
                .collect())
        }
        other => Err(format!("unknown input dtype `{other}` (f32 or f16)")),
    }
}

fn options_from(o: &Opts) -> CompressOptions {
    if o.exact {
        CompressOptions::exact()
    } else {
        let default = RandomizedSvd::default();
        CompressOptions {
            svd: SvdPlan::Randomized(RandomizedSvd {
                oversample: o.oversample.unwrap_or(default.oversample),
                power_iterations: o.power_iterations.unwrap_or(default.power_iterations),
                seed: default.seed,
            }),
        }
    }
}

fn ranks_for(o: &Opts, defaults: &[usize]) -> Vec<usize> {
    if let Some(list) = &o.ranks {
        return list.clone();
    }
    if let Some(r) = o.rank {
        return defaults.iter().map(|_| r).collect();
    }
    defaults.to_vec()
}

fn cmd_compress(args: &[String]) -> Result<(), String> {
    let o = parse_opts(args)?;
    let source = build_source(&o)?;
    let options = options_from(&o);
    let method = o.method.as_deref().unwrap_or("tucker");
    let dtype = match o.dtype.as_deref().unwrap_or("f16") {
        "f16" => StorageDtype::F16,
        "f32" => StorageDtype::F32,
        other => return Err(format!("unknown dtype `{other}` (f16 or f32)")),
    };
    let (domain_min, domain_max) = o.domain.unwrap_or_else(|| {
        if o.input.is_some() {
            ([0.0; 3], [1.0; 3])
        } else {
            ([-1.0; 3], [1.0; 3])
        }
    });

    let t0 = Instant::now();
    let (compressed, asset_dense_bytes, metrics) = match &source {
        Source::Vol3(vol) => {
            let ranks = ranks_for(&o, &[8, 8, 8]);
            let target = target_3d(&o, &ranks)?;
            let compressed = match method {
                "tucker" => CompressedVolume::Tucker(
                    compress_tucker_with(vol, target, options).map_err(|e| e.to_string())?,
                ),
                "tt" => CompressedVolume::TensorTrain(
                    compress_tt_with(vol, target, options).map_err(|e| e.to_string())?,
                ),
                other => return Err(format!("unknown method `{other}` (tucker or tt)")),
            };
            let metrics = compare_volumes(vol, &compressed.reconstruct_dense());
            (compressed, vol.dense_bytes_f32(), metrics)
        }
        Source::Vol4(vol) => {
            let ranks = ranks_for(&o, &[8, 8, 8, 6]);
            let target = target_4d(&o, &ranks)?;
            let compressed = match method {
                "tucker" => CompressedVolume::Tucker4(
                    compress_tucker4_with(vol, target, options).map_err(|e| e.to_string())?,
                ),
                "tt" => CompressedVolume::TensorTrain4(
                    compress_tt4_with(vol, target, options).map_err(|e| e.to_string())?,
                ),
                other => return Err(format!("unknown method `{other}` (tucker or tt)")),
            };
            let recon = compressed
                .reconstruct_dense4()
                .expect("4D source produces 4D asset");
            let metrics = compare_volumes4(vol, &recon);
            (compressed, vol.dense_bytes_f32(), metrics)
        }
    };
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;

    let asset = TvolAssetData::new(compressed, dtype).with_domain(domain_min, domain_max);
    let bytes = serialize_tvol(&asset);
    let out = o.out.unwrap_or_else(|| PathBuf::from("volume.tvol"));
    if let Some(parent) = out.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("could not create `{}`: {e}", parent.display()))?;
        }
    }
    std::fs::write(&out, &bytes)
        .map_err(|e| format!("could not write `{}`: {e}", out.display()))?;

    println!("wrote {} ({} bytes)", out.display(), bytes.len());
    println!("  method        {:?}", asset.method());
    println!("  dtype         {dtype:?}");
    println!(
        "  dims          {:?}  frames {}",
        asset.volume.dims(),
        asset.frames()
    );
    println!("  channels      {}", asset.volume.channels());
    println!("  params        {}", asset.volume.compressed_param_count());
    println!(
        "  gpu bytes     f32 {}  f16 {}",
        asset.volume.compressed_param_count() * 4,
        asset.volume.compressed_param_count() * 2
    );
    println!(
        "  vs dense f32  {:.1}x   ({} bytes)",
        asset_dense_bytes as f64 / (asset.volume.compressed_param_count() * 4) as f64,
        asset_dense_bytes
    );
    print_metrics(&metrics);
    println!("  compress time {elapsed_ms:.3} ms");
    Ok(())
}

fn rank_at(ranks: &[usize], i: usize, default: usize) -> usize {
    ranks
        .get(i)
        .copied()
        .unwrap_or_else(|| ranks.last().copied().unwrap_or(default))
}

fn target_3d(o: &Opts, ranks: &[usize]) -> Result<CompressTarget, String> {
    if let Some(tol) = o.tol {
        return Ok(CompressTarget::RelativeError {
            tol,
            max_rank: o.max_rank.unwrap_or(16),
        });
    }
    let r = [
        rank_at(ranks, 0, 8),
        rank_at(ranks, 1, 8),
        rank_at(ranks, 2, 8),
    ];
    Ok(CompressTarget::Ranks(r))
}

fn target_4d(o: &Opts, ranks: &[usize]) -> Result<CompressTarget4, String> {
    if let Some(tol) = o.tol {
        return Ok(CompressTarget4::RelativeError {
            tol,
            max_rank: o.max_rank.unwrap_or(16),
        });
    }
    let r = [
        rank_at(ranks, 0, 8),
        rank_at(ranks, 1, 8),
        rank_at(ranks, 2, 8),
        rank_at(ranks, 3, 6),
    ];
    Ok(CompressTarget4::Ranks(r))
}

fn print_metrics(m: &ErrorMetrics) {
    println!(
        "  RMSE {:.6e}  PSNR {:.3} dB  max_abs {:.6e}",
        m.rmse, m.psnr, m.max_abs
    );
}

fn cmd_inspect(args: &[String]) -> Result<(), String> {
    let path = args
        .iter()
        .find(|a| !a.starts_with('-'))
        .ok_or_else(|| "usage: tvol inspect <file.tvol>".to_string())?;
    let bytes = std::fs::read(path).map_err(|e| format!("could not read `{path}`: {e}"))?;
    let asset = deserialize_tvol(&bytes).map_err(|e| e.to_string())?;
    let vol = &asset.volume;
    let dims = vol.dims();
    let frames = vol.frames();
    let channels = vol.channels();
    let params = vol.compressed_param_count();
    let dense_values = dims[0] * dims[1] * dims[2] * frames * channels;
    println!("file            {path} ({} bytes)", bytes.len());
    println!("method          {:?}", asset.method());
    println!("dtype           {:?}", asset.dtype);
    println!(
        "dims            {} x {} x {} x {} (frames {frames})",
        dims[0], dims[1], dims[2], frames
    );
    println!("channels        {channels}");
    match vol {
        CompressedVolume::Tucker(v) => {
            println!("ranks           {:?}", v.ranks);
            println!(
                "params          ux={} uy={} uz={} core={}",
                v.ux.len(),
                v.uy.len(),
                v.uz.len(),
                v.core.len()
            );
        }
        CompressedVolume::TensorTrain(v) => {
            println!("ranks           {:?}", v.ranks);
            println!(
                "params          g1={} g2={} g3={}",
                v.g1.len(),
                v.g2.len(),
                v.g3.len()
            );
        }
        CompressedVolume::Tucker4(v) => {
            println!("ranks           {:?}", v.ranks);
            println!(
                "params          ux={} uy={} uz={} ut={} core={}",
                v.ux.len(),
                v.uy.len(),
                v.uz.len(),
                v.ut.len(),
                v.core.len()
            );
        }
        CompressedVolume::TensorTrain4(v) => {
            println!("ranks           {:?}", v.ranks);
            println!(
                "params          g1={} g2={} g3={} g4={}",
                v.g1.len(),
                v.g2.len(),
                v.g3.len(),
                v.g4.len()
            );
        }
    }
    println!("params total    {params} values");
    println!(
        "domain          {:?} .. {:?}",
        asset.domain_min, asset.domain_max
    );
    println!(
        "compressed      f32 {} bytes  f16 {} bytes",
        params * 4,
        params * 2
    );
    println!(
        "dense           f32 {} bytes  f16 {} bytes",
        dense_values * 4,
        dense_values * 2
    );
    println!(
        "ratio vs dense  f32 {:.2}x  f16 {:.2}x",
        dense_values as f64 / params as f64,
        dense_values as f64 / params as f64
    );
    println!(
        "per-frame dense f32 {} bytes",
        dims[0] * dims[1] * dims[2] * channels * 4
    );
    Ok(())
}

fn cmd_bench(args: &[String]) -> Result<(), String> {
    let o = parse_opts(args)?;
    let dims = o.dims.unwrap_or([64, 64, 64]);
    let frames = o.frames.unwrap_or(16);
    let options = options_from(&o);

    println!("tvol quick benchmark  (plan: {})", plan_label(&options));
    println!();

    // 3D smooth SDF.
    let vol = sdf_smooth_scene(dims);
    println!(
        "smooth SDF {:?}  dense f32 {} bytes",
        dims,
        vol.dense_bytes_f32()
    );
    bench_3d(
        "Tucker",
        &vol,
        CompressTarget::Ranks([8, 8, 8]),
        options,
        true,
    );
    bench_3d(
        "TT-SVD",
        &vol,
        CompressTarget::Ranks([12, 12, 0]),
        options,
        false,
    );
    println!();

    // 4D animated smoke.
    let vol4 = animated_smoke(dims, frames);
    println!(
        "animated smoke {:?} x {frames}  dense f32 {} bytes",
        dims,
        vol4.dense_bytes_f32()
    );
    bench_4d(
        "Tucker4D",
        &vol4,
        CompressTarget4::Ranks([8, 8, 8, 6]),
        options,
        true,
    );
    bench_4d(
        "TT-SVD 4D",
        &vol4,
        CompressTarget4::Ranks([10, 10, 8, 8]),
        options,
        false,
    );
    Ok(())
}

fn plan_label(options: &CompressOptions) -> String {
    match options.svd {
        SvdPlan::Exact => "exact".to_string(),
        SvdPlan::Randomized(p) => format!(
            "randomized (oversample {}, power iterations {})",
            p.oversample, p.power_iterations
        ),
    }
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
    let ms = t0.elapsed().as_secs_f64() * 1e3;
    let recon = compressed.reconstruct_dense();
    let m = compare_volumes(vol, &recon);
    println!(
        "  {label:<10} {:>10.3} ms  params {:>8}  f16 {:>8} B  PSNR {:>7.3} dB",
        ms,
        compressed.compressed_param_count(),
        compressed.compressed_param_count() * 2,
        m.psnr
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
    let ms = t0.elapsed().as_secs_f64() * 1e3;
    let recon = compressed.reconstruct_dense4().expect("4D");
    let m = compare_volumes4(vol, &recon);
    println!(
        "  {label:<10} {:>10.3} ms  params {:>8}  f16 {:>8} B  PSNR {:>7.3} dB",
        ms,
        compressed.compressed_param_count(),
        compressed.compressed_param_count() * 2,
        m.psnr
    );
}
