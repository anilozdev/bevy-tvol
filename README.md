# bevy-tvol

Tucker (HOSVD) and Tensor-Train (TT-SVD) compression for 3D volumetric game assets, with on-the-fly WGSL evaluation from GPU storage buffers.

## What this is

`bevy-tvol` compresses smooth 3D fields — signed distance fields, volumetric cloud/fog density, and multi-channel irradiance-like probe grids — into a compact factorized representation. At runtime the Bevy plugin uploads only the compressed cores and factors. Shaders reconstruct samples with trilinear interpolation directly from those buffers. A dense 3D texture is never expanded in VRAM.

The workspace has two crates:

- `tvol-core` — compression, reconstruction, continuous sampling, `.tvol` serialization, and the benchmark binary. No Bevy dependency.
- `bevy_tvol` — `TvolAsset`, `.tvol` `AssetLoader`, `GpuTvol` `RenderAsset`, reusable `tvol_sample.wgsl`, and a raymarching example.

## What this is NOT

This is not a replacement for hardware block compression of ordinary 2D textures. BC7 / ASTC win for albedo, normals, and other 2D maps: they are fast, ubiquitous, and designed for high-frequency image content.

Tucker and Tensor-Train target **smooth 3D/4D volumetric assets**. They still hit a **rank wall** on high-frequency, random, or sharply discontinuous fields. The benchmark includes that stress case on purpose: compression ratio can stay high while RMSE/PSNR collapse.

## Quickstart

```bash
# Core tests (no GPU required)
cargo test -p tvol-core

# Full workspace tests, including WGSL validation
cargo test --workspace

# Benchmark (release). Workspace equivalent of `cargo run --release --bin bench`.
cargo run --release -p tvol-core --bin bench

# Bevy example: compress/load a .tvol SDF and raymarch it
# Workspace equivalent of `cargo check --examples`.
cargo check --workspace --examples
cargo run -p bevy_tvol --example volumetric_sdf
```

Compress a dense volume:

```rust
use tvol_core::{compress_tucker, CompressTarget, DenseVolume};

let volume = DenseVolume::from_fn([64, 64, 64], 1, |x, y, z, _| {
    let p = [x, y, z].map(|i| i as f32 / 63.0 * 2.0 - 1.0);
    (p[0]*p[0] + p[1]*p[1] + p[2]*p[2]).sqrt() - 0.55
})?;
let tucker = compress_tucker(&volume, CompressTarget::Ranks([8, 8, 8]))?;
let mut sample = [0.0];
tucker.sample_trilinear(12.3, 20.1, 7.8, &mut sample);
```

## Architecture

1. A dense grid is unfolded along each spatial mode.
2. **Tucker / HOSVD** computes a truncated SVD of each unfolding, keeps factor matrices `Ux, Uy, Uz`, and contracts the volume into a small core `G`.
3. **TT-SVD** factors the same grid into three cores with ranks `(r1, r2)`.
4. Rank can be set explicitly or chosen from a relative singular-energy tolerance.
5. Sampling reconstructs the eight neighboring voxels from the compressed factors, then applies trilinear interpolation. The dense grid is not rebuilt.
6. `bevy_tvol` serializes the result as `.tvol`, loads it as `TvolAsset`, and prepares `GpuTvol` storage buffers in the render world.

SVD is a thin factorization: the Gram matrix is formed on the smaller unfolding dimension, then diagonalized with cyclic Jacobi. That keeps a `256 x 65536` unfolding from allocating a `65536²` factor.

## `.tvol` format (version 1)

Little-endian, 80-byte header, CRC-32 validated:

| Offset | Field |
| --- | --- |
| 0 | magic `TVOL` |
| 4 | version `u32 = 1` |
| 8 | method `u8` (1 = Tucker, 2 = TT) |
| 9 | dtype `u8` (1 = f32, 2 = f16) |
| 10 | channels `u16` |
| 12 | dims `u32 x 3` |
| 24 | ranks `u32 x 3` (TT uses the first two) |
| 36 | flags `u32` |
| 40 | domain min/max `f32 x 3` each |
| 64 | payload length `u64` |
| 72 | payload CRC-32 |
| 76 | header CRC-32 of bytes `[0, 76)` |

Payload order:

- Tucker: `Ux`, `Uy`, `Uz`, core `G`
- TT: `G1`, `G2`, `G3`

Cores and factors may be stored as `f32` or `f16`. GPU upload packs values into `u32` storage-buffer words (raw `f32` bits, or two `f16` values per word).

## Verified Benchmark Summary

Measured in this environment with:

```bash
cargo run --release -p tvol-core --bin bench
```

Machine: Linux cloud VM, `rustc 1.100.1`, release profile. Each case reports dense VRAM, compressed VRAM, compression ratio, RMSE, PSNR, max-abs error, compression time, and CPU point-sampling throughput (200,000 trilinear samples from the compressed representation).

Ranks used: Tucker `[12,12,12]` / TT `(16,16)` at 128³ SDF; Tucker `[16,16,16]` / TT `(20,20)` at 256³ SDF; Tucker `[16,16,16]` / TT `(20,20)` for 128³ clouds; Tucker `[8,8,8]` / TT `(12,12)` for 64³ irradiance and the 64³ stress field.

### Smooth analytical SDF, 128³

Dense VRAM: 8,388,608 B (`f32`), 4,194,304 B (`f16`).

| Method | Compress | `.tvol` VRAM f32 / f16 | Ratio vs dense | RMSE | PSNR | Max abs | Sample/s |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| Tucker | 2008.344 ms | 25,344 / 12,672 B | 330.990x | 1.929813e-3 | 57.267 dB | 2.824029e-2 | 101,221.3 |
| TT-SVD | 896.456 ms | 147,456 / 73,728 B | 56.889x | 1.172152e-3 | 61.598 dB | 1.956297e-2 | 582,902.7 |

### Smooth analytical SDF, 256³

Dense VRAM: 67,108,864 B (`f32`), 33,554,432 B (`f16`).

| Method | Compress | `.tvol` VRAM f32 / f16 | Ratio vs dense | RMSE | PSNR | Max abs | Sample/s |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| Tucker | 46741.510 ms | 65,536 / 32,768 B | 1024.000x | 1.149347e-3 | 61.798 dB | 2.366757e-2 | 42,950.5 |
| TT-SVD | 19660.581 ms | 450,560 / 225,280 B | 148.945x | 7.846401e-4 | 65.114 dB | 1.740226e-2 | 455,109.5 |

### Procedural cloud/fog density, 128³

Dense VRAM: 8,388,608 B (`f32`), 4,194,304 B (`f16`).

| Method | Compress | `.tvol` VRAM f32 / f16 | Ratio vs dense | RMSE | PSNR | Max abs | Sample/s |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| Tucker | 1905.512 ms | 40,960 / 20,480 B | 204.800x | 2.711200e-3 | 44.109 dB | 2.197450e-2 | 42,973.9 |
| TT-SVD | 787.479 ms | 225,280 / 112,640 B | 37.236x | 1.279680e-3 | 50.630 dB | 1.392947e-2 | 479,695.7 |

### Smooth multi-channel irradiance-like field, 64³ × 4

Dense VRAM: 4,194,304 B (`f32`), 2,097,152 B (`f16`).

| Method | Compress | `.tvol` VRAM f32 / f16 | Ratio vs dense | RMSE | PSNR | Max abs | Sample/s |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| Tucker | 244.305 ms | 14,336 / 7,168 B | 292.571x | 4.901292e-8 | 146.194 dB | 3.576279e-7 | 82,370.2 |
| TT-SVD | 1263.839 ms | 52,224 / 26,112 B | 80.314x | 3.940730e-8 | 148.088 dB | 2.384186e-7 | 801,283.3 |

### High-frequency / sharp-discontinuity stress case, 64³

Dense VRAM: 1,048,576 B (`f32`), 524,288 B (`f16`). This is the rank wall: the field mixes a checkerboard, hash noise, and a discontinuous step. Low-rank Tucker/TT keep a high compression ratio and lose the signal.

| Method | Compress | `.tvol` VRAM f32 / f16 | Ratio vs dense | RMSE | PSNR | Max abs | Sample/s |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| Tucker | 86.118 ms | 8,192 / 4,096 B | 128.000x | 2.033514e-1 | 19.501 dB | 5.653244e-1 | 315,596.3 |
| TT-SVD | 36.480 ms | 43,008 / 21,504 B | 24.381x | 1.924059e-1 | 19.982 dB | 6.895955e-1 | 934,498.1 |

These numbers are CPU reconstruction / sampling figures from `tvol-core`. They are not GPU timings.

## Honest limits

- High-frequency, random, or discontinuous volumes need ranks that approach the dense size. Compression then stops being useful.
- HOSVD / TT-SVD are offline, CPU-side, and `O(n^4)`-ish in the unfolding products. 256³ Tucker compression took 46741.510 ms in the recorded run.
- CPU Tucker sampling reconstructs eight corners from the core. That is more expensive than a hardware filtered 3D texture fetch. TT sampling was faster in these measurements because evaluation is a short chain of small contractions.
- The WGSL TT path currently assumes ranks `<= 64` because the intermediate vector lives in a fixed-size function array.
- `f16` storage halves payload size and adds quantization error on top of the low-rank approximation.
- Gram-matrix SVD is accurate enough for these graphics fields and is not a general-purpose LAPACK replacement.
- The Bevy example is a compile-checked raymarcher. This environment did not run a full interactive GPU session as part of the recorded benchmark table.

## License

Dual-licensed under MIT or Apache-2.0.
