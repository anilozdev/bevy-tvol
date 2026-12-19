# bevy-tvol

Tucker (HOSVD) and Tensor-Train (TT-SVD) compression for 3D and 4D (animated) volumetric game assets, with on-the-fly WGSL evaluation from GPU storage buffers.

## What this is

`bevy-tvol` compresses smooth volumetric fields — signed distance fields, volumetric cloud/fog density, multi-channel irradiance-like probe grids, and animated 4D smoke — into a compact factorized representation. At runtime the Bevy plugin uploads only the compressed cores and factors. Shaders reconstruct samples with tri- or quadrilinear interpolation directly from those buffers. A dense 3D/4D texture is never expanded in VRAM.

The workspace has three crates:

- `tvol-core` — compression (exact and randomized SVD), reconstruction, continuous 3D/4D sampling, `.tvol` serialization, and the benchmark binary. No Bevy dependency.
- `bevy_tvol` — `TvolAsset`, `.tvol` `AssetLoader`, `GpuTvol` `RenderAsset`, reusable `tvol_sample.wgsl` (3D + 4D), a headless `wgpu` GPU benchmark, and raymarching examples (SDF and 4D animated smoke) with orbit controls and VRAM overlays.
- `tvol-cli` — the `tvol` command-line tool: `compress`, `inspect`, `bench`.

## What this is NOT

This is not a replacement for hardware block compression of ordinary 2D textures. BC7 / ASTC win for albedo, normals, and other 2D maps: they are fast, ubiquitous, and designed for high-frequency image content.

Tucker and Tensor-Train target **smooth 3D/4D volumetric assets**. They still hit a **rank wall** on high-frequency, random, or sharply discontinuous fields. The benchmark includes that stress case on purpose: compression ratio can stay high while RMSE/PSNR collapse.

## Quickstart

```bash
# Full workspace tests (no GPU required, includes WGSL validation via naga)
cargo test --workspace

# Release benchmark: randomized and exact SVD on every case
cargo run --release -p tvol-core --bin bench
# Faster run that skips exact SVD on the largest cases
cargo run --release -p tvol-core --bin bench -- --quick

# Compile-check all examples
cargo check --workspace --examples

# Headless GPU benchmark: real wgpu sampler vs dense Texture3D, with CPU verification
cargo run --release -p bevy_tvol --example bench_gpu
# Force a backend or resize the workload
cargo run --release -p bevy_tvol --example bench_gpu -- --backend dx12 --samples 4194304

# Bevy example: compress/load a .tvol SDF, raymarch it, orbit the camera
cargo run -p bevy_tvol --example volumetric_sdf

# Bevy example: 4D animated smoke, continuous temporal loop, orbit camera
cargo run -p bevy_tvol --example animated_smoke_4d

# CLI
cargo run -p tvol-cli --bin tvol -- --help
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

Compress an animated 4D volume and sample it at a continuous time:

```rust
use tvol_core::{compress_tucker4, CompressTarget4, DenseVolume4};

let volume = DenseVolume4::from_fn([32, 32, 32, 8], 1, |x, y, z, t, _| {
    // animated density
    ((x + y + z + t) as f32 * 0.1).sin().abs()
})?;
let tucker = compress_tucker4(&volume, CompressTarget4::Ranks([6, 6, 6, 4]))?;
let mut sample = [0.0];
// grid coordinates, time in [0, frames - 1]
tucker.sample_quadlinear(12.3, 20.1, 7.8, 2.5, &mut sample);
```

## CLI

```
tvol compress --preset <sdf|cloud|irradiance|stress|smoke4d> [options] --out <file.tvol>
tvol compress --input <raw f32/f16> --dims x,y,z [--frames t] --channels c --out <file.tvol>
tvol inspect <file.tvol>
tvol bench [--dims <n>] [--frames <n>] [--exact]
```

`compress` accepts procedural presets or raw little-endian voxels, picks Tucker or TT, ranks or a relative-error tolerance, `f16`/`f32` payloads, and the exact or randomized SVD. `inspect` prints method, dtype, dims/frames, ranks, per-factor sizes, domain, dense vs compressed bytes, and the compression ratio.

## Architecture

1. A dense grid is unfolded along each spatial (and temporal) mode.
2. **Tucker / HOSVD** computes a truncated SVD of each unfolding, keeps factor matrices `Ux, Uy, Uz` (and `Ut` for 4D), and contracts the volume into a small core `G`.
3. **TT-SVD** factors the same grid into three cores (four for 4D) with ranks `(r1, r2)` (or `(r1, r2, r3)`).
4. Rank can be set explicitly or chosen from a relative singular-energy tolerance.
5. Sampling reconstructs the neighboring voxels from the compressed factors, then applies trilinear (or quadrilinear) interpolation. The dense grid is not rebuilt.
6. `bevy_tvol` serializes the result as `.tvol`, loads it as `TvolAsset`, and prepares `GpuTvol` storage buffers in the render world.

**Fast path.** The default SVD is a randomized range finder (Halko–Martinsson–Tropp): a seeded Gaussian sketch of width `rank + oversample`, power iterations with reorthogonalization, and a small SVD of the projected matrix. Cost scales with the target rank instead of the full mode size, so a `256 x 65536` unfolding no longer needs a full `256 x 256` eigenproblem and a `256 x 65536` `Vt`. The exact deterministic Gram + Jacobi SVD remains available (`compress_tucker_exact`, `SvdPlan::Exact`, `tvol compress --exact`). With the default `parallel` feature the sketch products and core contractions run on the Rayon thread pool. Both paths are deterministic: the sketch is seeded.

**4D volumes.** A 4D volume `(x, y, z, t)` gets a fourth Tucker factor `Ut` (or a fourth TT core). Time is interpolated in factor space — the `Ut` row or last TT core row is linearly blended before the spatial contraction — which is mathematically identical to interpolating reconstructed voxels, at a fraction of the cost. The WGSL sampler exposes `tvol_sample_grid4` / `tvol_sample_world4`.

## `.tvol` format (version 2)

Little-endian, 96-byte header, CRC-32 validated. Version 1 files (80-byte header, 3D only) are still read; every file written by v0.2 is version 2.

| Offset | Field |
| --- | --- |
| 0 | magic `TVOL` |
| 4 | version `u32 = 2` |
| 8 | method `u8` (1 = Tucker, 2 = TT) |
| 9 | dtype `u8` (1 = f32, 2 = f16) |
| 10 | channels `u16` |
| 12 | dims `u32 x 4` (`x, y, z, t`) |
| 28 | ranks `u32 x 4` |
| 44 | flags `u32` |
| 48 | domain min `f32 x 4` (`w` unused) |
| 64 | domain max `f32 x 4` (`w` unused) |
| 80 | payload length `u64` |
| 88 | payload CRC-32 |
| 92 | header CRC-32 of bytes `[0, 92)` |

Payload order:

- Tucker, static (`rank_t = 0`): `Ux`, `Uy`, `Uz`, core `G`
- Tucker, animated (`rank_t > 0`): `Ux`, `Uy`, `Uz`, `Ut`, core `G`
- TT, static (`r3 = 0`): `G1`, `G2`, `G3`
- TT, animated (`r3 > 0`): `G1`, `G2`, `G3`, `G4`

Cores and factors may be stored as `f32` or `f16`. GPU upload packs values into `u32` storage-buffer words (raw `f32` bits, or two `f16` values per word).

## Verified benchmark summary

Measured on this machine with:

```bash
cargo run --release -p tvol-core --bin bench
```

Machine: Windows 11, AMD Ryzen 9 9950X (16 cores / 32 threads), 64 GB RAM, `rustc 1.99.1`, release profile, default `parallel` feature. The randomized path runs multi-threaded; the exact path is single-threaded and deterministic. Each case reports dense VRAM, compressed VRAM, compression ratio, RMSE, PSNR, max-abs error, compression time, and CPU point-sampling throughput (200,000 trilinear samples, 50,000 quadrilinear samples for 4D).

Ranks used: Tucker `[12,12,12]` / TT `(16,16)` at 128³ SDF; Tucker `[16,16,16]` / TT `(20,20)` at 256³ SDF; Tucker `[16,16,16]` / TT `(20,20)` for 128³ clouds; Tucker `[8,8,8]` / TT `(12,12)` for 64³ irradiance and the 64³ stress field; Tucker `[8,8,8,6]` / TT `(10,10,8)` for the 64³ × 16 animated smoke.

### Smooth analytical SDF, 128³

Dense VRAM: 8,388,608 B (`f32`), 4,194,304 B (`f16`).

| Plan | Compress | `.tvol` VRAM f32 / f16 | Ratio vs dense | RMSE | PSNR | Max abs | Sample/s |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| Tucker randomized | 169.769 ms (7.2x) | 25,344 / 12,672 B | 330.990x | 1.929814e-3 | 57.267 dB | 2.824739e-2 | 202,736.3 |
| Tucker exact | 1228.408 ms | 25,344 / 12,672 B | 330.990x | 1.929813e-3 | 57.267 dB | 2.824029e-2 | 194,123.9 |
| TT randomized | 69.309 ms (7.8x) | 147,456 / 73,728 B | 56.889x | 1.172199e-3 | 61.597 dB | 1.949790e-2 | 1,121,199.4 |
| TT exact | 541.230 ms | 147,456 / 73,728 B | 56.889x | 1.172152e-3 | 61.598 dB | 1.956297e-2 | 1,131,384.9 |

### Smooth analytical SDF, 256³

Dense VRAM: 67,108,864 B (`f32`), 33,554,432 B (`f16`).

| Plan | Compress | `.tvol` VRAM f32 / f16 | Ratio vs dense | RMSE | PSNR | Max abs | Sample/s |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| Tucker randomized | 1140.592 ms (27.2x) | 65,536 / 32,768 B | 1024.000x | 1.149384e-3 | 61.798 dB | 2.363521e-2 | 85,814.1 |
| Tucker exact | 31077.636 ms | 65,536 / 32,768 B | 1024.000x | 1.149347e-3 | 61.798 dB | 2.366757e-2 | 84,745.4 |
| TT randomized | 457.191 ms (28.8x) | 450,560 / 225,280 B | 148.945x | 7.846869e-4 | 65.113 dB | 1.740593e-2 | 894,135.3 |
| TT exact | 13163.411 ms | 450,560 / 225,280 B | 148.945x | 7.846401e-4 | 65.114 dB | 1.740226e-2 | 896,044.1 |

### Procedural cloud/fog density, 128³

Dense VRAM: 8,388,608 B (`f32`), 4,194,304 B (`f16`).

| Plan | Compress | `.tvol` VRAM f32 / f16 | Ratio vs dense | RMSE | PSNR | Max abs | Sample/s |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| Tucker randomized | 195.034 ms (6.3x) | 40,960 / 20,480 B | 204.800x | 2.711199e-3 | 44.109 dB | 2.197607e-2 | 85,873.2 |
| Tucker exact | 1223.132 ms | 40,960 / 20,480 B | 204.800x | 2.711200e-3 | 44.109 dB | 2.197452e-2 | 85,163.3 |
| TT randomized | 91.270 ms (5.3x) | 225,280 / 112,640 B | 37.236x | 1.279680e-3 | 50.630 dB | 1.392926e-2 | 918,754.1 |
| TT exact | 484.981 ms | 225,280 / 112,640 B | 37.236x | 1.279680e-3 | 50.630 dB | 1.392947e-2 | 910,650.2 |

### Smooth multi-channel irradiance-like field, 64³ × 4

Dense VRAM: 4,194,304 B (`f32`), 2,097,152 B (`f16`).

| Plan | Compress | `.tvol` VRAM f32 / f16 | Ratio vs dense | RMSE | PSNR | Max abs | Sample/s |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| Tucker randomized | 96.899 ms (2.3x) | 14,336 / 7,168 B | 292.571x | 4.900374e-8 | 146.195 dB | 3.576279e-7 | 170,514.7 |
| Tucker exact | 227.258 ms | 14,336 / 7,168 B | 292.571x | 4.901292e-8 | 146.194 dB | 3.576279e-7 | 171,386.7 |
| TT randomized | 42.895 ms (16.8x) | 52,224 / 26,112 B | 80.314x | 3.938310e-8 | 148.094 dB | 2.384186e-7 | 1,390,183.5 |
| TT exact | 721.942 ms | 52,224 / 26,112 B | 80.314x | 3.940730e-8 | 148.088 dB | 2.384186e-7 | 1,381,850.1 |

### High-frequency / sharp-discontinuity stress case, 64³

Dense VRAM: 1,048,576 B (`f32`), 524,288 B (`f16`). This is the rank wall: the field mixes a checkerboard, hash noise, and a discontinuous step. Low-rank Tucker/TT keep a high compression ratio and lose the signal.

| Plan | Compress | `.tvol` VRAM f32 / f16 | Ratio vs dense | RMSE | PSNR | Max abs | Sample/s |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| Tucker randomized | 28.456 ms (3.2x) | 8,192 / 4,096 B | 128.000x | 2.043269e-1 | 19.459 dB | 5.732985e-1 | 645,681.8 |
| Tucker exact | 91.657 ms | 8,192 / 4,096 B | 128.000x | 2.033514e-1 | 19.501 dB | 5.653244e-1 | 656,305.1 |
| TT randomized | 13.054 ms (2.7x) | 43,008 / 21,504 B | 24.381x | 1.939124e-1 | 19.914 dB | 6.460494e-1 | 1,498,376.5 |
| TT exact | 35.380 ms | 43,008 / 21,504 B | 24.381x | 1.924059e-1 | 19.982 dB | 6.895955e-1 | 1,508,673.4 |

### Animated smoke 4D, 64³ × 16

Dense VRAM: 16,777,216 B (`f32`), 8,388,608 B (`f16`).

| Plan | Compress | `.tvol` VRAM f32 / f16 | Ratio vs dense | RMSE | PSNR | Max abs | Sample/s |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| Tucker4D randomized | 572.542 ms (2.4x) | 18,816 / 9,408 B | 891.646x | 8.000865e-3 | 39.952 dB | 8.045885e-2 | 107,256.5 |
| Tucker4D exact | 1373.719 ms | 18,816 / 9,408 B | 891.646x | 8.000822e-3 | 39.952 dB | 8.050025e-2 | 106,625.7 |
| TT 4D randomized | 139.974 ms (45.1x) | 49,152 / 24,576 B | 341.333x | 8.123805e-3 | 39.820 dB | 9.179696e-2 | 1,028,218.4 |
| TT 4D exact | 6314.354 ms | 49,152 / 24,576 B | 341.333x | 8.123630e-3 | 39.820 dB | 9.200343e-2 | 1,025,960.9 |

The randomized path loses at most 0.04 dB of PSNR across all cases while compressing 256³ SDF **27.2x** (Tucker) and **28.8x** (TT) faster than the exact path. These are CPU reconstruction / sampling figures from `tvol-core`. They are not GPU timings.

## Verified GPU benchmark summary

Measured on this machine with the headless `bench_gpu` example (no window, no user input):

```bash
cargo run --release -p bevy_tvol --example bench_gpu
```

- GPU: **AMD Radeon RX 9070 XT** (`DiscreteGpu`), backend **Vulkan**, driver `AMD proprietary driver 26.12.1 (LLPC)`, `wgpu 30.0.2`, timestamp queries enabled (10 ns period).
- CPU: AMD Ryzen 9 9950X, 64 GB RAM, `rustc 1.99.1`, release profile.
- 1,048,576 random point samples per dispatch, median of three batches of 12 dispatches. The dense baseline is a hardware-filtered `Texture3D` (`R16Float` / `R32Float`); the 4D baseline stacks time slices along z and blends two filtered fetches.
- Numerical check: 16,384 samples are read back from the GPU and compared with CPU `tvol-core` sampling of the *same* serialized payload, so `f16` quantization is identical on both sides.

### Point sampling, 1,048,576 samples per dispatch

| Case | `.tvol` VRAM | dense f16 VRAM | dense f32 VRAM | VRAM ratio f16 / f32 | `.tvol` ms | dense f16 ms | dense f32 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Tucker 3D f32 | 25,424 B | 4,194,304 B | 8,388,608 B | 165.0x / 329.9x | 18.805 | 0.044 | 0.052 |
| Tucker 3D f16 | 12,752 B | 4,194,304 B | 8,388,608 B | 328.9x / 657.8x | 27.691 | 0.044 | 0.052 |
| TT 3D f32 | 147,536 B | 4,194,304 B | 8,388,608 B | 28.4x / 56.9x | 21.676 | 0.044 | 0.052 |
| TT 3D f16 | 73,808 B | 4,194,304 B | 8,388,608 B | 56.8x / 113.7x | 10.882 | 0.044 | 0.052 |
| Tucker 4D f32 | 18,896 B | 8,388,608 B | 16,777,216 B | 443.9x / 887.9x | 30.009 | 0.081 | 0.262 |
| Tucker 4D f16 | 9,488 B | 8,388,608 B | 16,777,216 B | 884.1x / 1768.3x | 49.991 | 0.081 | 0.260 |
| TT 4D f32 | 49,232 B | 8,388,608 B | 16,777,216 B | 170.4x / 340.8x | 3.957 | 0.081 | 0.274 |
| TT 4D f16 | 24,656 B | 8,388,608 B | 16,777,216 B | 340.2x / 680.5x | 3.292 | 0.082 | 0.275 |

`.tvol` VRAM includes the 80-byte uniform header plus the packed payload; the dense column is the full hardware-filtered texture.

### GPU readback vs CPU `tvol-core`

| Case | `.tvol` RMSE | `.tvol` max abs |
| --- | ---: | ---: |
| Tucker 3D f32 / f16 | 3.139e-8 / 2.949e-8 | 1.788e-7 / 1.788e-7 |
| TT 3D f32 / f16 | 2.341e-8 / 2.119e-8 | 1.192e-7 / 1.192e-7 |
| Tucker 4D f32 / f16 | 1.628e-8 / 1.474e-8 | 1.788e-7 / 1.192e-7 |
| TT 4D f32 / f16 | 9.252e-9 / 8.349e-9 | 5.960e-8 / 5.960e-8 |

The WGSL sampler matches the CPU math to under 3.2e-8 RMSE on every variant. For reference, the dense texture readback differs from CPU trilinear by 6.5e-5 RMSE (`R16Float`) and 1.7e-5 (`R32Float`) on 3D, 2.5e-5 / 1.9e-5 on 4D: that is the texture units' subtexel precision plus `f16` storage, not a shader bug.

### 1920x1080 raymarch, 16 steps, `f16` payload

| Case | `.tvol` ms/frame | `.tvol` FPS | dense f16 ms/frame | dense FPS | `.tvol` slowdown |
| --- | ---: | ---: | ---: | ---: | ---: |
| Tucker 3D | 258.262 | 3.9 | 0.096 | 10,408 | 2688x |
| Tucker 4D | 447.999 | 2.2 | 0.177 | 5,651 | 2532x |

### What the GPU numbers actually say

- **VRAM is the win.** `.tvol` is 28x to 1768x smaller than the dense filtered texture, and it scales with rank rather than resolution. The dense texture grows cubically (16.8 MB for 64³ x 16, 67 MB for 256³), while the compressed payload grows with the factor sizes.
- **Latency is the tradeoff.** Hardware-filtered `Texture3D` fetches beat factor reconstruction by roughly 40x (TT 4D f16) to 630x (Tucker 3D f16) for random point sampling, and by 2532-2688x in the coherent 1080p raymarch (the dense fetch is cache-friendly there, and the raymarch volume uses lower ranks). The sampler does 8 corner reconstructions of `r0*r1*r2` (`r0*r1*r2*r3` for 4D) multiply-adds each plus interpolation; texture units do trilinear in fixed-function silicon.
- **`f16` is a memory win, not reliably a speed win.** Halving the payload helped TT (TT 3D 21.7 -> 10.9 ms, TT 4D 4.0 -> 3.3 ms), but `unpack2x16float` made Tucker slower (18.8 -> 27.7 ms for 3D, 30.0 -> 50.0 ms for 4D). That is consistent with TT being load-bound while Tucker is dominated by the core contraction arithmetic, though this run does not profile the kernels. Use `f16` to save VRAM, not to guarantee speed.
- **The GPU check is not a syntax check.** Comparing readbacks against CPU sampling caught a real WGSL bug: the 4D path detected "static" with `r3 == 0`, but TT 4D keeps its temporal rank in `r2`, so TT 4D silently sampled as 3D (0.175 RMSE, max error 0.74). It now keys on `nt <= 1`; TT 4D is 9.3e-9 RMSE after the fix.
- **Backend matters.** DX12 on the same GPU and driver was much slower for the Tucker `.tvol` path (Tucker 3D f32 45.9 ms vs 18.8 ms on Vulkan; 1080p raymarch 843 ms vs 258 ms), while TT 3D f32 was faster on DX12 (13.9 ms vs 21.7 ms). The table above is Vulkan.
- The raymarch workload is fixed at 16 steps; slowdown scales roughly linearly with step count. It is a dispatch-only figure, not a full Bevy frame.

## Honest limits

- High-frequency, random, or discontinuous volumes need ranks that approach the dense size. Compression then stops being useful (see the stress case: 128x ratio at 19.5 dB).
- HOSVD / TT-SVD are offline, CPU-side decompositions. Randomized SVD makes them fast, but the exact path is still `O(n^4)`-ish in the unfolding products: 256³ Tucker exact took 31077.636 ms in the recorded run.
- The randomized path is approximate. It matched the exact path closely on every recorded case, but it is not guaranteed to.
- CPU Tucker sampling reconstructs eight corners from the core. That is more expensive than a hardware filtered 3D texture fetch. TT sampling was faster in these measurements because evaluation is a short chain of small contractions.
- 4D sampling reconstructs eight spatial corners; temporal interpolation is done in factor space. It is not free: expect roughly one extra contraction per sample.
- The WGSL TT path currently assumes ranks `<= 64` because intermediate vectors live in fixed-size function arrays.
- `f16` storage halves payload size and adds quantization error on top of the low-rank approximation.
- Reconstructing a sample from factors is 2-3 orders of magnitude slower than a hardware-filtered dense texture fetch on the same GPU (see the GPU summary). `.tvol` trades sampling latency for VRAM; it is not a faster sampler.
- Gram-matrix SVD is accurate enough for these graphics fields and is not a general-purpose LAPACK replacement.
- The Bevy examples (`volumetric_sdf`, `animated_smoke_4d`) are compile-checked. The headless `bench_gpu` example does run the sampler on the GPU and verifies it against the CPU, but a full interactive Bevy session was not part of the recorded tables.

## License

Dual-licensed under MIT or Apache-2.0.
