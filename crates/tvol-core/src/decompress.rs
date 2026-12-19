//! Separable single-slice decompression of compressed volumes.
//!
//! Reconstructing one 3D frame of a Tucker or Tensor-Train volume voxel by
//! voxel costs `O(N^3 * r^3)` (Tucker) or `O(N^3 * r^2)` (TT) multiply-adds.
//! Because reconstruction is multilinear in every mode, the same frame can be
//! produced by contracting one mode at a time:
//!
//! - Tucker: `G ×2 Uz` (small), then `×1 Uy`, then `×0 Ux`.
//! - TT: contract the temporal core first (4D), then the z core, then y, then x.
//!
//! Each step only multiplies by one rank, so the total cost is `O(N^3 * r)`.
//! This module is the CPU reference implementation used by the tests and by
//! the GPU verification in `bench_gpu`; the WGSL version in
//! `crates/bevy_tvol/shaders/tvol_decompress.wgsl` mirrors it pass by pass.

use crate::dense::{axis_lerp, lerp};
use crate::sample::CompressedVolume;
use crate::tt::{TtVolume, TtVolume4};
use crate::tucker::{TuckerVolume, TuckerVolume4};

/// Storage sizes (in `f32` elements) of the intermediate buffers the GPU
/// decompression passes need for a given volume.
///
/// Passes: `prepare` writes `prepare` values, `stage_z` writes `stage1`
/// values, `stage_y` writes `stage2` values, and the final pass writes the
/// `nx * ny * nz` texture. TT volumes skip `stage_y` and read `stage1` in the
/// final pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecompressLayout {
    pub prepare: usize,
    pub stage1: usize,
    pub stage2: usize,
    pub voxels: usize,
}

impl CompressedVolume {
    /// Intermediate buffer sizes for the separable GPU decompression passes.
    pub fn decompress_layout(&self) -> DecompressLayout {
        let [nx, ny, nz] = self.dims();
        let voxels = nx * ny * nz;
        match self {
            CompressedVolume::Tucker(v) => {
                let [r1, r2, r3] = v.ranks;
                DecompressLayout {
                    prepare: r1 * r2 * r3,
                    stage1: r1 * r2 * nz,
                    stage2: r1 * ny * nz,
                    voxels,
                }
            }
            CompressedVolume::Tucker4(v) => {
                let [r1, r2, r3, _] = v.ranks;
                DecompressLayout {
                    prepare: r1 * r2 * r3,
                    stage1: r1 * r2 * nz,
                    stage2: r1 * ny * nz,
                    voxels,
                }
            }
            CompressedVolume::TensorTrain(v) => {
                let [r1, _] = v.ranks;
                DecompressLayout {
                    prepare: v.ranks[1] * nz,
                    stage1: r1 * ny * nz,
                    stage2: voxels,
                    voxels,
                }
            }
            CompressedVolume::TensorTrain4(v) => {
                let [r1, _, _] = v.ranks;
                DecompressLayout {
                    prepare: v.ranks[1] * nz,
                    stage1: r1 * ny * nz,
                    stage2: voxels,
                    voxels,
                }
            }
        }
    }

    /// Reconstruct one 3D frame at continuous time `t` (grid coordinates,
    /// clamped to `frames - 1`) into `out` (`nx * ny * nz * channels` values,
    /// x-fastest, then y, z, channel).
    ///
    /// This is the separable `O(N^3 * r)` path; the result matches
    /// [`CompressedVolume::reconstruct_voxel_at`] up to floating-point
    /// accumulation order.
    pub fn decompress_frame(&self, t: f32, out: &mut [f32]) {
        let [nx, ny, nz] = self.dims();
        let channels = self.channels();
        assert_eq!(out.len(), nx * ny * nz * channels);
        let (t0, t1, ft) = axis_lerp(t, self.frames());
        let mut frame = vec![0.0f32; nx * ny * nz];
        for c in 0..channels {
            match self {
                CompressedVolume::Tucker(v) => tucker_slice(v, c, &mut frame),
                CompressedVolume::Tucker4(v) => tucker4_slice(v, t0, t1, ft, c, &mut frame),
                CompressedVolume::TensorTrain(v) => tt_slice(v, c, &mut frame),
                CompressedVolume::TensorTrain4(v) => tt4_slice(v, t0, t1, ft, c, &mut frame),
            }
            for i in 0..frame.len() {
                out[i * channels + c] = frame[i];
            }
        }
    }
}

/// Tucker 3D: `G ×2 Uz`, `×1 Uy`, `×0 Ux`.
pub fn tucker_slice(v: &TuckerVolume, channel: usize, out: &mut [f32]) {
    let [nx, ny, nz] = v.dims;
    let [r1, r2, r3] = v.ranks;
    assert_eq!(out.len(), nx * ny * nz);

    // T1[a, b, z] = Σ_d G[a, b, d, c] * Uz[z, d]
    let mut t1 = vec![0.0f32; r1 * r2 * nz];
    for z in 0..nz {
        for d in 0..r3 {
            let uz = v.uz[z * r3 + d];
            for b in 0..r2 {
                for a in 0..r1 {
                    t1[a + r1 * (b + r2 * z)] +=
                        v.core[a + r1 * (b + r2 * (d + r3 * channel))] * uz;
                }
            }
        }
    }

    // T2[a, y, z] = Σ_b T1[a, b, z] * Uy[y, b]
    let mut t2 = vec![0.0f32; r1 * ny * nz];
    for z in 0..nz {
        for y in 0..ny {
            for b in 0..r2 {
                let uy = v.uy[y * r2 + b];
                for a in 0..r1 {
                    t2[a + r1 * (y + ny * z)] += t1[a + r1 * (b + r2 * z)] * uy;
                }
            }
        }
    }

    // V[x, y, z] = Σ_a T2[a, y, z] * Ux[x, a]
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let mut acc = 0.0;
                for a in 0..r1 {
                    acc += t2[a + r1 * (y + ny * z)] * v.ux[x * r1 + a];
                }
                out[x + nx * (y + ny * z)] = acc;
            }
        }
    }
}

/// Tucker 4D at an interpolated time: blend `Ut` into a 3D core, then the 3D
/// separable contractions.
pub fn tucker4_slice(
    v: &TuckerVolume4,
    t0: usize,
    t1: usize,
    ft: f32,
    channel: usize,
    out: &mut [f32],
) {
    let [nx, ny, nz, _] = v.dims;
    let [r1, r2, r3, r4] = v.ranks;
    assert_eq!(out.len(), nx * ny * nz);

    // Gt[a, b, d] = Σ_e G[a, b, d, e, c] * mix(Ut[t0, e], Ut[t1, e], ft)
    let mut gt = vec![0.0f32; r1 * r2 * r3];
    for e in 0..r4 {
        let ut = lerp(v.ut[t0 * r4 + e], v.ut[t1 * r4 + e], ft);
        for d in 0..r3 {
            for b in 0..r2 {
                for a in 0..r1 {
                    gt[a + r1 * (b + r2 * d)] +=
                        v.core[a + r1 * (b + r2 * (d + r3 * (e + r4 * channel)))] * ut;
                }
            }
        }
    }

    // T1[a, b, z]
    let mut tmp1 = vec![0.0f32; r1 * r2 * nz];
    for z in 0..nz {
        for d in 0..r3 {
            let uz = v.uz[z * r3 + d];
            for b in 0..r2 {
                for a in 0..r1 {
                    tmp1[a + r1 * (b + r2 * z)] += gt[a + r1 * (b + r2 * d)] * uz;
                }
            }
        }
    }

    // T2[a, y, z]
    let mut tmp2 = vec![0.0f32; r1 * ny * nz];
    for z in 0..nz {
        for y in 0..ny {
            for b in 0..r2 {
                let uy = v.uy[y * r2 + b];
                for a in 0..r1 {
                    tmp2[a + r1 * (y + ny * z)] += tmp1[a + r1 * (b + r2 * z)] * uy;
                }
            }
        }
    }

    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let mut acc = 0.0;
                for a in 0..r1 {
                    acc += tmp2[a + r1 * (y + ny * z)] * v.ux[x * r1 + a];
                }
                out[x + nx * (y + ny * z)] = acc;
            }
        }
    }
}

/// Tensor-Train 3D: contract the z core (channel slice), then y, then x.
pub fn tt_slice(v: &TtVolume, channel: usize, out: &mut [f32]) {
    let [nx, ny, nz] = v.dims;
    let [r1, r2] = v.ranks;
    assert_eq!(out.len(), nx * ny * nz);

    // M2[b, z] = G3[b, z, c]
    // T1[a, y, z] = Σ_b G2[a, y, b] * M2[b, z]
    let mut t1 = vec![0.0f32; r1 * ny * nz];
    for z in 0..nz {
        for b in 0..r2 {
            let m2 = v.g3[b + r2 * (z + nz * channel)];
            for y in 0..ny {
                for a in 0..r1 {
                    t1[a + r1 * (y + ny * z)] += v.g2[a + r1 * (y + ny * b)] * m2;
                }
            }
        }
    }

    // V[x, y, z] = Σ_a G1[x, a] * T1[a, y, z]
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let mut acc = 0.0;
                for a in 0..r1 {
                    acc += v.g1[x * r1 + a] * t1[a + r1 * (y + ny * z)];
                }
                out[x + nx * (y + ny * z)] = acc;
            }
        }
    }
}

/// Tensor-Train 4D at an interpolated time: blend `G4`, contract `G3`, then
/// the 3D chain.
pub fn tt4_slice(v: &TtVolume4, t0: usize, t1: usize, ft: f32, channel: usize, out: &mut [f32]) {
    let [nx, ny, nz, nt] = v.dims;
    let [r1, r2, r3] = v.ranks;
    assert_eq!(out.len(), nx * ny * nz);

    // M2[b, z] = Σ_d G3[b, z, d] * mix(G4[d, t0, c], G4[d, t1, c], ft)
    // T1[a, y, z] = Σ_b G2[a, y, b] * M2[b, z]
    let mut tmp1 = vec![0.0f32; r1 * ny * nz];
    for z in 0..nz {
        for b in 0..r2 {
            let mut m2 = 0.0;
            for d in 0..r3 {
                let g4 = lerp(
                    v.g4[d + r3 * (t0 + nt * channel)],
                    v.g4[d + r3 * (t1 + nt * channel)],
                    ft,
                );
                m2 += v.g3[b + r2 * (z + nz * d)] * g4;
            }
            for y in 0..ny {
                for a in 0..r1 {
                    tmp1[a + r1 * (y + ny * z)] += v.g2[a + r1 * (y + ny * b)] * m2;
                }
            }
        }
    }

    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let mut acc = 0.0;
                for a in 0..r1 {
                    acc += v.g1[x * r1 + a] * tmp1[a + r1 * (y + ny * z)];
                }
                out[x + nx * (y + ny * z)] = acc;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dense::{DenseVolume, DenseVolume4};
    use crate::metrics::compare_volumes;

    /// Deterministic pseudo-random fill so tests have a non-trivial signal.
    fn noise(seed: u64, len: usize) -> Vec<f32> {
        let mut state = seed;
        (0..len)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((state >> 40) as f32 / (1u64 << 24) as f32) - 0.5
            })
            .collect()
    }

    fn dense3(dims: [usize; 3], seed: u64) -> DenseVolume {
        let n = dims[0] * dims[1] * dims[2];
        DenseVolume::new(dims, 1, noise(seed, n)).unwrap()
    }

    fn dense4(dims: [usize; 4], seed: u64) -> DenseVolume4 {
        let n = dims[0] * dims[1] * dims[2] * dims[3];
        DenseVolume4::new(dims, 1, noise(seed, n)).unwrap()
    }

    fn slice_of4(volume: &CompressedVolume, t: usize) -> Vec<f32> {
        let [nx, ny, nz] = volume.dims();
        let mut out = vec![0.0f32; nx * ny * nz];
        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    volume.reconstruct_voxel_at(x, y, z, t, &mut out[x + nx * (y + ny * z)..][..1]);
                }
            }
        }
        out
    }

    fn rmse(a: &[f32], b: &[f32]) -> f64 {
        let mut sum = 0.0f64;
        for (x, y) in a.iter().zip(b) {
            let d = *x as f64 - *y as f64;
            sum += d * d;
        }
        (sum / a.len() as f64).sqrt()
    }

    #[test]
    fn tucker_separable_matches_naive() {
        let dense = dense3([19, 17, 13], 7);
        let tucker = crate::compress_tucker(&dense, crate::CompressTarget::Ranks([5, 4, 3]))
            .expect("compress");
        let volume = CompressedVolume::Tucker(tucker);
        let mut sep = vec![0.0f32; 19 * 17 * 13];
        volume.decompress_frame(0.0, &mut sep);
        let naive = slice_of4(&volume, 0);
        assert!(rmse(&sep, &naive) < 1e-5, "rmse {}", rmse(&sep, &naive));
    }

    #[test]
    fn tucker4_separable_matches_naive() {
        let dense = dense4([13, 11, 9, 6], 11);
        let tucker = crate::compress_tucker4(&dense, crate::CompressTarget4::Ranks([4, 3, 3, 2]))
            .expect("compress");
        let volume = CompressedVolume::Tucker4(tucker);
        for t in [0.0f32, 1.4, 2.5, 5.0] {
            let mut sep = vec![0.0f32; 13 * 11 * 9];
            volume.decompress_frame(t, &mut sep);
            let (t0, t1, ft) = axis_lerp(t, 6);
            let mut naive = vec![0.0f32; sep.len()];
            for z in 0..9 {
                for y in 0..11 {
                    for x in 0..13 {
                        let mut tmp = [0.0f32];
                        match &volume {
                            CompressedVolume::Tucker4(v) => {
                                v.reconstruct_voxel_lerp_t(x, y, z, t0, t1, ft, &mut tmp)
                            }
                            _ => unreachable!(),
                        }
                        naive[x + 13 * (y + 11 * z)] = tmp[0];
                    }
                }
            }
            assert!(
                rmse(&sep, &naive) < 1e-5,
                "t={t} rmse {}",
                rmse(&sep, &naive)
            );
        }
    }

    #[test]
    fn tt_separable_matches_naive() {
        let dense = dense3([17, 15, 11], 3);
        let tt = crate::compress_tt(&dense, crate::CompressTarget::Ranks([5, 4, 0])).expect("tt");
        let volume = CompressedVolume::TensorTrain(tt);
        let mut sep = vec![0.0f32; 17 * 15 * 11];
        volume.decompress_frame(0.0, &mut sep);
        let naive = slice_of4(&volume, 0);
        assert!(rmse(&sep, &naive) < 1e-5, "rmse {}", rmse(&sep, &naive));
    }

    #[test]
    fn tt4_separable_matches_naive() {
        let dense = dense4([11, 9, 7, 5], 13);
        let tt =
            crate::compress_tt4(&dense, crate::CompressTarget4::Ranks([4, 3, 2, 0])).expect("tt4");
        let volume = CompressedVolume::TensorTrain4(tt);
        for t in [0.0f32, 2.25, 4.0] {
            let mut sep = vec![0.0f32; 11 * 9 * 7];
            volume.decompress_frame(t, &mut sep);
            let (t0, t1, ft) = axis_lerp(t, 5);
            let mut naive = vec![0.0f32; sep.len()];
            for z in 0..7 {
                for y in 0..9 {
                    for x in 0..11 {
                        let mut tmp = [0.0f32];
                        match &volume {
                            CompressedVolume::TensorTrain4(v) => {
                                v.reconstruct_voxel_lerp_t(x, y, z, t0, t1, ft, &mut tmp)
                            }
                            _ => unreachable!(),
                        }
                        naive[x + 11 * (y + 9 * z)] = tmp[0];
                    }
                }
            }
            assert!(
                rmse(&sep, &naive) < 1e-5,
                "t={t} rmse {}",
                rmse(&sep, &naive)
            );
        }
    }

    #[test]
    fn decompressed_frame_tracks_full_reconstruction() {
        let dense = dense3([16, 16, 16], 5);
        let tucker = crate::compress_tucker(&dense, crate::CompressTarget::Ranks([6, 6, 6]))
            .expect("compress");
        let volume = CompressedVolume::Tucker(tucker);
        let full = volume.reconstruct_dense();
        let mut frame = vec![0.0f32; 16 * 16 * 16];
        volume.decompress_frame(0.0, &mut frame);
        let metrics = compare_volumes(&full, &DenseVolume::new([16, 16, 16], 1, frame).unwrap());
        assert!(metrics.rmse < 1e-5);
    }
}
