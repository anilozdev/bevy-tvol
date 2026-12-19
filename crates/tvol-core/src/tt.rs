use crate::dense::DenseVolume;
use crate::error::{Result, TvolError};
use crate::linalg::{rank_for_tolerance, truncated_svd_with, Matrix};
use crate::tucker::{CompressOptions, CompressTarget};

/// Tensor-Train factorization of a 3D multi-channel volume.
///
/// Cores:
/// - `g1`: `nx * r1`
/// - `g2`: `r1 * ny * r2`
/// - `g3`: `r2 * nz * channels`
///
/// Evaluation at a grid point contracts `g1[x,:] * g2[:,y,:] * g3[:,z,c]`.
#[derive(Clone, Debug)]
pub struct TtVolume {
    pub dims: [usize; 3],
    pub channels: usize,
    pub ranks: [usize; 2],
    pub g1: Vec<f32>,
    pub g2: Vec<f32>,
    pub g3: Vec<f32>,
}

impl TtVolume {
    pub fn compressed_param_count(&self) -> usize {
        self.g1.len() + self.g2.len() + self.g3.len()
    }

    pub fn reconstruct_voxel(&self, x: usize, y: usize, z: usize, out: &mut [f32]) {
        let [r1, r2] = self.ranks;
        let ny = self.dims[1];
        debug_assert_eq!(out.len(), self.channels);

        // v1 = g1[x, :]
        let mut v1 = vec![0.0f32; r1];
        v1.copy_from_slice(&self.g1[x * r1..(x + 1) * r1]);

        // v2[b] = Σ_a v1[a] * g2[a, y, b]
        let mut v2 = vec![0.0f32; r2];
        for (b, slot) in v2.iter_mut().enumerate() {
            let mut acc = 0.0;
            for (a, &v) in v1.iter().enumerate() {
                acc += v * self.g2[a + r1 * (y + ny * b)];
            }
            *slot = acc;
        }

        let nz = self.dims[2];
        for (c, slot) in out.iter_mut().enumerate() {
            let mut acc = 0.0;
            for (b, &v) in v2.iter().enumerate() {
                acc += v * self.g3[b + r2 * (z + nz * c)];
            }
            *slot = acc;
        }
    }

    pub fn reconstruct_dense(&self) -> DenseVolume {
        let [nx, ny, nz] = self.dims;
        let mut vol = DenseVolume::zeros(self.dims, self.channels).expect("valid tt dims");
        let mut tmp = vec![0.0; self.channels];
        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    self.reconstruct_voxel(x, y, z, &mut tmp);
                    for (c, value) in tmp.iter().enumerate() {
                        let i = vol.index(x, y, z, c);
                        vol.data[i] = *value;
                    }
                }
            }
        }
        vol
    }
}

/// Compress a dense volume with TT-SVD using the default (fast) SVD plan.
pub fn compress_tt(volume: &DenseVolume, target: CompressTarget) -> Result<TtVolume> {
    compress_tt_with(volume, target, CompressOptions::default())
}

/// Compress with the exact deterministic SVD.
pub fn compress_tt_exact(volume: &DenseVolume, target: CompressTarget) -> Result<TtVolume> {
    compress_tt_with(volume, target, CompressOptions::exact())
}

/// Compress a dense volume with TT-SVD and explicit options.
pub fn compress_tt_with(
    volume: &DenseVolume,
    target: CompressTarget,
    options: CompressOptions,
) -> Result<TtVolume> {
    let [nx, ny, nz] = volume.dims;
    let channels = volume.channels;

    // First unfolding: nx × (ny*nz*channels)
    let mut m1 = Matrix::zeros(nx, ny * nz * channels);
    for col in 0..(ny * nz * channels) {
        for x in 0..nx {
            m1.set(x, col, volume.data[x + nx * col] as f64);
        }
    }

    let max_r1 = nx.min(ny * nz * channels);
    let max_r2 = (nx * ny).min(nz * channels);
    let (svd1, r1) = match target {
        CompressTarget::Ranks(r) => {
            let r1 = clamp_rank(r[0], max_r1)?;
            (truncated_svd_with(&m1, r1, options.svd)?, r1)
        }
        CompressTarget::RelativeError { tol, max_rank } => {
            if !(tol > 0.0 && tol <= 1.0) {
                return Err(TvolError::InvalidTolerance(tol));
            }
            let cap = max_rank.min(max_r1);
            let svd = truncated_svd_with(&m1, cap, options.svd)?;
            let r1 = rank_for_tolerance(&svd.s, tol, cap);
            (svd, r1)
        }
    };
    let r1 = r1.min(svd1.s.len()).max(1);

    // g1 = U[:, :r1]
    let mut g1 = vec![0.0f32; nx * r1];
    for x in 0..nx {
        for a in 0..r1 {
            g1[x * r1 + a] = svd1.u.get(x, a) as f32;
        }
    }

    // remainder = diag(S[:r1]) * Vt[:r1, :]  shaped as (r1*ny) × (nz*channels)
    let mut rem = Matrix::zeros(r1 * ny, nz * channels);
    for a in 0..r1 {
        let sigma = svd1.s[a];
        for y in 0..ny {
            for zc in 0..(nz * channels) {
                let col = y + ny * zc;
                rem.set(a + r1 * y, zc, sigma * svd1.vt.get(a, col));
            }
        }
    }

    let (svd2, r2) = match target {
        CompressTarget::Ranks(r) => {
            let r2 = clamp_rank(r[1], max_r2.max(1))?;
            (truncated_svd_with(&rem, r2, options.svd)?, r2)
        }
        CompressTarget::RelativeError { tol, max_rank } => {
            let cap = max_rank.min(max_r2).max(1);
            let svd = truncated_svd_with(&rem, cap, options.svd)?;
            let r2 = rank_for_tolerance(&svd.s, tol, cap);
            (svd, r2)
        }
    };
    let r2 = r2.min(svd2.s.len()).max(1);

    // g2[a, y, b] = U2[a + r1*y, b]
    let mut g2 = vec![0.0f32; r1 * ny * r2];
    for b in 0..r2 {
        for y in 0..ny {
            for a in 0..r1 {
                g2[a + r1 * (y + ny * b)] = svd2.u.get(a + r1 * y, b) as f32;
            }
        }
    }

    // g3[b, z, c] = S2[b] * Vt2[b, z + nz*c]
    let mut g3 = vec![0.0f32; r2 * nz * channels];
    for c in 0..channels {
        for z in 0..nz {
            let col = z + nz * c;
            for b in 0..r2 {
                g3[b + r2 * (z + nz * c)] = (svd2.s[b] * svd2.vt.get(b, col)) as f32;
            }
        }
    }

    Ok(TtVolume {
        dims: volume.dims,
        channels,
        ranks: [r1, r2],
        g1,
        g2,
        g3,
    })
}

fn clamp_rank(rank: usize, size: usize) -> Result<usize> {
    if rank == 0 || rank > size {
        return Err(TvolError::InvalidRank { rank, size });
    }
    Ok(rank)
}

/// Tensor-Train factorization of a 4D animated multi-channel volume.
///
/// Cores:
/// - `g1`: `nx * r1`
/// - `g2`: `r1 * ny * r2`
/// - `g3`: `r2 * nz * r3`
/// - `g4`: `r3 * nt * channels`
///
/// Evaluation contracts `g1[x,:] * g2[:,y,:] * g3[:,z,:] * g4[:,t,c]`.
#[derive(Clone, Debug)]
pub struct TtVolume4 {
    pub dims: [usize; 4],
    pub channels: usize,
    pub ranks: [usize; 3],
    pub g1: Vec<f32>,
    pub g2: Vec<f32>,
    pub g3: Vec<f32>,
    pub g4: Vec<f32>,
}

impl TtVolume4 {
    pub fn compressed_param_count(&self) -> usize {
        self.g1.len() + self.g2.len() + self.g3.len() + self.g4.len()
    }

    pub fn reconstruct_voxel(&self, x: usize, y: usize, z: usize, t: usize, out: &mut [f32]) {
        let [r1, r2, r3] = self.ranks;
        let [_, ny, nz, nt] = self.dims;
        debug_assert_eq!(out.len(), self.channels);

        let mut v1 = vec![0.0f32; r1];
        v1.copy_from_slice(&self.g1[x * r1..(x + 1) * r1]);

        let mut v2 = vec![0.0f32; r2];
        for (b, slot) in v2.iter_mut().enumerate() {
            let mut acc = 0.0;
            for (a, &v) in v1.iter().enumerate() {
                acc += v * self.g2[a + r1 * (y + ny * b)];
            }
            *slot = acc;
        }

        let mut v3 = vec![0.0f32; r3];
        for (d, slot) in v3.iter_mut().enumerate() {
            let mut acc = 0.0;
            for (b, &v) in v2.iter().enumerate() {
                acc += v * self.g3[b + r2 * (z + nz * d)];
            }
            *slot = acc;
        }

        for (c, slot) in out.iter_mut().enumerate() {
            let mut acc = 0.0;
            for (d, &v) in v3.iter().enumerate() {
                acc += v * self.g4[d + r3 * (t + nt * c)];
            }
            *slot = acc;
        }
    }

    pub fn reconstruct_dense(&self) -> crate::dense::DenseVolume4 {
        let [nx, ny, nz, nt] = self.dims;
        let mut vol =
            crate::dense::DenseVolume4::zeros(self.dims, self.channels).expect("valid tt4 dims");
        let mut tmp = vec![0.0; self.channels];
        for t in 0..nt {
            for z in 0..nz {
                for y in 0..ny {
                    for x in 0..nx {
                        self.reconstruct_voxel(x, y, z, t, &mut tmp);
                        for (c, value) in tmp.iter().enumerate() {
                            let i = vol.index(x, y, z, t, c);
                            vol.data[i] = *value;
                        }
                    }
                }
            }
        }
        vol
    }
}

/// Compress a dense 4D volume with TT-SVD using the default (fast) SVD plan.
pub fn compress_tt4(
    volume: &crate::dense::DenseVolume4,
    target: crate::tucker::CompressTarget4,
) -> Result<TtVolume4> {
    compress_tt4_with(volume, target, CompressOptions::default())
}

/// Compress a dense 4D volume with the exact deterministic SVD.
pub fn compress_tt4_exact(
    volume: &crate::dense::DenseVolume4,
    target: crate::tucker::CompressTarget4,
) -> Result<TtVolume4> {
    compress_tt4_with(volume, target, CompressOptions::exact())
}

/// Compress a dense 4D volume with TT-SVD and explicit options.
///
/// `CompressTarget4::Ranks` uses the first three entries as TT ranks.
pub fn compress_tt4_with(
    volume: &crate::dense::DenseVolume4,
    target: crate::tucker::CompressTarget4,
    options: CompressOptions,
) -> Result<TtVolume4> {
    use crate::tucker::CompressTarget4;

    let [nx, ny, nz, nt] = volume.dims;
    let channels = volume.channels;

    // Unfolding 0: nx × (ny*nz*nt*channels)
    let mut m1 = Matrix::zeros(nx, ny * nz * nt * channels);
    for col in 0..(ny * nz * nt * channels) {
        for x in 0..nx {
            m1.set(x, col, volume.data[x + nx * col] as f64);
        }
    }

    let max_r1 = nx.min(ny * nz * nt * channels);
    let max_r2 = (nx * ny).min(nz * nt * channels);
    let max_r3 = (nx * ny * nz).min(nt * channels);

    let (svd1, r1) = match target {
        CompressTarget4::Ranks(r) => {
            let r1 = clamp_rank(r[0], max_r1)?;
            (truncated_svd_with(&m1, r1, options.svd)?, r1)
        }
        CompressTarget4::RelativeError { tol, max_rank } => {
            if !(tol > 0.0 && tol <= 1.0) {
                return Err(TvolError::InvalidTolerance(tol));
            }
            let cap = max_rank.min(max_r1);
            let svd = truncated_svd_with(&m1, cap, options.svd)?;
            let r1 = rank_for_tolerance(&svd.s, tol, cap);
            (svd, r1)
        }
    };
    let r1 = r1.min(svd1.s.len()).max(1);

    let mut g1 = vec![0.0f32; nx * r1];
    for x in 0..nx {
        for a in 0..r1 {
            g1[x * r1 + a] = svd1.u.get(x, a) as f32;
        }
    }

    // remainder: (r1*ny) × (nz*nt*channels)
    let mut rem = Matrix::zeros(r1 * ny, nz * nt * channels);
    for a in 0..r1 {
        let sigma = svd1.s[a];
        for y in 0..ny {
            for ztc in 0..(nz * nt * channels) {
                rem.set(a + r1 * y, ztc, sigma * svd1.vt.get(a, y + ny * ztc));
            }
        }
    }

    let (svd2, r2) = match target {
        CompressTarget4::Ranks(r) => {
            let r2 = clamp_rank(r[1], max_r2)?;
            (truncated_svd_with(&rem, r2, options.svd)?, r2)
        }
        CompressTarget4::RelativeError { tol, max_rank } => {
            let cap = max_rank.min(max_r2).max(1);
            let svd = truncated_svd_with(&rem, cap, options.svd)?;
            let r2 = rank_for_tolerance(&svd.s, tol, cap);
            (svd, r2)
        }
    };
    let r2 = r2.min(svd2.s.len()).max(1);

    let mut g2 = vec![0.0f32; r1 * ny * r2];
    for b in 0..r2 {
        for y in 0..ny {
            for a in 0..r1 {
                g2[a + r1 * (y + ny * b)] = svd2.u.get(a + r1 * y, b) as f32;
            }
        }
    }

    // remainder: (r2*nz) × (nt*channels)
    let mut rem2 = Matrix::zeros(r2 * nz, nt * channels);
    for b in 0..r2 {
        let sigma = svd2.s[b];
        for z in 0..nz {
            for tc in 0..(nt * channels) {
                rem2.set(b + r2 * z, tc, sigma * svd2.vt.get(b, z + nz * tc));
            }
        }
    }

    let (svd3, r3) = match target {
        CompressTarget4::Ranks(r) => {
            let r3 = clamp_rank(r[2], max_r3)?;
            (truncated_svd_with(&rem2, r3, options.svd)?, r3)
        }
        CompressTarget4::RelativeError { tol, max_rank } => {
            let cap = max_rank.min(max_r3).max(1);
            let svd = truncated_svd_with(&rem2, cap, options.svd)?;
            let r3 = rank_for_tolerance(&svd.s, tol, cap);
            (svd, r3)
        }
    };
    let r3 = r3.min(svd3.s.len()).max(1);

    let mut g3 = vec![0.0f32; r2 * nz * r3];
    for d in 0..r3 {
        for z in 0..nz {
            for b in 0..r2 {
                g3[b + r2 * (z + nz * d)] = svd3.u.get(b + r2 * z, d) as f32;
            }
        }
    }

    // g4[d, t, c] = S3[d] * Vt3[d, t + nt*c]
    let mut g4 = vec![0.0f32; r3 * nt * channels];
    for c in 0..channels {
        for t in 0..nt {
            let col = t + nt * c;
            for d in 0..r3 {
                g4[d + r3 * (t + nt * c)] = (svd3.s[d] * svd3.vt.get(d, col)) as f32;
            }
        }
    }

    Ok(TtVolume4 {
        dims: volume.dims,
        channels,
        ranks: [r1, r2, r3],
        g1,
        g2,
        g3,
        g4,
    })
}
