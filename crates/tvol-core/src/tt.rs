use crate::dense::DenseVolume;
use crate::error::{Result, TvolError};
use crate::linalg::{rank_for_tolerance, thin_svd, Matrix};
use crate::tucker::CompressTarget;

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
        for a in 0..r1 {
            v1[a] = self.g1[x * r1 + a];
        }

        // v2[b] = Σ_a v1[a] * g2[a, y, b]
        let mut v2 = vec![0.0f32; r2];
        for b in 0..r2 {
            let mut acc = 0.0;
            for a in 0..r1 {
                let g = self.g2[a + r1 * (y + ny * b)];
                acc += v1[a] * g;
            }
            v2[b] = acc;
        }

        let nz = self.dims[2];
        for (c, slot) in out.iter_mut().enumerate() {
            let mut acc = 0.0;
            for b in 0..r2 {
                let g = self.g3[b + r2 * (z + nz * c)];
                acc += v2[b] * g;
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

/// Compress a dense volume with TT-SVD.
pub fn compress_tt(volume: &DenseVolume, target: CompressTarget) -> Result<TtVolume> {
    let [nx, ny, nz] = volume.dims;
    let channels = volume.channels;

    // First unfolding: nx × (ny*nz*channels)
    let mut m1 = Matrix::zeros(nx, ny * nz * channels);
    for col in 0..(ny * nz * channels) {
        for x in 0..nx {
            m1.set(x, col, volume.data[x + nx * col] as f64);
        }
    }
    let svd1 = thin_svd(&m1);

    let max_r1 = nx.min(ny * nz * channels);
    let max_r2 = (nx * ny).min(nz * channels);
    let (r1, r2_target, tol_mode) = match target {
        CompressTarget::Ranks(r) => {
            let r1 = clamp_rank(r[0], max_r1)?;
            let r2 = clamp_rank(r[1], max_r2.max(1))?;
            (r1, Some(r2), None)
        }
        CompressTarget::RelativeError { tol, max_rank } => {
            if !(tol > 0.0 && tol <= 1.0) {
                return Err(TvolError::InvalidTolerance(tol));
            }
            let r1 = rank_for_tolerance(&svd1.s, tol, max_rank.min(max_r1));
            (r1, None, Some((tol, max_rank)))
        }
    };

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

    let svd2 = thin_svd(&rem);
    let r2 = if let Some(r2) = r2_target {
        r2.min(svd2.s.len()).max(1)
    } else {
        let (tol, max_rank) = tol_mode.expect("tolerance mode");
        rank_for_tolerance(&svd2.s, tol, max_rank.min(max_r2).min(svd2.s.len()))
    };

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
