use crate::dense::DenseVolume;
use crate::error::{Result, TvolError};
use crate::linalg::{rank_for_tolerance, thin_svd, Matrix};

/// Rank / error target for Tucker and TT compression.
#[derive(Clone, Copy, Debug)]
pub enum CompressTarget {
    /// Keep the leading `ranks` components on each spatial mode.
    Ranks([usize; 3]),
    /// Choose ranks so each mode's discarded singular energy is `<= tol^2`.
    RelativeError { tol: f32, max_rank: usize },
}

/// Tucker / HOSVD factorization of a 3D multi-channel volume.
///
/// Reconstruction:
/// `X[x,y,z,c] = Σ_{a,b,d} G[a,b,d,c] * Ux[x,a] * Uy[y,b] * Uz[z,d]`.
#[derive(Clone, Debug)]
pub struct TuckerVolume {
    pub dims: [usize; 3],
    pub channels: usize,
    pub ranks: [usize; 3],
    /// `Ux` stored as `nx * r1`, row-major over `(x, a)`.
    pub ux: Vec<f32>,
    /// `Uy` stored as `ny * r2`.
    pub uy: Vec<f32>,
    /// `Uz` stored as `nz * r3`.
    pub uz: Vec<f32>,
    /// Core `G` stored as `r1 * r2 * r3 * channels`, a-fastest then b, d, c.
    pub core: Vec<f32>,
}

impl TuckerVolume {
    pub fn compressed_param_count(&self) -> usize {
        self.ux.len() + self.uy.len() + self.uz.len() + self.core.len()
    }

    pub fn reconstruct_voxel(&self, x: usize, y: usize, z: usize, out: &mut [f32]) {
        let [r1, r2, r3] = self.ranks;
        debug_assert_eq!(out.len(), self.channels);
        out.fill(0.0);
        for c in 0..self.channels {
            let mut acc = 0.0;
            for d in 0..r3 {
                let uz = self.uz[z * r3 + d];
                for b in 0..r2 {
                    let uy = self.uy[y * r2 + b];
                    let wyz = uy * uz;
                    for a in 0..r1 {
                        let g = self.core[a + r1 * (b + r2 * (d + r3 * c))];
                        acc += g * self.ux[x * r1 + a] * wyz;
                    }
                }
            }
            out[c] = acc;
        }
    }

    pub fn reconstruct_dense(&self) -> DenseVolume {
        let [nx, ny, nz] = self.dims;
        let mut vol = DenseVolume::zeros(self.dims, self.channels).expect("valid tucker dims");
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

/// Compress a dense volume with Tucker / HOSVD.
pub fn compress_tucker(volume: &DenseVolume, target: CompressTarget) -> Result<TuckerVolume> {
    let unfold_x = unfold(volume, 0);
    let unfold_y = unfold(volume, 1);
    let unfold_z = unfold(volume, 2);

    let svd_x = thin_svd(&unfold_x);
    let svd_y = thin_svd(&unfold_y);
    let svd_z = thin_svd(&unfold_z);

    let ranks = match target {
        CompressTarget::Ranks(r) => [
            clamp_rank(r[0], volume.nx())?,
            clamp_rank(r[1], volume.ny())?,
            clamp_rank(r[2], volume.nz())?,
        ],
        CompressTarget::RelativeError { tol, max_rank } => {
            if !(tol > 0.0 && tol <= 1.0) {
                return Err(TvolError::InvalidTolerance(tol));
            }
            [
                rank_for_tolerance(&svd_x.s, tol, max_rank.min(volume.nx())),
                rank_for_tolerance(&svd_y.s, tol, max_rank.min(volume.ny())),
                rank_for_tolerance(&svd_z.s, tol, max_rank.min(volume.nz())),
            ]
        }
    };

    let ux = take_left_factor(&svd_x.u, ranks[0]);
    let uy = take_left_factor(&svd_y.u, ranks[1]);
    let uz = take_left_factor(&svd_z.u, ranks[2]);

    let core = tucker_core(volume, &ux, &uy, &uz, ranks);

    Ok(TuckerVolume {
        dims: volume.dims,
        channels: volume.channels,
        ranks,
        ux: ux.data.iter().map(|v| *v as f32).collect(),
        uy: uy.data.iter().map(|v| *v as f32).collect(),
        uz: uz.data.iter().map(|v| *v as f32).collect(),
        core,
    })
}

fn clamp_rank(rank: usize, size: usize) -> Result<usize> {
    if rank == 0 || rank > size {
        return Err(TvolError::InvalidRank { rank, size });
    }
    Ok(rank)
}

fn take_left_factor(u: &Matrix, rank: usize) -> Matrix {
    let mut out = Matrix::zeros(u.rows, rank);
    for i in 0..u.rows {
        for j in 0..rank {
            out.set(i, j, u.get(i, j));
        }
    }
    out
}

fn unfold(volume: &DenseVolume, mode: usize) -> Matrix {
    let [nx, ny, nz] = volume.dims;
    let c = volume.channels;
    match mode {
        0 => {
            let cols = ny * nz * c;
            let mut m = Matrix::zeros(nx, cols);
            for col in 0..cols {
                for x in 0..nx {
                    m.set(x, col, volume.data[x + nx * col] as f64);
                }
            }
            m
        }
        1 => {
            let cols = nx * nz * c;
            let mut m = Matrix::zeros(ny, cols);
            for ch in 0..c {
                for z in 0..nz {
                    for x in 0..nx {
                        let col = x + nx * (z + nz * ch);
                        for y in 0..ny {
                            m.set(y, col, volume.get(x, y, z, ch) as f64);
                        }
                    }
                }
            }
            m
        }
        2 => {
            let cols = nx * ny * c;
            let mut m = Matrix::zeros(nz, cols);
            for ch in 0..c {
                for y in 0..ny {
                    for x in 0..nx {
                        let col = x + nx * (y + ny * ch);
                        for z in 0..nz {
                            m.set(z, col, volume.get(x, y, z, ch) as f64);
                        }
                    }
                }
            }
            m
        }
        _ => unreachable!("spatial modes are 0,1,2"),
    }
}

fn tucker_core(
    volume: &DenseVolume,
    ux: &Matrix,
    uy: &Matrix,
    uz: &Matrix,
    ranks: [usize; 3],
) -> Vec<f32> {
    let [nx, ny, nz] = volume.dims;
    let [r1, r2, r3] = ranks;
    let channels = volume.channels;

    // Contract Ux: tmp1[a, y, z, c]
    let mut tmp1 = vec![0.0f64; r1 * ny * nz * channels];
    for c in 0..channels {
        for z in 0..nz {
            for y in 0..ny {
                for a in 0..r1 {
                    let mut acc = 0.0;
                    for x in 0..nx {
                        acc += ux.get(x, a) * volume.get(x, y, z, c) as f64;
                    }
                    tmp1[a + r1 * (y + ny * (z + nz * c))] = acc;
                }
            }
        }
    }

    // Contract Uy: tmp2[a, b, z, c]
    let mut tmp2 = vec![0.0f64; r1 * r2 * nz * channels];
    for c in 0..channels {
        for z in 0..nz {
            for b in 0..r2 {
                for a in 0..r1 {
                    let mut acc = 0.0;
                    for y in 0..ny {
                        acc += uy.get(y, b) * tmp1[a + r1 * (y + ny * (z + nz * c))];
                    }
                    tmp2[a + r1 * (b + r2 * (z + nz * c))] = acc;
                }
            }
        }
    }

    // Contract Uz: core[a, b, d, c]
    let mut core = vec![0.0f32; r1 * r2 * r3 * channels];
    for c in 0..channels {
        for d in 0..r3 {
            for b in 0..r2 {
                for a in 0..r1 {
                    let mut acc = 0.0;
                    for z in 0..nz {
                        acc += uz.get(z, d) * tmp2[a + r1 * (b + r2 * (z + nz * c))];
                    }
                    core[a + r1 * (b + r2 * (d + r3 * c))] = acc as f32;
                }
            }
        }
    }
    core
}
