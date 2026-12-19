use crate::dense::DenseVolume;
use crate::error::{Result, TvolError};
use crate::linalg::{
    rank_for_tolerance, thin_svd, truncated_svd_with, Matrix, RandomizedSvd, SvdPlan,
};

/// Rank / error target for Tucker and TT compression.
#[derive(Clone, Copy, Debug)]
pub enum CompressTarget {
    /// Keep the leading `ranks` components on each spatial mode.
    Ranks([usize; 3]),
    /// Choose ranks so each mode's discarded singular energy is `<= tol^2`.
    RelativeError { tol: f32, max_rank: usize },
}

/// Compression knobs shared by Tucker and TT (3D and 4D).
#[derive(Clone, Copy, Debug, Default)]
pub struct CompressOptions {
    pub svd: SvdPlan,
}

impl CompressOptions {
    /// Deterministic exact Gram/Jacobi SVD.
    pub fn exact() -> Self {
        Self {
            svd: SvdPlan::Exact,
        }
    }

    /// Randomized HMT sketch with the given parameters.
    pub fn randomized(params: RandomizedSvd) -> Self {
        Self {
            svd: SvdPlan::Randomized(params),
        }
    }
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
        for (c, slot) in out.iter_mut().enumerate() {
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
            *slot = acc;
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

/// Compress a dense volume with Tucker / HOSVD using the default (fast) SVD plan.
pub fn compress_tucker(volume: &DenseVolume, target: CompressTarget) -> Result<TuckerVolume> {
    compress_tucker_with(volume, target, CompressOptions::default())
}

/// Compress with the exact deterministic SVD.
pub fn compress_tucker_exact(volume: &DenseVolume, target: CompressTarget) -> Result<TuckerVolume> {
    compress_tucker_with(volume, target, CompressOptions::exact())
}

/// Compress a dense volume with Tucker / HOSVD and explicit options.
pub fn compress_tucker_with(
    volume: &DenseVolume,
    target: CompressTarget,
    options: CompressOptions,
) -> Result<TuckerVolume> {
    let unfold_x = unfold(volume, 0);
    let unfold_y = unfold(volume, 1);
    let unfold_z = unfold(volume, 2);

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
            let mut ranks = [1usize; 3];
            let modes = [&unfold_x, &unfold_y, &unfold_z];
            let sizes = [volume.nx(), volume.ny(), volume.nz()];
            for i in 0..3 {
                let cap = max_rank.min(sizes[i]);
                let spectrum = mode_spectrum(modes[i], cap, options.svd);
                ranks[i] = rank_for_tolerance(&spectrum, tol, cap);
            }
            ranks
        }
    };

    let svd_x = truncated_svd_with(&unfold_x, ranks[0], options.svd)?;
    let svd_y = truncated_svd_with(&unfold_y, ranks[1], options.svd)?;
    let svd_z = truncated_svd_with(&unfold_z, ranks[2], options.svd)?;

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

/// Singular spectrum used for tolerance-based rank selection.
fn mode_spectrum(unfold: &Matrix, cap: usize, plan: SvdPlan) -> Vec<f64> {
    match plan {
        SvdPlan::Exact => thin_svd(unfold).s,
        SvdPlan::Randomized(_) => truncated_svd_with(unfold, cap, plan)
            .map(|svd| svd.s)
            .unwrap_or_else(|_| thin_svd(unfold).s),
    }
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
    chunks_mut(&mut tmp1, r1, |o, chunk| {
        let y = o % ny;
        let z = (o / ny) % nz;
        let c = o / (ny * nz);
        for (a, slot) in chunk.iter_mut().enumerate() {
            let mut acc = 0.0;
            for x in 0..nx {
                acc += ux.get(x, a) * volume.get(x, y, z, c) as f64;
            }
            *slot = acc;
        }
    });

    // Contract Uy: tmp2[a, b, z, c]
    let mut tmp2 = vec![0.0f64; r1 * r2 * nz * channels];
    chunks_mut(&mut tmp2, r1 * r2, |o, chunk| {
        let z = o % nz;
        let c = o / nz;
        for b in 0..r2 {
            for a in 0..r1 {
                let mut acc = 0.0;
                for y in 0..ny {
                    acc += uy.get(y, b) * tmp1[a + r1 * (y + ny * (z + nz * c))];
                }
                chunk[a + r1 * b] = acc;
            }
        }
    });

    // Contract Uz: core[a, b, d, c]
    let mut core = vec![0.0f32; r1 * r2 * r3 * channels];
    chunks_mut(&mut core, r1 * r2 * r3, |c, chunk| {
        for d in 0..r3 {
            for b in 0..r2 {
                for a in 0..r1 {
                    let mut acc = 0.0;
                    for z in 0..nz {
                        acc += uz.get(z, d) * tmp2[a + r1 * (b + r2 * (z + nz * c))];
                    }
                    chunk[a + r1 * (b + r2 * d)] = acc as f32;
                }
            }
        }
    });
    core
}

/// Iterate mutably over `chunk`-sized slices, optionally in parallel.
pub(crate) fn chunks_mut<T: Send>(
    data: &mut [T],
    chunk: usize,
    f: impl Fn(usize, &mut [T]) + Sync + Send,
) {
    #[cfg(feature = "parallel")]
    {
        use rayon::prelude::*;
        data.par_chunks_mut(chunk)
            .enumerate()
            .for_each(|(i, slice)| f(i, slice));
    }
    #[cfg(not(feature = "parallel"))]
    {
        data.chunks_mut(chunk)
            .enumerate()
            .for_each(|(i, slice)| f(i, slice));
    }
}

/// Rank / error target for 4D compression.
#[derive(Clone, Copy, Debug)]
pub enum CompressTarget4 {
    /// Keep the leading `ranks` components on each mode `(x, y, z, t)`.
    Ranks([usize; 4]),
    /// Choose ranks so each mode's discarded singular energy is `<= tol^2`.
    RelativeError { tol: f32, max_rank: usize },
}

/// Tucker / HOSVD factorization of a 4D animated multi-channel volume.
///
/// Reconstruction:
/// `X[x,y,z,t,c] = Σ_{a,b,d,e} G[a,b,d,e,c] * Ux[x,a] * Uy[y,b] * Uz[z,d] * Ut[t,e]`.
#[derive(Clone, Debug)]
pub struct TuckerVolume4 {
    pub dims: [usize; 4],
    pub channels: usize,
    pub ranks: [usize; 4],
    pub ux: Vec<f32>,
    pub uy: Vec<f32>,
    pub uz: Vec<f32>,
    pub ut: Vec<f32>,
    /// Core `G` stored as `r1 * r2 * r3 * r4 * channels`, a-fastest then b, d, e, c.
    pub core: Vec<f32>,
}

impl TuckerVolume4 {
    pub fn compressed_param_count(&self) -> usize {
        self.ux.len() + self.uy.len() + self.uz.len() + self.ut.len() + self.core.len()
    }

    pub fn reconstruct_voxel(&self, x: usize, y: usize, z: usize, t: usize, out: &mut [f32]) {
        let [r1, r2, r3, r4] = self.ranks;
        debug_assert_eq!(out.len(), self.channels);
        for (c, slot) in out.iter_mut().enumerate() {
            let mut acc = 0.0;
            for e in 0..r4 {
                let ut = self.ut[t * r4 + e];
                for d in 0..r3 {
                    let uz = self.uz[z * r3 + d];
                    for b in 0..r2 {
                        let uy = self.uy[y * r2 + b];
                        let wyz = uy * uz * ut;
                        for a in 0..r1 {
                            let g = self.core[a + r1 * (b + r2 * (d + r3 * (e + r4 * c)))];
                            acc += g * self.ux[x * r1 + a] * wyz;
                        }
                    }
                }
            }
            *slot = acc;
        }
    }

    pub fn reconstruct_dense(&self) -> crate::dense::DenseVolume4 {
        let [nx, ny, nz, nt] = self.dims;
        let mut vol = crate::dense::DenseVolume4::zeros(self.dims, self.channels)
            .expect("valid tucker4 dims");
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

/// Compress a dense 4D volume with Tucker / HOSVD using the default (fast) SVD plan.
pub fn compress_tucker4(
    volume: &crate::dense::DenseVolume4,
    target: CompressTarget4,
) -> Result<TuckerVolume4> {
    compress_tucker4_with(volume, target, CompressOptions::default())
}

/// Compress a dense 4D volume with the exact deterministic SVD.
pub fn compress_tucker4_exact(
    volume: &crate::dense::DenseVolume4,
    target: CompressTarget4,
) -> Result<TuckerVolume4> {
    compress_tucker4_with(volume, target, CompressOptions::exact())
}

/// Compress a dense 4D volume with Tucker / HOSVD and explicit options.
pub fn compress_tucker4_with(
    volume: &crate::dense::DenseVolume4,
    target: CompressTarget4,
    options: CompressOptions,
) -> Result<TuckerVolume4> {
    let unfolds = [
        unfold4(volume, 0),
        unfold4(volume, 1),
        unfold4(volume, 2),
        unfold4(volume, 3),
    ];

    let ranks = match target {
        CompressTarget4::Ranks(r) => {
            let mut ranks = [1usize; 4];
            for i in 0..4 {
                ranks[i] = clamp_rank(r[i], volume.dims[i])?;
            }
            ranks
        }
        CompressTarget4::RelativeError { tol, max_rank } => {
            if !(tol > 0.0 && tol <= 1.0) {
                return Err(TvolError::InvalidTolerance(tol));
            }
            let mut ranks = [1usize; 4];
            for i in 0..4 {
                let cap = max_rank.min(volume.dims[i]);
                let spectrum = mode_spectrum(&unfolds[i], cap, options.svd);
                ranks[i] = rank_for_tolerance(&spectrum, tol, cap);
            }
            ranks
        }
    };

    let mut svds = Vec::with_capacity(4);
    for i in 0..4 {
        svds.push(truncated_svd_with(&unfolds[i], ranks[i], options.svd)?);
    }
    let [sx, sy, sz, st] = svds.as_slice() else {
        unreachable!("four modes")
    };
    let ux = take_left_factor(&sx.u, ranks[0]);
    let uy = take_left_factor(&sy.u, ranks[1]);
    let uz = take_left_factor(&sz.u, ranks[2]);
    let ut = take_left_factor(&st.u, ranks[3]);

    let core = tucker_core4(volume, &ux, &uy, &uz, &ut, ranks);

    Ok(TuckerVolume4 {
        dims: volume.dims,
        channels: volume.channels,
        ranks,
        ux: ux.data.iter().map(|v| *v as f32).collect(),
        uy: uy.data.iter().map(|v| *v as f32).collect(),
        uz: uz.data.iter().map(|v| *v as f32).collect(),
        ut: ut.data.iter().map(|v| *v as f32).collect(),
        core,
    })
}

fn unfold4(volume: &crate::dense::DenseVolume4, mode: usize) -> Matrix {
    let [nx, ny, nz, nt] = volume.dims;
    let c = volume.channels;
    match mode {
        0 => {
            let cols = ny * nz * nt * c;
            let mut m = Matrix::zeros(nx, cols);
            for col in 0..cols {
                for x in 0..nx {
                    m.set(x, col, volume.data[x + nx * col] as f64);
                }
            }
            m
        }
        1 => {
            let cols = nx * nz * nt * c;
            let mut m = Matrix::zeros(ny, cols);
            for ch in 0..c {
                for t in 0..nt {
                    for z in 0..nz {
                        for x in 0..nx {
                            let col = x + nx * (z + nz * (t + nt * ch));
                            for y in 0..ny {
                                m.set(y, col, volume.get(x, y, z, t, ch) as f64);
                            }
                        }
                    }
                }
            }
            m
        }
        2 => {
            let cols = nx * ny * nt * c;
            let mut m = Matrix::zeros(nz, cols);
            for ch in 0..c {
                for t in 0..nt {
                    for y in 0..ny {
                        for x in 0..nx {
                            let col = x + nx * (y + ny * (t + nt * ch));
                            for z in 0..nz {
                                m.set(z, col, volume.get(x, y, z, t, ch) as f64);
                            }
                        }
                    }
                }
            }
            m
        }
        3 => {
            let cols = nx * ny * nz * c;
            let mut m = Matrix::zeros(nt, cols);
            for ch in 0..c {
                for z in 0..nz {
                    for y in 0..ny {
                        for x in 0..nx {
                            let col = x + nx * (y + ny * (z + nz * ch));
                            for t in 0..nt {
                                m.set(t, col, volume.get(x, y, z, t, ch) as f64);
                            }
                        }
                    }
                }
            }
            m
        }
        _ => unreachable!("temporal mode is 3"),
    }
}

fn tucker_core4(
    volume: &crate::dense::DenseVolume4,
    ux: &Matrix,
    uy: &Matrix,
    uz: &Matrix,
    ut: &Matrix,
    ranks: [usize; 4],
) -> Vec<f32> {
    let [nx, ny, nz, nt] = volume.dims;
    let [r1, r2, r3, r4] = ranks;
    let channels = volume.channels;

    // Contract Ux: tmp1[a, y, z, t, c]
    let mut tmp1 = vec![0.0f64; r1 * ny * nz * nt * channels];
    chunks_mut(&mut tmp1, r1, |o, chunk| {
        let y = o % ny;
        let z = (o / ny) % nz;
        let t = (o / (ny * nz)) % nt;
        let c = o / (ny * nz * nt);
        for (a, slot) in chunk.iter_mut().enumerate() {
            let mut acc = 0.0;
            for x in 0..nx {
                acc += ux.get(x, a) * volume.get(x, y, z, t, c) as f64;
            }
            *slot = acc;
        }
    });

    // Contract Uy: tmp2[a, b, z, t, c]
    let mut tmp2 = vec![0.0f64; r1 * r2 * nz * nt * channels];
    chunks_mut(&mut tmp2, r1 * r2, |o, chunk| {
        let z = o % nz;
        let t = (o / nz) % nt;
        let c = o / (nz * nt);
        for b in 0..r2 {
            for a in 0..r1 {
                let mut acc = 0.0;
                for y in 0..ny {
                    acc += uy.get(y, b) * tmp1[a + r1 * (y + ny * (z + nz * (t + nt * c)))];
                }
                chunk[a + r1 * b] = acc;
            }
        }
    });

    // Contract Uz: tmp3[a, b, d, t, c]
    let mut tmp3 = vec![0.0f64; r1 * r2 * r3 * nt * channels];
    chunks_mut(&mut tmp3, r1 * r2 * r3, |o, chunk| {
        let t = o % nt;
        let c = o / nt;
        for d in 0..r3 {
            for b in 0..r2 {
                for a in 0..r1 {
                    let mut acc = 0.0;
                    for z in 0..nz {
                        acc += uz.get(z, d) * tmp2[a + r1 * (b + r2 * (z + nz * (t + nt * c)))];
                    }
                    chunk[a + r1 * (b + r2 * d)] = acc;
                }
            }
        }
    });

    // Contract Ut: core[a, b, d, e, c]
    let mut core = vec![0.0f32; r1 * r2 * r3 * r4 * channels];
    chunks_mut(&mut core, r1 * r2 * r3 * r4, |c, chunk| {
        for e in 0..r4 {
            for d in 0..r3 {
                for b in 0..r2 {
                    for a in 0..r1 {
                        let mut acc = 0.0;
                        for t in 0..nt {
                            acc += ut.get(t, e) * tmp3[a + r1 * (b + r2 * (d + r3 * (t + nt * c)))];
                        }
                        chunk[a + r1 * (b + r2 * (d + r3 * e))] = acc as f32;
                    }
                }
            }
        }
    });
    core
}
