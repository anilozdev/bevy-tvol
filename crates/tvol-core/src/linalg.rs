//! Dense linear algebra for volumetric compression.
//!
//! Two SVD strategies are provided:
//!
//! - **Exact** (`thin_svd`): forms the Gram matrix on the smaller unfolding
//!   dimension and diagonalizes it with cyclic Jacobi. Deterministic reference
//!   path, used for small modes and accuracy comparisons.
//! - **Randomized** (`randomized_svd`): Halko-Martinsson-Tropp range finder
//!   with power iterations and a thin QR. Cost scales with the target rank
//!   instead of the full mode size, which is what makes 256^3 compression fast.
//!
//! With the `parallel` feature (enabled by default) the large matrix products
//! run on the Rayon thread pool. Both paths are deterministic: the sketch uses
//! a seeded SplitMix64 generator.

use crate::error::{Result, TvolError};

#[cfg(feature = "parallel")]
use rayon::prelude::*;

/// Row-major dense matrix of `f64` values used internally by the decompositions.
#[derive(Clone, Debug)]
pub struct Matrix {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f64>,
}

impl Matrix {
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            data: vec![0.0; rows * cols],
        }
    }

    #[inline]
    pub fn get(&self, r: usize, c: usize) -> f64 {
        self.data[r * self.cols + c]
    }

    #[inline]
    pub fn set(&mut self, r: usize, c: usize, v: f64) {
        self.data[r * self.cols + c] = v;
    }
}

/// Truncated SVD factors: `A ≈ U * diag(S) * Vt` with `U` (`m x r`) and `Vt` (`r x n`).
#[derive(Clone, Debug)]
pub struct TruncatedSvd {
    pub u: Matrix,
    pub s: Vec<f64>,
    pub vt: Matrix,
}

/// Parameters for the randomized range finder.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RandomizedSvd {
    /// Extra sketch columns beyond the target rank.
    pub oversample: usize,
    /// Number of `A A^T` power iterations (each one reorthonormalized).
    pub power_iterations: usize,
    /// Seed for the deterministic Gaussian sketch.
    pub seed: u64,
}

impl Default for RandomizedSvd {
    fn default() -> Self {
        Self {
            oversample: 8,
            power_iterations: 2,
            seed: 0x7B01_5EED_D15C_A11E,
        }
    }
}

/// Which SVD strategy a compression call uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SvdPlan {
    /// Deterministic Gram matrix + Jacobi. Slower on large modes, most accurate.
    Exact,
    /// Randomized HMT sketch. Much faster on large modes, approximate.
    Randomized(RandomizedSvd),
}

impl Default for SvdPlan {
    fn default() -> Self {
        Self::Randomized(RandomizedSvd::default())
    }
}

/// Compute a thin SVD and keep the leading `rank` components (exact path).
pub fn truncated_svd(a: &Matrix, rank: usize) -> Result<TruncatedSvd> {
    truncated_svd_with(a, rank, SvdPlan::Exact)
}

/// Compute a thin SVD with the requested strategy and keep the leading `rank` components.
pub fn truncated_svd_with(a: &Matrix, rank: usize, plan: SvdPlan) -> Result<TruncatedSvd> {
    if rank == 0 {
        return Err(TvolError::InvalidRank {
            rank,
            size: a.rows.min(a.cols),
        });
    }
    let min_dim = a.rows.min(a.cols);
    let r = rank.min(min_dim);
    if r == 0 {
        return Err(TvolError::InvalidRank {
            rank,
            size: min_dim,
        });
    }
    match plan {
        SvdPlan::Exact => Ok(truncate_svd(thin_svd(a), r)),
        SvdPlan::Randomized(params) => {
            // The sketch needs strictly fewer columns than the mode size to be
            // worthwhile; fall back to the exact path for tiny or narrow modes.
            let sketch = r.saturating_add(params.oversample);
            if sketch >= min_dim {
                Ok(truncate_svd(thin_svd(a), r))
            } else {
                Ok(randomized_svd(a, r, params))
            }
        }
    }
}

/// Choose the smallest rank whose discarded singular energy is `<= tol^2`.
pub fn rank_for_tolerance(s: &[f64], tol: f32, max_rank: usize) -> usize {
    let energy: f64 = s.iter().map(|v| v * v).sum();
    if energy <= 0.0 {
        return 1;
    }
    let thresh = (tol as f64) * (tol as f64) * energy;
    let mut discarded = 0.0;
    let mut rank = s.len();
    for (i, sigma) in s.iter().enumerate().rev() {
        discarded += sigma * sigma;
        if discarded > thresh {
            rank = i + 1;
            break;
        }
        rank = i;
    }
    rank.clamp(1, max_rank.min(s.len()).max(1))
}

pub fn thin_svd(a: &Matrix) -> TruncatedSvd {
    if a.rows <= a.cols {
        svd_via_gram_rows(a)
    } else {
        let at = transpose(a);
        let svd_t = svd_via_gram_rows(&at);
        // A^T = U_t S V_t^T  =>  A = V_t S U_t^T
        TruncatedSvd {
            u: transpose(&svd_t.vt),
            s: svd_t.s,
            vt: transpose(&svd_t.u),
        }
    }
}

fn svd_via_gram_rows(a: &Matrix) -> TruncatedSvd {
    let m = a.rows;
    let n = a.cols;
    let mut gram = Matrix::zeros(m, m);
    // gram = A A^T
    for i in 0..m {
        for j in i..m {
            let mut acc = 0.0;
            let row_i = &a.data[i * n..(i + 1) * n];
            let row_j = &a.data[j * n..(j + 1) * n];
            for k in 0..n {
                acc += row_i[k] * row_j[k];
            }
            gram.set(i, j, acc);
            gram.set(j, i, acc);
        }
    }

    let (evals, evecs) = jacobi_eigen_symmetric(&gram);
    let mut order: Vec<usize> = (0..m).collect();
    order.sort_by(|&i, &j| {
        evals[j]
            .partial_cmp(&evals[i])
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let mut s = Vec::with_capacity(m);
    let mut u = Matrix::zeros(m, m);
    for (col, &src) in order.iter().enumerate() {
        let lambda = evals[src].max(0.0);
        s.push(lambda.sqrt());
        for row in 0..m {
            u.set(row, col, evecs.get(row, src));
        }
    }

    let mut vt = Matrix::zeros(m, n);
    for (i, sigma) in s.iter().enumerate() {
        if *sigma > 1e-15 {
            let inv = 1.0 / *sigma;
            for j in 0..n {
                let mut acc = 0.0;
                for k in 0..m {
                    acc += u.get(k, i) * a.get(k, j);
                }
                vt.set(i, j, acc * inv);
            }
        }
    }

    TruncatedSvd { u, s, vt }
}

fn truncate_svd(svd: TruncatedSvd, rank: usize) -> TruncatedSvd {
    let r = rank.min(svd.s.len());
    let mut u = Matrix::zeros(svd.u.rows, r);
    for i in 0..svd.u.rows {
        for j in 0..r {
            u.set(i, j, svd.u.get(i, j));
        }
    }
    let mut vt = Matrix::zeros(r, svd.vt.cols);
    for i in 0..r {
        for j in 0..svd.vt.cols {
            vt.set(i, j, svd.vt.get(i, j));
        }
    }
    TruncatedSvd {
        u,
        s: svd.s[..r].to_vec(),
        vt,
    }
}

fn transpose(a: &Matrix) -> Matrix {
    let mut t = Matrix::zeros(a.cols, a.rows);
    for i in 0..a.rows {
        for j in 0..a.cols {
            t.set(j, i, a.get(i, j));
        }
    }
    t
}

/// Deterministic SplitMix64 generator for the sketch matrix.
#[derive(Clone, Debug)]
struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_f64(&mut self) -> f64 {
        // Uniform in [0, 1) with 53 bits of precision.
        (self.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }

    /// Standard normal via Box-Muller.
    fn next_gaussian(&mut self) -> f64 {
        let u1 = self.next_f64().max(1e-300);
        let u2 = self.next_f64();
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }
}

/// Matrix product `A * B` with the `i-k-j` loop order for cache-friendly axpy updates.
pub fn matmul(a: &Matrix, b: &Matrix) -> Matrix {
    assert_eq!(a.cols, b.rows, "matmul shape mismatch");
    let m = a.rows;
    let k = a.cols;
    let n = b.cols;
    let mut out = Matrix::zeros(m, n);
    let a_data = &a.data;
    let b_data = &b.data;

    let row_fn = |(i, row): (usize, &mut [f64])| {
        let a_row = &a_data[i * k..(i + 1) * k];
        for (kk, &aik) in a_row.iter().enumerate() {
            let b_row = &b_data[kk * n..(kk + 1) * n];
            for (o, &bv) in row.iter_mut().zip(b_row.iter()) {
                *o += aik * bv;
            }
        }
    };

    #[cfg(feature = "parallel")]
    {
        out.data.par_chunks_mut(n).enumerate().for_each(row_fn);
    }
    #[cfg(not(feature = "parallel"))]
    {
        out.data.chunks_mut(n).enumerate().for_each(row_fn);
    }
    out
}

/// Orthonormal basis stored column-major (`data[col * rows + row]`) so modified
/// Gram-Schmidt works on contiguous slices.
#[derive(Clone, Debug)]
struct QFactor {
    rows: usize,
    cols: usize,
    data: Vec<f64>,
}

impl QFactor {
    fn col(&self, c: usize) -> &[f64] {
        &self.data[c * self.rows..(c + 1) * self.rows]
    }

    fn to_matrix(&self) -> Matrix {
        let mut m = Matrix::zeros(self.rows, self.cols);
        for c in 0..self.cols {
            let col = self.col(c);
            for (r, &value) in col.iter().enumerate() {
                m.set(r, c, value);
            }
        }
        m
    }
}

/// Thin QR via modified Gram-Schmidt with one reorthogonalization pass.
fn orthonormalize(a: &Matrix) -> QFactor {
    let rows = a.rows;
    let cols = a.cols;
    let mut data = vec![0.0f64; rows * cols];
    for c in 0..cols {
        let mut input_norm = 0.0;
        for r in 0..rows {
            let value = a.data[r * a.cols + c];
            input_norm += value * value;
            data[c * rows + r] = value;
        }
        let input_norm = input_norm.sqrt();
        let (done, rest) = data.split_at_mut(c * rows);
        let v = &mut rest[..rows];
        for pass in 0..2 {
            for prev in 0..c {
                let q = &done[prev * rows..(prev + 1) * rows];
                let mut dot = 0.0;
                for i in 0..rows {
                    dot += q[i] * v[i];
                }
                if pass == 0 || dot.abs() > 0.0 {
                    for i in 0..rows {
                        v[i] -= dot * q[i];
                    }
                }
            }
        }
        let mut norm = 0.0;
        for value in v.iter() {
            norm += value * value;
        }
        let norm = norm.sqrt();
        // Only normalize columns that still carry information. A residual at
        // the rounding floor is pure noise; normalizing it would fabricate a
        // direction that is not orthogonal to the earlier columns and corrupt
        // the sketch (the classic "twice is enough" caveat).
        if norm > 1e-300 && norm > 1e-12 * input_norm {
            for value in v.iter_mut() {
                *value /= norm;
            }
        } else {
            v.fill(0.0);
        }
    }
    QFactor { rows, cols, data }
}

/// Randomized truncated SVD (Halko, Martinsson, Tropp) with power iterations.
///
/// Returns the leading `rank` triplets. The range finder uses a
/// `rank + oversample` sketch; each power iteration applies `A^T A` and
/// reorthonormalizes, which sharpens the captured subspace at the cost of two
/// extra matrix products.
pub fn randomized_svd(a: &Matrix, rank: usize, params: RandomizedSvd) -> TruncatedSvd {
    let m = a.rows;
    let n = a.cols;
    let min_dim = m.min(n);
    let l = (rank + params.oversample).min(min_dim).max(1);
    let mut rng = SplitMix64::new(params.seed ^ ((m as u64) << 32) ^ n as u64);

    let mut omega = Matrix::zeros(n, l);
    for v in omega.data.iter_mut() {
        *v = rng.next_gaussian();
    }

    let at = transpose(a);
    let mut q = orthonormalize(&matmul(a, &omega));
    for _ in 0..params.power_iterations {
        let z = matmul(&at, &q.to_matrix());
        let qz = orthonormalize(&z);
        let y = matmul(a, &qz.to_matrix());
        q = orthonormalize(&y);
    }

    // B = Q^T A (l x n); computed as (A^T Q)^T to keep memory access row-wise.
    let b = transpose(&matmul(&at, &q.to_matrix()));
    let svd_b = thin_svd(&b);

    let r = rank.min(svd_b.s.len()).min(l);
    let mut u = Matrix::zeros(m, r);
    for i in 0..m {
        for j in 0..r {
            let mut acc = 0.0;
            for k in 0..l {
                acc += q.data[k * m + i] * svd_b.u.get(k, j);
            }
            u.set(i, j, acc);
        }
    }
    let mut vt = Matrix::zeros(r, n);
    for j in 0..r {
        for c in 0..n {
            vt.set(j, c, svd_b.vt.get(j, c));
        }
    }
    TruncatedSvd {
        u,
        s: svd_b.s[..r].to_vec(),
        vt,
    }
}

/// Cyclic Jacobi eigensolver for a symmetric matrix. Returns `(eigenvalues, eigenvectors)`
/// with eigenvectors stored as columns of the returned matrix.
pub fn jacobi_eigen_symmetric(a: &Matrix) -> (Vec<f64>, Matrix) {
    let n = a.rows;
    debug_assert_eq!(a.cols, n);
    let mut m = a.clone();
    let mut v = Matrix::zeros(n, n);
    for i in 0..n {
        v.set(i, i, 1.0);
    }

    const MAX_SWEEPS: usize = 64;
    for _ in 0..MAX_SWEEPS {
        let mut max_off = 0.0;
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = m.get(p, q);
                max_off = f64::max(max_off, apq.abs());
                if apq.abs() <= 1e-18 {
                    continue;
                }
                let app = m.get(p, p);
                let aqq = m.get(q, q);
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                m.set(p, p, app - t * apq);
                m.set(q, q, aqq + t * apq);
                m.set(p, q, 0.0);
                m.set(q, p, 0.0);

                for k in 0..n {
                    if k == p || k == q {
                        continue;
                    }
                    let mkp = m.get(k, p);
                    let mkq = m.get(k, q);
                    let new_kp = c * mkp - s * mkq;
                    let new_kq = s * mkp + c * mkq;
                    m.set(k, p, new_kp);
                    m.set(p, k, new_kp);
                    m.set(k, q, new_kq);
                    m.set(q, k, new_kq);
                }

                for k in 0..n {
                    let vkp = v.get(k, p);
                    let vkq = v.get(k, q);
                    v.set(k, p, c * vkp - s * vkq);
                    v.set(k, q, s * vkp + c * vkq);
                }
            }
        }
        if max_off < 1e-14 {
            break;
        }
    }

    let evals = (0..n).map(|i| m.get(i, i)).collect();
    (evals, v)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reconstruct(svd: &TruncatedSvd, m: usize, n: usize) -> Matrix {
        let mut out = Matrix::zeros(m, n);
        for i in 0..m {
            for j in 0..n {
                let mut acc = 0.0;
                for k in 0..svd.s.len() {
                    acc += svd.u.get(i, k) * svd.s[k] * svd.vt.get(k, j);
                }
                out.set(i, j, acc);
            }
        }
        out
    }

    fn max_abs_diff(a: &Matrix, b: &Matrix) -> f64 {
        a.data
            .iter()
            .zip(b.data.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, f64::max)
    }

    #[test]
    fn svd_reconstructs_small_matrix() {
        let mut a = Matrix::zeros(3, 4);
        let vals = [
            1.0, 2.0, 0.0, 1.0, //
            0.0, 1.0, 3.0, 0.0, //
            2.0, 0.0, 1.0, 1.0,
        ];
        a.data.copy_from_slice(&vals);
        let svd = thin_svd(&a);
        let recon = reconstruct(&svd, 3, 4);
        for i in 0..12 {
            assert!((recon.data[i] - a.data[i]).abs() < 1e-10);
        }
    }

    fn low_rank_test_matrix(rows: usize, cols: usize) -> Matrix {
        // Deterministic smooth rank-6 matrix plus a tiny amount of structure.
        let mut m = Matrix::zeros(rows, cols);
        for i in 0..rows {
            for j in 0..cols {
                let x = i as f64 / rows as f64;
                let y = j as f64 / cols as f64;
                let mut v = 0.0;
                for k in 0..6 {
                    let a = (k + 1) as f64;
                    v +=
                        (a * x * std::f64::consts::PI).sin() * (a * y * std::f64::consts::PI).cos();
                }
                m.set(i, j, v);
            }
        }
        m
    }

    #[test]
    fn randomized_svd_matches_exact_reconstruction() {
        let a = low_rank_test_matrix(96, 320);
        let exact = truncated_svd(&a, 6).unwrap();
        let fast = randomized_svd(&a, 6, RandomizedSvd::default());
        let exact_recon = reconstruct(&exact, 96, 320);
        let fast_recon = reconstruct(&fast, 96, 320);
        let err = max_abs_diff(&exact_recon, &fast_recon);
        assert!(err < 1e-6, "randomized vs exact max abs error {err}");
        // Singular values must agree to high relative accuracy.
        for (e, f) in exact.s.iter().zip(fast.s.iter()) {
            assert!((e - f).abs() <= 1e-8 * e.max(1.0), "exact {e} fast {f}");
        }
    }

    #[test]
    fn randomized_svd_is_deterministic() {
        let a = low_rank_test_matrix(64, 200);
        let params = RandomizedSvd::default();
        let first = randomized_svd(&a, 5, params);
        let second = randomized_svd(&a, 5, params);
        assert_eq!(first.s, second.s);
        assert_eq!(first.u.data, second.u.data);
        assert_eq!(first.vt.data, second.vt.data);
    }

    #[test]
    fn randomized_svd_captures_noise_free_rank() {
        let a = low_rank_test_matrix(48, 160);
        let fast = randomized_svd(&a, 6, RandomizedSvd::default());
        let recon = reconstruct(&fast, 48, 160);
        let err = max_abs_diff(&a, &recon);
        assert!(err < 1e-5, "rank-6 reconstruction error {err}");
    }
}
