//! Thin truncated SVD via a Gram matrix and cyclic Jacobi eigensolver.
//!
//! The Gram matrix is formed on the smaller matrix dimension so unfoldings of
//! `256 x 65536` never allocate a `65536 x 65536` factor.

use crate::error::{Result, TvolError};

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

/// Compute a thin SVD and keep the leading `rank` components.
pub fn truncated_svd(a: &Matrix, rank: usize) -> Result<TruncatedSvd> {
    if rank == 0 {
        return Err(TvolError::InvalidRank {
            rank,
            size: a.rows.min(a.cols),
        });
    }
    let full = thin_svd(a);
    let r = rank.min(full.s.len()).min(a.rows).min(a.cols);
    if r == 0 {
        return Err(TvolError::InvalidRank {
            rank,
            size: a.rows.min(a.cols),
        });
    }
    Ok(truncate_svd(full, r))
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
        let r = svd.s.len();
        let mut recon = Matrix::zeros(3, 4);
        for i in 0..3 {
            for j in 0..4 {
                let mut acc = 0.0;
                for k in 0..r {
                    acc += svd.u.get(i, k) * svd.s[k] * svd.vt.get(k, j);
                }
                recon.set(i, j, acc);
            }
        }
        for i in 0..12 {
            assert!((recon.data[i] - a.data[i]).abs() < 1e-10);
        }
    }
}
