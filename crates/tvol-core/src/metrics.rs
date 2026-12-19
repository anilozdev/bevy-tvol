use crate::dense::{DenseVolume, DenseVolume4};

/// Reconstruction error metrics against a dense ground-truth volume.
#[derive(Clone, Copy, Debug)]
pub struct ErrorMetrics {
    pub rmse: f64,
    pub psnr: f64,
    pub max_abs: f64,
}

pub fn compare_volumes(reference: &DenseVolume, reconstructed: &DenseVolume) -> ErrorMetrics {
    compare_slices(&reference.data, &reconstructed.data)
}

pub fn compare_volumes4(reference: &DenseVolume4, reconstructed: &DenseVolume4) -> ErrorMetrics {
    compare_slices(&reference.data, &reconstructed.data)
}

pub fn compare_slices(reference: &[f32], reconstructed: &[f32]) -> ErrorMetrics {
    assert_eq!(reference.len(), reconstructed.len());
    let mut sse = 0.0f64;
    let mut max_abs = 0.0f64;
    let mut min_v = f64::INFINITY;
    let mut max_v = f64::NEG_INFINITY;
    for (a, b) in reference.iter().zip(reconstructed.iter()) {
        let da = *a as f64;
        let db = *b as f64;
        let e = (da - db).abs();
        sse += e * e;
        if e > max_abs {
            max_abs = e;
        }
        min_v = min_v.min(da);
        max_v = max_v.max(da);
    }
    let n = reference.len() as f64;
    let rmse = (sse / n).sqrt();
    let peak = (max_v - min_v).abs().max(1e-12);
    let psnr = if rmse <= 0.0 {
        f64::INFINITY
    } else {
        20.0 * (peak / rmse).log10()
    };
    ErrorMetrics {
        rmse,
        psnr,
        max_abs,
    }
}
