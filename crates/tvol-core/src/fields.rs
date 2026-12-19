//! Procedural fields used by tests, the example, and the benchmark binary.

use crate::dense::DenseVolume;

fn grid_coord(i: usize, n: usize) -> f32 {
    if n <= 1 {
        0.0
    } else {
        (i as f32 / (n - 1) as f32) * 2.0 - 1.0
    }
}

/// Smooth analytical SDF: sphere of radius 0.55 centered at the origin, domain [-1,1]^3.
pub fn sdf_sphere(dims: [usize; 3]) -> DenseVolume {
    DenseVolume::from_fn(dims, 1, |x, y, z, _| {
        let px = grid_coord(x, dims[0]);
        let py = grid_coord(y, dims[1]);
        let pz = grid_coord(z, dims[2]);
        (px * px + py * py + pz * pz).sqrt() - 0.55
    })
    .expect("sdf dims")
}

/// Smooth union of a sphere and a box, still a low-rank-friendly SDF.
pub fn sdf_smooth_scene(dims: [usize; 3]) -> DenseVolume {
    DenseVolume::from_fn(dims, 1, |x, y, z, _| {
        let px = grid_coord(x, dims[0]);
        let py = grid_coord(y, dims[1]);
        let pz = grid_coord(z, dims[2]);
        let sphere = ((px + 0.15).powi(2) + py.powi(2) + pz.powi(2)).sqrt() - 0.42;
        let bx = (px - 0.28).abs() - 0.28;
        let by = py.abs() - 0.22;
        let bz = pz.abs() - 0.22;
        let box_sdf = bx.max(by).max(bz);
        smooth_min(sphere, box_sdf, 0.18)
    })
    .expect("sdf dims")
}

fn smooth_min(a: f32, b: f32, k: f32) -> f32 {
    let h = (0.5 + 0.5 * (b - a) / k).clamp(0.0, 1.0);
    b * (1.0 - h) + a * h - k * h * (1.0 - h)
}

/// Procedural volumetric cloud / fog density in `[0, 1]`.
pub fn cloud_density(dims: [usize; 3]) -> DenseVolume {
    DenseVolume::from_fn(dims, 1, |x, y, z, _| {
        let px = grid_coord(x, dims[0]);
        let py = grid_coord(y, dims[1]);
        let pz = grid_coord(z, dims[2]);
        let base = fbm(px * 1.4, py * 1.4, pz * 1.4, 4);
        let envelope = (-(px * px + pz * pz) * 1.6 - (py * 0.85).powi(2) * 2.2).exp();
        (base * envelope).clamp(0.0, 1.0)
    })
    .expect("cloud dims")
}

/// Smooth multi-channel irradiance-like field (RGB + sky visibility).
pub fn irradiance_like(dims: [usize; 3]) -> DenseVolume {
    DenseVolume::from_fn(dims, 4, |x, y, z, c| {
        let px = grid_coord(x, dims[0]);
        let py = grid_coord(y, dims[1]);
        let pz = grid_coord(z, dims[2]);
        let sky = (0.5 + 0.5 * py).clamp(0.0, 1.0);
        let wrap = (0.5 + 0.5 * (px * 0.6 + pz * 0.3)).clamp(0.0, 1.0);
        match c {
            0 => 0.15 + 0.75 * sky * wrap,
            1 => 0.12 + 0.70 * sky * (0.6 + 0.4 * wrap),
            2 => 0.20 + 0.80 * sky,
            _ => sky,
        }
    })
    .expect("irradiance dims")
}

/// High-frequency / discontinuous stress field. Tensor compression hits a rank wall here.
pub fn high_frequency_stress(dims: [usize; 3]) -> DenseVolume {
    DenseVolume::from_fn(dims, 1, |x, y, z, _| {
        let px = grid_coord(x, dims[0]);
        let py = grid_coord(y, dims[1]);
        let checker = if ((x / 2) + (y / 2) + (z / 2)) % 2 == 0 {
            1.0
        } else {
            -1.0
        };
        let noise = hash_noise(x as u32, y as u32, z as u32);
        let step = if px + 0.3 * py > 0.0 { 0.8 } else { -0.8 };
        0.45 * checker + 0.35 * noise + 0.20 * step
    })
    .expect("stress dims")
}

/// Animated volumetric smoke / cloud density in `[0, 1]`.
///
/// The field loops seamlessly over `frames` time slices: the noise domain is
/// warped by periodic functions of the normalized time, so frame `frames`
/// matches frame 0.
pub fn animated_smoke(dims: [usize; 3], frames: usize) -> crate::dense::DenseVolume4 {
    let frames = frames.max(1);
    crate::dense::DenseVolume4::from_fn([dims[0], dims[1], dims[2], frames], 1, |x, y, z, t, _| {
        let px = grid_coord(x, dims[0]);
        let py = grid_coord(y, dims[1]);
        let pz = grid_coord(z, dims[2]);
        let tau = if frames <= 1 {
            0.0
        } else {
            (t as f32 / frames as f32) * std::f32::consts::TAU
        };
        // Periodic domain warp: billowing, slowly rotating plume.
        let wx = px * 1.7 + 0.22 * (tau.sin() + py * 1.4);
        let wy = py * 1.7 + 0.22 * (tau * 0.5).sin() + 0.12 * tau.cos();
        let wz = pz * 1.7 + 0.22 * (tau * 1.3).cos();
        let base = fbm(wx, wy, wz, 4);
        let envelope = (-(px * px + pz * pz) * 1.9 - (py * 0.9).powi(2) * 1.3).exp();
        let cx = 0.18 * tau.sin();
        let cz = 0.18 * tau.cos();
        let plume = (-((px - cx).powi(2) + (pz - cz).powi(2)) * 5.0).exp()
            * (0.55 + 0.45 * py).clamp(0.0, 1.0);
        ((base * 0.85 + plume * 0.45) * envelope).clamp(0.0, 1.0)
    })
    .expect("smoke dims")
}

fn fbm(mut x: f32, mut y: f32, mut z: f32, octaves: u32) -> f32 {
    let mut amp = 0.5;
    let mut sum = 0.0;
    let mut norm = 0.0;
    for _ in 0..octaves {
        sum += amp * value_noise(x, y, z);
        norm += amp;
        x *= 2.03;
        y *= 2.03;
        z *= 2.03;
        amp *= 0.5;
    }
    (sum / norm) * 0.5 + 0.5
}

fn value_noise(x: f32, y: f32, z: f32) -> f32 {
    let x0 = x.floor();
    let y0 = y.floor();
    let z0 = z.floor();
    let tx = fade(x - x0);
    let ty = fade(y - y0);
    let tz = fade(z - z0);
    let mut corners = [0.0f32; 8];
    let mut i = 0;
    for dz in 0..2 {
        for dy in 0..2 {
            for dx in 0..2 {
                corners[i] = hash_noise(
                    (x0 as i32 + dx) as u32,
                    (y0 as i32 + dy) as u32,
                    (z0 as i32 + dz) as u32,
                );
                i += 1;
            }
        }
    }
    let c00 = lerp(corners[0], corners[1], tx);
    let c10 = lerp(corners[2], corners[3], tx);
    let c01 = lerp(corners[4], corners[5], tx);
    let c11 = lerp(corners[6], corners[7], tx);
    let c0 = lerp(c00, c10, ty);
    let c1 = lerp(c01, c11, ty);
    lerp(c0, c1, tz)
}

fn fade(t: f32) -> f32 {
    t * t * (3.0 - 2.0 * t)
}

fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

fn hash_noise(x: u32, y: u32, z: u32) -> f32 {
    let mut n = x
        .wrapping_mul(374761393)
        .wrapping_add(y.wrapping_mul(668265263))
        .wrapping_add(z.wrapping_mul(2147483647));
    n = (n ^ (n >> 13)).wrapping_mul(1274126177);
    n ^= n >> 16;
    (n as f32 / u32::MAX as f32) * 2.0 - 1.0
}
