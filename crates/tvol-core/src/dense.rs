use crate::error::{Result, TvolError};

/// Dense 3D multi-channel volume.
///
/// Layout is x-fastest, then y, then z, then channel:
/// `index = x + nx * (y + ny * (z + nz * c))`.
#[derive(Clone, Debug)]
pub struct DenseVolume {
    pub dims: [usize; 3],
    pub channels: usize,
    pub data: Vec<f32>,
}

impl DenseVolume {
    pub fn new(dims: [usize; 3], channels: usize, data: Vec<f32>) -> Result<Self> {
        let expected = voxel_count(dims, channels)?;
        if data.len() != expected {
            return Err(TvolError::InvalidShape {
                dims,
                channels,
                data_len: data.len(),
            });
        }
        Ok(Self {
            dims,
            channels,
            data,
        })
    }

    pub fn zeros(dims: [usize; 3], channels: usize) -> Result<Self> {
        let n = voxel_count(dims, channels)?;
        Ok(Self {
            dims,
            channels,
            data: vec![0.0; n],
        })
    }

    pub fn from_fn(
        dims: [usize; 3],
        channels: usize,
        mut f: impl FnMut(usize, usize, usize, usize) -> f32,
    ) -> Result<Self> {
        let mut vol = Self::zeros(dims, channels)?;
        let [nx, ny, nz] = dims;
        for c in 0..channels {
            for z in 0..nz {
                for y in 0..ny {
                    for x in 0..nx {
                        let i = vol.index(x, y, z, c);
                        vol.data[i] = f(x, y, z, c);
                    }
                }
            }
        }
        Ok(vol)
    }

    #[inline]
    pub fn index(&self, x: usize, y: usize, z: usize, c: usize) -> usize {
        let [nx, ny, nz] = self.dims;
        x + nx * (y + ny * (z + nz * c))
    }

    #[inline]
    pub fn get(&self, x: usize, y: usize, z: usize, c: usize) -> f32 {
        self.data[self.index(x, y, z, c)]
    }

    pub fn nx(&self) -> usize {
        self.dims[0]
    }
    pub fn ny(&self) -> usize {
        self.dims[1]
    }
    pub fn nz(&self) -> usize {
        self.dims[2]
    }

    pub fn voxel_count(&self) -> usize {
        self.data.len()
    }

    /// Dense storage size in bytes for `f32` voxels.
    pub fn dense_bytes_f32(&self) -> usize {
        self.data.len() * 4
    }

    /// Dense storage size in bytes for `f16` voxels.
    pub fn dense_bytes_f16(&self) -> usize {
        self.data.len() * 2
    }

    /// Trilinear sample in grid coordinates. Channels are returned in `out`.
    pub fn sample_trilinear(&self, gx: f32, gy: f32, gz: f32, out: &mut [f32]) {
        debug_assert_eq!(out.len(), self.channels);
        let (x0, x1, tx) = axis_lerp(gx, self.nx());
        let (y0, y1, ty) = axis_lerp(gy, self.ny());
        let (z0, z1, tz) = axis_lerp(gz, self.nz());

        for (c, slot) in out.iter_mut().enumerate() {
            let c000 = self.get(x0, y0, z0, c);
            let c100 = self.get(x1, y0, z0, c);
            let c010 = self.get(x0, y1, z0, c);
            let c110 = self.get(x1, y1, z0, c);
            let c001 = self.get(x0, y0, z1, c);
            let c101 = self.get(x1, y0, z1, c);
            let c011 = self.get(x0, y1, z1, c);
            let c111 = self.get(x1, y1, z1, c);
            let c00 = lerp(c000, c100, tx);
            let c10 = lerp(c010, c110, tx);
            let c01 = lerp(c001, c101, tx);
            let c11 = lerp(c011, c111, tx);
            let c0 = lerp(c00, c10, ty);
            let c1 = lerp(c01, c11, ty);
            *slot = lerp(c0, c1, tz);
        }
    }
}

pub fn voxel_count(dims: [usize; 3], channels: usize) -> Result<usize> {
    if dims.contains(&0) || channels == 0 {
        return Err(TvolError::InvalidShape {
            dims,
            channels,
            data_len: 0,
        });
    }
    dims[0]
        .checked_mul(dims[1])
        .and_then(|v| v.checked_mul(dims[2]))
        .and_then(|v| v.checked_mul(channels))
        .ok_or(TvolError::InvalidShape {
            dims,
            channels,
            data_len: 0,
        })
}

/// Clamp a continuous grid coordinate and return the two neighboring indices plus the fraction.
#[inline]
pub fn axis_lerp(g: f32, n: usize) -> (usize, usize, f32) {
    if n <= 1 {
        return (0, 0, 0.0);
    }
    let max = (n - 1) as f32;
    let g = g.clamp(0.0, max);
    let i0 = g.floor() as usize;
    let i1 = (i0 + 1).min(n - 1);
    let t = g - i0 as f32;
    (i0, i1, t)
}

#[inline]
pub fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

/// Convert a world-space position into continuous grid coordinates using an axis-aligned domain.
pub fn world_to_grid(
    pos: [f32; 3],
    domain_min: [f32; 3],
    domain_max: [f32; 3],
    dims: [usize; 3],
) -> [f32; 3] {
    let mut g = [0.0; 3];
    for i in 0..3 {
        let span = (domain_max[i] - domain_min[i]).max(1e-20);
        let u = ((pos[i] - domain_min[i]) / span).clamp(0.0, 1.0);
        let n = dims[i].max(1) as f32;
        g[i] = u * (n - 1.0);
    }
    g
}

/// Dense 4D multi-channel volume `(x, y, z, t)` for animated volumetric assets.
///
/// Layout matches [`DenseVolume`] with a time axis inserted before channels:
/// `index = x + nx * (y + ny * (z + nz * (t + nt * c)))`.
#[derive(Clone, Debug)]
pub struct DenseVolume4 {
    pub dims: [usize; 4],
    pub channels: usize,
    pub data: Vec<f32>,
}

impl DenseVolume4 {
    pub fn new(dims: [usize; 4], channels: usize, data: Vec<f32>) -> Result<Self> {
        let expected = voxel_count4(dims, channels)?;
        if data.len() != expected {
            return Err(TvolError::InvalidShape4 {
                dims,
                channels,
                data_len: data.len(),
            });
        }
        Ok(Self {
            dims,
            channels,
            data,
        })
    }

    pub fn zeros(dims: [usize; 4], channels: usize) -> Result<Self> {
        let n = voxel_count4(dims, channels)?;
        Ok(Self {
            dims,
            channels,
            data: vec![0.0; n],
        })
    }

    pub fn from_fn(
        dims: [usize; 4],
        channels: usize,
        mut f: impl FnMut(usize, usize, usize, usize, usize) -> f32,
    ) -> Result<Self> {
        let mut vol = Self::zeros(dims, channels)?;
        let [nx, ny, nz, nt] = dims;
        for c in 0..channels {
            for t in 0..nt {
                for z in 0..nz {
                    for y in 0..ny {
                        for x in 0..nx {
                            let i = vol.index(x, y, z, t, c);
                            vol.data[i] = f(x, y, z, t, c);
                        }
                    }
                }
            }
        }
        Ok(vol)
    }

    #[inline]
    pub fn index(&self, x: usize, y: usize, z: usize, t: usize, c: usize) -> usize {
        let [nx, ny, nz, nt] = self.dims;
        x + nx * (y + ny * (z + nz * (t + nt * c)))
    }

    #[inline]
    pub fn get(&self, x: usize, y: usize, z: usize, t: usize, c: usize) -> f32 {
        self.data[self.index(x, y, z, t, c)]
    }

    pub fn nx(&self) -> usize {
        self.dims[0]
    }
    pub fn ny(&self) -> usize {
        self.dims[1]
    }
    pub fn nz(&self) -> usize {
        self.dims[2]
    }
    pub fn nt(&self) -> usize {
        self.dims[3]
    }

    pub fn voxel_count(&self) -> usize {
        self.data.len()
    }

    pub fn dense_bytes_f32(&self) -> usize {
        self.data.len() * 4
    }

    pub fn dense_bytes_f16(&self) -> usize {
        self.data.len() * 2
    }

    /// Quadrilinear sample in grid coordinates `(x, y, z, t)`.
    pub fn sample_quadlinear(&self, gx: f32, gy: f32, gz: f32, gt: f32, out: &mut [f32]) {
        debug_assert_eq!(out.len(), self.channels);
        let (x0, x1, tx) = axis_lerp(gx, self.nx());
        let (y0, y1, ty) = axis_lerp(gy, self.ny());
        let (z0, z1, tz) = axis_lerp(gz, self.nz());
        let (t0, t1, tt) = axis_lerp(gt, self.nt());

        for (c, slot) in out.iter_mut().enumerate() {
            let mut plane = [0.0f32; 2];
            for (i, ti) in [t0, t1].into_iter().enumerate() {
                let c000 = self.get(x0, y0, z0, ti, c);
                let c100 = self.get(x1, y0, z0, ti, c);
                let c010 = self.get(x0, y1, z0, ti, c);
                let c110 = self.get(x1, y1, z0, ti, c);
                let c001 = self.get(x0, y0, z1, ti, c);
                let c101 = self.get(x1, y0, z1, ti, c);
                let c011 = self.get(x0, y1, z1, ti, c);
                let c111 = self.get(x1, y1, z1, ti, c);
                let c00 = lerp(c000, c100, tx);
                let c10 = lerp(c010, c110, tx);
                let c01 = lerp(c001, c101, tx);
                let c11 = lerp(c011, c111, tx);
                let c0 = lerp(c00, c10, ty);
                let c1 = lerp(c01, c11, ty);
                plane[i] = lerp(c0, c1, tz);
            }
            *slot = lerp(plane[0], plane[1], tt);
        }
    }
}

pub fn voxel_count4(dims: [usize; 4], channels: usize) -> Result<usize> {
    if dims.contains(&0) || channels == 0 {
        return Err(TvolError::InvalidShape4 {
            dims,
            channels,
            data_len: 0,
        });
    }
    dims[0]
        .checked_mul(dims[1])
        .and_then(|v| v.checked_mul(dims[2]))
        .and_then(|v| v.checked_mul(dims[3]))
        .and_then(|v| v.checked_mul(channels))
        .ok_or(TvolError::InvalidShape4 {
            dims,
            channels,
            data_len: 0,
        })
}
