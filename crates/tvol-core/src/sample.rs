use crate::dense::{axis_lerp, lerp, world_to_grid, DenseVolume, DenseVolume4};
use crate::tt::{TtVolume, TtVolume4};
use crate::tucker::{TuckerVolume, TuckerVolume4};

/// Anything that can evaluate voxels with temporal interpolation.
///
/// Implemented by both static 3D volumes (`t0 = t1 = 0`) and animated 4D
/// volumes. Sampling is built on top of this trait so concrete types and the
/// [`CompressedVolume`] enum share one code path without cloning.
pub trait VoxelSource {
    fn dims(&self) -> [usize; 3];
    fn frames(&self) -> usize;
    fn channels(&self) -> usize;
    #[allow(clippy::too_many_arguments)]
    fn voxel_lerp_t(
        &self,
        x: usize,
        y: usize,
        z: usize,
        t0: usize,
        t1: usize,
        tt: f32,
        out: &mut [f32],
    );
}

#[allow(clippy::too_many_arguments)]
fn sample_quadlinear_source<S: VoxelSource + ?Sized>(
    source: &S,
    gx: f32,
    gy: f32,
    gz: f32,
    gt: f32,
    out: &mut [f32],
) {
    let dims = source.dims();
    let channels = source.channels();
    debug_assert_eq!(out.len(), channels);
    let (x0, x1, tx) = axis_lerp(gx, dims[0]);
    let (y0, y1, ty) = axis_lerp(gy, dims[1]);
    let (z0, z1, tz) = axis_lerp(gz, dims[2]);
    let (t0, t1, tt) = axis_lerp(gt, source.frames());

    let mut corners = vec![0.0f32; 8 * channels];
    let coords = [
        (x0, y0, z0),
        (x1, y0, z0),
        (x0, y1, z0),
        (x1, y1, z0),
        (x0, y0, z1),
        (x1, y0, z1),
        (x0, y1, z1),
        (x1, y1, z1),
    ];
    for (i, &(x, y, z)) in coords.iter().enumerate() {
        source.voxel_lerp_t(
            x,
            y,
            z,
            t0,
            t1,
            tt,
            &mut corners[i * channels..(i + 1) * channels],
        );
    }

    for c in 0..channels {
        let c000 = corners[c];
        let c100 = corners[channels + c];
        let c010 = corners[2 * channels + c];
        let c110 = corners[3 * channels + c];
        let c001 = corners[4 * channels + c];
        let c101 = corners[5 * channels + c];
        let c011 = corners[6 * channels + c];
        let c111 = corners[7 * channels + c];
        let c00 = lerp(c000, c100, tx);
        let c10 = lerp(c010, c110, tx);
        let c01 = lerp(c001, c101, tx);
        let c11 = lerp(c011, c111, tx);
        let c0 = lerp(c00, c10, ty);
        let c1 = lerp(c01, c11, ty);
        out[c] = lerp(c0, c1, tz);
    }
}

/// Compressed volume that can be sampled without dense reconstruction.
///
/// 3D variants are static volumes; 4D variants carry an extra time axis and
/// support continuous temporal interpolation.
#[derive(Clone, Debug)]
pub enum CompressedVolume {
    Tucker(TuckerVolume),
    TensorTrain(TtVolume),
    Tucker4(TuckerVolume4),
    TensorTrain4(TtVolume4),
}

impl CompressedVolume {
    pub fn dims(&self) -> [usize; 3] {
        match self {
            Self::Tucker(v) => v.dims,
            Self::TensorTrain(v) => v.dims,
            Self::Tucker4(v) => [v.dims[0], v.dims[1], v.dims[2]],
            Self::TensorTrain4(v) => [v.dims[0], v.dims[1], v.dims[2]],
        }
    }

    /// Number of time slices (1 for static 3D volumes).
    pub fn frames(&self) -> usize {
        match self {
            Self::Tucker(_) | Self::TensorTrain(_) => 1,
            Self::Tucker4(v) => v.dims[3],
            Self::TensorTrain4(v) => v.dims[3],
        }
    }

    pub fn is_4d(&self) -> bool {
        matches!(self, Self::Tucker4(_) | Self::TensorTrain4(_))
    }

    pub fn channels(&self) -> usize {
        match self {
            Self::Tucker(v) => v.channels,
            Self::TensorTrain(v) => v.channels,
            Self::Tucker4(v) => v.channels,
            Self::TensorTrain4(v) => v.channels,
        }
    }

    pub fn compressed_param_count(&self) -> usize {
        match self {
            Self::Tucker(v) => v.compressed_param_count(),
            Self::TensorTrain(v) => v.compressed_param_count(),
            Self::Tucker4(v) => v.compressed_param_count(),
            Self::TensorTrain4(v) => v.compressed_param_count(),
        }
    }

    /// Borrow the volume as a [`VoxelSource`].
    pub fn as_voxel_source(&self) -> &dyn VoxelSource {
        match self {
            Self::Tucker(v) => v,
            Self::TensorTrain(v) => v,
            Self::Tucker4(v) => v,
            Self::TensorTrain4(v) => v,
        }
    }

    /// Reconstruct a voxel at time slice 0 (3D semantics).
    pub fn reconstruct_voxel(&self, x: usize, y: usize, z: usize, out: &mut [f32]) {
        self.reconstruct_voxel_at(x, y, z, 0, out);
    }

    /// Reconstruct a voxel at an integer time slice (ignored for 3D volumes).
    pub fn reconstruct_voxel_at(&self, x: usize, y: usize, z: usize, t: usize, out: &mut [f32]) {
        match self {
            Self::Tucker(v) => v.reconstruct_voxel(x, y, z, out),
            Self::TensorTrain(v) => v.reconstruct_voxel(x, y, z, out),
            Self::Tucker4(v) => v.reconstruct_voxel(x, y, z, t.min(v.dims[3] - 1), out),
            Self::TensorTrain4(v) => v.reconstruct_voxel(x, y, z, t.min(v.dims[3] - 1), out),
        }
    }

    pub fn reconstruct_dense(&self) -> DenseVolume {
        match self {
            Self::Tucker(v) => v.reconstruct_dense(),
            Self::TensorTrain(v) => v.reconstruct_dense(),
            Self::Tucker4(v) => first_frame(&v.reconstruct_dense()),
            Self::TensorTrain4(v) => first_frame(&v.reconstruct_dense()),
        }
    }

    /// Full dense reconstruction for 4D volumes (`None` for static 3D volumes).
    pub fn reconstruct_dense4(&self) -> Option<DenseVolume4> {
        match self {
            Self::Tucker4(v) => Some(v.reconstruct_dense()),
            Self::TensorTrain4(v) => Some(v.reconstruct_dense()),
            _ => None,
        }
    }

    /// Trilinear interpolation of reconstructed corners in continuous grid coordinates.
    pub fn sample_trilinear(&self, gx: f32, gy: f32, gz: f32, out: &mut [f32]) {
        sample_quadlinear_source(self.as_voxel_source(), gx, gy, gz, 0.0, out);
    }

    /// Quadrilinear interpolation for 4D volumes; `gt` is ignored for 3D volumes.
    pub fn sample_quadlinear(&self, gx: f32, gy: f32, gz: f32, gt: f32, out: &mut [f32]) {
        sample_quadlinear_source(self.as_voxel_source(), gx, gy, gz, gt, out);
    }

    /// Sample in world space using the supplied axis-aligned domain.
    pub fn sample_world(
        &self,
        pos: [f32; 3],
        domain_min: [f32; 3],
        domain_max: [f32; 3],
        out: &mut [f32],
    ) {
        let g = world_to_grid(pos, domain_min, domain_max, self.dims());
        self.sample_trilinear(g[0], g[1], g[2], out);
    }

    /// Sample a 4D volume in world space at normalized time `time01` in `[0, 1]`.
    pub fn sample_world_time(
        &self,
        pos: [f32; 3],
        time01: f32,
        domain_min: [f32; 3],
        domain_max: [f32; 3],
        out: &mut [f32],
    ) {
        let g = world_to_grid(pos, domain_min, domain_max, self.dims());
        let frames = self.frames();
        let gt = if frames <= 1 {
            0.0
        } else {
            time01.clamp(0.0, 1.0) * (frames - 1) as f32
        };
        self.sample_quadlinear(g[0], g[1], g[2], gt, out);
    }
}

fn first_frame(dense: &DenseVolume4) -> DenseVolume {
    let [nx, ny, nz, _] = dense.dims;
    let mut frame = DenseVolume::zeros([nx, ny, nz], dense.channels).expect("valid frame dims");
    for c in 0..dense.channels {
        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    let i = frame.index(x, y, z, c);
                    frame.data[i] = dense.get(x, y, z, 0, c);
                }
            }
        }
    }
    frame
}

impl VoxelSource for TuckerVolume {
    fn dims(&self) -> [usize; 3] {
        self.dims
    }
    fn frames(&self) -> usize {
        1
    }
    fn channels(&self) -> usize {
        self.channels
    }
    fn voxel_lerp_t(
        &self,
        x: usize,
        y: usize,
        z: usize,
        _t0: usize,
        _t1: usize,
        _tt: f32,
        out: &mut [f32],
    ) {
        self.reconstruct_voxel(x, y, z, out);
    }
}

impl VoxelSource for TtVolume {
    fn dims(&self) -> [usize; 3] {
        self.dims
    }
    fn frames(&self) -> usize {
        1
    }
    fn channels(&self) -> usize {
        self.channels
    }
    fn voxel_lerp_t(
        &self,
        x: usize,
        y: usize,
        z: usize,
        _t0: usize,
        _t1: usize,
        _tt: f32,
        out: &mut [f32],
    ) {
        self.reconstruct_voxel(x, y, z, out);
    }
}

impl VoxelSource for TuckerVolume4 {
    fn dims(&self) -> [usize; 3] {
        [self.dims[0], self.dims[1], self.dims[2]]
    }
    fn frames(&self) -> usize {
        self.dims[3]
    }
    fn channels(&self) -> usize {
        self.channels
    }
    fn voxel_lerp_t(
        &self,
        x: usize,
        y: usize,
        z: usize,
        t0: usize,
        t1: usize,
        tt: f32,
        out: &mut [f32],
    ) {
        self.reconstruct_voxel_lerp_t(x, y, z, t0, t1, tt, out);
    }
}

impl VoxelSource for TtVolume4 {
    fn dims(&self) -> [usize; 3] {
        [self.dims[0], self.dims[1], self.dims[2]]
    }
    fn frames(&self) -> usize {
        self.dims[3]
    }
    fn channels(&self) -> usize {
        self.channels
    }
    fn voxel_lerp_t(
        &self,
        x: usize,
        y: usize,
        z: usize,
        t0: usize,
        t1: usize,
        tt: f32,
        out: &mut [f32],
    ) {
        self.reconstruct_voxel_lerp_t(x, y, z, t0, t1, tt, out);
    }
}

impl TuckerVolume {
    pub fn sample_trilinear(&self, gx: f32, gy: f32, gz: f32, out: &mut [f32]) {
        sample_quadlinear_source(self, gx, gy, gz, 0.0, out);
    }
}

impl TtVolume {
    pub fn sample_trilinear(&self, gx: f32, gy: f32, gz: f32, out: &mut [f32]) {
        sample_quadlinear_source(self, gx, gy, gz, 0.0, out);
    }
}

impl TuckerVolume4 {
    /// Reconstruct a voxel with the temporal factor row interpolated between
    /// slices `t0` and `t1`. Mathematically identical to interpolating the two
    /// reconstructed voxels because reconstruction is linear in `Ut`.
    #[allow(clippy::too_many_arguments)]
    pub fn reconstruct_voxel_lerp_t(
        &self,
        x: usize,
        y: usize,
        z: usize,
        t0: usize,
        t1: usize,
        tt: f32,
        out: &mut [f32],
    ) {
        let [r1, r2, r3, r4] = self.ranks;
        for (c, slot) in out.iter_mut().enumerate() {
            let mut acc = 0.0;
            for e in 0..r4 {
                let ut = lerp(self.ut[t0 * r4 + e], self.ut[t1 * r4 + e], tt);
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

    pub fn sample_quadlinear(&self, gx: f32, gy: f32, gz: f32, gt: f32, out: &mut [f32]) {
        sample_quadlinear_source(self, gx, gy, gz, gt, out);
    }
}

impl TtVolume4 {
    /// Reconstruct a voxel with the `g4` time slices interpolated. Because the
    /// last core is the only time-dependent factor, this equals interpolating
    /// the reconstructed voxels.
    #[allow(clippy::too_many_arguments)]
    pub fn reconstruct_voxel_lerp_t(
        &self,
        x: usize,
        y: usize,
        z: usize,
        t0: usize,
        t1: usize,
        tt: f32,
        out: &mut [f32],
    ) {
        let [r1, r2, r3] = self.ranks;
        let [_, ny, nz, nt] = self.dims;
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
                let ga = self.g4[d + r3 * (t0 + nt * c)];
                let gb = self.g4[d + r3 * (t1 + nt * c)];
                acc += v * lerp(ga, gb, tt);
            }
            *slot = acc;
        }
    }

    pub fn sample_quadlinear(&self, gx: f32, gy: f32, gz: f32, gt: f32, out: &mut [f32]) {
        sample_quadlinear_source(self, gx, gy, gz, gt, out);
    }
}
