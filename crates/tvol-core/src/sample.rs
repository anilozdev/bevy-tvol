use crate::dense::{axis_lerp, lerp, world_to_grid};
use crate::tt::TtVolume;
use crate::tucker::TuckerVolume;

/// Compressed volume that can be sampled without dense reconstruction.
#[derive(Clone, Debug)]
pub enum CompressedVolume {
    Tucker(TuckerVolume),
    TensorTrain(TtVolume),
}

impl CompressedVolume {
    pub fn dims(&self) -> [usize; 3] {
        match self {
            Self::Tucker(v) => v.dims,
            Self::TensorTrain(v) => v.dims,
        }
    }

    pub fn channels(&self) -> usize {
        match self {
            Self::Tucker(v) => v.channels,
            Self::TensorTrain(v) => v.channels,
        }
    }

    pub fn compressed_param_count(&self) -> usize {
        match self {
            Self::Tucker(v) => v.compressed_param_count(),
            Self::TensorTrain(v) => v.compressed_param_count(),
        }
    }

    pub fn reconstruct_voxel(&self, x: usize, y: usize, z: usize, out: &mut [f32]) {
        match self {
            Self::Tucker(v) => v.reconstruct_voxel(x, y, z, out),
            Self::TensorTrain(v) => v.reconstruct_voxel(x, y, z, out),
        }
    }

    pub fn reconstruct_dense(&self) -> crate::dense::DenseVolume {
        match self {
            Self::Tucker(v) => v.reconstruct_dense(),
            Self::TensorTrain(v) => v.reconstruct_dense(),
        }
    }

    /// Trilinear interpolation of reconstructed corners in continuous grid coordinates.
    pub fn sample_trilinear(&self, gx: f32, gy: f32, gz: f32, out: &mut [f32]) {
        let dims = self.dims();
        let channels = self.channels();
        debug_assert_eq!(out.len(), channels);
        let (x0, x1, tx) = axis_lerp(gx, dims[0]);
        let (y0, y1, ty) = axis_lerp(gy, dims[1]);
        let (z0, z1, tz) = axis_lerp(gz, dims[2]);

        let mut c000 = vec![0.0; channels];
        let mut c100 = vec![0.0; channels];
        let mut c010 = vec![0.0; channels];
        let mut c110 = vec![0.0; channels];
        let mut c001 = vec![0.0; channels];
        let mut c101 = vec![0.0; channels];
        let mut c011 = vec![0.0; channels];
        let mut c111 = vec![0.0; channels];
        self.reconstruct_voxel(x0, y0, z0, &mut c000);
        self.reconstruct_voxel(x1, y0, z0, &mut c100);
        self.reconstruct_voxel(x0, y1, z0, &mut c010);
        self.reconstruct_voxel(x1, y1, z0, &mut c110);
        self.reconstruct_voxel(x0, y0, z1, &mut c001);
        self.reconstruct_voxel(x1, y0, z1, &mut c101);
        self.reconstruct_voxel(x0, y1, z1, &mut c011);
        self.reconstruct_voxel(x1, y1, z1, &mut c111);

        for c in 0..channels {
            let c00 = lerp(c000[c], c100[c], tx);
            let c10 = lerp(c010[c], c110[c], tx);
            let c01 = lerp(c001[c], c101[c], tx);
            let c11 = lerp(c011[c], c111[c], tx);
            let c0 = lerp(c00, c10, ty);
            let c1 = lerp(c01, c11, ty);
            out[c] = lerp(c0, c1, tz);
        }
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
}

impl TuckerVolume {
    pub fn sample_trilinear(&self, gx: f32, gy: f32, gz: f32, out: &mut [f32]) {
        CompressedVolume::Tucker(self.clone()).sample_trilinear(gx, gy, gz, out);
    }
}

impl TtVolume {
    pub fn sample_trilinear(&self, gx: f32, gy: f32, gz: f32, out: &mut [f32]) {
        CompressedVolume::TensorTrain(self.clone()).sample_trilinear(gx, gy, gz, out);
    }
}
