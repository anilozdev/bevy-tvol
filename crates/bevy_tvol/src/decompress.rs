//! Shared CPU-side description of the separable GPU decompression passes.
//!
//! The WGSL implementation lives in `shaders/tvol_decompress.wgsl`; this module
//! mirrors its uniform header, pass list and workgroup counts so the Bevy
//! render plugin and the headless `bench_gpu` example dispatch the exact same
//! shader.

use bevy::render::render_resource::ShaderType;
use bytemuck::{Pod, Zeroable};
use tvol_core::CompressedVolume;

use crate::gpu::GpuTvolHeader;

/// Source of the separable decompression compute shader.
pub const TVOL_DECOMPRESS_WGSL: &str = include_str!("../shaders/tvol_decompress.wgsl");

/// Integer uniform layout of `DecompressHeader` in the WGSL shader.
///
/// `method`, `dtype`, ... match [`GpuTvolHeader`]; `t0`, `t1`, `ft` and
/// `channel` select the frame and channel to decompress.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable, ShaderType)]
pub struct GpuDecompressHeader {
    pub method: u32,
    pub dtype: u32,
    pub channels: u32,
    pub nx: u32,
    pub ny: u32,
    pub nz: u32,
    pub r0: u32,
    pub r1: u32,
    pub r2: u32,
    pub r3: u32,
    pub nt: u32,
    pub channel: u32,
    pub t0: u32,
    pub t1: u32,
    pub ft: f32,
    pub pad: u32,
}

impl GpuDecompressHeader {
    /// Build the decompression header for `time01` in `[0, 1]` (clamped).
    pub fn new(header: &GpuTvolHeader, time01: f32, channel: u32) -> Self {
        let frames = header.nt.max(1);
        let t = time01.clamp(0.0, 1.0) * (frames - 1) as f32;
        let t0 = t.floor() as u32;
        let t1 = (t0 + 1).min(frames - 1);
        let ft = t - t0 as f32;
        Self {
            method: header.method,
            dtype: header.dtype,
            channels: header.channels,
            nx: header.nx,
            ny: header.ny,
            nz: header.nz,
            r0: header.r0,
            r1: header.r1,
            r2: header.r2,
            r3: header.r3,
            nt: header.nt,
            channel,
            t0,
            t1,
            ft,
            pad: 0,
        }
    }

    pub fn is_tensor_train(&self) -> bool {
        self.method == 2
    }

    pub fn is_4d(&self) -> bool {
        self.nt > 1
    }

    /// Whether `stage_y` runs (Tucker only; TT contracts the last core in
    /// `write_out`).
    pub fn uses_stage_y(&self) -> bool {
        !self.is_tensor_train()
    }

    fn wg(count: u32) -> u32 {
        count.div_ceil(64)
    }

    pub fn prepare_workgroups(&self) -> u32 {
        if self.is_tensor_train() {
            Self::wg(self.r1 * self.nz)
        } else {
            Self::wg(self.r0 * self.r1 * self.r2)
        }
    }

    pub fn stage_z_workgroups(&self) -> u32 {
        if self.is_tensor_train() {
            Self::wg(self.r0 * self.ny * self.nz)
        } else {
            Self::wg(self.r0 * self.r1 * self.nz)
        }
    }

    pub fn stage_y_workgroups(&self) -> u32 {
        Self::wg(self.r0 * self.ny * self.nz)
    }

    pub fn write_out_workgroups(&self) -> u32 {
        Self::wg(self.nx * self.ny * self.nz)
    }

    /// Sizes (in `f32` elements) of the three intermediate storage buffers:
    /// `[prepare, stage1, stage2]`. Matches `tvol_core::DecompressLayout`.
    pub fn stage_sizes(&self) -> [usize; 3] {
        let (nx, ny, nz) = (self.nx as usize, self.ny as usize, self.nz as usize);
        if self.is_tensor_train() {
            let (r1, r2) = (self.r0 as usize, self.r1 as usize);
            [r2 * nz, r1 * ny * nz, nx * ny * nz]
        } else {
            let (r0, r1, r2) = (self.r0 as usize, self.r1 as usize, self.r2 as usize);
            [r0 * r1 * r2, r0 * r1 * nz, r0 * ny * nz]
        }
    }
}

/// One dispatchable pass of the separable decompressor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TvolDecompressPass {
    Prepare,
    StageZ,
    StageY,
    WriteOut,
}

impl TvolDecompressPass {
    /// WGSL entry point name.
    pub fn entry_point(self) -> &'static str {
        match self {
            Self::Prepare => "prepare",
            Self::StageZ => "stage_z",
            Self::StageY => "stage_y",
            Self::WriteOut => "write_out",
        }
    }

    /// Workgroup count along x for this pass.
    pub fn workgroups(self, header: &GpuDecompressHeader) -> u32 {
        match self {
            Self::Prepare => header.prepare_workgroups(),
            Self::StageZ => header.stage_z_workgroups(),
            Self::StageY => header.stage_y_workgroups(),
            Self::WriteOut => header.write_out_workgroups(),
        }
    }
}

/// Ordered passes for a volume: TT skips `stage_y`.
pub fn passes_for(volume: &CompressedVolume) -> &'static [TvolDecompressPass] {
    match volume {
        CompressedVolume::Tucker(_) | CompressedVolume::Tucker4(_) => passes_for_method(false),
        CompressedVolume::TensorTrain(_) | CompressedVolume::TensorTrain4(_) => {
            passes_for_method(true)
        }
    }
}

/// Ordered passes by compression method: TT skips `stage_y`.
pub fn passes_for_method(is_tensor_train: bool) -> &'static [TvolDecompressPass] {
    const TUCKER: [TvolDecompressPass; 4] = [
        TvolDecompressPass::Prepare,
        TvolDecompressPass::StageZ,
        TvolDecompressPass::StageY,
        TvolDecompressPass::WriteOut,
    ];
    const TT: [TvolDecompressPass; 3] = [
        TvolDecompressPass::Prepare,
        TvolDecompressPass::StageZ,
        TvolDecompressPass::WriteOut,
    ];
    if is_tensor_train {
        &TT
    } else {
        &TUCKER
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn header_matches_wgsl_size() {
        // 16 words: 4 vec4-ish rows of 4 u32/f32.
        assert_eq!(std::mem::size_of::<GpuDecompressHeader>(), 64);
    }

    #[test]
    fn time_is_split_into_two_slices() {
        let mut header = GpuTvolHeader::zeroed();
        header.nt = 5;
        let h = GpuDecompressHeader::new(&header, 0.5, 0);
        // t = 0.5 * 4 = 2.0
        assert_eq!((h.t0, h.t1), (2, 3));
        assert_eq!(h.ft, 0.0);
        let h = GpuDecompressHeader::new(&header, 0.3, 0);
        // t = 1.2
        assert_eq!((h.t0, h.t1), (1, 2));
        assert!((h.ft - 0.2).abs() < 1e-6);
    }
}
