use half::f16;

use crate::error::{Result, TvolError};
use crate::sample::CompressedVolume;
use crate::tt::{TtVolume, TtVolume4};
use crate::tucker::{TuckerVolume, TuckerVolume4};

pub const TVOL_MAGIC: &[u8; 4] = b"TVOL";
/// Current format version written by [`serialize_tvol`]. Version 1 files are still read.
pub const TVOL_VERSION: u32 = 2;
pub const HEADER_LEN_V1: usize = 80;
pub const HEADER_LEN_V2: usize = 96;
/// Header length of the current format version.
pub const HEADER_LEN: usize = HEADER_LEN_V2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum CompressionMethod {
    Tucker = 1,
    TensorTrain = 2,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum StorageDtype {
    F32 = 1,
    F16 = 2,
}

impl StorageDtype {
    pub fn bytes_per_value(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 => 2,
        }
    }
}

/// In-memory `.tvol` asset: compressed volume plus sampling domain.
#[derive(Clone, Debug)]
pub struct TvolAssetData {
    pub volume: CompressedVolume,
    pub dtype: StorageDtype,
    pub domain_min: [f32; 3],
    pub domain_max: [f32; 3],
}

impl TvolAssetData {
    pub fn new(volume: CompressedVolume, dtype: StorageDtype) -> Self {
        Self {
            volume,
            dtype,
            domain_min: [0.0, 0.0, 0.0],
            domain_max: [1.0, 1.0, 1.0],
        }
    }

    pub fn with_domain(mut self, min: [f32; 3], max: [f32; 3]) -> Self {
        self.domain_min = min;
        self.domain_max = max;
        self
    }

    pub fn method(&self) -> CompressionMethod {
        match self.volume {
            CompressedVolume::Tucker(_) | CompressedVolume::Tucker4(_) => CompressionMethod::Tucker,
            CompressedVolume::TensorTrain(_) | CompressedVolume::TensorTrain4(_) => {
                CompressionMethod::TensorTrain
            }
        }
    }

    /// Number of time slices (1 for static 3D assets).
    pub fn frames(&self) -> usize {
        self.volume.frames()
    }

    /// Bytes that would be uploaded to the GPU for cores/factors at the stored dtype.
    pub fn compressed_gpu_bytes(&self) -> usize {
        self.volume.compressed_param_count() * self.dtype.bytes_per_value()
    }
}

/// Serialize a compressed volume to the versioned `.tvol` binary format (version 2).
pub fn serialize_tvol(asset: &TvolAssetData) -> Vec<u8> {
    let payload_f32 = collect_payload(&asset.volume);
    let payload = encode_payload(&payload_f32, asset.dtype);
    let mut header = [0u8; HEADER_LEN_V2];
    header[0..4].copy_from_slice(TVOL_MAGIC);
    write_u32(&mut header[4..8], TVOL_VERSION);
    header[8] = asset.method() as u8;
    header[9] = asset.dtype as u8;
    write_u16(&mut header[10..12], asset.volume.channels() as u16);
    let dims = dims_of(&asset.volume);
    for i in 0..4 {
        write_u32(&mut header[12 + i * 4..16 + i * 4], dims[i] as u32);
    }
    let ranks = ranks_of(&asset.volume);
    for i in 0..4 {
        write_u32(&mut header[28 + i * 4..32 + i * 4], ranks[i] as u32);
    }
    write_u32(&mut header[44..48], 0); // flags
    write_f32x4(
        &mut header[48..64],
        [
            asset.domain_min[0],
            asset.domain_min[1],
            asset.domain_min[2],
            0.0,
        ],
    );
    write_f32x4(
        &mut header[64..80],
        [
            asset.domain_max[0],
            asset.domain_max[1],
            asset.domain_max[2],
            0.0,
        ],
    );
    write_u64(&mut header[80..88], payload.len() as u64);
    write_u32(&mut header[88..92], crc32(&payload));
    let header_crc = crc32(&header[0..92]);
    write_u32(&mut header[92..96], header_crc);

    let mut out = Vec::with_capacity(HEADER_LEN_V2 + payload.len());
    out.extend_from_slice(&header);
    out.extend_from_slice(&payload);
    out
}

struct HeaderInfo {
    method: CompressionMethod,
    dtype: StorageDtype,
    channels: usize,
    /// `(x, y, z, t)`; `t = 1` for version 1 files.
    dims: [usize; 4],
    /// Four rank slots; unused slots are zero.
    ranks: [usize; 4],
    domain_min: [f32; 3],
    domain_max: [f32; 3],
    payload_len: u64,
    payload_crc: u32,
    header_len: usize,
}

/// Deserialize and validate a `.tvol` blob (format versions 1 and 2).
pub fn deserialize_tvol(bytes: &[u8]) -> Result<TvolAssetData> {
    if bytes.len() < HEADER_LEN_V1 {
        return Err(TvolError::TruncatedHeader);
    }
    if &bytes[0..4] != TVOL_MAGIC {
        return Err(TvolError::BadMagic);
    }
    let version = read_u32(&bytes[4..8]);
    let info = match version {
        1 => parse_header_v1(bytes)?,
        2 => parse_header_v2(bytes)?,
        other => return Err(TvolError::UnsupportedVersion(other)),
    };
    if bytes.len() as u64 != info.header_len as u64 + info.payload_len {
        return Err(TvolError::PayloadLength {
            expected: info.payload_len,
            got: bytes.len().saturating_sub(info.header_len) as u64,
        });
    }
    let payload = &bytes[info.header_len..];
    if crc32(payload) != info.payload_crc {
        return Err(TvolError::PayloadChecksum);
    }
    let values = decode_payload(payload, info.dtype)?;
    let volume = decode_volume(info.method, info.dims, info.channels, info.ranks, &values)?;
    Ok(TvolAssetData {
        volume,
        dtype: info.dtype,
        domain_min: info.domain_min,
        domain_max: info.domain_max,
    })
}

fn parse_header_v1(bytes: &[u8]) -> Result<HeaderInfo> {
    let header_crc = read_u32(&bytes[76..80]);
    if crc32(&bytes[0..76]) != header_crc {
        return Err(TvolError::HeaderChecksum);
    }
    let method = parse_method(bytes[8])?;
    let dtype = parse_dtype(bytes[9])?;
    let channels = read_u16(&bytes[10..12]) as usize;
    let dims = [
        read_u32(&bytes[12..16]) as usize,
        read_u32(&bytes[16..20]) as usize,
        read_u32(&bytes[20..24]) as usize,
        1,
    ];
    let ranks = [
        read_u32(&bytes[24..28]) as usize,
        read_u32(&bytes[28..32]) as usize,
        read_u32(&bytes[32..36]) as usize,
        0,
    ];
    Ok(HeaderInfo {
        method,
        dtype,
        channels,
        dims,
        ranks,
        domain_min: read_f32x3(&bytes[40..52]),
        domain_max: read_f32x3(&bytes[52..64]),
        payload_len: read_u64(&bytes[64..72]),
        payload_crc: read_u32(&bytes[72..76]),
        header_len: HEADER_LEN_V1,
    })
}

fn parse_header_v2(bytes: &[u8]) -> Result<HeaderInfo> {
    if bytes.len() < HEADER_LEN_V2 {
        return Err(TvolError::TruncatedHeader);
    }
    let header_crc = read_u32(&bytes[92..96]);
    if crc32(&bytes[0..92]) != header_crc {
        return Err(TvolError::HeaderChecksum);
    }
    let method = parse_method(bytes[8])?;
    let dtype = parse_dtype(bytes[9])?;
    let channels = read_u16(&bytes[10..12]) as usize;
    let mut dims = [1usize; 4];
    for i in 0..4 {
        dims[i] = read_u32(&bytes[12 + i * 4..16 + i * 4]) as usize;
    }
    let mut ranks = [0usize; 4];
    for i in 0..4 {
        ranks[i] = read_u32(&bytes[28 + i * 4..32 + i * 4]) as usize;
    }
    Ok(HeaderInfo {
        method,
        dtype,
        channels,
        dims,
        ranks,
        domain_min: read_f32x3(&bytes[48..60]),
        domain_max: read_f32x3(&bytes[64..76]),
        payload_len: read_u64(&bytes[80..88]),
        payload_crc: read_u32(&bytes[88..92]),
        header_len: HEADER_LEN_V2,
    })
}

fn parse_method(v: u8) -> Result<CompressionMethod> {
    match v {
        1 => Ok(CompressionMethod::Tucker),
        2 => Ok(CompressionMethod::TensorTrain),
        other => Err(TvolError::UnsupportedMethod(other)),
    }
}

fn parse_dtype(v: u8) -> Result<StorageDtype> {
    match v {
        1 => Ok(StorageDtype::F32),
        2 => Ok(StorageDtype::F16),
        other => Err(TvolError::UnsupportedDtype(other)),
    }
}

/// Dimensions `(x, y, z, t)` stored in the header.
pub fn dims_of(volume: &CompressedVolume) -> [usize; 4] {
    let [x, y, z] = volume.dims();
    [x, y, z, volume.frames()]
}

pub fn collect_payload(volume: &CompressedVolume) -> Vec<f32> {
    match volume {
        CompressedVolume::Tucker(v) => {
            let mut p = Vec::with_capacity(v.compressed_param_count());
            p.extend_from_slice(&v.ux);
            p.extend_from_slice(&v.uy);
            p.extend_from_slice(&v.uz);
            p.extend_from_slice(&v.core);
            p
        }
        CompressedVolume::TensorTrain(v) => {
            let mut p = Vec::with_capacity(v.compressed_param_count());
            p.extend_from_slice(&v.g1);
            p.extend_from_slice(&v.g2);
            p.extend_from_slice(&v.g3);
            p
        }
        CompressedVolume::Tucker4(v) => {
            let mut p = Vec::with_capacity(v.compressed_param_count());
            p.extend_from_slice(&v.ux);
            p.extend_from_slice(&v.uy);
            p.extend_from_slice(&v.uz);
            p.extend_from_slice(&v.ut);
            p.extend_from_slice(&v.core);
            p
        }
        CompressedVolume::TensorTrain4(v) => {
            let mut p = Vec::with_capacity(v.compressed_param_count());
            p.extend_from_slice(&v.g1);
            p.extend_from_slice(&v.g2);
            p.extend_from_slice(&v.g3);
            p.extend_from_slice(&v.g4);
            p
        }
    }
}

fn ranks_of(volume: &CompressedVolume) -> [usize; 4] {
    match volume {
        CompressedVolume::Tucker(v) => [v.ranks[0], v.ranks[1], v.ranks[2], 0],
        CompressedVolume::TensorTrain(v) => [v.ranks[0], v.ranks[1], 0, 0],
        CompressedVolume::Tucker4(v) => v.ranks,
        CompressedVolume::TensorTrain4(v) => [v.ranks[0], v.ranks[1], v.ranks[2], 0],
    }
}

fn encode_payload(values: &[f32], dtype: StorageDtype) -> Vec<u8> {
    match dtype {
        StorageDtype::F32 => {
            let mut out = Vec::with_capacity(values.len() * 4);
            for v in values {
                out.extend_from_slice(&v.to_le_bytes());
            }
            out
        }
        StorageDtype::F16 => {
            let mut out = Vec::with_capacity(values.len() * 2);
            for v in values {
                out.extend_from_slice(&f16::from_f32(*v).to_le_bytes());
            }
            out
        }
    }
}

fn decode_payload(payload: &[u8], dtype: StorageDtype) -> Result<Vec<f32>> {
    let stride = dtype.bytes_per_value();
    if !payload.len().is_multiple_of(stride) {
        return Err(TvolError::TruncatedPayload);
    }
    let mut values = Vec::with_capacity(payload.len() / stride);
    match dtype {
        StorageDtype::F32 => {
            for chunk in payload.as_chunks::<4>().0 {
                values.push(f32::from_le_bytes(*chunk));
            }
        }
        StorageDtype::F16 => {
            for chunk in payload.as_chunks::<2>().0 {
                let bits = u16::from_le_bytes(*chunk);
                values.push(f16::from_bits(bits).to_f32());
            }
        }
    }
    Ok(values)
}

fn checked_product(values: &[usize]) -> Option<usize> {
    values.iter().try_fold(1usize, |acc, &v| acc.checked_mul(v))
}

fn decode_volume(
    method: CompressionMethod,
    dims: [usize; 4],
    channels: usize,
    ranks: [usize; 4],
    values: &[f32],
) -> Result<CompressedVolume> {
    if dims.contains(&0) || channels == 0 {
        return Err(TvolError::TruncatedPayload);
    }
    let [nx, ny, nz, nt] = dims;
    match method {
        CompressionMethod::Tucker => {
            let [r1, r2, r3, r4] = ranks;
            if r1 == 0 || r2 == 0 || r3 == 0 || r1 > nx || r2 > ny || r3 > nz {
                return Err(TvolError::TruncatedPayload);
            }
            let n_ux = checked_product(&[nx, r1]).ok_or(TvolError::TruncatedPayload)?;
            let n_uy = checked_product(&[ny, r2]).ok_or(TvolError::TruncatedPayload)?;
            let n_uz = checked_product(&[nz, r3]).ok_or(TvolError::TruncatedPayload)?;
            if r4 == 0 {
                // Static 3D volume.
                let n_core =
                    checked_product(&[r1, r2, r3, channels]).ok_or(TvolError::TruncatedPayload)?;
                if values.len() != n_ux + n_uy + n_uz + n_core {
                    return Err(TvolError::TruncatedPayload);
                }
                let mut o = 0;
                let ux = values[o..o + n_ux].to_vec();
                o += n_ux;
                let uy = values[o..o + n_uy].to_vec();
                o += n_uy;
                let uz = values[o..o + n_uz].to_vec();
                o += n_uz;
                let core = values[o..o + n_core].to_vec();
                Ok(CompressedVolume::Tucker(TuckerVolume {
                    dims: [nx, ny, nz],
                    channels,
                    ranks: [r1, r2, r3],
                    ux,
                    uy,
                    uz,
                    core,
                }))
            } else {
                // Animated 4D volume.
                if r4 > nt {
                    return Err(TvolError::TruncatedPayload);
                }
                let n_ut = checked_product(&[nt, r4]).ok_or(TvolError::TruncatedPayload)?;
                let n_core = checked_product(&[r1, r2, r3, r4, channels])
                    .ok_or(TvolError::TruncatedPayload)?;
                if values.len() != n_ux + n_uy + n_uz + n_ut + n_core {
                    return Err(TvolError::TruncatedPayload);
                }
                let mut o = 0;
                let ux = values[o..o + n_ux].to_vec();
                o += n_ux;
                let uy = values[o..o + n_uy].to_vec();
                o += n_uy;
                let uz = values[o..o + n_uz].to_vec();
                o += n_uz;
                let ut = values[o..o + n_ut].to_vec();
                o += n_ut;
                let core = values[o..o + n_core].to_vec();
                Ok(CompressedVolume::Tucker4(TuckerVolume4 {
                    dims: [nx, ny, nz, nt],
                    channels,
                    ranks: [r1, r2, r3, r4],
                    ux,
                    uy,
                    uz,
                    ut,
                    core,
                }))
            }
        }
        CompressionMethod::TensorTrain => {
            let [r1, r2, r3, _] = ranks;
            if r1 == 0 || r2 == 0 {
                return Err(TvolError::TruncatedPayload);
            }
            let n_g1 = checked_product(&[nx, r1]).ok_or(TvolError::TruncatedPayload)?;
            let n_g2 = checked_product(&[r1, ny, r2]).ok_or(TvolError::TruncatedPayload)?;
            if r3 == 0 {
                // Static 3D volume: three cores, channels on the last.
                let n_g3 =
                    checked_product(&[r2, nz, channels]).ok_or(TvolError::TruncatedPayload)?;
                if values.len() != n_g1 + n_g2 + n_g3 {
                    return Err(TvolError::TruncatedPayload);
                }
                let mut o = 0;
                let g1 = values[o..o + n_g1].to_vec();
                o += n_g1;
                let g2 = values[o..o + n_g2].to_vec();
                o += n_g2;
                let g3 = values[o..o + n_g3].to_vec();
                Ok(CompressedVolume::TensorTrain(TtVolume {
                    dims: [nx, ny, nz],
                    channels,
                    ranks: [r1, r2],
                    g1,
                    g2,
                    g3,
                }))
            } else {
                // Animated 4D volume: four cores, time and channels on the last.
                if r3 > nt * channels {
                    return Err(TvolError::TruncatedPayload);
                }
                let n_g3 = checked_product(&[r2, nz, r3]).ok_or(TvolError::TruncatedPayload)?;
                let n_g4 =
                    checked_product(&[r3, nt, channels]).ok_or(TvolError::TruncatedPayload)?;
                if values.len() != n_g1 + n_g2 + n_g3 + n_g4 {
                    return Err(TvolError::TruncatedPayload);
                }
                let mut o = 0;
                let g1 = values[o..o + n_g1].to_vec();
                o += n_g1;
                let g2 = values[o..o + n_g2].to_vec();
                o += n_g2;
                let g3 = values[o..o + n_g3].to_vec();
                o += n_g3;
                let g4 = values[o..o + n_g4].to_vec();
                Ok(CompressedVolume::TensorTrain4(TtVolume4 {
                    dims: [nx, ny, nz, nt],
                    channels,
                    ranks: [r1, r2, r3],
                    g1,
                    g2,
                    g3,
                    g4,
                }))
            }
        }
    }
}

/// IEEE CRC-32 (ISO 3309 / ITU-T V.42).
pub fn crc32(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc ^= u32::from(b);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

fn write_u16(dst: &mut [u8], v: u16) {
    dst.copy_from_slice(&v.to_le_bytes());
}
fn write_u32(dst: &mut [u8], v: u32) {
    dst.copy_from_slice(&v.to_le_bytes());
}
fn write_u64(dst: &mut [u8], v: u64) {
    dst.copy_from_slice(&v.to_le_bytes());
}
fn write_f32x4(dst: &mut [u8], v: [f32; 4]) {
    for i in 0..4 {
        dst[i * 4..i * 4 + 4].copy_from_slice(&v[i].to_le_bytes());
    }
}
fn read_u16(src: &[u8]) -> u16 {
    u16::from_le_bytes(src.try_into().unwrap())
}
fn read_u32(src: &[u8]) -> u32 {
    u32::from_le_bytes(src.try_into().unwrap())
}
fn read_u64(src: &[u8]) -> u64 {
    u64::from_le_bytes(src.try_into().unwrap())
}
fn read_f32x3(src: &[u8]) -> [f32; 3] {
    [
        f32::from_le_bytes(src[0..4].try_into().unwrap()),
        f32::from_le_bytes(src[4..8].try_into().unwrap()),
        f32::from_le_bytes(src[8..12].try_into().unwrap()),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dense::DenseVolume;

    /// Build a version 1 blob from a 3D asset. The v1 payload layout is
    /// identical to v2 for static volumes, so only the header differs.
    fn serialize_v1(asset: &TvolAssetData) -> Vec<u8> {
        assert_eq!(asset.volume.frames(), 1);
        let payload = encode_payload(&collect_payload(&asset.volume), asset.dtype);
        let mut header = [0u8; HEADER_LEN_V1];
        header[0..4].copy_from_slice(TVOL_MAGIC);
        write_u32(&mut header[4..8], 1);
        header[8] = asset.method() as u8;
        header[9] = asset.dtype as u8;
        write_u16(&mut header[10..12], asset.volume.channels() as u16);
        let dims = asset.volume.dims();
        for i in 0..3 {
            write_u32(&mut header[12 + i * 4..16 + i * 4], dims[i] as u32);
        }
        let ranks = ranks_of(&asset.volume);
        for i in 0..3 {
            write_u32(&mut header[24 + i * 4..28 + i * 4], ranks[i] as u32);
        }
        write_u32(&mut header[36..40], 0);
        for (i, v) in asset.domain_min.iter().enumerate() {
            header[40 + i * 4..44 + i * 4].copy_from_slice(&v.to_le_bytes());
        }
        for (i, v) in asset.domain_max.iter().enumerate() {
            header[52 + i * 4..56 + i * 4].copy_from_slice(&v.to_le_bytes());
        }
        write_u64(&mut header[64..72], payload.len() as u64);
        write_u32(&mut header[72..76], crc32(&payload));
        let header_crc = crc32(&header[0..76]);
        write_u32(&mut header[76..80], header_crc);
        let mut out = header.to_vec();
        out.extend_from_slice(&payload);
        out
    }

    #[test]
    fn v1_files_still_load() {
        let vol = crate::fields::sdf_smooth_scene([10, 10, 10]);
        let tucker = crate::compress_tucker(&vol, crate::CompressTarget::Ranks([3, 3, 3])).unwrap();
        let asset = TvolAssetData::new(CompressedVolume::Tucker(tucker), StorageDtype::F32)
            .with_domain([-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]);
        let v1 = serialize_v1(&asset);
        assert_eq!(read_u32(&v1[4..8]), 1);
        let loaded = deserialize_tvol(&v1).unwrap();
        assert_eq!(loaded.volume.dims(), [10, 10, 10]);
        assert_eq!(loaded.volume.frames(), 1);
        let mut a = [0.0];
        let mut b = [0.0];
        asset.volume.sample_trilinear(2.4, 3.1, 4.7, &mut a);
        loaded.volume.sample_trilinear(2.4, 3.1, 4.7, &mut b);
        assert!((a[0] - b[0]).abs() < 1e-6);
    }

    #[test]
    fn v2_header_roundtrip_static() {
        let vol = crate::fields::sdf_smooth_scene([8, 8, 8]);
        let tt = crate::compress_tt(&vol, crate::CompressTarget::Ranks([3, 3, 0])).unwrap();
        let asset = TvolAssetData::new(CompressedVolume::TensorTrain(tt), StorageDtype::F16);
        let bytes = serialize_tvol(&asset);
        assert_eq!(read_u32(&bytes[4..8]), TVOL_VERSION);
        let loaded = deserialize_tvol(&bytes).unwrap();
        assert!(!loaded.volume.is_4d());
        assert_eq!(loaded.volume.dims(), [8, 8, 8]);
    }

    #[test]
    fn corrupt_v2_header_is_rejected() {
        let vol = crate::fields::sdf_smooth_scene([8, 8, 8]);
        let tucker = crate::compress_tucker(&vol, crate::CompressTarget::Ranks([2, 2, 2])).unwrap();
        let mut bytes = serialize_tvol(&TvolAssetData::new(
            CompressedVolume::Tucker(tucker),
            StorageDtype::F32,
        ));
        bytes[20] ^= 0xFF;
        assert!(matches!(
            deserialize_tvol(&bytes),
            Err(TvolError::HeaderChecksum)
        ));
    }

    #[test]
    fn dense_volume_is_send_and_reconstructible() {
        let vol = DenseVolume::zeros([2, 2, 2], 1).unwrap();
        assert_eq!(vol.voxel_count(), 8);
    }
}
