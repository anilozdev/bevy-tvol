use half::f16;

use crate::error::{Result, TvolError};
use crate::sample::CompressedVolume;
use crate::tt::TtVolume;
use crate::tucker::TuckerVolume;

pub const TVOL_MAGIC: &[u8; 4] = b"TVOL";
pub const TVOL_VERSION: u32 = 1;
pub const HEADER_LEN: usize = 80;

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
            CompressedVolume::Tucker(_) => CompressionMethod::Tucker,
            CompressedVolume::TensorTrain(_) => CompressionMethod::TensorTrain,
        }
    }

    /// Bytes that would be uploaded to the GPU for cores/factors at the stored dtype.
    pub fn compressed_gpu_bytes(&self) -> usize {
        self.volume.compressed_param_count() * self.dtype.bytes_per_value()
    }
}

/// Serialize a compressed volume to the versioned `.tvol` binary format.
pub fn serialize_tvol(asset: &TvolAssetData) -> Vec<u8> {
    let payload_f32 = collect_payload(&asset.volume);
    let payload = encode_payload(&payload_f32, asset.dtype);
    let mut header = [0u8; HEADER_LEN];
    header[0..4].copy_from_slice(TVOL_MAGIC);
    write_u32(&mut header[4..8], TVOL_VERSION);
    header[8] = asset.method() as u8;
    header[9] = asset.dtype as u8;
    write_u16(&mut header[10..12], asset.volume.channels() as u16);
    let dims = asset.volume.dims();
    write_u32(&mut header[12..16], dims[0] as u32);
    write_u32(&mut header[16..20], dims[1] as u32);
    write_u32(&mut header[20..24], dims[2] as u32);
    let ranks = ranks_of(&asset.volume);
    write_u32(&mut header[24..28], ranks[0] as u32);
    write_u32(&mut header[28..32], ranks[1] as u32);
    write_u32(&mut header[32..36], ranks[2] as u32);
    write_u32(&mut header[36..40], 0); // flags
    write_f32x3(&mut header[40..52], asset.domain_min);
    write_f32x3(&mut header[52..64], asset.domain_max);
    write_u64(&mut header[64..72], payload.len() as u64);
    write_u32(&mut header[72..76], crc32(&payload));
    let header_crc = crc32(&header[0..76]);
    write_u32(&mut header[76..80], header_crc);

    let mut out = Vec::with_capacity(HEADER_LEN + payload.len());
    out.extend_from_slice(&header);
    out.extend_from_slice(&payload);
    out
}

/// Deserialize and validate a `.tvol` blob.
pub fn deserialize_tvol(bytes: &[u8]) -> Result<TvolAssetData> {
    if bytes.len() < HEADER_LEN {
        return Err(TvolError::TruncatedHeader);
    }
    if &bytes[0..4] != TVOL_MAGIC {
        return Err(TvolError::BadMagic);
    }
    let version = read_u32(&bytes[4..8]);
    if version != TVOL_VERSION {
        return Err(TvolError::UnsupportedVersion(version));
    }
    let method = match bytes[8] {
        1 => CompressionMethod::Tucker,
        2 => CompressionMethod::TensorTrain,
        other => return Err(TvolError::UnsupportedMethod(other)),
    };
    let dtype = match bytes[9] {
        1 => StorageDtype::F32,
        2 => StorageDtype::F16,
        other => return Err(TvolError::UnsupportedDtype(other)),
    };
    let channels = read_u16(&bytes[10..12]) as usize;
    let dims = [
        read_u32(&bytes[12..16]) as usize,
        read_u32(&bytes[16..20]) as usize,
        read_u32(&bytes[20..24]) as usize,
    ];
    let ranks = [
        read_u32(&bytes[24..28]) as usize,
        read_u32(&bytes[28..32]) as usize,
        read_u32(&bytes[32..36]) as usize,
    ];
    let domain_min = read_f32x3(&bytes[40..52]);
    let domain_max = read_f32x3(&bytes[52..64]);
    let payload_len = read_u64(&bytes[64..72]);
    let payload_crc = read_u32(&bytes[72..76]);
    let header_crc = read_u32(&bytes[76..80]);
    if crc32(&bytes[0..76]) != header_crc {
        return Err(TvolError::HeaderChecksum);
    }
    if bytes.len() as u64 != HEADER_LEN as u64 + payload_len {
        return Err(TvolError::PayloadLength {
            expected: payload_len,
            got: bytes.len().saturating_sub(HEADER_LEN) as u64,
        });
    }
    let payload = &bytes[HEADER_LEN..];
    if crc32(payload) != payload_crc {
        return Err(TvolError::PayloadChecksum);
    }
    let values = decode_payload(payload, dtype)?;
    let volume = decode_volume(method, dims, channels, ranks, &values)?;
    Ok(TvolAssetData {
        volume,
        dtype,
        domain_min,
        domain_max,
    })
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
    }
}

fn ranks_of(volume: &CompressedVolume) -> [usize; 3] {
    match volume {
        CompressedVolume::Tucker(v) => v.ranks,
        CompressedVolume::TensorTrain(v) => [v.ranks[0], v.ranks[1], 0],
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

fn decode_volume(
    method: CompressionMethod,
    dims: [usize; 3],
    channels: usize,
    ranks: [usize; 3],
    values: &[f32],
) -> Result<CompressedVolume> {
    if dims.contains(&0) || channels == 0 {
        return Err(TvolError::TruncatedPayload);
    }
    match method {
        CompressionMethod::Tucker => {
            let [nx, ny, nz] = dims;
            let [r1, r2, r3] = ranks;
            if r1 == 0 || r2 == 0 || r3 == 0 || r1 > nx || r2 > ny || r3 > nz {
                return Err(TvolError::TruncatedPayload);
            }
            let n_ux = nx * r1;
            let n_uy = ny * r2;
            let n_uz = nz * r3;
            let n_core = r1 * r2 * r3 * channels;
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
                dims,
                channels,
                ranks,
                ux,
                uy,
                uz,
                core,
            }))
        }
        CompressionMethod::TensorTrain => {
            let [nx, ny, nz] = dims;
            let r1 = ranks[0];
            let r2 = ranks[1];
            if r1 == 0 || r2 == 0 {
                return Err(TvolError::TruncatedPayload);
            }
            let n_g1 = nx * r1;
            let n_g2 = r1 * ny * r2;
            let n_g3 = r2 * nz * channels;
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
                dims,
                channels,
                ranks: [r1, r2],
                g1,
                g2,
                g3,
            }))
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
fn write_f32x3(dst: &mut [u8], v: [f32; 3]) {
    dst[0..4].copy_from_slice(&v[0].to_le_bytes());
    dst[4..8].copy_from_slice(&v[1].to_le_bytes());
    dst[8..12].copy_from_slice(&v[2].to_le_bytes());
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
