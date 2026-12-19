use thiserror::Error;

/// Errors produced by compression, sampling, and `.tvol` I/O.
#[derive(Debug, Error)]
pub enum TvolError {
    #[error("invalid volume shape: dims={dims:?}, channels={channels}, data_len={data_len}")]
    InvalidShape {
        dims: [usize; 3],
        channels: usize,
        data_len: usize,
    },
    #[error("invalid 4D volume shape: dims={dims:?}, channels={channels}, data_len={data_len}")]
    InvalidShape4 {
        dims: [usize; 4],
        channels: usize,
        data_len: usize,
    },
    #[error("rank {rank} is invalid for mode size {size}")]
    InvalidRank { rank: usize, size: usize },
    #[error("relative error tolerance must be in (0, 1], got {0}")]
    InvalidTolerance(f32),
    #[error("sample coordinate is non-finite")]
    NonFiniteCoordinate,
    #[error("`.tvol` header is truncated")]
    TruncatedHeader,
    #[error("`.tvol` magic mismatch")]
    BadMagic,
    #[error("unsupported `.tvol` version {0}")]
    UnsupportedVersion(u32),
    #[error("unsupported compression method {0}")]
    UnsupportedMethod(u8),
    #[error("unsupported storage dtype {0}")]
    UnsupportedDtype(u8),
    #[error("`.tvol` header checksum mismatch")]
    HeaderChecksum,
    #[error("`.tvol` payload checksum mismatch")]
    PayloadChecksum,
    #[error("`.tvol` payload length mismatch: expected {expected}, got {got}")]
    PayloadLength { expected: u64, got: u64 },
    #[error("`.tvol` payload is truncated or malformed")]
    TruncatedPayload,
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

pub type Result<T> = std::result::Result<T, TvolError>;
