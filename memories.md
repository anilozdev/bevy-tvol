# Memories

## Preferences
- Dual license MIT OR Apache-2.0.
- Work on `main`.
- Verify with `cargo +stable` / rust-toolchain stable (1.100.1). Default VM rustc 1.83 is too old for Bevy 0.20.

## Project status
- New workspace: `tvol-core` + `bevy_tvol`.
- Bevy 0.20.1, `.tvol` version 1, Tucker HOSVD + TT-SVD.
- Release benchmark recorded 2026-12-19 from `cargo run --release -p tvol-core --bin bench`.

## Known constraints
- Tensor compression is for smooth 3D volumes; high-frequency fields hit a rank wall.
- WGSL TT sampling currently caps ranks at 64.
