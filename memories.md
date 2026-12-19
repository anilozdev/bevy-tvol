# Memories

## Preferences
- Dual license MIT OR Apache-2.0.
- Work on `main`.
- Verify with the stable toolchain (rust-toolchain.toml); this machine has rustc 1.99.1.

## Project status
- Workspace: `tvol-core` + `bevy_tvol` + `tvol-cli` (binary `tvol`), version 0.2.0.
- Bevy 0.20.1, `.tvol` version 2 (version 1 still readable), Tucker HOSVD + TT-SVD for 3D and 4D.
- Randomized HMT SVD is the default compression plan; exact Gram/Jacobi SVD remains available.
- Rayon parallelism behind the default `parallel` feature.
- Release benchmark recorded 2026-12-19 on AMD Ryzen 9 9950X from `cargo run --release -p tvol-core --bin bench`.

## Known constraints
- Tensor compression is for smooth 3D/4D volumes; high-frequency fields hit a rank wall.
- WGSL TT sampling currently caps ranks at 64.
- The exact SVD path is single-threaded; the randomized path uses all cores.
