# Memories

## Preferences
- Dual license MIT OR Apache-2.0.
- Work on `main`.
- Verify with the stable toolchain (rust-toolchain.toml); this machine has rustc 1.99.1.
- Bevy 0.20 render graph is schedule-based (`RenderGraph` schedule + `Core3d` sub-schedule); render work is added as systems in sets like `RenderGraphSystems::Begin`, not as `Node` trait objects.

## Project status
- Workspace: `tvol-core` + `bevy_tvol` + `tvol-cli` (binary `tvol`), version 0.5.0.
- Bevy 0.20.1, `.tvol` version 2 (version 1 still readable), Tucker HOSVD + TT-SVD for 3D and 4D.
- v0.5 adds the GPU Streaming Texture3D Cache: separable compute decompression (`crates/bevy_tvol/shaders/tvol_decompress.wgsl`, `O(N^3 * r)`) into ONE reusable `R32Float` Texture3D, `TvolStreamingCache` / `TvolCachePlugin`, and a 3-way dense / on-the-fly / cache benchmark in `bench_gpu`.
- CPU separable frame reference lives in `tvol-core` (`decompress` module, `CompressedVolume::decompress_frame`), tested against the naive per-voxel reconstruction.
- Randomized HMT SVD is the default compression plan; exact Gram/Jacobi SVD remains available.
- Rayon parallelism behind the default `parallel` feature.
- Release benchmark recorded 2026-12-19 on AMD Ryzen 9 9950X from `cargo run --release -p tvol-core --bin bench`.

## Known constraints
- Tensor compression is for smooth 3D/4D volumes; high-frequency fields hit a rank wall.
- WGSL on-the-fly sampler caps ranks at 64.
- The exact SVD path is single-threaded; the randomized path uses all cores.
- The streaming cache stores ONE channel (channel 0 by default) and ONE frame; hardware filtering of `R32Float` needs `FLOAT32_FILTERABLE` (available on the RX 9070 XT).
- TT payload offsets in `tvol_decompress.wgsl`: `off.z` is where G3 starts (`n_g1 + n_g2`), not the size of G3.
