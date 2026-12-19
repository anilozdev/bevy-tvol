// Separable GPU decompression of Tucker / Tensor-Train `.tvol` volumes into
// ONE 3D texture frame (R32Float), replacing the naive O(N^3 * r^3) per-voxel
// reconstruction with O(N^3 * r) multi-pass contractions.
//
// Every entry point shares one bind group:
//   0  uniform   DecompressHeader
//   1  storage   data    : array<u32>  (packed payload: f32 bits or f16 pairs)
//   2  storage   stage0  : array<f32>  (Tucker: 3D core Gt; TT: M2)
//   3  storage   stage1  : array<f32>  (Tucker: T1[a,b,z]; TT: T1[a,y,z])
//   4  storage   stage2  : array<f32>  (Tucker: T2[a,y,z])
//   5  texture   out_tex : texture_storage_3d<r32float, write>
//
// Passes:
//   prepare    Tucker: Gt[a,b,d] = sum_e G[a,b,d,e,c] * mix(Ut[t0,e], Ut[t1,e], ft)
//              TT:     M2[b,z]   = sum_d G3[b,z,d] * mix(G4[d,t0,c], G4[d,t1,c], ft)
//   stage_z    Tucker: T1[a,b,z] = sum_d Gt[a,b,d] * Uz[z,d]
//              TT:     T1[a,y,z] = sum_b G2[a,y,b] * M2[b,z]
//   stage_y    Tucker: T2[a,y,z] = sum_b T1[a,b,z] * Uy[y,b]
//   write_out  Tucker: V[x,y,z]  = sum_a T2[a,y,z] * Ux[x,a]
//              TT:     V[x,y,z]  = sum_a G1[x,a] * T1[a,y,z]
//
// TT skips stage_y: write_out contracts the last TT core directly.
// The temporal blend happens once, in `prepare`, so a 4D frame costs the same
// as a 3D frame. Only `channel` is cached (the texture is single-channel).

struct DecompressHeader {
    method: u32,   // 1 = Tucker, 2 = Tensor-Train
    dtype: u32,    // 1 = f32, 2 = packed f16
    channels: u32,
    nx: u32,
    ny: u32,
    nz: u32,
    r0: u32,
    r1: u32,
    r2: u32,
    r3: u32,       // temporal rank (0 for static 3D volumes)
    nt: u32,       // time slices (1 for static 3D volumes)
    channel: u32,  // channel cached into the texture
    t0: u32,       // lower time slice
    t1: u32,       // upper time slice
    ft: f32,       // blend between t0 and t1
    _pad: u32,
}

@group(0) @binding(0) var<uniform> header: DecompressHeader;
@group(0) @binding(1) var<storage, read> tvol_data: array<u32>;
@group(0) @binding(2) var<storage, read_write> stage0: array<f32>;
@group(0) @binding(3) var<storage, read_write> stage1: array<f32>;
@group(0) @binding(4) var<storage, read_write> stage2: array<f32>;
@group(0) @binding(5) var out_tex: texture_storage_3d<r32float, write>;

fn tvol_load(dtype: u32, index: u32) -> f32 {
    if (dtype == 1u) {
        return bitcast<f32>(tvol_data[index]);
    }
    let pair = unpack2x16float(tvol_data[index / 2u]);
    if ((index & 1u) == 0u) {
        return pair.x;
    }
    return pair.y;
}

// Tucker payload offsets: Ux at x, Uy at y, Uz at z, Ut at w (Ut absent for 3D).
fn tucker_offsets(h: DecompressHeader) -> vec4<u32> {
    let n_ux = h.nx * h.r0;
    let n_uy = h.ny * h.r1;
    let n_uz = h.nz * h.r2;
    return vec4<u32>(0u, n_ux, n_ux + n_uy, n_ux + n_uy + n_uz);
}

// TT payload offsets: G1 at x, G2 at y, G3 at z, G4 at w.
fn tt_offsets(h: DecompressHeader) -> vec4<u32> {
    let n_g1 = h.nx * h.r0;
    let n_g2 = h.r0 * h.ny * h.r1;
    var n_g3 = h.r1 * h.nz * h.r2;
    if (h.nt <= 1u) {
        n_g3 = h.r1 * h.nz * h.channels;
    }
    let g3_start = n_g1 + n_g2;
    return vec4<u32>(n_g1, n_g2, g3_start, g3_start + n_g3);
}

// ---------------------------------------------------------------------------
// prepare
// ---------------------------------------------------------------------------

@compute @workgroup_size(64)
fn prepare(@builtin(global_invocation_id) gid: vec3<u32>) {
    let h = header;
    if (h.method == 1u) {
        let count = h.r0 * h.r1 * h.r2;
        if (gid.x >= count) {
            return;
        }
        let a = gid.x % h.r0;
        let b = (gid.x / h.r0) % h.r1;
        let d = gid.x / (h.r0 * h.r1);
        let off = tucker_offsets(h);
        var acc = 0.0;
        if (h.nt <= 1u) {
            acc = tvol_load(h.dtype, off.w + a + h.r0 * (b + h.r1 * (d + h.r2 * h.channel)));
        } else {
            for (var e = 0u; e < h.r3; e = e + 1u) {
                let ut = mix(
                    tvol_load(h.dtype, off.w + h.t0 * h.r3 + e),
                    tvol_load(h.dtype, off.w + h.t1 * h.r3 + e),
                    h.ft,
                );
                let g = tvol_load(
                    h.dtype,
                    off.w + h.nt * h.r3
                        + a + h.r0 * (b + h.r1 * (d + h.r2 * (e + h.r3 * h.channel))),
                );
                acc = fma(g, ut, acc);
            }
        }
        stage0[gid.x] = acc;
        return;
    }

    // TT: M2[b, z]
    let count = h.r1 * h.nz;
    if (gid.x >= count) {
        return;
    }
    let b = gid.x % h.r1;
    let z = gid.x / h.r1;
    let off = tt_offsets(h);
    var acc = 0.0;
    if (h.nt <= 1u) {
        acc = tvol_load(h.dtype, off.z + b + h.r1 * (z + h.nz * h.channel));
    } else {
        for (var d = 0u; d < h.r2; d = d + 1u) {
            let vt = mix(
                tvol_load(h.dtype, off.w + d + h.r2 * (h.t0 + h.nt * h.channel)),
                tvol_load(h.dtype, off.w + d + h.r2 * (h.t1 + h.nt * h.channel)),
                h.ft,
            );
            acc = fma(tvol_load(h.dtype, off.z + b + h.r1 * (z + h.nz * d)), vt, acc);
        }
    }
    stage0[gid.x] = acc;
}

// ---------------------------------------------------------------------------
// stage_z
// ---------------------------------------------------------------------------

@compute @workgroup_size(64)
fn stage_z(@builtin(global_invocation_id) gid: vec3<u32>) {
    let h = header;
    if (h.method == 1u) {
        // T1[a, b, z] = sum_d Gt[a, b, d] * Uz[z, d]
        let count = h.r0 * h.r1 * h.nz;
        if (gid.x >= count) {
            return;
        }
        let a = gid.x % h.r0;
        let b = (gid.x / h.r0) % h.r1;
        let z = gid.x / (h.r0 * h.r1);
        let off = tucker_offsets(h);
        var acc = 0.0;
        for (var d = 0u; d < h.r2; d = d + 1u) {
            acc = fma(
                stage0[a + h.r0 * (b + h.r1 * d)],
                tvol_load(h.dtype, off.z + z * h.r2 + d),
                acc,
            );
        }
        stage1[gid.x] = acc;
        return;
    }

    // T1[a, y, z] = sum_b G2[a, y, b] * M2[b, z]
    let count = h.r0 * h.ny * h.nz;
    if (gid.x >= count) {
        return;
    }
    let a = gid.x % h.r0;
    let y = (gid.x / h.r0) % h.ny;
    let z = gid.x / (h.r0 * h.ny);
    let off = tt_offsets(h);
    var acc = 0.0;
    for (var b = 0u; b < h.r1; b = b + 1u) {
        acc = fma(
            tvol_load(h.dtype, off.x + a + h.r0 * (y + h.ny * b)),
            stage0[b + h.r1 * z],
            acc,
        );
    }
    stage1[gid.x] = acc;
}

// ---------------------------------------------------------------------------
// stage_y (Tucker only)
// ---------------------------------------------------------------------------

@compute @workgroup_size(64)
fn stage_y(@builtin(global_invocation_id) gid: vec3<u32>) {
    let h = header;
    // T2[a, y, z] = sum_b T1[a, b, z] * Uy[y, b]
    let count = h.r0 * h.ny * h.nz;
    if (gid.x >= count) {
        return;
    }
    let a = gid.x % h.r0;
    let y = (gid.x / h.r0) % h.ny;
    let z = gid.x / (h.r0 * h.ny);
    let off = tucker_offsets(h);
    var acc = 0.0;
    for (var b = 0u; b < h.r1; b = b + 1u) {
        acc = fma(
            stage1[a + h.r0 * (b + h.r1 * z)],
            tvol_load(h.dtype, off.y + y * h.r1 + b),
            acc,
        );
    }
    stage2[gid.x] = acc;
}

// ---------------------------------------------------------------------------
// write_out
// ---------------------------------------------------------------------------

@compute @workgroup_size(64)
fn write_out(@builtin(global_invocation_id) gid: vec3<u32>) {
    let h = header;
    let count = h.nx * h.ny * h.nz;
    if (gid.x >= count) {
        return;
    }
    let x = gid.x % h.nx;
    let y = (gid.x / h.nx) % h.ny;
    let z = gid.x / (h.nx * h.ny);
    var acc = 0.0;
    if (h.method == 1u) {
        let off = tucker_offsets(h);
        for (var a = 0u; a < h.r0; a = a + 1u) {
            acc = fma(
                stage2[a + h.r0 * (y + h.ny * z)],
                tvol_load(h.dtype, off.x + x * h.r0 + a),
                acc,
            );
        }
    } else {
        for (var a = 0u; a < h.r0; a = a + 1u) {
            acc = fma(
                stage1[a + h.r0 * (y + h.ny * z)],
                tvol_load(h.dtype, x * h.r0 + a),
                acc,
            );
        }
    }
    textureStore(out_tex, vec3<u32>(x, y, z), vec4<f32>(acc, 0.0, 0.0, 0.0));
}

// ---------------------------------------------------------------------------
// Workgroup counts (dispatched by the host; mirrors tvol-core DecompressLayout)
// ---------------------------------------------------------------------------

fn wg(count: u32) -> u32 {
    return (count + 63u) / 64u;
}

fn prepare_workgroups(h: DecompressHeader) -> u32 {
    if (h.method == 1u) {
        return wg(h.r0 * h.r1 * h.r2);
    }
    return wg(h.r1 * h.nz);
}

fn stage_z_workgroups(h: DecompressHeader) -> u32 {
    if (h.method == 1u) {
        return wg(h.r0 * h.r1 * h.nz);
    }
    return wg(h.r0 * h.ny * h.nz);
}

fn stage_y_workgroups(h: DecompressHeader) -> u32 {
    return wg(h.r0 * h.ny * h.nz);
}

fn write_out_workgroups(h: DecompressHeader) -> u32 {
    return wg(h.nx * h.ny * h.nz);
}
