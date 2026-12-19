// Reusable WGSL helpers for sampling Tucker and Tensor-Train `.tvol` volumes.
//
// The including shader must declare:
//   tvol_header : TvolHeader
//   tvol_data   : array<u32>   // f32 bit patterns, or packed f16 pairs
//
// Grid coordinates are continuous voxel indices in [0, dim-1].
// Sampling reconstructs the neighboring voxels from the compressed factors and
// then applies (tri/quadri)linear interpolation. Dense 3D/4D textures are never
// materialized.
//
// 4D volumes carry a time axis: `nt` time slices and rank `r3` on the temporal
// mode. Temporal interpolation is done on the factor row (Tucker) or the last
// core (TT), which is mathematically identical to interpolating the
// reconstructed voxels because reconstruction is linear in those values.

struct TvolHeader {
    method: u32,      // 1 = Tucker, 2 = Tensor-Train
    dtype: u32,       // 1 = f32, 2 = packed f16
    channels: u32,
    nx: u32,
    ny: u32,
    nz: u32,
    r0: u32,
    r1: u32,
    r2: u32,
    r3: u32,          // temporal rank (0 for static 3D volumes)
    nt: u32,          // time slices (1 for static 3D volumes)
    _pad: u32,
    domain_min: vec4<f32>,
    domain_max: vec4<f32>,
}

fn tvol_load(dtype: u32, index: u32) -> f32 {
    if dtype == 1u {
        return bitcast<f32>(tvol_data[index]);
    }
    let word = tvol_data[index / 2u];
    let pair = unpack2x16float(word);
    if (index & 1u) == 0u {
        return pair.x;
    }
    return pair.y;
}

fn tvol_axis_lerp(g: f32, n: u32) -> vec3<f32> {
    if n <= 1u {
        return vec3<f32>(0.0, 0.0, 0.0);
    }
    let max_g = f32(n - 1u);
    let cg = clamp(g, 0.0, max_g);
    let i0 = floor(cg);
    let i1 = min(i0 + 1.0, max_g);
    return vec3<f32>(i0, i1, cg - i0);
}

fn tvol_world_to_grid(pos: vec3<f32>, header: TvolHeader) -> vec3<f32> {
    let span = max(header.domain_max.xyz - header.domain_min.xyz, vec3<f32>(1e-20));
    let u = clamp((pos - header.domain_min.xyz) / span, vec3<f32>(0.0), vec3<f32>(1.0));
    return vec3<f32>(
        u.x * f32(header.nx - 1u),
        u.y * f32(header.ny - 1u),
        u.z * f32(header.nz - 1u),
    );
}

fn tvol_tucker_offsets(header: TvolHeader) -> vec4<u32> {
    let n_ux = header.nx * header.r0;
    let n_uy = header.ny * header.r1;
    let n_uz = header.nz * header.r2;
    return vec4<u32>(0u, n_ux, n_ux + n_uy, n_ux + n_uy + n_uz);
}

fn tvol_reconstruct_tucker(header: TvolHeader, x: u32, y: u32, z: u32, channel: u32) -> f32 {
    let off = tvol_tucker_offsets(header);
    var acc = 0.0;
    for (var d = 0u; d < header.r2; d = d + 1u) {
        let uz = tvol_load(header.dtype, off.z + z * header.r2 + d);
        for (var b = 0u; b < header.r1; b = b + 1u) {
            let uy = tvol_load(header.dtype, off.y + y * header.r1 + b);
            let wyz = uy * uz;
            for (var a = 0u; a < header.r0; a = a + 1u) {
                let ux = tvol_load(header.dtype, off.x + x * header.r0 + a);
                let g_index = a + header.r0 * (b + header.r1 * (d + header.r2 * channel));
                let g = tvol_load(header.dtype, off.w + g_index);
                acc = acc + g * ux * wyz;
            }
        }
    }
    return acc;
}

fn tvol_reconstruct_tt(header: TvolHeader, x: u32, y: u32, z: u32, channel: u32) -> f32 {
    let r1 = header.r0;
    let r2 = header.r1;
    let n_g1 = header.nx * r1;
    let n_g2 = r1 * header.ny * r2;

    var v2: array<f32, 64>;
    for (var b = 0u; b < r2; b = b + 1u) {
        var acc = 0.0;
        for (var a = 0u; a < r1; a = a + 1u) {
            let g1 = tvol_load(header.dtype, x * r1 + a);
            let g2 = tvol_load(header.dtype, n_g1 + a + r1 * (y + header.ny * b));
            acc = acc + g1 * g2;
        }
        v2[b] = acc;
    }

    var out = 0.0;
    for (var b = 0u; b < r2; b = b + 1u) {
        let g3 = tvol_load(header.dtype, n_g1 + n_g2 + b + r2 * (z + header.nz * channel));
        out = out + v2[b] * g3;
    }
    return out;
}

fn tvol_reconstruct_voxel(header: TvolHeader, x: u32, y: u32, z: u32, channel: u32) -> f32 {
    if header.method == 1u {
        return tvol_reconstruct_tucker(header, x, y, z, channel);
    }
    return tvol_reconstruct_tt(header, x, y, z, channel);
}

fn tvol_sample_grid(header: TvolHeader, grid: vec3<f32>, channel: u32) -> f32 {
    let ax = tvol_axis_lerp(grid.x, header.nx);
    let ay = tvol_axis_lerp(grid.y, header.ny);
    let az = tvol_axis_lerp(grid.z, header.nz);
    let x0 = u32(ax.x);
    let x1 = u32(ax.y);
    let y0 = u32(ay.x);
    let y1 = u32(ay.y);
    let z0 = u32(az.x);
    let z1 = u32(az.y);

    let c000 = tvol_reconstruct_voxel(header, x0, y0, z0, channel);
    let c100 = tvol_reconstruct_voxel(header, x1, y0, z0, channel);
    let c010 = tvol_reconstruct_voxel(header, x0, y1, z0, channel);
    let c110 = tvol_reconstruct_voxel(header, x1, y1, z0, channel);
    let c001 = tvol_reconstruct_voxel(header, x0, y0, z1, channel);
    let c101 = tvol_reconstruct_voxel(header, x1, y0, z1, channel);
    let c011 = tvol_reconstruct_voxel(header, x0, y1, z1, channel);
    let c111 = tvol_reconstruct_voxel(header, x1, y1, z1, channel);

    let c00 = mix(c000, c100, ax.z);
    let c10 = mix(c010, c110, ax.z);
    let c01 = mix(c001, c101, ax.z);
    let c11 = mix(c011, c111, ax.z);
    let c0 = mix(c00, c10, ay.z);
    let c1 = mix(c01, c11, ay.z);
    return mix(c0, c1, az.z);
}

fn tvol_sample_world(header: TvolHeader, pos: vec3<f32>, channel: u32) -> f32 {
    return tvol_sample_grid(header, tvol_world_to_grid(pos, header), channel);
}

// ---------------------------------------------------------------------------
// 4D (animated) volumes.
// ---------------------------------------------------------------------------

/// Tucker voxel with the temporal factor row interpolated between `t0` and `t1`.
fn tvol_reconstruct_tucker4(
    header: TvolHeader,
    x: u32,
    y: u32,
    z: u32,
    t0: u32,
    t1: u32,
    tt: f32,
    channel: u32,
) -> f32 {
    let n_ux = header.nx * header.r0;
    let n_uy = header.ny * header.r1;
    let n_uz = header.nz * header.r2;
    let off_ut = n_ux + n_uy + n_uz;
    let off_g = off_ut + header.nt * header.r3;

    var acc = 0.0;
    for (var e = 0u; e < header.r3; e = e + 1u) {
        let uta = tvol_load(header.dtype, off_ut + t0 * header.r3 + e);
        let utb = tvol_load(header.dtype, off_ut + t1 * header.r3 + e);
        let ut = mix(uta, utb, tt);
        for (var d = 0u; d < header.r2; d = d + 1u) {
            let uz = tvol_load(header.dtype, n_ux + n_uy + z * header.r2 + d);
            for (var b = 0u; b < header.r1; b = b + 1u) {
                let uy = tvol_load(header.dtype, n_ux + y * header.r1 + b);
                let wyz = uy * uz * ut;
                for (var a = 0u; a < header.r0; a = a + 1u) {
                    let ux = tvol_load(header.dtype, x * header.r0 + a);
                    let g_index =
                        a + header.r0 * (b + header.r1 * (d + header.r2 * (e + header.r3 * channel)));
                    let g = tvol_load(header.dtype, off_g + g_index);
                    acc = acc + g * ux * wyz;
                }
            }
        }
    }
    return acc;
}

/// TT voxel with the time slices of the last core interpolated.
fn tvol_reconstruct_tt4(
    header: TvolHeader,
    x: u32,
    y: u32,
    z: u32,
    t0: u32,
    t1: u32,
    tt: f32,
    channel: u32,
) -> f32 {
    let r1 = header.r0;
    let r2 = header.r1;
    let r3 = header.r2;
    let n_g1 = header.nx * r1;
    let n_g2 = r1 * header.ny * r2;
    let n_g3 = r2 * header.nz * r3;

    var v2: array<f32, 64>;
    for (var b = 0u; b < r2; b = b + 1u) {
        var acc = 0.0;
        for (var a = 0u; a < r1; a = a + 1u) {
            let g1 = tvol_load(header.dtype, x * r1 + a);
            let g2 = tvol_load(header.dtype, n_g1 + a + r1 * (y + header.ny * b));
            acc = acc + g1 * g2;
        }
        v2[b] = acc;
    }

    var out = 0.0;
    for (var d = 0u; d < r3; d = d + 1u) {
        var v3 = 0.0;
        for (var b = 0u; b < r2; b = b + 1u) {
            let g3 = tvol_load(header.dtype, n_g1 + n_g2 + b + r2 * (z + header.nz * d));
            v3 = v3 + v2[b] * g3;
        }
        let g4a = tvol_load(header.dtype, n_g1 + n_g2 + n_g3 + d + r3 * (t0 + header.nt * channel));
        let g4b = tvol_load(header.dtype, n_g1 + n_g2 + n_g3 + d + r3 * (t1 + header.nt * channel));
        out = out + v3 * mix(g4a, g4b, tt);
    }
    return out;
}

fn tvol_reconstruct_voxel4(
    header: TvolHeader,
    x: u32,
    y: u32,
    z: u32,
    t0: u32,
    t1: u32,
    tt: f32,
    channel: u32,
) -> f32 {
    // `nt` is the 4D discriminator: TT 4D volumes keep the temporal rank in
    // `r2` and leave `r3` at zero, so `r3 == 0` would wrongly take the 3D path.
    if header.nt <= 1u {
        return tvol_reconstruct_voxel(header, x, y, z, channel);
    }
    if header.method == 1u {
        return tvol_reconstruct_tucker4(header, x, y, z, t0, t1, tt, channel);
    }
    return tvol_reconstruct_tt4(header, x, y, z, t0, t1, tt, channel);
}

/// Quadrilinear sample in grid coordinates `(x, y, z, t)`.
fn tvol_sample_grid4(header: TvolHeader, grid: vec4<f32>, channel: u32) -> f32 {
    let ax = tvol_axis_lerp(grid.x, header.nx);
    let ay = tvol_axis_lerp(grid.y, header.ny);
    let az = tvol_axis_lerp(grid.z, header.nz);
    let at = tvol_axis_lerp(grid.w, header.nt);
    let x0 = u32(ax.x);
    let x1 = u32(ax.y);
    let y0 = u32(ay.x);
    let y1 = u32(ay.y);
    let z0 = u32(az.x);
    let z1 = u32(az.y);
    let t0 = u32(at.x);
    let t1 = u32(at.y);

    let c000 = tvol_reconstruct_voxel4(header, x0, y0, z0, t0, t1, at.z, channel);
    let c100 = tvol_reconstruct_voxel4(header, x1, y0, z0, t0, t1, at.z, channel);
    let c010 = tvol_reconstruct_voxel4(header, x0, y1, z0, t0, t1, at.z, channel);
    let c110 = tvol_reconstruct_voxel4(header, x1, y1, z0, t0, t1, at.z, channel);
    let c001 = tvol_reconstruct_voxel4(header, x0, y0, z1, t0, t1, at.z, channel);
    let c101 = tvol_reconstruct_voxel4(header, x1, y0, z1, t0, t1, at.z, channel);
    let c011 = tvol_reconstruct_voxel4(header, x0, y1, z1, t0, t1, at.z, channel);
    let c111 = tvol_reconstruct_voxel4(header, x1, y1, z1, t0, t1, at.z, channel);

    let c00 = mix(c000, c100, ax.z);
    let c10 = mix(c010, c110, ax.z);
    let c01 = mix(c001, c101, ax.z);
    let c11 = mix(c011, c111, ax.z);
    let c0 = mix(c00, c10, ay.z);
    let c1 = mix(c01, c11, ay.z);
    return mix(c0, c1, az.z);
}

/// Sample in world space at normalized time `time01` in `[0, 1]`.
fn tvol_sample_world4(header: TvolHeader, pos: vec3<f32>, time01: f32, channel: u32) -> f32 {
    let grid = tvol_world_to_grid(pos, header);
    let gt = clamp(time01, 0.0, 1.0) * f32(max(header.nt, 1u) - 1u);
    return tvol_sample_grid4(header, vec4<f32>(grid, gt), channel);
}
