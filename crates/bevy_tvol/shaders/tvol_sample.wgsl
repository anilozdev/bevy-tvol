// Reusable WGSL helpers for sampling Tucker and Tensor-Train `.tvol` volumes.
//
// The including shader must declare:
//   tvol_header : TvolHeader
//   tvol_data   : array<u32>   // f32 bit patterns, or packed f16 pairs
//
// Grid coordinates are continuous voxel indices in [0, dim-1].
//
// Both Tucker and Tensor-Train reconstruction are multilinear in every factor
// row / core slice, so trilinear (or quadrilinear) interpolation of the
// reconstructed volume is exactly equal to interpolating the adjacent factor
// rows first and contracting once. Sampling therefore mixes the two factor rows
// per axis, then performs a single contraction: one core pass instead of eight.
// Dense 3D/4D textures are never materialized.
//
// 4D volumes carry a time axis: `nt` time slices and rank `r3` on the temporal
// mode. The temporal factor row (Tucker) or last core slice (TT) is blended the
// same way, which is mathematically identical to interpolating the
// reconstructed voxels.
//
// Factor ranks are capped at TVOL_MAX_RANK by the local factor arrays.

const TVOL_MAX_RANK: u32 = 64u;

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

// Linear blend of two stored values (used to interpolate factor rows).
fn tvol_mix(dtype: u32, a: u32, b: u32, t: f32) -> f32 {
    return mix(tvol_load(dtype, a), tvol_load(dtype, b), t);
}

// Two consecutive stored values starting at an even index. For packed f16 this
// is a single word load plus one unpack; for f32 it is just two loads.
fn tvol_load_pair(dtype: u32, index: u32) -> vec2<f32> {
    if dtype == 1u {
        return vec2<f32>(bitcast<f32>(tvol_data[index]), bitcast<f32>(tvol_data[index + 1u]));
    }
    return unpack2x16float(tvol_data[index / 2u]);
}

// Sum_a core[a] * row[a] for one contiguous core row.
fn tvol_dot_row(dtype: u32, g_base: u32, r: u32, row: ptr<function, array<f32, TVOL_MAX_RANK>>) -> f32 {
    var sum = 0.0;
    if dtype == 2u {
        var a = 0u;
        if (g_base & 1u) == 1u {
            sum = fma(tvol_load(2u, g_base), (*row)[0], sum);
            a = 1u;
        }
        loop {
            if a + 1u >= r {
                break;
            }
            let gp = tvol_load_pair(2u, g_base + a);
            sum = fma(gp.x, (*row)[a], sum);
            sum = fma(gp.y, (*row)[a + 1u], sum);
            a = a + 2u;
        }
        if a < r {
            sum = fma(tvol_load(2u, g_base + a), (*row)[a], sum);
        }
        return sum;
    }
    for (var a = 0u; a < r; a = a + 1u) {
        sum = fma(tvol_load(1u, g_base + a), (*row)[a], sum);
    }
    return sum;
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

// ---------------------------------------------------------------------------
// Tucker: mix the two adjacent factor rows per axis, then contract once.
// ---------------------------------------------------------------------------

fn tvol_sample_tucker3(
    header: TvolHeader,
    ax: vec3<f32>,
    ay: vec3<f32>,
    az: vec3<f32>,
    channel: u32,
) -> f32 {
    let r0 = header.r0;
    let r1 = header.r1;
    let r2 = header.r2;
    let off = tvol_tucker_offsets(header);
    let x0 = u32(ax.x) * r0;
    let x1 = u32(ax.y) * r0;
    let y0 = u32(ay.x) * r1;
    let y1 = u32(ay.y) * r1;
    let z0 = u32(az.x) * r2;
    let z1 = u32(az.y) * r2;

    var ux: array<f32, TVOL_MAX_RANK>;
    for (var a = 0u; a < r0; a = a + 1u) {
        ux[a] = tvol_mix(header.dtype, off.x + x0 + a, off.x + x1 + a, ax.z);
    }
    var uy: array<f32, TVOL_MAX_RANK>;
    for (var b = 0u; b < r1; b = b + 1u) {
        uy[b] = tvol_mix(header.dtype, off.y + y0 + b, off.y + y1 + b, ay.z);
    }
    var uz: array<f32, TVOL_MAX_RANK>;
    for (var d = 0u; d < r2; d = d + 1u) {
        uz[d] = tvol_mix(header.dtype, off.z + z0 + d, off.z + z1 + d, az.z);
    }

    var acc = 0.0;
    for (var d = 0u; d < r2; d = d + 1u) {
        var sum_b = 0.0;
        for (var b = 0u; b < r1; b = b + 1u) {
            let g_base = off.w + r0 * (b + r1 * (d + r2 * channel));
            sum_b = fma(tvol_dot_row(header.dtype, g_base, r0, &ux), uy[b], sum_b);
        }
        acc = fma(sum_b, uz[d], acc);
    }
    return acc;
}

fn tvol_sample_tucker4(
    header: TvolHeader,
    ax: vec3<f32>,
    ay: vec3<f32>,
    az: vec3<f32>,
    at: vec3<f32>,
    channel: u32,
) -> f32 {
    let r0 = header.r0;
    let r1 = header.r1;
    let r2 = header.r2;
    let r3 = header.r3;
    let off = tvol_tucker_offsets(header);
    let off_ut = off.w;
    let off_g = off_ut + header.nt * r3;
    let x0 = u32(ax.x) * r0;
    let x1 = u32(ax.y) * r0;
    let y0 = u32(ay.x) * r1;
    let y1 = u32(ay.y) * r1;
    let z0 = u32(az.x) * r2;
    let z1 = u32(az.y) * r2;
    let t0 = u32(at.x) * r3;
    let t1 = u32(at.y) * r3;

    var ux: array<f32, TVOL_MAX_RANK>;
    for (var a = 0u; a < r0; a = a + 1u) {
        ux[a] = tvol_mix(header.dtype, off.x + x0 + a, off.x + x1 + a, ax.z);
    }
    var uy: array<f32, TVOL_MAX_RANK>;
    for (var b = 0u; b < r1; b = b + 1u) {
        uy[b] = tvol_mix(header.dtype, off.y + y0 + b, off.y + y1 + b, ay.z);
    }
    var uz: array<f32, TVOL_MAX_RANK>;
    for (var d = 0u; d < r2; d = d + 1u) {
        uz[d] = tvol_mix(header.dtype, off.z + z0 + d, off.z + z1 + d, az.z);
    }
    var ut: array<f32, TVOL_MAX_RANK>;
    for (var e = 0u; e < r3; e = e + 1u) {
        ut[e] = tvol_mix(header.dtype, off_ut + t0 + e, off_ut + t1 + e, at.z);
    }

    var acc = 0.0;
    for (var e = 0u; e < r3; e = e + 1u) {
        var sum_d = 0.0;
        for (var d = 0u; d < r2; d = d + 1u) {
            var sum_b = 0.0;
            for (var b = 0u; b < r1; b = b + 1u) {
                let g_base = off_g + r0 * (b + r1 * (d + r2 * (e + r3 * channel)));
                sum_b = fma(tvol_dot_row(header.dtype, g_base, r0, &ux), uy[b], sum_b);
            }
            sum_d = fma(sum_b, uz[d], sum_d);
        }
        acc = fma(sum_d, ut[e], acc);
    }
    return acc;
}

// ---------------------------------------------------------------------------
// Tensor-Train: mix the two adjacent core slices per axis, then contract once.
// ---------------------------------------------------------------------------

fn tvol_sample_tt3(
    header: TvolHeader,
    ax: vec3<f32>,
    ay: vec3<f32>,
    az: vec3<f32>,
    channel: u32,
) -> f32 {
    let r1 = header.r0;
    let r2 = header.r1;
    let n_g1 = header.nx * r1;
    let n_g2 = r1 * header.ny * r2;
    let x0 = u32(ax.x) * r1;
    let x1 = u32(ax.y) * r1;
    let y0 = u32(ay.x);
    let y1 = u32(ay.y);
    let z0 = u32(az.x);
    let z1 = u32(az.y);

    // g1 row interpolated along x.
    var u1: array<f32, TVOL_MAX_RANK>;
    for (var a = 0u; a < r1; a = a + 1u) {
        u1[a] = tvol_mix(header.dtype, x0 + a, x1 + a, ax.z);
    }

    // v2[b] = sum_a u1[a] * mix(g2[a, y0, b], g2[a, y1, b], fy)
    var v2: array<f32, TVOL_MAX_RANK>;
    for (var b = 0u; b < r2; b = b + 1u) {
        var acc = 0.0;
        for (var a = 0u; a < r1; a = a + 1u) {
            let i0 = n_g1 + a + r1 * (y0 + header.ny * b);
            let i1 = n_g1 + a + r1 * (y1 + header.ny * b);
            acc = fma(u1[a], tvol_mix(header.dtype, i0, i1, ay.z), acc);
        }
        v2[b] = acc;
    }

    var out = 0.0;
    for (var b = 0u; b < r2; b = b + 1u) {
        let i0 = n_g1 + n_g2 + b + r2 * (z0 + header.nz * channel);
        let i1 = n_g1 + n_g2 + b + r2 * (z1 + header.nz * channel);
        out = fma(v2[b], tvol_mix(header.dtype, i0, i1, az.z), out);
    }
    return out;
}

fn tvol_sample_tt4(
    header: TvolHeader,
    ax: vec3<f32>,
    ay: vec3<f32>,
    az: vec3<f32>,
    at: vec3<f32>,
    channel: u32,
) -> f32 {
    let r1 = header.r0;
    let r2 = header.r1;
    let r3 = header.r2;
    let n_g1 = header.nx * r1;
    let n_g2 = r1 * header.ny * r2;
    let n_g3 = r2 * header.nz * r3;
    let x0 = u32(ax.x) * r1;
    let x1 = u32(ax.y) * r1;
    let y0 = u32(ay.x);
    let y1 = u32(ay.y);
    let z0 = u32(az.x);
    let z1 = u32(az.y);
    let t0 = u32(at.x);
    let t1 = u32(at.y);

    var u1: array<f32, TVOL_MAX_RANK>;
    for (var a = 0u; a < r1; a = a + 1u) {
        u1[a] = tvol_mix(header.dtype, x0 + a, x1 + a, ax.z);
    }

    var v2: array<f32, TVOL_MAX_RANK>;
    for (var b = 0u; b < r2; b = b + 1u) {
        var acc = 0.0;
        for (var a = 0u; a < r1; a = a + 1u) {
            let i0 = n_g1 + a + r1 * (y0 + header.ny * b);
            let i1 = n_g1 + a + r1 * (y1 + header.ny * b);
            acc = fma(u1[a], tvol_mix(header.dtype, i0, i1, ay.z), acc);
        }
        v2[b] = acc;
    }

    var v3: array<f32, TVOL_MAX_RANK>;
    for (var d = 0u; d < r3; d = d + 1u) {
        var acc = 0.0;
        for (var b = 0u; b < r2; b = b + 1u) {
            let i0 = n_g1 + n_g2 + b + r2 * (z0 + header.nz * d);
            let i1 = n_g1 + n_g2 + b + r2 * (z1 + header.nz * d);
            acc = fma(v2[b], tvol_mix(header.dtype, i0, i1, az.z), acc);
        }
        v3[d] = acc;
    }

    var out = 0.0;
    for (var d = 0u; d < r3; d = d + 1u) {
        let i0 = n_g1 + n_g2 + n_g3 + d + r3 * (t0 + header.nt * channel);
        let i1 = n_g1 + n_g2 + n_g3 + d + r3 * (t1 + header.nt * channel);
        out = fma(v3[d], tvol_mix(header.dtype, i0, i1, at.z), out);
    }
    return out;
}

fn tvol_sample_grid(header: TvolHeader, grid: vec3<f32>, channel: u32) -> f32 {
    let ax = tvol_axis_lerp(grid.x, header.nx);
    let ay = tvol_axis_lerp(grid.y, header.ny);
    let az = tvol_axis_lerp(grid.z, header.nz);
    if header.method == 1u {
        return tvol_sample_tucker3(header, ax, ay, az, channel);
    }
    return tvol_sample_tt3(header, ax, ay, az, channel);
}

fn tvol_sample_world(header: TvolHeader, pos: vec3<f32>, channel: u32) -> f32 {
    return tvol_sample_grid(header, tvol_world_to_grid(pos, header), channel);
}

// ---------------------------------------------------------------------------
// 4D (animated) volumes.
// ---------------------------------------------------------------------------

/// Quadrilinear sample in grid coordinates `(x, y, z, t)`.
fn tvol_sample_grid4(header: TvolHeader, grid: vec4<f32>, channel: u32) -> f32 {
    let ax = tvol_axis_lerp(grid.x, header.nx);
    let ay = tvol_axis_lerp(grid.y, header.ny);
    let az = tvol_axis_lerp(grid.z, header.nz);
    if header.nt <= 1u {
        if header.method == 1u {
            return tvol_sample_tucker3(header, ax, ay, az, channel);
        }
        return tvol_sample_tt3(header, ax, ay, az, channel);
    }
    let at = tvol_axis_lerp(grid.w, header.nt);
    if header.method == 1u {
        return tvol_sample_tucker4(header, ax, ay, az, at, channel);
    }
    return tvol_sample_tt4(header, ax, ay, az, at, channel);
}

/// Sample in world space at normalized time `time01` in `[0, 1]`.
fn tvol_sample_world4(header: TvolHeader, pos: vec3<f32>, time01: f32, channel: u32) -> f32 {
    let grid = tvol_world_to_grid(pos, header);
    let gt = clamp(time01, 0.0, 1.0) * f32(max(header.nt, 1u) - 1u);
    return tvol_sample_grid4(header, vec4<f32>(grid, gt), channel);
}
