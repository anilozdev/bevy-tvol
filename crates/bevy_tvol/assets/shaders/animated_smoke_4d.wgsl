// Animated 4D smoke raymarcher for the compressed `.tvol` storage-buffer
// sampler. Plain WGSL (no WESL imports), mirroring the 3D + 4D helpers from
// `shaders/tvol_sample.wgsl` in the bevy_tvol crate.
//
// Bindings (group 2, supplied by `SmokeMaterial`):
//   tvol_header_words : the 20-word TvolHeader as u32 bits
//   tvol_data         : compressed factors/cores (f32 bits or packed f16 pairs)
//   draw              : camera matrices plus normalized time and density

struct TvolHeader {
    method: u32,
    dtype: u32,
    channels: u32,
    nx: u32,
    ny: u32,
    nz: u32,
    r0: u32,
    r1: u32,
    r2: u32,
    r3: u32,
    nt: u32,
    _pad: u32,
    domain_min: vec4<f32>,
    domain_max: vec4<f32>,
}

struct DrawParams {
    view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    model: mat4x4<f32>,
    inv_model: mat4x4<f32>,
    time: f32,
    density: f32,
    _pad0: vec2<f32>,
}

@group(2) @binding(0) var<storage, read> tvol_header_words: array<u32>;
@group(2) @binding(1) var<storage, read> tvol_data: array<u32>;
@group(2) @binding(2) var<uniform> draw: DrawParams;

fn header_u32(i: u32) -> u32 {
    return tvol_header_words[i];
}

fn header_f32(i: u32) -> f32 {
    return bitcast<f32>(tvol_header_words[i]);
}

fn load_header() -> TvolHeader {
    var h: TvolHeader;
    h.method = header_u32(0u);
    h.dtype = header_u32(1u);
    h.channels = header_u32(2u);
    h.nx = header_u32(3u);
    h.ny = header_u32(4u);
    h.nz = header_u32(5u);
    h.r0 = header_u32(6u);
    h.r1 = header_u32(7u);
    h.r2 = header_u32(8u);
    h.r3 = header_u32(9u);
    h.nt = header_u32(10u);
    h._pad = header_u32(11u);
    h.domain_min = vec4<f32>(header_f32(12u), header_f32(13u), header_f32(14u), header_f32(15u));
    h.domain_max = vec4<f32>(header_f32(16u), header_f32(17u), header_f32(18u), header_f32(19u));
    return h;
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

fn tvol_reconstruct_tucker(header: TvolHeader, x: u32, y: u32, z: u32, channel: u32) -> f32 {
    let n_ux = header.nx * header.r0;
    let n_uy = header.ny * header.r1;
    let n_uz = header.nz * header.r2;
    let uy_off = n_ux;
    let uz_off = n_ux + n_uy;
    let g_off = n_ux + n_uy + n_uz;
    var acc = 0.0;
    for (var d = 0u; d < header.r2; d = d + 1u) {
        let uz = tvol_load(header.dtype, uz_off + z * header.r2 + d);
        for (var b = 0u; b < header.r1; b = b + 1u) {
            let uy = tvol_load(header.dtype, uy_off + y * header.r1 + b);
            let wyz = uy * uz;
            for (var a = 0u; a < header.r0; a = a + 1u) {
                let ux = tvol_load(header.dtype, x * header.r0 + a);
                let g_index = a + header.r0 * (b + header.r1 * (d + header.r2 * channel));
                let g = tvol_load(header.dtype, g_off + g_index);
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
    if header.nt <= 1u {
        return tvol_reconstruct_voxel(header, x, y, z, channel);
    }
    if header.method == 1u {
        return tvol_reconstruct_tucker4(header, x, y, z, t0, t1, tt, channel);
    }
    return tvol_reconstruct_tt4(header, x, y, z, t0, t1, tt, channel);
}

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

fn tvol_sample_world4(header: TvolHeader, pos: vec3<f32>, time01: f32, channel: u32) -> f32 {
    let grid = tvol_world_to_grid(pos, header);
    let gt = clamp(time01, 0.0, 1.0) * f32(max(header.nt, 1u) - 1u);
    return tvol_sample_grid4(header, vec4<f32>(grid, gt), channel);
}

// ---------------------------------------------------------------------------
// Rendering.
// ---------------------------------------------------------------------------

struct VertexIn {
    @builtin(instance_index) instance_index: u32,
    @location(0) position: vec3<f32>,
}

struct VertexOut {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) world_position: vec3<f32>,
}

@vertex
fn vertex(v: VertexIn) -> VertexOut {
    var out: VertexOut;
    let world = draw.model * vec4<f32>(v.position, 1.0);
    out.world_position = world.xyz;
    out.clip_position = draw.view_proj * world;
    return out;
}

@fragment
fn fragment(v: VertexOut) -> @location(0) vec4<f32> {
    let header = load_header();
    let local_cam = (draw.inv_model * vec4<f32>(draw.camera_pos.xyz, 1.0)).xyz;
    let local_hit = (draw.inv_model * vec4<f32>(v.world_position, 1.0)).xyz;
    let dir = normalize(local_hit - local_cam);

    let steps = 64;
    let dt = 2.6 / f32(steps);
    var color = vec3<f32>(0.0);
    var trans = 1.0;
    for (var i = 0; i < steps; i = i + 1) {
        let p = local_hit + dir * (f32(i) * dt);
        if (all(abs(p) <= vec3<f32>(1.0))) {
            let d = tvol_sample_world4(header, p, draw.time, 0u);
            let a = 1.0 - exp(-d * draw.density * dt);
            let heat = smoothstep(0.05, 0.85, d);
            let ember = mix(vec3<f32>(0.95, 0.45, 0.18), vec3<f32>(1.0, 0.94, 0.80), heat);
            let tint = mix(vec3<f32>(0.20, 0.22, 0.28), ember, heat);
            color = color + trans * a * tint;
            trans = trans * (1.0 - a);
        }
        if (trans < 0.015) {
            break;
        }
    }
    if (trans > 0.985) {
        discard;
    }
    return vec4<f32>(color, 1.0 - trans);
}
