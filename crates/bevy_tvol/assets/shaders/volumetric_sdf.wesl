// Example material shader: raymarch a Tucker/TT compressed SDF.
//
// The sampling helpers come from the shared `tvol_sample.wgsl` library,
// registered by `TvolPlugin` as the WESL module
// `bevy_tvol::shaders::tvol_sample`, so this example cannot drift from the
// factor-space sampler used by the crate.

import bevy_tvol::shaders::tvol_sample::{TvolHeader, tvol_sample_world};

struct DrawParams {
    view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    model: mat4x4<f32>,
    inv_model: mat4x4<f32>,
    albedo: vec4<f32>,
}

// Material bindings live in group 3 in Bevy 0.20
// (`bevy::pbr::MATERIAL_BIND_GROUP_INDEX`).
@group(3) @binding(0) var<storage, read> tvol_header_words: array<u32>;
@group(3) @binding(1) var<storage, read> tvol_data: array<u32>;
@group(3) @binding(2) var<uniform> draw: DrawParams;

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

fn sdf_normal(header: TvolHeader, p: vec3<f32>) -> vec3<f32> {
    let e = 0.01;
    let dx = tvol_sample_world(header, p + vec3<f32>(e, 0.0, 0.0), 0u)
        - tvol_sample_world(header, p - vec3<f32>(e, 0.0, 0.0), 0u);
    let dy = tvol_sample_world(header, p + vec3<f32>(0.0, e, 0.0), 0u)
        - tvol_sample_world(header, p - vec3<f32>(0.0, e, 0.0), 0u);
    let dz = tvol_sample_world(header, p + vec3<f32>(0.0, 0.0, e), 0u)
        - tvol_sample_world(header, p - vec3<f32>(0.0, 0.0, e), 0u);
    return normalize(vec3<f32>(dx, dy, dz));
}

@fragment
fn fragment(v: VertexOut) -> @location(0) vec4<f32> {
    // WESL strips main-module declarations that are only referenced from
    // imported modules; this keeps the sampler's data binding alive.
    let _tvol_data_len = arrayLength(&tvol_data);
    let header = load_header();
    let cam = draw.camera_pos.xyz;
    var dir = normalize(v.world_position - cam);
    var t = 0.0;
    var hit = false;
    var p = cam;
    for (var i = 0; i < 96; i = i + 1) {
        p = cam + dir * t;
        let local = (draw.inv_model * vec4<f32>(p, 1.0)).xyz;
        // Volume domain is authored in local cube space [-1,1]^3.
        let d = tvol_sample_world(header, local, 0u);
        if d < 0.002 {
            hit = true;
            break;
        }
        t = t + max(d, 0.01);
        if t > 8.0 {
            break;
        }
    }
    if !hit {
        discard;
    }
    let local = (draw.inv_model * vec4<f32>(p, 1.0)).xyz;
    let n = sdf_normal(header, local);
    let light = normalize(vec3<f32>(0.4, 0.8, 0.3));
    let ndotl = max(dot(n, light), 0.0);
    let color = draw.albedo.xyz * (0.18 + 0.82 * ndotl);
    return vec4<f32>(color, 1.0);
}
