// Animated 4D smoke raymarcher for the compressed `.tvol` storage-buffer
// sampler. The sampling helpers come from the shared `tvol_sample.wgsl`
// library, registered by `TvolPlugin` as the WESL module
// `bevy_tvol::shaders::tvol_sample`, so this example cannot drift from the
// factor-space sampler used by the crate.
//
// Bindings (group 3, supplied by `SmokeMaterial`):
//   tvol_header_words : the 20-word TvolHeader as u32 bits
//   tvol_data         : compressed factors/cores (f32 bits or packed f16 pairs)
//   draw              : camera matrices plus normalized time and density

import bevy_tvol::shaders::tvol_sample::{TvolHeader, tvol_sample_world4};

struct DrawParams {
    view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    model: mat4x4<f32>,
    inv_model: mat4x4<f32>,
    time: f32,
    density: f32,
    _pad0: vec2<f32>,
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
    // WESL strips main-module declarations that are only referenced from
    // imported modules; this keeps the sampler's data binding alive.
    let _tvol_data_len = arrayLength(&tvol_data);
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
