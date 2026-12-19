// Streaming 4D smoke raymarcher for the v0.5 Texture3D cache. Bindings come
// from `CacheSmokeMaterial`: one R32Float Texture3D holding the current frame
// (decompressed on the GPU from the `.tvol` payload) plus draw parameters.
//
// Material bindings live in group 3 in Bevy 0.20
// (`bevy::pbr::MATERIAL_BIND_GROUP_INDEX`).

struct DrawParams {
    view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    model: mat4x4<f32>,
    inv_model: mat4x4<f32>,
    density: f32,
    _pad: vec3<f32>,
}

@group(3) @binding(0) var cache_tex: texture_3d<f32>;
@group(3) @binding(1) var cache_sampler: sampler;
@group(3) @binding(2) var<uniform> draw: DrawParams;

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
    let local_cam = (draw.inv_model * vec4<f32>(draw.camera_pos.xyz, 1.0)).xyz;
    let local_hit = (draw.inv_model * vec4<f32>(v.world_position, 1.0)).xyz;
    let dir = normalize(local_hit - local_cam);
    let n = vec3<f32>(textureDimensions(cache_tex));

    let steps = 64;
    let dt = 2.6 / f32(steps);
    var color = vec3<f32>(0.0);
    var trans = 1.0;
    for (var i = 0; i < steps; i = i + 1) {
        let p = local_hit + dir * (f32(i) * dt);
        if (all(abs(p) <= vec3<f32>(1.0))) {
            // Domain [-1, 1] -> hardware-filtered Texture3D fetch.
            let g = clamp(p * 0.5 + 0.5, vec3<f32>(0.0), vec3<f32>(1.0)) * (n - vec3<f32>(1.0));
            let d = textureSampleLevel(cache_tex, cache_sampler, (g + vec3<f32>(0.5)) / n, 0.0).r;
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
