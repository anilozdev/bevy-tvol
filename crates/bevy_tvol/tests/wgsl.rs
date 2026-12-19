fn validate_wgsl(source: &str, label: &str) {
    let module = naga::front::wgsl::parse_str(source).unwrap_or_else(|e| {
        panic!("{label} failed to parse: {e}");
    });
    let mut validator = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    );
    validator
        .validate(&module)
        .unwrap_or_else(|e| panic!("{label} failed validation: {e}"));
}

#[test]
fn tvol_sample_wgsl_parses_with_required_bindings() {
    let lib = include_str!("../shaders/tvol_sample.wgsl");
    let wrapped = format!(
        "{lib}\n
@group(2) @binding(0) var<uniform> tvol_header: TvolHeader;
@group(2) @binding(1) var<storage, read> tvol_data: array<u32>;

@fragment
fn probe() -> @location(0) vec4<f32> {{
    let v = tvol_sample_world(tvol_header, vec3<f32>(0.0, 0.0, 0.0), 0u);
    let v4 = tvol_sample_world4(tvol_header, vec3<f32>(0.0, 0.0, 0.0), 0.5, 0u);
    return vec4<f32>(v, v4, v, 1.0);
}}
"
    );
    validate_wgsl(&wrapped, "tvol_sample.wgsl");
}

#[test]
fn tvol_sample_wgsl_4d_grid_probe_validates() {
    let lib = include_str!("../shaders/tvol_sample.wgsl");
    let wrapped = format!(
        "{lib}\n
@group(0) @binding(0) var<uniform> tvol_header: TvolHeader;
@group(0) @binding(1) var<storage, read> tvol_data: array<u32>;

@fragment
fn probe4() -> @location(0) vec4<f32> {{
    let g = vec4<f32>(3.5, 4.25, 5.75, 7.5);
    let a = tvol_sample_grid4(tvol_header, g, 0u);
    return vec4<f32>(a, a, a, 1.0);
}}
"
    );
    validate_wgsl(&wrapped, "tvol_sample.wgsl 4D");
}

#[test]
fn volumetric_sdf_example_shader_validates() {
    let source = include_str!("../assets/shaders/volumetric_sdf.wgsl");
    validate_wgsl(source, "volumetric_sdf.wgsl");
}

#[test]
fn animated_smoke_4d_example_shader_validates() {
    let source = include_str!("../assets/shaders/animated_smoke_4d.wgsl");
    validate_wgsl(source, "animated_smoke_4d.wgsl");
}
