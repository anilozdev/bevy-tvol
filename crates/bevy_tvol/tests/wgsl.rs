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

/// Import path of the shared sampler, matching the embedded shader path
/// registered by `TvolPlugin`.
const TVOL_SAMPLE_IMPORT: &str = "bevy_tvol::shaders::tvol_sample";

/// Compile an example shader as WESL against the shared `tvol_sample.wgsl`
/// module and return the composed WGSL.
///
/// This fails if the example stops importing the shared sampler or starts
/// declaring its own `tvol_*` helpers again, so the examples cannot drift from
/// the crate's sampler unnoticed.
fn compile_example(source: &str, module: &str, label: &str) -> String {
    assert!(
        source.contains(&format!("import {TVOL_SAMPLE_IMPORT}")),
        "{label} must import the shared sampler from {TVOL_SAMPLE_IMPORT}"
    );
    assert!(
        !source.contains("fn tvol_"),
        "{label} must not duplicate sampler functions from tvol_sample.wgsl"
    );
    let material_group = bevy::pbr::MATERIAL_BIND_GROUP_INDEX;
    assert!(
        source.contains(&format!("@group({material_group})")),
        "{label} must bind material resources at group {material_group}"
    );

    let lib = include_str!("../shaders/tvol_sample.wgsl");
    let root: wesl::syntax::ModulePath = format!("package::{module}").parse().unwrap();
    let mut resolver = wesl::resolver::VirtualResolver::new();
    resolver.add_module(TVOL_SAMPLE_IMPORT.parse().unwrap(), lib.into());
    resolver.add_module(root.clone(), source.into());

    // Match the options Bevy's shader cache uses for WESL assets.
    let options = wesl::CompileOptions {
        imports: true,
        condcomp: true,
        visibility: false,
        ..Default::default()
    };
    let compiled = wesl::compile(&root, &options, &resolver)
        .unwrap_or_else(|e| panic!("{label} failed WESL compilation: {e}"));
    compiled.syntax.to_string()
}

#[test]
fn tvol_decompress_wgsl_validates() {
    let source = include_str!("../shaders/tvol_decompress.wgsl");
    validate_wgsl(source, "tvol_decompress.wgsl");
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
    let source = include_str!("../assets/shaders/volumetric_sdf.wesl");
    let composed = compile_example(source, "volumetric_sdf", "volumetric_sdf.wesl");
    validate_wgsl(&composed, "volumetric_sdf.wesl");
}

#[test]
fn animated_smoke_4d_example_shader_validates() {
    let source = include_str!("../assets/shaders/animated_smoke_4d.wesl");
    let composed = compile_example(source, "animated_smoke_4d", "animated_smoke_4d.wesl");
    validate_wgsl(&composed, "animated_smoke_4d.wesl");
}

#[test]
fn streaming_cache_4d_example_shader_validates() {
    let source = include_str!("../assets/shaders/streaming_cache_4d.wesl");
    validate_wgsl(source, "streaming_cache_4d.wesl");
}
