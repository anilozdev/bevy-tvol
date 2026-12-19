use bevy::asset::{load_internal_asset, uuid_handle};
use bevy::prelude::*;
use bevy::render::render_asset::RenderAssetPlugin;
use bevy::render::storage::ShaderBuffer;
use bevy::shader::Shader;

use crate::asset::TvolAsset;
use crate::cache::TvolCachePlugin;
use crate::gpu::GpuTvol;
use crate::loader::TvolLoader;
use crate::material::TvolMaterial;

/// Handle of the shared sampling library, importable from material shaders as
/// `bevy_tvol::shaders::tvol_sample`.
const TVOL_SAMPLE_SHADER_HANDLE: Handle<Shader> =
    uuid_handle!("397cc958-dc11-435f-8774-e3de29d63610");

/// Registers `.tvol` loading, GPU upload, the shared WGSL sampler, and the
/// volumetric material.
pub struct TvolPlugin;

impl Plugin for TvolPlugin {
    fn build(&self, app: &mut App) {
        // Loaded as WESL so material shaders can import it; the source itself
        // is plain WGSL apart from the import statements in the shaders that
        // use it. The embedded path gives it the import path
        // `bevy_tvol::shaders::tvol_sample`.
        load_internal_asset!(
            app,
            TVOL_SAMPLE_SHADER_HANDLE,
            "../shaders/tvol_sample.wgsl",
            |source, _path| Shader::from_wesl(
                source,
                "embedded://bevy_tvol/shaders/tvol_sample.wgsl"
            )
        );
        app.init_asset::<TvolAsset>()
            .init_asset::<ShaderBuffer>()
            .init_asset_loader::<TvolLoader>()
            .add_plugins(RenderAssetPlugin::<GpuTvol>::default())
            .add_plugins(TvolCachePlugin)
            .add_plugins(bevy::pbr::MaterialPlugin::<TvolMaterial>::default());
    }
}
