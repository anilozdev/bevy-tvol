use bevy::prelude::*;
use bevy::render::render_asset::RenderAssetPlugin;
use bevy::render::storage::ShaderBuffer;

use crate::asset::TvolAsset;
use crate::gpu::GpuTvol;
use crate::loader::TvolLoader;
use crate::material::TvolMaterial;

/// Registers `.tvol` loading, GPU upload, and the volumetric material.
pub struct TvolPlugin;

impl Plugin for TvolPlugin {
    fn build(&self, app: &mut App) {
        let _ = include_str!("../shaders/tvol_sample.wgsl");
        app.init_asset::<TvolAsset>()
            .init_asset::<ShaderBuffer>()
            .init_asset_loader::<TvolLoader>()
            .add_plugins(RenderAssetPlugin::<GpuTvol>::default())
            .add_plugins(bevy::pbr::MaterialPlugin::<TvolMaterial>::default());
    }
}
