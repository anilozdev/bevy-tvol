//! Load a compressed `.tvol` SDF and raymarch it with on-the-fly WGSL sampling.

use std::fs;
use std::path::PathBuf;

use bevy::prelude::*;
use bevy::render::storage::ShaderBuffer;
use bevy_tvol::material::shader_buffers_from_asset;
use bevy_tvol::{TvolAsset, TvolDrawParams, TvolMaterial, TvolPlugin};
use tvol_core::fields::sdf_smooth_scene;
use tvol_core::{
    compress_tucker, serialize_tvol, CompressTarget, CompressedVolume, StorageDtype, TvolAssetData,
};

fn main() {
    App::new()
        .add_plugins(DefaultPlugins.set(AssetPlugin {
            file_path: asset_root(),
            ..default()
        }))
        .add_plugins(TvolPlugin)
        .add_systems(Startup, (ensure_demo_asset, setup).chain())
        .add_systems(Update, (bind_loaded_volume, update_draw_params).chain())
        .run();
}

fn asset_root() -> String {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("assets")
        .to_string_lossy()
        .into_owned()
}

fn demo_asset_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("assets/demo_sdf.tvol")
}

fn ensure_demo_asset() {
    let path = demo_asset_path();
    if path.exists() {
        return;
    }
    let volume = sdf_smooth_scene([48, 48, 48]);
    let compressed = compress_tucker(&volume, CompressTarget::Ranks([8, 8, 8])).expect("compress");
    let asset = TvolAssetData::new(CompressedVolume::Tucker(compressed), StorageDtype::F16)
        .with_domain([-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]);
    fs::create_dir_all(path.parent().unwrap()).ok();
    fs::write(&path, serialize_tvol(&asset)).expect("write demo .tvol");
}

#[derive(Resource)]
struct DemoHandles {
    volume: Handle<TvolAsset>,
    material: Handle<TvolMaterial>,
    bound: bool,
}

fn setup(
    mut commands: Commands,
    asset_server: Res<AssetServer>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<TvolMaterial>>,
    mut buffers: ResMut<Assets<ShaderBuffer>>,
) {
    let volume = asset_server.load("demo_sdf.tvol");
    // Placeholder buffers until the `.tvol` asset finishes loading.
    let header = buffers.add(ShaderBuffer::from(vec![0u32; 18]));
    let data = buffers.add(ShaderBuffer::from(vec![0u32; 4]));
    let material = materials.add(TvolMaterial {
        header,
        data,
        params: TvolDrawParams {
            view_proj: Mat4::IDENTITY,
            camera_pos: Vec4::ZERO,
            model: Mat4::IDENTITY,
            inv_model: Mat4::IDENTITY,
            albedo: Vec4::new(0.82, 0.55, 0.32, 1.0),
        },
    });

    commands.spawn((
        Mesh3d(meshes.add(Cuboid::from_length(2.0))),
        MeshMaterial3d(material.clone()),
        Transform::IDENTITY,
    ));
    commands.spawn((
        Camera3d::default(),
        Transform::from_xyz(2.4, 1.6, 2.8).looking_at(Vec3::ZERO, Vec3::Y),
    ));
    commands.spawn((
        DirectionalLight::default(),
        Transform::from_xyz(3.0, 6.0, 2.0).looking_at(Vec3::ZERO, Vec3::Y),
    ));
    commands.insert_resource(DemoHandles {
        volume,
        material,
        bound: false,
    });
}

fn bind_loaded_volume(
    mut handles: ResMut<DemoHandles>,
    volumes: Res<Assets<TvolAsset>>,
    mut materials: ResMut<Assets<TvolMaterial>>,
    mut buffers: ResMut<Assets<ShaderBuffer>>,
) {
    if handles.bound {
        return;
    }
    let Some(asset) = volumes.get(&handles.volume) else {
        return;
    };
    let (header, data) = shader_buffers_from_asset(asset, &mut buffers);
    if let Some(mut material) = materials.get_mut(&handles.material) {
        material.header = header;
        material.data = data;
        handles.bound = true;
        info!(
            "bound compressed .tvol ({} channels, dims {:?})",
            asset.data.volume.channels(),
            asset.data.volume.dims()
        );
    }
}

fn update_draw_params(
    handles: Res<DemoHandles>,
    mut materials: ResMut<Assets<TvolMaterial>>,
    cameras: Query<(&Camera, &GlobalTransform), With<Camera3d>>,
    cubes: Query<&GlobalTransform, With<MeshMaterial3d<TvolMaterial>>>,
) {
    let Some(mut material) = materials.get_mut(&handles.material) else {
        return;
    };
    let Ok((camera, cam_tf)) = cameras.single() else {
        return;
    };
    let Ok(cube_tf) = cubes.single() else {
        return;
    };
    let view = cam_tf.to_matrix().inverse();
    let proj = camera.clip_from_view();
    material.params.view_proj = proj * view;
    material.params.camera_pos = cam_tf.translation().extend(1.0);
    material.params.model = cube_tf.to_matrix();
    material.params.inv_model = cube_tf.to_matrix().inverse();
}
