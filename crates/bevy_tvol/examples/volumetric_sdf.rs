//! Load a compressed `.tvol` SDF and raymarch it with on-the-fly WGSL sampling.
//!
//! Controls: arrow keys orbit the camera, +/- zoom, and the on-screen overlay
//! reports dense vs compressed VRAM once the asset is bound.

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
        .init_resource::<Orbit>()
        .add_systems(Startup, (ensure_demo_asset, setup).chain())
        .add_systems(
            Update,
            (bind_loaded_volume, update_draw_params, orbit_camera).chain(),
        )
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
    overlay: Option<Entity>,
    bound: bool,
}

#[derive(Resource)]
struct Orbit {
    yaw: f32,
    pitch: f32,
    radius: f32,
}

impl Default for Orbit {
    fn default() -> Self {
        Self {
            yaw: 0.7,
            pitch: 0.45,
            radius: 4.0,
        }
    }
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
    let header = buffers.add(ShaderBuffer::from(vec![0u32; 20]));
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

    let overlay = commands
        .spawn((
            Text::new("loading .tvol ..."),
            TextFont {
                font_size: bevy::text::FontSize::Px(18.0),
                ..default()
            },
            TextColor(Color::WHITE),
            Node {
                position_type: PositionType::Absolute,
                top: Val::Px(10.0),
                left: Val::Px(10.0),
                ..default()
            },
        ))
        .id();

    commands.insert_resource(DemoHandles {
        volume,
        material,
        overlay: Some(overlay),
        bound: false,
    });
}

fn bind_loaded_volume(
    mut handles: ResMut<DemoHandles>,
    volumes: Res<Assets<TvolAsset>>,
    mut materials: ResMut<Assets<TvolMaterial>>,
    mut buffers: ResMut<Assets<ShaderBuffer>>,
    mut texts: Query<&mut Text>,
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

        let dims = asset.data.volume.dims();
        let frames = asset.data.volume.frames();
        let channels = asset.data.volume.channels();
        let dense_values = dims[0] * dims[1] * dims[2] * frames * channels;
        let params = asset.data.volume.compressed_param_count();
        let compressed_f16 = params * 2;
        let dense_f32 = dense_values * 4;
        let dense_f16 = dense_values * 2;
        let summary = format!(
            "dims {dims:?} x{frames} ch{channels}\n\
             dense  f32 {:>10} B / f16 {:>10} B\n\
             .tvol  f16 {:>10} B  ({} params)\n\
             saving {:.1}x vs dense f32, {:.1}x vs dense f16",
            dense_f32,
            dense_f16,
            compressed_f16,
            params,
            dense_f32 as f64 / compressed_f16 as f64,
            dense_f16 as f64 / compressed_f16 as f64,
        );
        info!("bound compressed .tvol:\n{summary}");
        if let Some(entity) = handles.overlay {
            if let Ok(mut text) = texts.get_mut(entity) {
                *text = Text::new(summary);
            }
        }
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

fn orbit_camera(
    keys: Res<ButtonInput<KeyCode>>,
    time: Res<Time>,
    mut orbit: ResMut<Orbit>,
    mut cameras: Query<&mut Transform, With<Camera3d>>,
) {
    let dt = time.delta_secs();
    let angular = 1.4 * dt;
    if keys.pressed(KeyCode::ArrowLeft) || keys.pressed(KeyCode::KeyA) {
        orbit.yaw -= angular;
    }
    if keys.pressed(KeyCode::ArrowRight) || keys.pressed(KeyCode::KeyD) {
        orbit.yaw += angular;
    }
    if keys.pressed(KeyCode::ArrowUp) || keys.pressed(KeyCode::KeyW) {
        orbit.pitch = (orbit.pitch + angular).min(1.5);
    }
    if keys.pressed(KeyCode::ArrowDown) || keys.pressed(KeyCode::KeyS) {
        orbit.pitch = (orbit.pitch - angular).max(-1.5);
    }
    if keys.pressed(KeyCode::Equal) || keys.pressed(KeyCode::KeyE) {
        orbit.radius = (orbit.radius - 2.0 * dt).max(1.8);
    }
    if keys.pressed(KeyCode::Minus) || keys.pressed(KeyCode::KeyQ) {
        orbit.radius = (orbit.radius + 2.0 * dt).min(12.0);
    }

    let offset = Vec3::new(
        orbit.radius * orbit.pitch.cos() * orbit.yaw.sin(),
        orbit.radius * orbit.pitch.sin(),
        orbit.radius * orbit.pitch.cos() * orbit.yaw.cos(),
    );
    if let Ok(mut transform) = cameras.single_mut() {
        *transform = Transform::from_translation(offset).looking_at(Vec3::ZERO, Vec3::Y);
    }
}
