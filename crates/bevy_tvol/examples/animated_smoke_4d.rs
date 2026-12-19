//! Raymarch a compressed 4D animated smoke `.tvol` with continuous temporal
//! looping and an orbit camera.
//!
//! Controls: arrow keys / WASD orbit, +/- or Q/E zoom, Space pauses time.
//! The overlay reports dense vs `.tvol` VRAM once the asset is bound.

use std::fs;
use std::path::PathBuf;

use bevy::pbr::MaterialPlugin;
use bevy::prelude::*;
use bevy::render::render_resource::{AsBindGroup, ShaderType};
use bevy::render::storage::ShaderBuffer;
use bevy::shader::ShaderRef;
use bevy_tvol::material::shader_buffers_from_asset;
use bevy_tvol::{TvolAsset, TvolPlugin};
use tvol_core::fields::animated_smoke;
use tvol_core::{
    compress_tucker4, serialize_tvol, CompressTarget4, CompressedVolume, StorageDtype,
    TvolAssetData,
};

/// Seconds per full animation loop. The smoke field is periodic in time, so
/// wrapping `time01` at the loop boundary is seamless.
const LOOP_SECONDS: f32 = 8.0;

fn main() {
    App::new()
        .add_plugins(DefaultPlugins.set(AssetPlugin {
            file_path: asset_root(),
            ..default()
        }))
        .add_plugins(TvolPlugin)
        .add_plugins(MaterialPlugin::<SmokeMaterial>::default())
        .init_resource::<Orbit>()
        .init_resource::<Clock>()
        .add_systems(Startup, (ensure_smoke_asset, setup).chain())
        .add_systems(
            Update,
            (
                bind_loaded_volume,
                animate_time,
                update_params,
                orbit_camera,
            )
                .chain(),
        )
        .run();
}

fn asset_root() -> String {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("assets")
        .to_string_lossy()
        .into_owned()
}

fn smoke_asset_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("assets/animated_smoke_4d.tvol")
}

/// The repository ships a pre-compressed asset. If it is missing (fresh
/// checkout or deleted), regenerate it; this is slow in debug builds.
fn ensure_smoke_asset() {
    let path = smoke_asset_path();
    if path.exists() {
        return;
    }
    eprintln!("animated_smoke_4d.tvol missing, compressing (slow in debug, use --release) ...");
    let volume = animated_smoke([64, 64, 64], 16);
    let compressed =
        compress_tucker4(&volume, CompressTarget4::Ranks([8, 8, 8, 6])).expect("compress smoke");
    let asset = TvolAssetData::new(CompressedVolume::Tucker4(compressed), StorageDtype::F16)
        .with_domain([-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]);
    fs::create_dir_all(path.parent().unwrap()).ok();
    fs::write(&path, serialize_tvol(&asset)).expect("write smoke .tvol");
}

/// Per-draw parameters for the smoke material.
#[derive(Clone, Copy, Debug, ShaderType)]
struct SmokeParams {
    view_proj: Mat4,
    camera_pos: Vec4,
    model: Mat4,
    inv_model: Mat4,
    time: f32,
    density: f32,
    _pad0: Vec2,
}

#[derive(Asset, TypePath, AsBindGroup, Debug, Clone)]
struct SmokeMaterial {
    #[storage(0, read_only)]
    header: Handle<ShaderBuffer>,
    #[storage(1, read_only)]
    data: Handle<ShaderBuffer>,
    #[uniform(2)]
    params: SmokeParams,
}

impl Material for SmokeMaterial {
    fn vertex_shader() -> ShaderRef {
        "shaders/animated_smoke_4d.wesl".into()
    }

    fn fragment_shader() -> ShaderRef {
        "shaders/animated_smoke_4d.wesl".into()
    }
}

#[derive(Resource)]
struct SmokeHandles {
    volume: Handle<TvolAsset>,
    material: Handle<SmokeMaterial>,
    overlay: Entity,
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
            pitch: 0.35,
            radius: 3.6,
        }
    }
}

#[derive(Resource, Default)]
struct Clock {
    elapsed: f32,
    paused: bool,
}

fn setup(
    mut commands: Commands,
    asset_server: Res<AssetServer>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<SmokeMaterial>>,
    mut buffers: ResMut<Assets<ShaderBuffer>>,
) {
    let volume = asset_server.load("animated_smoke_4d.tvol");
    // Placeholder buffers until the `.tvol` asset finishes loading.
    let header = buffers.add(ShaderBuffer::from(vec![0u32; 20]));
    let data = buffers.add(ShaderBuffer::from(vec![0u32; 4]));
    let material = materials.add(SmokeMaterial {
        header,
        data,
        params: SmokeParams {
            view_proj: Mat4::IDENTITY,
            camera_pos: Vec4::ZERO,
            model: Mat4::IDENTITY,
            inv_model: Mat4::IDENTITY,
            time: 0.0,
            density: 3.5,
            _pad0: Vec2::ZERO,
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
            Text::new("loading 4D smoke .tvol ..."),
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

    commands.insert_resource(SmokeHandles {
        volume,
        material,
        overlay,
        bound: false,
    });
}

fn bind_loaded_volume(
    mut handles: ResMut<SmokeHandles>,
    volumes: Res<Assets<TvolAsset>>,
    mut materials: ResMut<Assets<SmokeMaterial>>,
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
        let params = asset.data.volume.compressed_param_count();
        let dense_f32 = dims[0] * dims[1] * dims[2] * frames * 4;
        let dense_f16 = dense_f32 / 2;
        let tvol_f16 = params * 2;
        let summary = format!(
            "dims {dims:?} x{frames} (4D animated smoke)\n\
             dense  f32 {:>10} B / f16 {:>10} B\n\
             .tvol  f16 {:>10} B  ({} params)\n\
             saving {:.1}x vs dense f32, {:.1}x vs dense f16\n\
             Space pauses time, arrows orbit, +/- zoom",
            dense_f32,
            dense_f16,
            tvol_f16,
            params,
            dense_f32 as f64 / tvol_f16 as f64,
            dense_f16 as f64 / tvol_f16 as f64,
        );
        info!("bound compressed 4D smoke .tvol:\n{summary}");
        if let Ok(mut text) = texts.get_mut(handles.overlay) {
            *text = Text::new(summary);
        }
    }
}

fn animate_time(time: Res<Time>, keys: Res<ButtonInput<KeyCode>>, mut clock: ResMut<Clock>) {
    if keys.just_pressed(KeyCode::Space) {
        clock.paused = !clock.paused;
    }
    if !clock.paused {
        clock.elapsed += time.delta_secs();
    }
}

fn update_params(
    handles: Res<SmokeHandles>,
    clock: Res<Clock>,
    mut materials: ResMut<Assets<SmokeMaterial>>,
    cameras: Query<(&Camera, &GlobalTransform), With<Camera3d>>,
    cubes: Query<&GlobalTransform, With<MeshMaterial3d<SmokeMaterial>>>,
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
    material.params.time = (clock.elapsed / LOOP_SECONDS).fract();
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
