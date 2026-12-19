//! Streaming Texture3D cache: decompress one frame of a 4D animated smoke
//! `.tvol` into a single reusable `R32Float` Texture3D on the GPU and raymarch
//! it with hardware trilinear filtering.
//!
//! The `.tvol` payload stays small; only ONE 3D frame is resident in the cache
//! texture, and it is re-decompressed by separable compute passes only when
//! the animation time changes.
//!
//! Controls: arrow keys / WASD orbit, +/- or Q/E zoom, Space pauses time.

use std::fs;
use std::path::PathBuf;

use bevy::image::{Image, ImageAddressMode, ImageFilterMode, ImageSampler, ImageSamplerDescriptor};
use bevy::pbr::MaterialPlugin;
use bevy::prelude::*;
use bevy::render::render_resource::{
    AsBindGroup, Extent3d, ShaderType, TextureDimension, TextureFormat,
};
use bevy::shader::ShaderRef;
use bevy_tvol::{TvolAsset, TvolPlugin, TvolStreamingCache};
use tvol_core::fields::animated_smoke;
use tvol_core::{
    compress_tucker4, serialize_tvol, CompressTarget4, CompressedVolume, StorageDtype,
    TvolAssetData,
};

/// Seconds per full animation loop.
const LOOP_SECONDS: f32 = 8.0;

fn main() {
    App::new()
        .add_plugins(DefaultPlugins.set(AssetPlugin {
            file_path: asset_root(),
            ..default()
        }))
        .add_plugins(TvolPlugin)
        .add_plugins(MaterialPlugin::<CacheSmokeMaterial>::default())
        .init_resource::<Orbit>()
        .init_resource::<Clock>()
        .add_systems(Startup, (ensure_smoke_asset, setup).chain())
        .add_systems(
            Update,
            (
                animate_time,
                drive_cache_time,
                bind_cache_image,
                update_params,
                orbit_camera,
                log_cache_state,
                auto_exit,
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

/// Per-draw parameters for the cache material.
#[derive(Clone, Copy, Debug, ShaderType)]
struct CacheParams {
    view_proj: Mat4,
    camera_pos: Vec4,
    model: Mat4,
    inv_model: Mat4,
    density: f32,
    _pad: Vec3,
}

#[derive(Asset, TypePath, AsBindGroup, Debug, Clone)]
struct CacheSmokeMaterial {
    #[texture(0, dimension = "3d")]
    #[sampler(1)]
    cache: Handle<Image>,
    #[uniform(2)]
    params: CacheParams,
}

impl Material for CacheSmokeMaterial {
    fn vertex_shader() -> ShaderRef {
        "shaders/streaming_cache_4d.wesl".into()
    }

    fn fragment_shader() -> ShaderRef {
        "shaders/streaming_cache_4d.wesl".into()
    }
}

#[derive(Resource)]
struct CacheHandles {
    volume: Handle<TvolAsset>,
    cache: Entity,
    material: Handle<CacheSmokeMaterial>,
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
    mut materials: ResMut<Assets<CacheSmokeMaterial>>,
    mut images: ResMut<Assets<Image>>,
) {
    let volume = asset_server.load("animated_smoke_4d.tvol");
    // Placeholder 1x1x1 R32Float texture until the cache image exists.
    let mut placeholder = Image::new_fill(
        Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        },
        TextureDimension::D3,
        &0.0f32.to_le_bytes(),
        TextureFormat::R32Float,
        bevy::asset::RenderAssetUsages::default(),
    );
    placeholder.sampler = ImageSampler::Descriptor(ImageSamplerDescriptor {
        address_mode_u: ImageAddressMode::ClampToEdge,
        address_mode_v: ImageAddressMode::ClampToEdge,
        address_mode_w: ImageAddressMode::ClampToEdge,
        mag_filter: ImageFilterMode::Linear,
        min_filter: ImageFilterMode::Linear,
        mipmap_filter: ImageFilterMode::Nearest,
        ..default()
    });
    let placeholder = images.add(placeholder);

    let material = materials.add(CacheSmokeMaterial {
        cache: placeholder.clone(),
        params: CacheParams {
            view_proj: Mat4::IDENTITY,
            camera_pos: Vec4::ZERO,
            model: Mat4::IDENTITY,
            inv_model: Mat4::IDENTITY,
            density: 3.5,
            _pad: Vec3::ZERO,
        },
    });

    let cache = commands.spawn(TvolStreamingCache::new(volume.clone())).id();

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

    commands.insert_resource(CacheHandles {
        volume,
        cache,
        material,
        overlay,
        bound: false,
    });
}

fn animate_time(time: Res<Time>, keys: Res<ButtonInput<KeyCode>>, mut clock: ResMut<Clock>) {
    if keys.just_pressed(KeyCode::Space) {
        clock.paused = !clock.paused;
    }
    if !clock.paused {
        clock.elapsed += time.delta_secs();
    }
}

/// Feed the animation clock into the streaming cache; the GPU only
/// re-decompresses when the resulting time slice changes.
fn drive_cache_time(
    clock: Res<Clock>,
    handles: Res<CacheHandles>,
    mut caches: Query<&mut TvolStreamingCache>,
) {
    let Ok(mut cache) = caches.get_mut(handles.cache) else {
        return;
    };
    cache.set_time((clock.elapsed / LOOP_SECONDS).fract());
}

fn bind_cache_image(
    mut handles: ResMut<CacheHandles>,
    caches: Query<&TvolStreamingCache>,
    mut materials: ResMut<Assets<CacheSmokeMaterial>>,
    volumes: Res<Assets<TvolAsset>>,
    mut texts: Query<&mut Text>,
) {
    if handles.bound {
        return;
    }
    let Ok(cache) = caches.get(handles.cache) else {
        return;
    };
    let Some(image) = cache.image() else {
        return;
    };
    let Some(mut material) = materials.get_mut(&handles.material) else {
        return;
    };
    material.cache = image.clone();
    handles.bound = true;

    let mut summary = "streaming cache bound".to_string();
    if let Some(asset) = volumes.get(&handles.volume) {
        let dims = asset.data.volume.dims();
        let frames = asset.data.volume.frames();
        let params = asset.data.volume.compressed_param_count();
        let dense_f32 = dims[0] * dims[1] * dims[2] * frames * 4;
        let dense_f16 = dense_f32 / 2;
        let tvol_f16 = params * 2;
        let cache_f32 = dims[0] * dims[1] * dims[2] * 4;
        summary = format!(
            "dims {dims:?} x{frames} (4D animated smoke)\n\
             dense  f32 {:>10} B / f16 {:>10} B\n\
             .tvol  f16 {:>10} B  ({params} params)\n\
             1-frame Texture3D cache {:>10} B (R32Float)\n\
             saving {:.1}x vs dense f32 in the cache\n\
             Space pauses time, arrows orbit, +/- zoom",
            dense_f32,
            dense_f16,
            tvol_f16,
            cache_f32,
            dense_f32 as f64 / (tvol_f16 + cache_f32) as f64,
        );
        info!("bound streaming Texture3D cache:\n{summary}");
    }
    if let Ok(mut text) = texts.get_mut(handles.overlay) {
        *text = Text::new(summary);
    }
}

fn update_params(
    handles: Res<CacheHandles>,
    mut materials: ResMut<Assets<CacheSmokeMaterial>>,
    cameras: Query<(&Camera, &GlobalTransform), With<Camera3d>>,
    cubes: Query<&GlobalTransform, With<MeshMaterial3d<CacheSmokeMaterial>>>,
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

/// Periodic proof that the GPU cache is being re-decompressed as time moves.
fn log_cache_state(
    handles: Res<CacheHandles>,
    caches: Query<&TvolStreamingCache>,
    mut frame: Local<u32>,
) {
    *frame += 1;
    if !(*frame).is_multiple_of(120) {
        return;
    }
    if let Ok(cache) = caches.get(handles.cache) {
        info!(
            "streaming cache: generation {} time {:.3} image_ready {}",
            cache.generation(),
            cache.time,
            cache.image().is_some()
        );
    }
}

/// `TVOL_EXAMPLE_SECONDS=8` closes the window after 8 seconds (used for
/// automated launch checks on a real GPU).
fn auto_exit(time: Res<Time>, mut elapsed: Local<f32>, mut exit: MessageWriter<AppExit>) {
    let Ok(seconds) = std::env::var("TVOL_EXAMPLE_SECONDS") else {
        return;
    };
    let Ok(seconds) = seconds.parse::<f32>() else {
        return;
    };
    *elapsed += time.delta_secs();
    if *elapsed > seconds {
        exit.write(AppExit::Success);
    }
}
