//! The cameras: the UI camera, the main camera (an orbit camera on the model, in the main view), and the orthographic
//! cameras of the polycube window (rendered to textures, looking as the main camera does).

use super::Objects;
use super::gizmos::world_to_view;
use crate::resources::{Configuration, SolutionResource};
use crate::ui::viewport::ViewResource;
use bevy::camera::visibility::RenderLayers;
use bevy::camera::{CameraOutputMode, RenderTarget, ScalingMode, Viewport};
use bevy::core_pipeline::tonemapping::{DebandDither, Tonemapping};
use bevy::prelude::*;
use bevy::render::render_resource::{BlendState, Extent3d, TextureDescriptor, TextureDimension, TextureFormat, TextureUsages};
use bevy_axes_gizmo::AxesGizmoSyncCamera;
use bevy_egui::{EguiGlobalSettings, PrimaryEguiContext, egui::Rect};
use bevy_orbit_camera::{Controller, LookTransform, OrbitCameraBundle, automatic};
use dualcube::prelude::{HasPosition as _, POLYCUBE};

const DEFAULT_CAMERA_EYE: Vec3 = Vec3::new(25.0, 25.0, 25.0);
const DEFAULT_CAMERA_TEXTURE_SIZE: u32 = 640 * 2;
// The distance of the orthographic cameras to the target: beyond the models (they fit in about [-25, 25]^3), within the
// covers around them (spheres of radius 400).
const ORTHOGRAPHIC_DISTANCE: f32 = 200.;
// The objects shown in the windows (rendered to textures).
const WINDOW_OBJECTS: [Objects; 2] = [Objects::Polycube, Objects::PolycubeMap];
// The room around the polycube in its window (relative to the sphere around it).
const FIT_MARGIN: f32 = 1.02;

#[derive(Component, PartialEq, Eq, Hash, Debug, Copy, Clone, Default)]
pub struct CameraFor(pub Objects);

#[derive(Resource, Default)]
pub struct CameraHandles {
    pub map: rustc_hash::FxHashMap<CameraFor, Handle<Image>>,
}

pub fn setup(mut commands: Commands<'_, '_>, mut egui_global_settings: ResMut<'_, EguiGlobalSettings>, mut images: ResMut<'_, Assets<Image>>, mut handles: ResMut<'_, CameraHandles>, configuration: Res<'_, Configuration>, cameras: Query<'_, '_, Entity, With<Camera>>) {
    for camera in cameras.iter() {
        commands.entity(camera).despawn();
    }

    egui_global_settings.auto_create_primary_context = false;

    let clear_color = ClearColorConfig::Custom(super::clear_color());

    // The UI camera owns the primary egui context and renders no world layers.
    commands.spawn((PrimaryEguiContext, Camera2d, RenderLayers::none(), Camera { order: 1, output_mode: CameraOutputMode::Write { blend_state: Some(BlendState::ALPHA_BLENDING), clear_color: ClearColorConfig::None }, clear_color: ClearColorConfig::Custom(Color::NONE), ..default() }));

    let mut controller = Controller::default();
    configuration.mouse_sensitivity.apply(&mut controller, 1.);
    commands.spawn((Camera3d::default(), Camera { clear_color, ..Default::default() }, AxesGizmoSyncCamera, Tonemapping::None, DebandDither::Disabled, automatic::Marker, OrbitCameraBundle::new(controller, DEFAULT_CAMERA_EYE + Vec3::from(Objects::InputMesh), Vec3::from(Objects::InputMesh), Vec3::Y), CameraFor(Objects::InputMesh)));

    let mut image = Image { texture_descriptor: TextureDescriptor { label: None, size: Extent3d { width: DEFAULT_CAMERA_TEXTURE_SIZE, height: DEFAULT_CAMERA_TEXTURE_SIZE, ..default() }, dimension: TextureDimension::D2, format: TextureFormat::Bgra8UnormSrgb, mip_level_count: 1, sample_count: 1, usage: TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST | TextureUsages::RENDER_ATTACHMENT, view_formats: &[] }, ..default() };
    image.resize(image.texture_descriptor.size);

    for object in WINDOW_OBJECTS {
        let handle = images.add(image.clone());
        handles.map.insert(CameraFor(object), handle.clone());
        commands.spawn((Camera3d::default(), RenderTarget::Image(handle.into()), Camera { clear_color, ..Default::default() }, Projection::Orthographic(OrthographicProjection { scaling_mode: ScalingMode::FixedVertical { viewport_height: 30. }, ..OrthographicProjection::default_3d() }), Tonemapping::None, DebandDither::Disabled, CameraFor(object)));
    }
}

/// The sensitivity of the main camera to the mouse (see `Configuration`); none while the mouse is over the UI (menus,
/// windows).
pub fn update_camera_settings(mut camera_controller: Query<'_, '_, &mut Controller>, configuration: Res<'_, Configuration>, egui_input: Res<'_, bevy_egui::input::EguiWantsInput>, menus: Res<'_, crate::ui::popup::MenuInput>) {
    let Ok(mut main_camera) = camera_controller.single_mut() else {
        warn_once!("No main camera controller");
        return;
    };

    // A locked camera ignores the mouse entirely.
    let active = if configuration.camera_locked || (egui_input.wants_any_pointer_input() && !menus.viewport_press) { 0. } else { 1. };
    configuration.mouse_sensitivity.apply(&mut main_camera, active);
}

pub fn update(configuration: Res<'_, Configuration>, view: Res<'_, ViewResource>, window: Single<'_, '_, &Window>, mut main_camera: Query<'_, '_, (&mut LookTransform, &Transform, &mut Camera), With<Controller>>, mut other_cameras: Query<'_, '_, (&mut Transform, &mut Projection, &mut Camera, &CameraFor), Without<Controller>>, handles: Res<'_, CameraHandles>, mut images: ResMut<'_, Assets<Image>>, solution: Res<'_, SolutionResource>) {
    let (mut look, main_transform, mut main_camera) = main_camera.single_mut().unwrap();

    main_camera.is_active = false;
    if let Some(viewport) = view.main.and_then(|rect| viewport_from_rect(rect, window.physical_size())) {
        main_camera.is_active = true;
        if viewport_changed(main_camera.viewport.as_ref(), &viewport) {
            main_camera.viewport = Some(viewport);
        }
    }

    look.up = configuration.camera_up.normalize();

    // The sub-cameras look as the main camera does, at their own objects. They are orthographic: their distance does not
    // change what they show, so they stay at a fixed distance in front of the target (not at the eye: zoomed in, that
    // is inside the object; zoomed out, beyond the cover around it). Their size follows the main camera's distance.
    let target = look.target - Vec3::from(Objects::InputMesh);
    let normalized_rotation = main_transform.rotation;
    let distance = (main_transform.translation - look.target).length().max(0.001);
    let normalized_translation = target + normalized_rotation * Vec3::Z * ORTHOGRAPHIC_DISTANCE;

    // With a polycube, the sub-cameras fit the sphere around it instead (see `fit`): centered, filling the
    // window at the main camera's default distance, and zoomed in (not out) with it. (The polycube map is normalized as
    // the polycube, so it fits the same.)
    let zoom = (distance / DEFAULT_CAMERA_EYE.length()).min(1.);
    let fit = solution.current_solution.polycube.as_ref().and_then(|polycube| fit(&polycube.structure, normalized_rotation));

    for (mut sub_transform, mut sub_projection, mut sub_camera, sub_object) in &mut other_cameras {
        // Only render the views whose tab is shown (rendering every view each frame is expensive).
        let visible = view.shows(sub_object.0);
        if sub_camera.is_active != visible {
            sub_camera.is_active = visible;
        }
        let (center, scaling_mode) = match fit {
            Some((center, size)) => (center + normalized_rotation * Vec3::Z * ORTHOGRAPHIC_DISTANCE, ScalingMode::AutoMin { min_width: size.x * FIT_MARGIN * zoom, min_height: size.y * FIT_MARGIN * zoom }),
            // The larger side of the window spans `distance` (the texture has the window's aspect ratio).
            None => (normalized_translation, ScalingMode::AutoMax { max_width: distance, max_height: distance }),
        };
        sub_transform.translation = center + Vec3::from(sub_object.0);
        sub_transform.rotation = normalized_rotation;
        if let Projection::Orthographic(orthographic) = sub_projection.as_mut() {
            orthographic.scaling_mode = scaling_mode;
        }
        // The texture is rendered at the size it is shown, so its lines are as wide as on the main view.
        if visible
            && let Some(size) = view.polycube_size
            && let Some(handle) = handles.map.get(sub_object)
            && images.get(handle).is_some_and(|image| image.size() != size)
            && let Some(mut image) = images.get_mut(handle)
        {
            image.resize(Extent3d { width: size.x, height: size.y, ..default() });
        }
    }
}

/// The center (in view space, on the plane through the origin) and the size (width, height) of the polycube as seen
/// through `rotation`, normalized as it is rendered. The size is the diameter of the sphere around the polycube (about
/// the center of its bounding box), so it is the same from every direction: orbiting does not resize the polycube.
fn fit(structure: &mehsh::prelude::Mesh<POLYCUBE>, rotation: Quat) -> Option<(Vec3, Vec2)> {
    let (scale, translation) = structure.scale_translation();
    let positions = structure.vert_ids().into_iter().map(|vert_id| world_to_view(structure.position(vert_id), translation, scale)).collect::<Vec<_>>();
    let (min, max) = positions.iter().fold(None, |bounds: Option<(Vec3, Vec3)>, &point| Some(bounds.map_or((point, point), |(min, max)| (min.min(point), max.max(point)))))?;
    let center = (min + max) / 2.;
    let radius = positions.iter().map(|&point| point.distance(center)).fold(0.001, f32::max);
    let inverse = rotation.inverse();
    Some((rotation * (inverse * center).truncate().extend(0.), Vec2::splat(2. * radius)))
}

fn viewport_from_rect(rect: Rect, window_size: UVec2) -> Option<Viewport> {
    // Bevy panics on zero-sized viewports during window minimization/resizing.
    if window_size.x == 0 || window_size.y == 0 {
        return None;
    }
    // Clamped to the window bounds so the viewport never exceeds the render target.
    let pos = UVec2::new(rect.min[0] as u32, rect.min[1] as u32).min(window_size.saturating_sub(UVec2::ONE));
    let end = UVec2::new(rect.max[0] as u32, rect.max[1] as u32).min(window_size);
    let size = end.saturating_sub(pos);
    if size.x == 0 || size.y == 0 {
        return None;
    }
    Some(Viewport { physical_position: pos, physical_size: size, ..Default::default() })
}

fn viewport_changed(current: Option<&Viewport>, next: &Viewport) -> bool {
    current.is_none_or(|current| current.physical_position != next.physical_position || current.physical_size != next.physical_size || current.depth != next.depth)
}
