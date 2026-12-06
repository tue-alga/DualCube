//! Slicing the objects open (as in Polycuber): per axis, the part kept lies between two planes, each dragged along
//! its axis in the view (or set in the Settings menu). The surfaces are cut in their shader and the lines on the CPU
//! (see `store::sync_renders`); the part of the model cut away stays as a faint ghost (see `surface`).
//!
//! While the planes are shown, all six are drawn across each object, in the colors of their axes; the one pointed at
//! or dragged strongly, with the part it removes tinted.

use super::Objects;
use super::camera::CameraFor;
use super::gizmos::PerpetualGizmos;
use super::store::{RenderAsset, RenderObjectSettingStore, RenderObjectStore};
use crate::colors::{self, Perspective};
use crate::resources::Configuration;
use bevy::mesh::{Mesh as BevyMesh, VertexAttributeValues};
use bevy::picking::backend::ray::RayMap;
use bevy::prelude::*;
use bevy_orbit_camera::Controller;
use dualcube::prelude::*;
use rustc_hash::FxHashMap as HashMap;

/// The plane sides of an axis.
const SIDES: [usize; 2] = [0, 1];

/// The slice: per axis, the part kept, from `keep[axis][0]` to `keep[axis][1]`, as fractions of the extent of the
/// planes along the axis (see `ObjectBounds::planes`); [0, 1] cuts nothing.
#[derive(Resource, Clone, Copy, Debug, PartialEq)]
pub struct Slice {
    pub keep: [[f32; 2]; 3],
    /// Whether the planes are shown (the slice applies either way).
    pub shown: bool,
    /// Whether the part cut away stays as a faint ghost (see `surface`).
    pub ghost: bool,
}

impl Default for Slice {
    fn default() -> Self {
        Self { keep: [[0., 1.]; 3], shown: false, ghost: true }
    }
}

/// The plane pointed at or dragged in the main view (see `drag`); apart from the slice, which only changes when the
/// planes move.
#[derive(Resource, Clone, Copy, Debug, Default, PartialEq)]
pub struct SliceDrag {
    /// Its axis and side (0 the low one).
    pub active: Option<(usize, usize)>,
    /// Whether it is being dragged.
    pub dragging: bool,
}

impl Slice {
    /// The slice in the environment variable `DUALCUBE_SLICE`, "x from,x to,y from,y to,z from,z to" (fractions as in
    /// `keep`), without a ghost, e.g. to look inside a model in a figure; else the default.
    pub fn from_env() -> Self {
        let Some(values) = std::env::var("DUALCUBE_SLICE").ok().map(|s| s.split(',').filter_map(|t| t.trim().parse::<f32>().ok()).collect::<Vec<_>>()) else {
            return Self::default();
        };
        if values.len() != 6 {
            warn!("DUALCUBE_SLICE needs six fractions (x from, x to, y from, y to, z from, z to); ignored");
            return Self::default();
        }
        Self { keep: [[values[0], values[1]], [values[2], values[3]], [values[4], values[5]]], shown: false, ghost: false }
    }

    /// Whether anything is cut away.
    pub fn cuts(&self) -> bool {
        self.keep.iter().any(|&[lo, hi]| lo > 0. || hi < 1.)
    }

    /// The box kept of an object, in its coordinates (around its own origin), unbounded where nothing is cut; None
    /// when nothing is cut at all.
    pub fn kept(&self, bounds: &ObjectBounds, object: Objects) -> Option<(Vec3, Vec3)> {
        let planes = bounds.planes(object)?;
        self.cuts().then(|| {
            let (mut min, mut max) = (Vec3::splat(f32::NEG_INFINITY), Vec3::splat(f32::INFINITY));
            for axis in 0..3 {
                let [lo, hi] = self.keep[axis];
                if lo > 0. {
                    min[axis] = planes.at(axis, lo);
                }
                if hi < 1. {
                    max[axis] = planes.at(axis, hi);
                }
            }
            (min, max)
        })
    }

    /// The box of `kept` in the world (the object placed at its own position, see `Objects`): everything (a huge
    /// box) when nothing is cut.
    pub fn kept_in_world(&self, bounds: &ObjectBounds, object: Objects) -> (Vec3, Vec3) {
        const HUGE: f32 = 1e30;
        let (min, max) = self.kept(bounds, object).unwrap_or((Vec3::NEG_INFINITY, Vec3::INFINITY));
        let at = Vec3::from(object);
        ((min + at).max(Vec3::splat(-HUGE)), (max + at).min(Vec3::splat(HUGE)))
    }
}

/// Per object, the extent of the planes: around its features (a little wider, so planes that cut nothing are clear of
/// it), in its coordinates.
#[derive(Resource, Default)]
pub struct ObjectBounds {
    bounds: HashMap<Objects, Planes>,
}

/// The extent of the planes of an object (see `ObjectBounds`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Planes {
    pub min: Vec3,
    pub max: Vec3,
}

impl Planes {
    /// The coordinate along `axis` of a fraction of the extent.
    pub fn at(&self, axis: usize, t: f32) -> f32 {
        self.min[axis] + t * (self.max[axis] - self.min[axis])
    }

    /// The fraction of the extent along `axis` of a coordinate (clamped to it).
    fn fraction(&self, axis: usize, x: f32) -> f32 {
        let length = self.max[axis] - self.min[axis];
        if length > 0. { ((x - self.min[axis]) / length).clamp(0., 1.) } else { 0. }
    }
}

impl ObjectBounds {
    pub fn planes(&self, object: Objects) -> Option<Planes> {
        self.bounds.get(&object).copied()
    }
}

/// Follows the extents of the objects (of their visible meshes).
pub fn update_bounds(store: Res<'_, RenderObjectStore>, settings: Res<'_, RenderObjectSettingStore>, mut bounds: ResMut<'_, ObjectBounds>) {
    if !store.is_changed() && !settings.is_changed() {
        return;
    }
    let new: HashMap<Objects, Planes> = store
        .objects
        .iter()
        .filter_map(|(&object, render_object)| {
            // (Of the visible features: some, e.g. those in the space of the polycube, lie elsewhere.)
            let visible = |label: &str| settings.objects.get(&object).and_then(|s| s.visible.get(label)).is_some_and(|&v| v);
            let (min, max) = render_object
                .features
                .iter()
                .filter(|(label, _)| visible(label))
                .filter_map(|(_, asset)| match asset {
                    RenderAsset::Mesh(mesh) | RenderAsset::TranslucentMesh(mesh) => match mesh.attribute(BevyMesh::ATTRIBUTE_POSITION)? {
                        VertexAttributeValues::Float32x3(positions) => positions.iter().map(|&p| (Vec3::from(p), Vec3::from(p))).reduce(|(a, b), (c, d)| (a.min(c), b.max(d))),
                        _ => None,
                    },
                    RenderAsset::Gizmo { .. } => None,
                })
                .reduce(|(a, b), (c, d)| (a.min(c), b.max(d)))?;
            // (The planes start a little out from the object on each side.)
            let margin = 0.02 * (max - min).length();
            Some((object, Planes { min: min - margin, max: max + margin }))
        })
        .collect();
    if new != bounds.bounds {
        bounds.bounds = new;
    }
}

/// The entities of the planes of an object, and of the part the active one removes.
pub struct PlaneEntities {
    planes: [[Entity; 2]; 3],
    removed: Entity,
}

/// The materials of the planes: per axis, as drawn and while active; and of the removed part, per axis.
pub struct PlaneMaterials {
    plane: [[Handle<StandardMaterial>; 2]; 3],
    removed: [Handle<StandardMaterial>; 3],
}

/// Shows the planes of the slice across the objects (while `Slice::shown`), and their outlines.
pub fn draw_planes(
    mut commands: Commands<'_, '_>, slice: Res<'_, Slice>, slice_drag: Res<'_, SliceDrag>, bounds: Res<'_, ObjectBounds>, configuration: Res<'_, Configuration>, mut meshes: ResMut<'_, Assets<BevyMesh>>, mut materials: ResMut<'_, Assets<StandardMaterial>>, mut transforms: Query<'_, '_, (&mut Transform, &mut Visibility, &mut MeshMaterial3d<StandardMaterial>)>, mut gizmos: Gizmos<'_, '_, PerpetualGizmos>, mut spawned: Local<'_, HashMap<Objects, PlaneEntities>>,
    mut plane_materials: Local<'_, Option<PlaneMaterials>>, mut quad: Local<'_, Option<(Handle<BevyMesh>, Handle<BevyMesh>)>>,
) {
    // (Built once; the colors follow the style.)
    let (plane_mesh, box_mesh) = quad.get_or_insert_with(|| (meshes.add(Rectangle::new(1., 1.)), meshes.add(Cuboid::new(1., 1., 1.)))).clone();
    let color = |axis: usize, alpha: f32| {
        let [r, g, b] = colors::from_direction(DIRECTIONS[axis], Perspective::Primal);
        Color::srgba(r, g, b, alpha)
    };
    let translucent = |color: Color| StandardMaterial { base_color: color, unlit: true, alpha_mode: AlphaMode::Blend, cull_mode: None, ..default() };
    // (The alphas of a plane, as drawn and while active, and of the part it removes.)
    const PLANE: [f32; 2] = [0.06, 0.25];
    const REMOVED: f32 = 0.1;
    let created = plane_materials.is_none();
    let plane_materials = plane_materials.get_or_insert_with(|| PlaneMaterials { plane: std::array::from_fn(|axis| PLANE.map(|alpha| materials.add(translucent(color(axis, alpha))))), removed: std::array::from_fn(|axis| materials.add(translucent(color(axis, REMOVED)))) });
    if configuration.is_changed() && !created {
        for axis in 0..3 {
            for (handle, alpha) in plane_materials.plane[axis].iter().zip(PLANE) {
                if let Some(mut material) = materials.get_mut(handle) {
                    material.base_color = color(axis, alpha);
                }
            }
            if let Some(mut material) = materials.get_mut(&plane_materials.removed[axis]) {
                material.base_color = color(axis, REMOVED);
            }
        }
    }

    for object in Objects::ALL {
        let entities = spawned.entry(object).or_insert_with(|| PlaneEntities { planes: std::array::from_fn(|axis| SIDES.map(|_| commands.spawn((Mesh3d(plane_mesh.clone()), MeshMaterial3d(plane_materials.plane[axis][0].clone()), Transform::default(), Visibility::Hidden)).id())), removed: commands.spawn((Mesh3d(box_mesh.clone()), MeshMaterial3d(plane_materials.removed[0].clone()), Transform::default(), Visibility::Hidden)).id() });
        let planes = bounds.planes(object).filter(|_| slice.shown);
        let at = Vec3::from(object);
        let center = planes.map_or(Vec3::ZERO, |p| (p.min + p.max) / 2.);
        let size = planes.map_or(Vec3::ZERO, |p| p.max - p.min);
        for axis in 0..3 {
            for side in SIDES {
                let entity = entities.planes[axis][side];
                let active = slice_drag.active == Some((axis, side));
                let Ok((mut transform, mut visibility, mut material)) = transforms.get_mut(entity) else {
                    continue;
                };
                let handle = &plane_materials.plane[axis][usize::from(active)];
                if material.0 != *handle {
                    material.0 = handle.clone();
                }
                let Some(planes) = planes else {
                    visibility.set_if_neq(Visibility::Hidden);
                    continue;
                };
                visibility.set_if_neq(Visibility::Visible);
                let coord = planes.at(axis, slice.keep[axis][side]);
                // (The rectangle spans x and y: turned to lie across the axis, as wide as the extent.)
                let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
                let mut position = center;
                position[axis] = coord;
                let rotation = Quat::from_mat3(&Mat3::from_cols(Vec3::AXES[u], Vec3::AXES[v], Vec3::AXES[axis]));
                let new = Transform { translation: at + position, rotation, scale: Vec3::new(size[u], size[v], 1.) };
                transform.set_if_neq(new);
                // The outline of the plane.
                let corners = [(-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)].map(|(a, b)| new.transform_point(Vec3::new(a, b, 0.)));
                let alpha = if active { 1. } else { 0.6 };
                gizmos.linestrip(corners.into_iter().chain([corners[0]]), color(axis, alpha));
            }
        }
        // The part the active plane removes: from the end of its axis up to it.
        let removed = entities.removed;
        if let Ok((mut transform, mut visibility, mut material)) = transforms.get_mut(removed) {
            let shown = planes.zip(slice_drag.active).filter(|(planes, (axis, side))| {
                let t = slice.keep[*axis][*side];
                let coord = planes.at(*axis, t);
                let end = if *side == 0 { planes.min[*axis] } else { planes.max[*axis] };
                (coord - end).abs() > 1e-6
            });
            match shown {
                Some((planes, (axis, side))) => {
                    let (mut min, mut max) = (planes.min, planes.max);
                    let coord = planes.at(axis, slice.keep[axis][side]);
                    if side == 0 {
                        max[axis] = coord;
                    } else {
                        min[axis] = coord;
                    }
                    let handle = &plane_materials.removed[axis];
                    if material.0 != *handle {
                        material.0 = handle.clone();
                    }
                    transform.set_if_neq(Transform { translation: at + (min + max) / 2., rotation: Quat::IDENTITY, scale: max - min });
                    visibility.set_if_neq(Visibility::Visible);
                }
                None => {
                    visibility.set_if_neq(Visibility::Hidden);
                }
            }
        }
    }
}

/// Drags the planes in the main view: the plane under the mouse becomes the active one, and follows it along its
/// axis while the left button is held (the camera stays put meanwhile); Esc hides the planes. Runs after the camera settings are set
/// (see `camera::update_camera_settings`), to hold the camera.
pub fn drag(ray_map: Res<'_, RayMap>, mouse: Res<'_, ButtonInput<MouseButton>>, keyboard: Res<'_, ButtonInput<KeyCode>>, bounds: Res<'_, ObjectBounds>, egui_input: Res<'_, bevy_egui::input::EguiWantsInput>, mut slice: ResMut<'_, Slice>, mut slice_drag: ResMut<'_, SliceDrag>, mut controller: Query<'_, '_, &mut Controller>, main_camera: Query<'_, '_, (), (With<Controller>, With<CameraFor>)>) {
    // (Esc hides the planes; the slice stays.)
    if slice.shown && !slice_drag.dragging && keyboard.just_pressed(KeyCode::Escape) {
        slice.shown = false;
    }
    let object = Objects::InputMesh;
    let planes = bounds.planes(object).filter(|_| slice.shown);
    let ray = ray_map.iter().find(|(id, _)| main_camera.contains(id.camera)).map(|(_, ray)| *ray);
    let (Some(planes), Some(ray)) = (planes, ray) else {
        slice_drag.set_if_neq(SliceDrag::default());
        return;
    };
    let at = Vec3::from(object);

    if slice_drag.dragging {
        let Some((axis, side)) = slice_drag.active else {
            slice_drag.dragging = false;
            return;
        };
        if !mouse.pressed(MouseButton::Left) {
            slice_drag.dragging = false;
            return;
        }
        if let Ok(mut controller) = controller.single_mut() {
            controller.mouse_rotate_sensitivity = Vec2::ZERO;
            controller.mouse_translate_sensitivity = Vec2::ZERO;
        }
        // Where along the axis (through the middle of the extent) the ray comes closest.
        let center = at + (planes.min + planes.max) / 2.;
        let d = Vec3::AXES[axis];
        let w = center - ray.origin;
        let b = d.dot(*ray.direction);
        let denominator = 1. - b * b;
        if denominator < 1e-6 {
            return;
        }
        let x = center[axis] - at[axis] + (b * w.dot(*ray.direction) - w.dot(d)) / denominator;
        let t = planes.fraction(axis, x);
        let mut keep = slice.keep;
        keep[axis][side] = if side == 0 { t.min(keep[axis][1]) } else { t.max(keep[axis][0]) };
        if keep != slice.keep {
            slice.keep = keep;
        }
        return;
    }

    // The plane under the mouse (the nearest one hit within its rectangle), unless the mouse is over the UI.
    let hovered = (!egui_input.wants_any_pointer_input())
        .then(|| {
            let mut nearest: Option<(f32, (usize, usize))> = None;
            for axis in 0..3 {
                for side in SIDES {
                    let coord = at[axis] + planes.at(axis, slice.keep[axis][side]);
                    if ray.direction[axis].abs() < 1e-6 {
                        continue;
                    }
                    let distance = (coord - ray.origin[axis]) / ray.direction[axis];
                    if distance <= 0. {
                        continue;
                    }
                    let point = ray.get_point(distance) - at;
                    let inside = (0..3).filter(|&k| k != axis).all(|k| point[k] >= planes.min[k] && point[k] <= planes.max[k]);
                    if inside && nearest.is_none_or(|(d, _)| distance < d) {
                        nearest = Some((distance, (axis, side)));
                    }
                }
            }
            nearest.map(|(_, plane)| plane)
        })
        .flatten();
    let dragging = hovered.is_some() && mouse.just_pressed(MouseButton::Left);
    slice_drag.set_if_neq(SliceDrag { active: hovered, dragging });
    if dragging {
        if let Ok(mut controller) = controller.single_mut() {
            controller.mouse_rotate_sensitivity = Vec2::ZERO;
            controller.mouse_translate_sensitivity = Vec2::ZERO;
        }
    }
}
