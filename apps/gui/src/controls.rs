//! Manual editing with the mouse and keyboard: adding and removing loops, and moving the corners of the segmentation.

mod loop_modification;
mod segmentation_modification;

use crate::colors;
use crate::jobs::Job;
use crate::render::Objects;
use crate::render::gizmos::{PerpetualGizmos, PreviewBehindGizmos, PreviewFrontGizmos, vector3d_to_vec3};
use crate::render::slicer::{ObjectBounds, Slice, SliceDrag};
use crate::render::store::MainMesh;
use crate::resources::{Configuration, InputResource, SolutionResource};
use bevy::ecs::system::SystemParam;
use bevy::picking::backend::ray::RayMap;
use bevy::prelude::*;
use dualcube::prelude::*;

/// Registers the interactive mouse/keyboard controls.
pub struct ControlsPlugin;

impl Plugin for ControlsPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<CacheResource>().add_systems(
            Update,
            control_system.run_if(not(crate::ui::popup::wants_pointer_input)),
        );
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum InteractiveMode {
    None,
    LoopModification,
    SegmentationModification,
}

/// The vertex lookup of the layout's granulated mesh, with the layout it was built for.
struct GranulatedLookup {
    /// The numbers of vertices and faces of the granulated mesh, and the alignment of the layout (its bits).
    layout: (usize, usize, u64),
    lookup: VertLocation<INPUT>,
}

/// Cached interactive control previews.
#[derive(Default, Resource)]
struct CacheResource {
    loop_preview_key: Option<LoopPreviewKey>,
    // The edges of the previewed loop.
    loop_preview: Option<Vec<EdgeID>>,
    // The gaps (in the existing loop orders) of a previewed valid loop.
    loop_preview_gaps: Option<Vec<(usize, usize)>>,
    // Where the previewed loop would be placed (in the middle of its gaps between the existing loops).
    loop_preview_positions: Vec<Vector3D>,
    locked_loop_direction: Option<Direction>,
    // (Rebuilding it every frame is expensive.)
    granulated_lookup: Option<GranulatedLookup>,
}

impl CacheResource {
    /// Forgets the previewed loop (it is computed again for the next hover).
    fn reset_preview(&mut self) {
        self.loop_preview = None;
        self.loop_preview_key = None;
    }

    /// Forgets the previewed loop and the direction locked by the anchors.
    fn reset_loop(&mut self) {
        self.reset_preview();
        self.locked_loop_direction = None;
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct LoopPreviewKey {
    direction: Direction,
    hover: [EdgeID; 2],
    anchors: Vec<[EdgeID; 2]>,
}

/// What the interactive modes read and change.
#[derive(SystemParam)]
struct Controls<'w, 's> {
    mouse: Res<'w, ButtonInput<MouseButton>>,
    keyboard: Res<'w, ButtonInput<KeyCode>>,
    input: Res<'w, InputResource>,
    solution: ResMut<'w, SolutionResource>,
    cache: ResMut<'w, CacheResource>,
    gizmos: Gizmos<'w, 's, PerpetualGizmos>,
    preview: PreviewGizmos<'w, 's>,
    configuration: ResMut<'w, Configuration>,
    jobs: MessageWriter<'w, Job>,
}

/// Finds the point of the model under the mouse, and hands it to the interactive mode.
fn control_system(ray_map: Res<'_, RayMap>, mut ray_cast: MeshRayCast<'_, '_>, main_mesh: Query<'_, '_, (), With<MainMesh>>, slice: Res<'_, Slice>, slice_drag: Res<'_, SliceDrag>, bounds: Res<'_, ObjectBounds>, mut controls: Controls<'_, '_>) {
    let mode = controls.configuration.interactive_mode;
    // (A slice plane pointed at or dragged takes the mouse.)
    if mode == InteractiveMode::None || controls.keyboard.pressed(KeyCode::ControlLeft) || controls.mouse.pressed(MouseButton::Right) || slice_drag.active.is_some() {
        return;
    }
    // Only the input mesh is hit, where it is not sliced away.
    let filter = |entity| main_mesh.contains(entity);
    let settings = MeshRayCastSettings::default().with_filter(&filter);
    // (The ray starts where it enters the box kept by the slice, so the part sliced away is not hit.)
    let (min, max) = slice.kept_in_world(&bounds, Objects::InputMesh);
    let kept = |p: Vec3| p.cmpge(min - 1e-3).all() && p.cmple(max + 1e-3).all();
    let Some(intersection) = ray_map.iter().find_map(|(_, ray)| {
        let (near, far) = (0..3).fold((0_f32, f32::INFINITY), |(near, far), k| {
            let (a, b) = ((min[k] - ray.origin[k]) / ray.direction[k], (max[k] - ray.origin[k]) / ray.direction[k]);
            (near.max(a.min(b)), far.min(a.max(b)))
        });
        if near > far {
            return None;
        }
        let ray = Ray3d::new(ray.get_point(near), ray.direction);
        let (_, hit) = ray_cast.cast_ray(ray, &settings).first().filter(|(_, hit)| kept(hit.point))?;
        Some(hit.point)
    }) else {
        return;
    };

    let input = &controls.input;
    let position = input.properties.to_world(intersection);
    let nearest_face = input.triangle_lookup.nearest(&position.into());
    let normal = vector3d_to_vec3(input.mesh.normal(nearest_face)).normalize();
    controls.gizmos.circle(Isometry3d::new(intersection, Quat::from_rotation_arc(Vec3::Z, normal)), 0.1, colors::to_bevy(colors::BLACK));

    if controls.input.mesh.nr_verts() == 0 {
        return;
    }
    match mode {
        InteractiveMode::None => {}
        InteractiveMode::LoopModification => {
            loop_modification::update(&mut controls, position, nearest_face);
        }
        InteractiveMode::SegmentationModification => {
            segmentation_modification::update(&mut controls, position);
        }
    }
}

/// An arrow along the edge pair.
fn draw_edgepair_arrow(gizmos: &mut Gizmos<'_, '_, PerpetualGizmos>, input: &InputResource, edgepair: [EdgeID; 2], color: Color) {
    let [u, v] = edgepair.map(|edge| input.properties.to_view(input.mesh.position(edge)));
    gizmos.arrow(u, v, color);
}

/// The previewed loop (closed, through `positions`) in its color, flat: as the loops where it is in front of the mesh,
/// and thin and faint through the mesh where it is behind it (see `PreviewFrontGizmos` and `PreviewBehindGizmos`).
fn draw_loop_preview(preview: &mut PreviewGizmos<'_, '_>, input: &InputResource, positions: &[Vector3D], color: colors::Kolor) {
    if positions.len() < 2 {
        return;
    }
    let points = positions.iter().chain(positions.first()).map(|&p| input.properties.to_view(p)).collect::<Vec<_>>();
    let color = colors::to_bevy(color);
    preview.behind.linestrip(points.clone(), color.with_alpha(0.35));
    preview.front.linestrip(points, color);
}

/// The gizmos of the previewed loop (see `draw_loop_preview`).
#[derive(SystemParam)]
struct PreviewGizmos<'w, 's> {
    front: Gizmos<'w, 's, PreviewFrontGizmos>,
    behind: Gizmos<'w, 's, PreviewBehindGizmos>,
}
