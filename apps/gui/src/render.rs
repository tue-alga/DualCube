//! Rendering: cameras, render-object stores, and per-object scene construction.

pub mod camera;
pub mod gizmos;
pub mod objects;
pub mod slicer;
pub mod store;
pub mod surface;

use crate::resources::Configuration;
use bevy::prelude::*;
use dualcube::prelude::*;
use std::sync::{Arc, Mutex, Weak};
use store::{RenderObject, RenderObjectStore};

/// Registers the render resources, the cameras, and the systems that keep the renders in sync.
pub struct RenderPlugin;

impl Plugin for RenderPlugin {
    fn build(&self, app: &mut App) {
        app.add_plugins(surface::SurfacePlugin)
            .init_resource::<RenderObjectStore>()
            .init_resource::<store::RenderObjectSettingStore>()
            .init_resource::<camera::CameraHandles>()
            .init_resource::<objects::skeleton::SkeletonLayers>()
            .init_gizmo_group::<gizmos::PerpetualGizmos>()
            .init_gizmo_group::<gizmos::PreviewFrontGizmos>()
            .init_gizmo_group::<gizmos::PreviewBehindGizmos>()
            .add_systems(Startup, (camera::setup, gizmos::setup))
            .insert_resource(slicer::Slice::from_env())
            .init_resource::<slicer::SliceDrag>()
            .init_resource::<slicer::ObjectBounds>()
            .add_systems(PreUpdate, (camera::update_camera_settings.after(crate::ui::popup::dismiss), slicer::drag.after(camera::update_camera_settings)))
            .add_systems(
                Update,
                (
                    camera::update,
                    sync_style,
                    // Settings must be derived from the store before (re)spawning from them.
                    (objects::skeleton::sync, store::update_render_settings, crate::ui::apply_pending_view, slicer::update_bounds, store::sync_renders, slicer::draw_planes).chain().after(crate::jobs::poll_jobs),
                ),
            );
        // (An exclusive system runs on the render thread itself.)
        if let Some(render_app) = app.get_sub_app_mut(bevy::render::RenderApp) {
            render_app.add_systems(bevy::render::Render, prioritize_render_thread);
        }
    }
}

// See `prioritize_thread`.
fn prioritize_render_thread(_world: &mut World) {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(crate::prioritize_thread);
}

/// Builds the render of a scene (`None`: nothing to show).
type Builder = fn(&Solution, &Configuration) -> Option<RenderObject>;

/// The scenes the application can show.
#[derive(PartialEq, Eq, Hash, Debug, Copy, Clone, Default)]
pub(crate) enum Objects {
    InputMesh,
    #[default]
    Polycube,
    PolycubeMap,
}

impl Objects {
    pub const ALL: [Self; 3] = [Self::InputMesh, Self::Polycube, Self::PolycubeMap];

    fn name(self) -> &'static str {
        match self {
            Self::InputMesh => "input mesh",
            Self::Polycube => "polycube",
            Self::PolycubeMap => "polycube-map",
        }
    }

    fn builder(self) -> Builder {
        match self {
            Self::InputMesh => objects::input_mesh::build,
            Self::Polycube => objects::polycube::build,
            Self::PolycubeMap => objects::polycube_map::build,
        }
    }
}

impl std::fmt::Display for Objects {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

/// World-space offset of each scene, spaced far enough apart that the scenes never overlap.
impl From<Objects> for Vec3 {
    fn from(object: Objects) -> Self {
        Self::new(0., 0., 1_000. * object as u8 as f32)
    }
}

/// Builds the complete [`RenderObjectStore`] for the given solution. The layout is shown with smoothed paths
/// (see `Solution::finish_layout`): only in the renders (so only the solutions that are shown are
/// smoothed), as the optimizations need the paths of the solution as they are.
#[must_use]
pub fn refresh(solution: &Solution, configuration: &Configuration) -> RenderObjectStore {
    let smoothed = smoothed(solution);
    let build = |object: Objects| {
        let shown = match (object, &smoothed) {
            (Objects::InputMesh | Objects::Polycube, Some(smoothed)) => smoothed,
            _ => solution,
        };
        Some((object, object.builder()(shown, configuration)?))
    };
    // (The scenes are built in parallel.)
    let (input, (polycube, map)) = pool().join(|| build(Objects::InputMesh), || pool().join(|| build(Objects::Polycube), || build(Objects::PolycubeMap)));
    RenderObjectStore { objects: [input, polycube, map].into_iter().flatten().collect() }
}

// The solution with smoothed paths for showing it (see `refresh`), or `None` if
// it has no layout, or if the smoothing fails. The last smoothed layout is kept: the same paths (of the same mesh) are
// not smoothed again, e.g., on a refresh for another reason, during an optimization that has not improved, or after the
// loops are refitted (only the layout is kept: the loops are always those of the solution).
pub(crate) fn smoothed(solution: &Solution) -> Option<Solution> {
    type Last = (Weak<mehsh::prelude::Mesh<INPUT>>, u64, Option<Layout>);
    static LAST: Mutex<Option<Last>> = Mutex::new(None);
    let layout = solution.layout.as_ref()?;
    // (Not again if the solution's own paths are smoothed already, e.g., post-processed.)
    if layout.is_smoothed() {
        return None;
    }
    let with_layout = |layout: Option<Layout>| {
        layout.map(|layout| {
            let mut shown = solution.clone();
            shown.layout = Some(layout);
            shown
        })
    };
    let fingerprint = layout.paths_fingerprint();
    if let Ok(last) = LAST.lock()
        && let Some((mesh, paths, smoothed)) = &*last
        && Weak::ptr_eq(mesh, &Arc::downgrade(&solution.mesh_ref))
        && *paths == fingerprint
    {
        return with_layout(smoothed.clone());
    }
    let mut smoothed = solution.clone();
    let result = smoothed.finish_layout();
    let layout = result.ok().and(smoothed.layout);
    if let Ok(mut last) = LAST.lock() {
        *last = Some((Arc::downgrade(&solution.mesh_ref), fingerprint, layout.clone()));
    }
    with_layout(layout)
}

/// How far the negative side of a loop is lightened toward white (as in Polycuber).
pub(crate) const LIGHT_MIX: f32 = 0.4;

/// The background color: that of the UI (see `ui::theme::bg_color`), so the views and the panels are one surface.
pub(crate) fn clear_color() -> Color {
    let [r, g, b, _] = crate::ui::theme::bg_color().to_array();
    Color::srgb_u8(r, g, b)
}

// The views follow the style: their background when the UI switches between light and dark (cameras with a transparent
// background, like the axes gizmo's, stay transparent), and the axes gizmo the colors of the axes.
fn sync_style(mut cameras: Query<'_, '_, &mut Camera, With<Camera3d>>, mut axes: ResMut<'_, bevy_axes_gizmo::AxesGizmoColors>) {
    let background = clear_color();
    for mut camera in &mut cameras {
        if let ClearColorConfig::Custom(color) = camera.clear_color
            && color != Color::NONE
            && color != background
        {
            camera.clear_color = ClearColorConfig::Custom(background);
        }
    }
    let faces = crate::colors::palette().faces.map(crate::colors::to_bevy);
    axes.set_if_neq(bevy_axes_gizmo::AxesGizmoColors(faces));
}
