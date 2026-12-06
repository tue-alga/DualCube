//! Render object for the input (triangle) mesh.

use super::super::gizmos::{frame_lines, loop_half_width, path_lines, segmentation_color_map, uniform_color_map, world_to_view};
use super::super::store::{RenderAsset, RenderObject};
use super::ArcCache;
use crate::colors::{self, Perspective};
use crate::controls::InteractiveMode;
use crate::resources::Configuration;
use bevy::prelude::*;
use dualcube::prelude::*;
use rustc_hash::FxHashMap as HashMap;
use std::sync::Arc;

mod flow;

/// The render of the model: the mesh (gray, black, lambert-shaded, wireframe), its features (protrusions), its
/// segmentation and alignment (with a layout), the refined wireframe, the loops, the paths, and the flow (see `flow`).
pub(crate) fn build(solution: &Solution, configuration: &Configuration) -> Option<RenderObject> {
    let input = solution.mesh_ref.as_ref();
    let (scale, translation) = input.scale_translation();

    // The loops and paths as lines, sampled at a spacing relative to the diagonal of the bounding box.
    let half = loop_half_width(input, configuration.loop_width);
    // (Faded while loops are added or removed by hand, so the previewed loop stands out, see `controls`.)
    let alpha = if configuration.interactive_mode == InteractiveMode::LoopModification { 0.3 } else { 1. };
    let [loops_x, loops_y, loops_z] = loop_lines(solution, half, alpha, translation, scale);
    let [paths, flat_paths] = path_lines(&solution.path_bands(half), 0.25 * half, translation, scale);

    // The refined mesh of the layout, in the colors of the segmentation and of the alignment.
    let empty_mesh = mehsh::prelude::Mesh::<INPUT>::default();
    let mut granulated_mesh = &empty_mesh;
    // (The layout's surface is drawn as an ordinary mesh.)
    let ordinary;
    let mut granulated_mesh_gizmos = GizmoAsset::new();
    let mut color_map_segmentation = HashMap::default();
    let mut color_map_alignment = HashMap::default();
    if let (Some(layout), Some(polycube)) = (&solution.layout, &solution.polycube) {
        ordinary = layout.granulated_mesh.to_mesh();
        granulated_mesh = &ordinary;
        granulated_mesh_gizmos = mehsh::integrations::bevy::gizmos(granulated_mesh, colors::GRAY);
        color_map_segmentation = segmentation_color_map(layout, polycube);
        for triangle_id in granulated_mesh.face_ids() {
            let score = layout.alignment_per_triangle.get(&triangle_id);
            color_map_alignment.insert(triangle_id, score.map_or(colors::PALE_YELLOW, |&s| colors::magma(s as f32)));
        }
    }
    // (One geometry of the refined mesh, in both colorings.)
    let [segmentation, alignment] = mehsh::integrations::bevy::to_bevy_mapped(granulated_mesh, granulated_mesh, [&color_map_segmentation, &color_map_alignment]);
    let [gray, black, lambert, wireframe] = mesh_layers(&solution.mesh_ref);

    let mut object = RenderObject::default();
    object
        .add("gray", gray)
        .add("black", black)
        .add("lambert", lambert)
        .add("segmentation", RenderAsset::mesh(segmentation))
        .add("alignment", RenderAsset::mesh(alignment))
        .add("wireframe", wireframe)
        .add("features", features(solution))
        .add("protrusions", protrusions(solution))
        .gizmo(feature_heights(solution, translation, scale), PATH_WIDTH, "feature heights")
        .gizmo(feature_neighbors(solution, translation, scale), PATH_WIDTH, "unseparated features")
        .gizmo(loops_x, loop_width(), "x-loops")
        .gizmo(loops_y, loop_width(), "y-loops")
        .gizmo(loops_z, loop_width(), "z-loops")
        .gizmo(paths, PATH_WIDTH, "paths")
        .gizmo(flat_paths, FLAT_PATH_WIDTH, "flat paths")
        .gizmo(granulated_mesh_gizmos, 0.5, "refined wireframe");
    let [fields, graphs] = flow::layers(solution);
    for (kind, layers) in [("field", fields), ("graph", graphs)] {
        for (axis, layer) in ["x", "y", "z"].into_iter().zip(layers) {
            object.add(&format!("{axis}-{kind}"), layer);
        }
    }
    Some(object)
}

/// The color of the protrusions that the loops do not capture.
const UNCAPTURED: colors::Kolor = [0.79, 0.44, 0.49];

/// The protrusions (see `dualcube::preprocessing::features`), each in the color of its axis, the stronger the larger
/// its weight (and every other one lighter, so neighbors differ); the smaller ones over the larger ones they lie in.
fn protrusions(solution: &Solution) -> RenderAsset {
    let input = solution.mesh_ref.as_ref();
    let mut color_map = uniform_color_map(input, colors::LIGHT_GRAY);
    let mut protrusions = solution.protrusions();
    protrusions.sort_by(|a, b| b.area.total_cmp(&a.area));
    for (k, protrusion) in protrusions.iter().enumerate() {
        let axis = colors::from_direction(protrusion.axis, Perspective::Primal);
        let strength = (0.35 + 0.65 * protrusion.weight as f32) * if k % 2 == 1 { 0.8 } else { 1. };
        let color = [0, 1, 2].map(|i| colors::LIGHT_GRAY[i] + strength * (axis[i] - colors::LIGHT_GRAY[i]));
        for face_id in input.face_ids() {
            if input.vertices(face_id).all(|v| protrusion.vertices.contains(&v)) {
                color_map.insert(face_id, color);
            }
        }
    }
    RenderAsset::mesh(mehsh::integrations::bevy::to_bevy(input, &color_map).0)
}

/// The height of every protrusion: a line along its axis from the level of its saddle to its tip.
fn feature_heights(solution: &Solution, translation: Vector3D, scale: f64) -> GizmoAsset {
    let input = solution.mesh_ref.as_ref();
    let mut asset = GizmoAsset::new();
    for protrusion in solution.protrusions() {
        let tip = input.position(protrusion.tip);
        let base = tip - Vector3D::from(protrusion.axis) * protrusion.sign * protrusion.height();
        asset.line(world_to_view(base, translation, scale), world_to_view(tip, translation, scale), colors::to_bevy(colors::from_direction(protrusion.axis, Perspective::Primal)));
    }
    asset
}

/// The pairs of protrusions that no loop separates (see `Solution::unseparated_protrusions`): the shortest path
/// between them, in red.
fn feature_neighbors(solution: &Solution, translation: Vector3D, scale: f64) -> GizmoAsset {
    let input = solution.mesh_ref.as_ref();
    let mut asset = GizmoAsset::new();
    for path in solution.unseparated_protrusions() {
        asset.linestrip(path.iter().map(|&v| world_to_view(input.position(v), translation, scale)), colors::to_bevy(UNCAPTURED));
    }
    asset
}

/// The features: the protrusions (see `protrusions`) in the color of their axis when the loops capture them, in red
/// when not; the smaller ones over the larger ones they lie in.
fn features(solution: &Solution) -> RenderAsset {
    let input = solution.mesh_ref.as_ref();
    let mut color_map = uniform_color_map(input, colors::LIGHT_GRAY);
    let mut protrusions = solution.protrusions();
    protrusions.sort_by(|a, b| b.area.total_cmp(&a.area));
    for protrusion in &protrusions {
        let color = if solution.captures(protrusion) { colors::from_direction(protrusion.axis, Perspective::Primal) } else { UNCAPTURED };
        for face_id in input.face_ids() {
            if input.vertices(face_id).all(|v| protrusion.vertices.contains(&v)) {
                color_map.insert(face_id, color);
            }
        }
    }
    RenderAsset::mesh(mehsh::integrations::bevy::to_bevy(input, &color_map).0)
}

// The layers of the input mesh that only depend on the mesh (gray, black, lambert, wireframe): built once per mesh (see
// `ArcCache`; nor uploaded again, see `RenderAsset`).
fn mesh_layers(mesh: &Arc<mehsh::prelude::Mesh<INPUT>>) -> [RenderAsset; 4] {
    static LAYERS: ArcCache<mehsh::prelude::Mesh<INPUT>, [RenderAsset; 4]> = ArcCache::new();
    LAYERS.get(mesh, |input| {
        let colored = |map| RenderAsset::mesh(mehsh::integrations::bevy::to_bevy(input, &map).0);
        [
            colored(uniform_color_map(input, colors::LIGHT_GRAY)),
            colored(uniform_color_map(input, colors::charcoal())),
            // (White: shaded by its material, see `surface::Shading`.)
            colored(uniform_color_map(input, [1.0; 3])),
            RenderAsset::gizmo(mehsh::integrations::bevy::gizmos(input, colors::GRAY), 0.5),
        ]
    })
}

/// The widths (in pixels) of the lines of the loops and the paths (all lines share this style). The lines have no depth
/// bias: they are lifted off the surface, and the surfaces are offset in depth (see `SLOPE_SCALE` and `CONSTANT` in
/// `render::surface`), so lines behind thin parts of the mesh stay hidden.
pub(crate) const LOOP_WIDTH: f32 = 4.;
// How much thicker the loops are drawn (`--loop-thickness`, see `loop_width`), as the bits of an f32 (0: not set).
static LOOP_THICKNESS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// The width of the loops of the model and of the polycube: `LOOP_WIDTH`, times the thickness if set.
pub(crate) fn loop_width() -> f32 {
    match LOOP_THICKNESS.load(std::sync::atomic::Ordering::Relaxed) {
        0 => LOOP_WIDTH,
        bits => LOOP_WIDTH * f32::from_bits(bits),
    }
}

/// Sets how much thicker the loops are drawn (before they are built).
pub(crate) fn set_loop_thickness(factor: f32) {
    LOOP_THICKNESS.store(factor.max(1e-3).to_bits(), std::sync::atomic::Ordering::Relaxed);
}
pub(crate) const PATH_WIDTH: f32 = 2.5;
pub(crate) const FLAT_PATH_WIDTH: f32 = 1.5;
/// How far the loops and the paths are lifted off the surface (in multiples of half the loop width): the loops higher,
/// so they are drawn over the paths where they cross. Just off it: the depth offset of the surfaces keeps them visible.
pub(crate) const LOOP_LIFT: f64 = 0.2;
pub(crate) const PATH_LIFT: f64 = 0.1;

/// The loops per principal direction, as lines in their colors (with opacity `alpha`; resampled at about `half`),
/// slightly off the surface.
fn loop_lines(solution: &Solution, half: f64, alpha: f32, translation: Vector3D, scale: f64) -> [GizmoAsset; 3] {
    let mut assets = DIRECTIONS.map(|_| GizmoAsset::new());
    for loop_id in solution.loops.keys() {
        let direction = solution.loops[loop_id].direction;
        let frames = solution.loop_band(loop_id, half);
        let color = colors::to_bevy(colors::from_direction(direction, Perspective::Dual)).with_alpha(alpha);
        frame_lines(&mut assets[direction as usize], &frames, true, LOOP_LIFT * half, color, translation, scale);
    }
    assets
}
