//! Render object for the polycube.

use super::super::gizmos::{loop_half_width, uniform_color_map, world_to_view};
use super::super::store::RenderObject;
use super::input_mesh::{FLAT_PATH_WIDTH, LOOP_LIFT, PATH_LIFT, PATH_WIDTH, loop_width};
use crate::colors::{self, Perspective};
use crate::resources::Configuration;
use bevy::prelude::*;
use dualcube::prelude::*;
use rustc_hash::FxHashMap as HashMap;

/// The render of the polycube: its faces (black, gray, colored), the loops per direction, and its edges (flat and
/// non-flat).
pub(in crate::render) fn build(solution: &Solution, configuration: &Configuration) -> Option<RenderObject> {
    let polycube = solution.polycube.as_ref()?;
    let structure = &polycube.structure;
    let (scale, translation) = structure.scale_translation();

    let mut colored_color_map = HashMap::default();
    // The loops as lines (as on the model), lifted slightly off its faces (relative to the diagonal of the polycube).
    let half = loop_half_width(structure, configuration.loop_width);
    let mut loops = DIRECTIONS.map(|_| GizmoAsset::new());
    for face_id in structure.face_ids() {
        let direction = to_principal_direction(structure.normal(face_id)).0;
        colored_color_map.insert(face_id, colors::from_direction(direction, Perspective::Primal));

        // Each quad face carries two loop segments, connecting the midpoints of opposite edges, colored by the dual
        // direction they run along.
        let Some(edges) = structure.edges(face_id).collect_array::<4>() else {
            panic!("Expected four edges for face {face_id:?}");
        };
        let positions = edges.map(|edge_id| structure.position(edge_id));
        let normal = structure.normal(face_id).normalize();

        for (from, to, across) in [(0, 2, positions[1] - positions[3]), (1, 3, positions[0] - positions[2])] {
            // The loop runs across the segment's axis.
            let dir = to_principal_direction(across).0;
            // (Higher than the paths, so the loops are drawn over them.)
            let lift = LOOP_LIFT * half;
            loops[dir as usize].line(world_to_view(positions[from] + normal * lift, translation, scale), world_to_view(positions[to] + normal * lift, translation, scale), colors::to_bevy(colors::from_direction(dir, Perspective::Dual)));
        }
    }

    let [x_loops, y_loops, z_loops] = loops;

    // The polycube's edges as lines, lifted slightly off its faces: "paths", the edges between faces with different
    // normals; "flat paths", all edges.
    let mut paths = GizmoAsset::new();
    let mut flat_paths = GizmoAsset::new();
    let path = colors::to_bevy(colors::PATH);
    for pedge_id in structure.edge_ids() {
        let twin = structure.twin(pedge_id);
        if twin < pedge_id {
            continue;
        }
        let Some([u, v]) = structure.vertices(pedge_id).collect_array::<2>() else {
            continue;
        };
        let normals = [structure.face(pedge_id), structure.face(twin)].map(|face| structure.normal(face).normalize());
        let lift = (normals[0] + normals[1]).normalize() * (PATH_LIFT * half);
        let (a, b) = (world_to_view(structure.position(u) + lift, translation, scale), world_to_view(structure.position(v) + lift, translation, scale));
        if normals[0] != normals[1] {
            paths.line(a, b, path);
        }
        flat_paths.line(a, b, path);
    }

    let mut object = RenderObject::default();
    object.mesh(structure, &uniform_color_map(structure, colors::charcoal()), "black").mesh(structure, &uniform_color_map(structure, colors::LIGHT_GRAY), "gray").mesh(structure, &colored_color_map, "colored").gizmo(x_loops, loop_width(), "x-loops").gizmo(y_loops, loop_width(), "y-loops").gizmo(z_loops, loop_width(), "z-loops").gizmo(paths, PATH_WIDTH, "paths").gizmo(flat_paths, FLAT_PATH_WIDTH, "flat paths");
    Some(object)
}
