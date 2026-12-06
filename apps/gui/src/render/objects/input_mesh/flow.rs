//! The flow layers of the input mesh: per axis, the flow field (a stroke per triangle) and the cheapest moves of the
//! flow graph, of the flow that the loop searches of the optimization follow.

use super::super::super::gizmos::{flow_graph_gizmos, world_to_view};
use super::super::super::store::RenderAsset;
use super::super::ArcCache;
use crate::colors::{self, Perspective};
use bevy::prelude::GizmoAsset;
use dualcube::prelude::*;
use std::sync::Arc;

/// The field and graph layers per axis (X, Y, Z), as `[fields, graphs]`: those of the solution (see
/// `Solution::prepare_flow`). The fields depend on the mesh only, the graphs on the flow graphs only: both are built
/// once (see `ArcCache`).
pub(super) fn layers(solution: &Solution) -> [[RenderAsset; 3]; 2] {
    static FIELDS: ArcCache<Mesh<INPUT>, [RenderAsset; 3]> = ArcCache::new();
    static GRAPHS: ArcCache<[FlowGraph; 3], [RenderAsset; 3]> = ArcCache::new();
    let input = solution.mesh_ref.as_ref();
    let (scale, translation) = input.scale_translation();
    let fields = FIELDS.get(&solution.mesh_ref, |input| {
        let fields = Field::all(input);
        DIRECTIONS.map(|direction| {
            let axis = direction as usize;
            let strokes = field_strokes(input, &fields[axis], direction, translation, scale);
            RenderAsset::Gizmo { asset: Arc::new(strokes), line_width: 1., depth_bias: -0.0002 - 0.00002 * axis as f32 }
        })
    });
    let graph_layers = |graphs: Option<&[FlowGraph; 3]>| {
        DIRECTIONS.map(|direction| {
            let axis = direction as usize;
            let edges = graphs.map_or(vec![], |graphs| graphs[axis].moves.all_edges().map(|(from, to, &weight)| (from, to, weight)).collect());
            let color = colors::from_direction(direction, Perspective::Primal);
            let moves = flow_graph_gizmos(&edges, input, color, translation, scale);
            RenderAsset::Gizmo { asset: Arc::new(moves), line_width: 1., depth_bias: -0.0001 - 0.00001 * axis as f32 }
        })
    };
    let graphs = match &solution.flow_graphs {
        Some(graphs) => GRAPHS.get(graphs, |graphs| graph_layers(Some(graphs))),
        None => graph_layers(None),
    };
    [fields, graphs]
}

// A stroke through the middle of every triangle along the field (interpolated over the triangle), its length relative
// to the size of the triangle times the confidence of the field there (so short on the caps that face the axis).
fn field_strokes(mesh: &Mesh<INPUT>, field: &Field, direction: Direction, translation: Vector3D, scale: f64) -> GizmoAsset {
    let color = colors::to_bevy(colors::from_direction(direction, Perspective::Primal));
    let mut gizmos = GizmoAsset::new();
    for face in mesh.face_ids() {
        let normal = mesh.normal(face);
        let sum = mesh.vertices(face).filter_map(|v| field.vector_at(v)).sum::<Vector3D>();
        let flow = (sum - normal * sum.dot(&normal)) / 3.;
        if flow.norm() <= 1e-6 {
            continue;
        }
        let half = 0.4 * mesh.size(face).sqrt() * flow.norm().min(1.) * flow.normalize();
        let center = mesh.position(face);
        gizmos.line(world_to_view(center - half, translation, scale), world_to_view(center + half, translation, scale), color);
    }
    gizmos
}
