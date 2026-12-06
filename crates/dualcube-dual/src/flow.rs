//! Flow fields and flow graphs that steer loops along the principal axes ([Snoep et al.
//! 2025](https://doi.org/10.1111/cgf.70195)).
//!
//! Per axis, the flow field gives at every vertex the direction around the axis (normal x tangential part of the
//! axis), scaled by the sine of the angle between normal and axis (one on the sides, zero on the caps that face the
//! axis). Deliberately unsmoothed: smoothing spreads directions across features and gives worse polycube loops. The
//! flow graph turns it into a weighted graph over the mesh edges, in which loops are searched as cycles.
//!
//! `LoopCost::Angle` weights the same graph without a field, as in the paper: a move costs the angle between the axis
//! and its direction crossed with the normal of its triangle, to the power `ANGLE_STRICTNESS`.

use crate::prelude::*;
use serde::{Deserialize, Serialize};

const EPS: f64 = 1e-12;
// The strictness factor alpha of `LoopCost::Angle`.
const ANGLE_STRICTNESS: i32 = 10;

/// How the moves of loops are weighted.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum LoopCost {
    /// By their length and how well they follow the flow field (loops also keep away from each other).
    #[default]
    Flow,
    /// By the angle of the move alone (see the module docs).
    Angle,
}

/// The flow field of one axis.
#[derive(Debug, Clone)]
pub struct Field {
    /// The vector at every vertex.
    pub vectors: HashMap<VertID, Vector3D>,
}

impl Field {
    /// The fields of the three axes (indexed by `Direction as usize`).
    pub fn all(mesh: &Mesh<INPUT>) -> [Self; 3] {
        DIRECTIONS.map(|axis| Self { vectors: mesh.vert_ids().into_iter().map(|id| (id, around_axis(mesh.normal(id).normalize(), Vector3D::from(axis)))).collect() })
    }

    pub fn vector_at(&self, id: VertID) -> Option<Vector3D> {
        self.vectors.get(&id).copied()
    }
}

// The unit direction around `axis` at a point with unit `normal`, scaled by the length of the tangential part of the
// axis (the sine of the angle between normal and axis).
fn around_axis(normal: Vector3D, axis: Vector3D) -> Vector3D {
    let tangent_axis = axis - normal * axis.dot(&normal);
    let confidence = tangent_axis.norm();
    if confidence < EPS {
        return Vector3D::zeros();
    }
    normal.cross(&tangent_axis).normalize() * confidence
}

// Moves cost their length, scaled by `1 + ALIGNMENT_WEIGHT * misalignment + CONFIDENCE_WEIGHT * (1 - flow magnitude)`.
const ALIGNMENT_WEIGHT: f64 = 10.;
const CONFIDENCE_WEIGHT: f64 = 10.;
// Weight of the exact per-face target direction, relative to the vertex field (interpolated over the face).
const FACE_WEIGHT: f64 = 0.5;
// Landmarks for the A* bounds (see `FlowGraph::bound_towards`): more give tighter bounds, each costs two Dijkstra
// searches and 16 bytes per mesh edge.
const LANDMARKS: usize = 8;

type Move = (EdgeID, f64);

/// The moves of loops along the flow of one axis (between the mesh edges, through a face or to the twin), with their
/// costs.
#[derive(Clone, Debug)]
pub struct FlowGraph {
    /// How the moves are weighted.
    pub cost: LoopCost,
    pub moves: DiGraphMap<EdgeID, f64>,
    // The moves from every edge with their costs, in the order of `moves` (whose `edges` looks up every cost; the
    // searches iterate these in their inner loops).
    outgoing: ids::SecMap<EDGE, INPUT, Vec<Move>>,
    /// The least cost per distance (between edge midpoints) over the moves through a face, 0 if a cost is negative or
    /// NaN: a scale for A* bounds.
    pub cost_per_distance: f64,
    // The landmarks of the moves (by the index of their mesh edges), built when first asked for; none if a cost is
    // negative or NaN.
    landmarks: std::sync::OnceLock<Option<(ids::DenseIndex<EDGE, INPUT>, fastar::Landmarks)>>,
}

impl FlowGraph {
    /// The moves from `edge` with their costs.
    pub fn outgoing(&self, edge: EdgeID) -> impl Iterator<Item = Move> + '_ {
        self.outgoing.get(&edge).into_iter().flatten().copied()
    }

    /// Lower bounds on the cost of the cheapest moves from an edge to `to`, by landmarks (ALT, see
    /// `fastar::Landmarks`): admissible and consistent for any search whose steps cost at least these moves. Usually
    /// much tighter than geometric bounds. The landmarks are built when first asked for.
    pub fn bound_towards(&self, to: EdgeID) -> impl Fn(EdgeID) -> f64 + '_ {
        let landmarks = self.landmarks.get_or_init(|| {
            let nodes: Vec<_> = self.moves.nodes().collect();
            if self.moves.all_edges().any(|(_, _, &cost)| !(cost >= 0.)) {
                return None;
            }
            let index = ids::DenseIndex::of(&nodes);
            let landmarks = fastar::Landmarks::new(nodes.len(), LANDMARKS, |v, out| {
                out.extend(self.outgoing(nodes[v]).map(|(next, cost)| (index[&next], cost)));
            });
            Some((index, landmarks))
        });
        let towards = landmarks.as_ref().and_then(|(index, landmarks)| Some((index, landmarks.towards(index.get(&to)?))));
        move |from| match &towards {
            Some((index, towards)) => index.get(&from).map_or(0., towards),
            None => 0.,
        }
    }
}

/// The flow graphs of the three axes: every move, costing more the more it deviates from the flow.
pub fn build_flow_graphs(mesh: &Mesh<INPUT>, fields: &[Field; 3]) -> [FlowGraph; 3] {
    build_graphs(mesh, LoopCost::Flow, |axis, edge, next| edge_weight(mesh, &fields[axis as usize], axis, edge, next))
}

/// The graphs of the three axes that loops are searched in, by `cost`.
pub fn build_loop_graphs(mesh: &Mesh<INPUT>, cost: LoopCost) -> [FlowGraph; 3] {
    match cost {
        LoopCost::Flow => build_flow_graphs(mesh, &Field::all(mesh)),
        LoopCost::Angle => build_graphs(mesh, cost, |axis, edge, next| angle_weight(mesh, axis, edge, next)),
    }
}

fn build_graphs(mesh: &Mesh<INPUT>, cost: LoopCost, weight: impl Fn(Direction, EdgeID, EdgeID) -> f64) -> [FlowGraph; 3] {
    let nodes = mesh.edge_ids();
    let neighbors = mesh.neighbor_function_edgegraph();

    DIRECTIONS.map(|axis| {
        let mut all = vec![];
        for &edge in &nodes {
            for next in neighbors(edge) {
                all.push((edge, next, weight(axis, edge, next)));
            }
        }
        let moves = digraph_map(&nodes, &all);
        let mut outgoing = ids::SecMap::new();
        for &edge in &nodes {
            outgoing.insert(&edge, moves.edges(edge).map(|(_, next, &cost)| (next, cost)).collect());
        }
        FlowGraph { cost, cost_per_distance: cost_per_distance(mesh, &moves), moves, outgoing, landmarks: std::sync::OnceLock::new() }
    })
}

fn cost_per_distance(mesh: &Mesh<INPUT>, moves: &DiGraphMap<EdgeID, f64>) -> f64 {
    let mut scale = f64::INFINITY;
    for (from, to, &weight) in moves.all_edges() {
        if weight.is_nan() || weight < 0. {
            return 0.;
        }
        let distance = (mesh.position(to) - mesh.position(from)).norm();
        if mesh.twin(from) != to && distance > 1e-12 {
            scale = scale.min(weight / distance);
        }
    }
    if scale.is_finite() { scale } else { 0. }
}

// The cost of a move by `LoopCost::Angle` (crossing an edge is free).
fn angle_weight(mesh: &Mesh<INPUT>, axis: Direction, e0: EdgeID, e1: EdgeID) -> f64 {
    if mesh.twin(e0) == e1 {
        return 0.;
    }
    assert!(mesh.face(e0) == mesh.face(e1));
    let side = (mesh.position(e1) - mesh.position(e0)).cross(&mesh.normal(mesh.face(e0)));
    let angle = if side.norm() > EPS { side.angle(&Vector3D::from(axis)) } else { std::f64::consts::FRAC_PI_2 };
    angle.powi(ANGLE_STRICTNESS)
}

// Cost of moving from edge `e0` to `e1` through their face: its length, scaled by misalignment with the flow and by
// flow uncertainty (cf. the anisotropic metric of Campen, Bommes & Kobbelt 2012, "Dual loops meshing":
// https://doi.org/10.1145/2185520.2185606). Crossing to the twin is free.
fn edge_weight(mesh: &Mesh<INPUT>, field: &Field, axis: Direction, e0: EdgeID, e1: EdgeID) -> f64 {
    if mesh.twin(e0) == e1 {
        return 0.0;
    }
    assert!(mesh.face(e0) == mesh.face(e1));
    // The flow: the field at the midpoints of both edges (the mean of the vectors at their endpoints), blended with the
    // exact target of the face, which matters on large flat faces, e.g., of CAD models, whose vertices mostly lie on
    // features with averaged normals.
    let normal = mesh.normal(mesh.face(e0)).normalize();
    let at_edge = |edge: EdgeID| match (field.vector_at(mesh.root(edge)), field.vector_at(mesh.toor(edge))) {
        (Some(f0), Some(f1)) => 0.5 * (f0 + f1),
        _ => Vector3D::zeros(),
    };
    let flow = face_flow(normal, axis, 0.5 * (at_edge(e0) + at_edge(e1)));
    move_cost(flow, mesh.position(e1) - mesh.position(e0))
}

/// The flow in a face of unit normal `normal`: `vertex_flow` (of the field) blended with the exact target of the face.
#[must_use]
pub fn face_flow(normal: Vector3D, axis: Direction, vertex_flow: Vector3D) -> Vector3D {
    let axis_vector = Vector3D::from(axis);
    let face_target = normal.cross(&(axis_vector - normal * axis_vector.dot(&normal)));
    (1.0 - FACE_WEIGHT) * vertex_flow + FACE_WEIGHT * face_target
}

/// The cost of moving by `delta` where the flow is `flow`: its length, scaled by misalignment and flow uncertainty.
#[must_use]
pub fn move_cost(flow: Vector3D, delta: Vector3D) -> f64 {
    let flow_magnitude = flow.norm().clamp(0.0, 1.0);
    let length = delta.norm();
    let cos = if flow_magnitude > 1e-12 && length > 1e-12 { flow.dot(&delta) / (flow.norm() * length) } else { 0.0 };
    // tan^2(angle / 2): zero when aligned, one when orthogonal, unbounded when opposite to the flow.
    let misalignment = ((1.0 - cos) / (1.0 + cos).max(1e-3)).min(1e3);
    length * (1.0 + ALIGNMENT_WEIGHT * misalignment + CONFIDENCE_WEIGHT * (1.0 - flow_magnitude))
}
