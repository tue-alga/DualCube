//! Types shared by the crates of this workspace: the tags and ids of the input mesh and the polycube, the axis
//! directions and signs, and small helpers (Fx-hashed petgraph graphs and bimaps keyed by our own ids).

pub mod parallel;

pub mod prelude {
    pub use crate::types::parallel::{drop_later, on_side_pool, pool, with_cpu_share};
    pub use crate::types::{BiHashMap, DIRECTIONS, DiGraphMap, Direction, EdgeID, FaceID, INPUT, POLYCUBE, Sign, VertID, digraph_map, to_principal_direction, to_vector};
    pub use mehsh::prelude::*;
    pub use ordered_float::OrderedFloat;
    pub use petgraph;
    pub use std::collections::VecDeque;
}

use mehsh::prelude::*;
use serde::{Deserialize, Serialize};
use std::fmt::Display;

#[derive(Default, Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct INPUT;
pub type VertID = VertKey<INPUT>;
pub type EdgeID = EdgeKey<INPUT>;
pub type FaceID = FaceKey<INPUT>;

#[derive(Copy, Clone, Default, PartialEq, Eq, Debug, Hash, Serialize, Deserialize)]
pub enum Direction {
    #[default]
    X,
    Y,
    Z,
}

impl Display for Direction {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}-direction", ["x", "y", "z"][*self as usize])
    }
}

pub const DIRECTIONS: [Direction; 3] = [Direction::X, Direction::Y, Direction::Z];

#[derive(Default, Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Sign {
    #[default]
    Positive,
    Negative,
}

impl From<Direction> for Vector3D {
    fn from(dir: Direction) -> Self {
        Self::ith(dir as usize, 1.)
    }
}

pub fn to_principal_direction(v: Vector3D) -> (Direction, Sign) {
    if v.iter().any(|c| c.is_nan()) {
        // E.g. a normalized zero-length vector.
        warn!("to_principal_direction: degenerate vector {v:?}, defaulting to +X");
        return (Direction::X, Sign::Positive);
    }
    // First maximum wins ties (x before y before z).
    let i = v.iamax();
    (DIRECTIONS[i], if v[i] > 0. { Sign::Positive } else { Sign::Negative })
}

pub fn to_vector(dir: Direction, sign: Sign) -> Vector3D {
    let v = Vector3D::from(dir);
    match sign {
        Sign::Positive => v,
        Sign::Negative => -v,
    }
}

#[derive(Default, Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct POLYCUBE;

/// A bidirectional map with Fx hashing (deterministic, like the prelude's `HashMap`).
pub type BiHashMap<L, R> = bimap::BiHashMap<L, R, rustc_hash::FxBuildHasher, rustc_hash::FxBuildHasher>;

/// A directed graph keyed by our own node ids (so petgraph's algorithms return them), without parallel edges.
pub type DiGraphMap<V, E> = petgraph::graphmap::DiGraphMap<V, E, rustc_hash::FxBuildHasher>;

/// The graph on `nodes` (in this order) with `edges` (no two between the same nodes in the same direction). The
/// neighbors of a node come in reverse order of `edges`: the searches break ties by this order.
#[must_use]
pub fn digraph_map<V: petgraph::graphmap::NodeTrait, E: Clone>(nodes: &[V], edges: &[(V, V, E)]) -> DiGraphMap<V, E> {
    let mut graph = DiGraphMap::with_capacity_and_hasher(nodes.len(), edges.len(), rustc_hash::FxBuildHasher);
    for &node in nodes {
        graph.add_node(node);
    }
    for (from, to, weight) in edges.iter().rev() {
        let parallel = graph.add_edge(*from, *to, weight.clone()).is_some();
        debug_assert!(!parallel, "parallel edges");
    }
    graph
}
