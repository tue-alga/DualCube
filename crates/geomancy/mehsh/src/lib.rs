//! A meh mesh processing library: polygon meshes (closed, or with boundaries) as half-edge structures, with typed keys.
//!
//! - [`mesh`]: the half-edge [`Mesh`](mesh::connectivity::Mesh), its construction and element queries, and
//!   algorithms on it (refinement, point location, geodesic distances).
//! - [`integrations`]: reading and writing OBJ files, and conversion to Bevy meshes.
//! - [`intrinsic`]: intrinsic triangulations (the `intrinsic` crate, re-exported) on meshes of this crate, and curves
//!   inserted into them exactly.
//! - [`utils`]: geometry helpers, typed keys and maps, math, and scalar and vector types.

pub mod integrations;
pub mod intrinsic;
pub mod mesh;
pub mod utils;

pub mod prelude {
    pub use crate::mesh::algo::geodesic;
    pub use crate::mesh::algo::location::{face::FaceLocation, vert::VertLocation};
    pub use crate::mesh::connectivity::{EDGE, EdgeKey, FACE, FaceKey, HasEdges, HasFaces, HasNeighbors, HasNormal, HasPosition, HasSize, HasVertices, Mesh, MeshError, MeshWithMaps, SetPosition, Tag, VERT, VertKey};
    pub use crate::utils::geom;
    pub use crate::utils::ids;
    pub use crate::utils::math;
    pub use crate::utils::primitives::*;
    pub use fastar::{ShortestPaths, shortest_paths};
    pub use itertools::Itertools;
    pub use rustc_hash::{FxHashMap as HashMap, FxHashSet as HashSet};
    pub use tracing::{debug, error, info, warn};
}

#[cfg(test)]
mod tests;
