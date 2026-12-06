//! Quad layouts on triangle meshes, cut and mapped.
//!
//! A quad layout is a quad mesh embedded on a target triangle mesh: its corners are points on the surface, and every
//! arc (a layout edge between two corners) is a polyline on the surface whose consecutive points share a triangle
//! (points that do not are joined by shortest paths). The surface is cut along the layout exactly: every triangle the
//! layout passes through is split by a constrained Delaunay triangulation of its points and arc pieces, so arcs may
//! come arbitrarily close to each other and to mesh vertices. Every patch can be mapped harmonically onto a rectangle,
//! with cotangent weights (Pinkall and Polthier 1993), or mean-value weights (Floater 2003), which onto a convex
//! rectangle cannot fold.
//!
//! This is the ground relayout (layout embedding optimization) builds on.

pub mod cut;
pub mod geodesic;
pub mod layout;
pub mod mesh;
pub mod param;
pub mod surface;

pub use cut::Cut;
pub use layout::Layout;
pub use mesh::{Mesh, Triangles};
pub use param::Weights;
pub use surface::Point;

pub type V2 = nalgebra::Vector2<f64>;
pub type V3 = nalgebra::Vector3<f64>;
pub type Map<K, V> = rustc_hash::FxHashMap<K, V>;
pub type Set<K> = rustc_hash::FxHashSet<K>;

#[cfg(test)]
mod tests;
