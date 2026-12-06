//! Embedding optimization of quad layouts on triangle meshes.
//!
//! A layout is a quad mesh embedded on a target triangle mesh: its corners are points on the surface, and every arc
//! (a layout edge between two corners) is a polyline on the surface whose consecutive points share a triangle. The
//! layout is evaluated as in "Embedding Optimization of Layouts via Distortion Minimization": every patch is mapped
//! harmonically onto a rectangle (sides by arc length, the rectangle's sides the means of opposite patch sides), and
//! the distortion of these maps is summed. It is optimized without gradients, by relocation: an arc is redrawn as the
//! straight line between its corners in a joint harmonic map of its two patches, and a corner moves to the centre of
//! a joint harmonic map of the patches around it (with its arcs redrawn as the straight spokes of that map).
//!
//! The surface is cut along the layout exactly: every triangle that the layout passes through is split by a
//! constrained Delaunay triangulation of its points and arc pieces, so arcs may come arbitrarily close to each other
//! and to mesh vertices.

pub mod energy;
pub mod features;
pub mod relocate;
pub mod trace;

// (The layout, the cut and the harmonic maps are those of `quadlayout`.)
pub use energy::Energy;
pub use quadlayout::{Cut, Layout, Map, Mesh, Point, Set, Triangles, V2, V3, cut, geodesic, layout, mesh, param, surface};
