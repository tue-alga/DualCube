//! Loops on the input triangle mesh and their dual structure, following "Polycubes via dual loops" (Snoep,
//! Speckmann & Verbeek, [IMR 2025](https://doi.org/10.1137/1.9781611978575.7)) and "Robust construction of polycube
//! segmentations via dual loops" ([SGP 2025](https://doi.org/10.1111/cgf.70195)).
//!
//! - `loops`: loops as curves on the input surface, by their points on the input edges and inside its faces.
//! - `arrangement` (private): the cells that the loops cut the triangles into, and their regions.
//! - `intrinsic_loops` (private): the loops inserted into an exact intrinsic triangulation of the input mesh, and the
//!   regions and crossings read off it, from which `dual` is built.
//! - `dual`: the loop structure (intersections, segments, regions), zones, level graphs and validity checks.
//! - `fixing`: the cycles of a new loop through the loop regions that make the structure valid after removing loops.
//! - `partial`: topology of incomplete loop arrangements, to compare drawings with templates.
//! - `insertion` (private): inserting a template loop into a drawing of other template loops, arc by arc.
//! - `sampler`: finding new loops, valid by construction.
//! - `flow`: flow fields and flow graphs that steer loops along the principal axes.
//! - `loop_map`: the input surface cut by loops, as a combinatorial planar map.
//! - `surface_curve`: piecewise linear curves on the input triangles, as segments per triangle.
//! - `types`: the ids, tags and directions shared by all crates (in the prelude).

#[doc(hidden)]
pub mod arrangement;
pub mod dual;
pub mod fixing;
pub mod flow;
#[doc(hidden)]
pub mod insertion;
#[doc(hidden)]
pub mod intrinsic_loops;
pub mod loop_map;
pub mod loops;
pub mod partial;
pub mod sampler;
pub mod surface_curve;
pub mod types;

pub mod prelude {
    pub use crate::arrangement::SurfaceCurveError;
    pub use crate::dual::*;
    pub use crate::flow::*;
    pub use crate::loops::*;
    pub use crate::sampler::*;
    pub use crate::types::prelude::*;
}

// Root paths used by the skeleton crate (e.g., `dualcube_dual::Dual`, `dualcube_dual::FlowGraph`).
pub use dual::*;
pub use flow::FlowGraph;
pub use loops::*;
pub use sampler::*;
pub use surface_curve::*;
