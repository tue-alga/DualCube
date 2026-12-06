//! Polycube segmentation of triangle meshes via dual loops, as in "Polycubes via dual loops"
//! ([Snoep, Speckmann, Verbeek, IMR 2025](https://doi.org/10.1137/1.9781611978575.7)) and "Robust construction of
//! polycube segmentations via dual loops" ([Snoep, Speckmann, Verbeek, SGP 2025](https://doi.org/10.1111/cgf.70195)).
//!
//! A [`Solution`] holds the loops on an input mesh and everything derived from them (`solution`), with the loop
//! operations of `dual` built on `dualcube_dual` and the layout of `dualcube_primal`. The modules follow the pipeline:
//!
//! - `preprocessing`: the protrusions of the input (`features`).
//! - `initial`: a first loop structure: three crossing loops (`cube`), or loops from the skeleton (`skeleton`).
//! - `optimization`: the loop mutations (`loop_mutations`, `center` loops), the primal mutations (`primal_mutations`:
//!   corner moves), the `quality`, the `method` with its switches and presets
//!   (as in the paper, or everything added since), and the `framework` that combines them (cycles of annealing or
//!   evolution and hill climbing, tabu, adaptive mutation choice, monitor).
//! - `drawing`: loops and paths as bands, for figures and the GUI.

pub mod drawing;
pub mod dual;
pub mod solution;

/// Before the search: the protrusions of the input mesh.
pub mod preprocessing {
    pub mod features;
}

/// The first loop structure: three crossing loops (`cube`), or the loops of the skeleton (`skeleton`).
pub mod initial {
    pub mod cube;
    pub mod skeleton;
}

/// The search: loop mutations (with `center` loops), primal mutations (corner moves), the quality, and the framework
/// that combines them.
pub mod optimization {
    pub mod bad_loops;
    pub mod center;
    pub mod loop_mutations;
    pub mod method;
    pub mod primal_mutations;
    pub mod quality;

    /// Alternating cycles of a search over the loops (`annealing` or `evolution`) and layout hill climbing (`coupled`), with the shared machinery of
    /// `search` (offspring, tabu), adaptive mutation choice (`selection`) and progress reports (`monitor`).
    pub mod framework {
        pub mod annealing;
        pub mod coupled;
        pub mod evolution;
        pub mod monitor;
        pub mod search;
        pub mod selection;
    }
}

pub mod prelude {
    pub use dualcube_dual::prelude::*;

    pub use dualcube_primal::prelude::*;
    pub use mesher_quad::{DEFAULT_QUAD_FACTOR, QUAD, Quad, QuadDensity, build_quad_from_layout, relocated_layout, surface_layout};

    pub use crate::drawing::*;
    pub use crate::optimization::framework::annealing::*;
    pub use crate::optimization::framework::coupled::*;
    pub use crate::optimization::framework::monitor::*;
    pub use crate::optimization::framework::selection::*;
    pub use crate::optimization::loop_mutations::*;
    pub use crate::optimization::method::*;
    pub use crate::optimization::quality::*;
    pub use crate::preprocessing::features::Protrusion;
    pub use crate::solution::*;
}

pub use skeleton;

pub use prelude::*;
