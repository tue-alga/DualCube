//! Intrinsic triangulations (see the `intrinsic` crate, re-exported here) on meshes of this crate: a mesh as the input of an
//! intrinsic triangulation (`InputMesh`), an intrinsic triangulation with its faces in the mesh's terms
//! (`IntrinsicSurface`), and curves inserted into one exactly (`Curves`).

pub use ::intrinsic::*;

mod curves;
mod input;
mod lazy;
mod surface;
pub use curves::{Curves, canonical_face};
pub use input::InputMesh;
pub use surface::IntrinsicSurface;

/// Exact (rational) numbers and points, and the traits to work with them.
pub mod rational {
    pub use super::curves::{Exact, ExactPoint, exact, lerp_exact, orient_exact, split_fraction};
    pub use num_traits::{One, Signed, ToPrimitive, Zero};
}

#[cfg(test)]
pub(crate) mod tests;
