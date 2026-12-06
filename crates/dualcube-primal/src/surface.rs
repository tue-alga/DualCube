//! The surface a layout is placed on (`Layout::granulated_mesh`): an exact intrinsic triangulation of the input mesh,
//! with the loops, corners and paths as its edges, exact lengths and areas, and positions on the input mesh. It answers
//! the queries of a mesh (see `mehsh::intrinsic::IntrinsicSurface`).

use dualcube_dual::prelude::*;

/// See the module docs.
pub type Surface = mehsh::intrinsic::IntrinsicSurface<INPUT>;
