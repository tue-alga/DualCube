//! The primal side of a polycube segmentation (Snoep et al.: [IMR 2025](https://doi.org/10.1137/1.9781611978575.7),
//! [SGP 2025](https://doi.org/10.1111/cgf.70195)): the polycube derived from the loop structure (`polycube`), and its
//! layout on the input surface (`layout`): corners at mesh vertices, edges as non-crossing paths, faces as patches,
//! which give the polycube segmentation and map. Post-processing straightens the paths (`straighten`); `corners` holds
//! the score of a layout for its mutations (`LayoutScore`).

pub mod center_lines;
pub mod corners;
mod double;
pub mod intrinsic_map;
pub mod inverse_map;
pub mod layout;
pub mod polycube;
pub mod straighten;
pub mod surface;

pub mod prelude {
    pub use crate::center_lines::*;
    pub use crate::corners::*;
    pub use crate::intrinsic_map::*;
    pub use crate::inverse_map::*;
    pub use crate::layout::*;
    pub use crate::polycube::*;
    pub use crate::straighten::*;
    pub use crate::surface::*;
    pub use mehsh::intrinsic::Location;
}
