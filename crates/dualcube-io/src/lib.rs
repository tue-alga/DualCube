//! Files of `DualCube`: solutions and meshes in and out (`formats`), paper figures of a solution (`figure`), and
//! benchmarks of the optimization over sets of models (`benchmark`).

pub mod benchmark;
pub mod figure;
pub mod formats;

pub use crate::formats::{Export, Import, apg::Apg, dc::Dc, export_solution, export_solution_as, flag::Flag, import_solution, nlr::Nlr, obj::Obj};
