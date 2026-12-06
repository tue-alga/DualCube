//! The file formats: reading a solution (an obj mesh, or `.dc`) and writing it in each format.

pub mod apg;
pub mod dc;
mod dc2;
pub mod flag;
mod legacy;
pub mod nlr;
pub mod obj;

use dualcube::prelude::*;
use std::{path::Path, sync::Arc};

/// A format a solution can be written in; the path's extension is replaced by the format's own.
pub trait Export {
    fn export(solution: &Solution, path: &Path) -> anyhow::Result<()>;
}

/// A format a solution can be read from.
pub trait Import {
    fn import(path: &Path) -> anyhow::Result<Solution>;
}

fn extension_of(path: &Path) -> anyhow::Result<String> {
    path.extension().and_then(|e| e.to_str()).map(str::to_ascii_lowercase).ok_or_else(|| anyhow::anyhow!("{} has no file extension", path.display()))
}

/// Reads a mesh (obj) as a solution without loops, or a solution (dc), by the path's extension.
pub fn import_solution(path: &Path) -> anyhow::Result<Solution> {
    match extension_of(path)?.as_str() {
        "obj" => {
            let (mesh, ..) = Mesh::from_file(path).map_err(|err| anyhow::anyhow!("reading mesh {}: {err}", path.display()))?;
            // (A surface of positive genus is replaced by that of its TetGen volume where TetGen split it; a TetGen
            // failure keeps the mesh as read, and the skeleton reports it again.)
            let mesh = match dualcube::skeleton::validate::conform_input(&mesh) {
                Ok(Some((refined, added))) => {
                    info!("{}: TetGen added {added} boundary vertices", path.display());
                    refined
                }
                Ok(None) => mesh,
                Err(error) => {
                    warn!("{}: input kept as read ({error})", path.display());
                    mesh
                }
            };
            Ok(Solution::new(Arc::new(mesh)))
        }
        "dc" => dc::Dc::import(path),
        ext => anyhow::bail!("unsupported file extension `{ext}` for {}", path.display()),
    }
}

/// Writes a solution in the format of the path's extension (see [`export_solution_as`]).
pub fn export_solution(solution: &Solution, path: &Path) -> anyhow::Result<()> {
    export_solution_as(solution, path, &extension_of(path)?)
}

/// Writes a solution in a format: dc, obj, flag, apg or nlr.
pub fn export_solution_as(solution: &Solution, path: &Path, format: &str) -> anyhow::Result<()> {
    match format {
        "dc" => dc::Dc::export(solution, path),
        "obj" => obj::Obj::export(solution, path),
        "flag" => flag::Flag::export(solution, path),
        "apg" => apg::Apg::export(solution, path),
        "nlr" => nlr::Nlr::export(solution, path),
        other => anyhow::bail!("unsupported format `{other}` for {}", path.display()),
    }
}
