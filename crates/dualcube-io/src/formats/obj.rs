//! The refined mesh of the layout as an obj file.

use crate::formats::Export;
use anyhow::Context;
use dualcube::prelude::*;
use std::path::Path;

pub struct Obj;

impl Export for Obj {
    fn export(solution: &Solution, path: &Path) -> anyhow::Result<()> {
        let path = path.with_extension("obj");
        let layout = solution.layout.as_ref().context("no layout")?;
        layout.granulated_mesh.to_mesh().to_obj(&path).with_context(|| format!("writing Obj to {}", path.display()))?;
        Ok(())
    }
}
