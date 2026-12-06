//! The polycube labeling of the refined mesh of the layout: per face, one line with its label (0 to 5: +X, -X, +Y,
//! -Y, +Z, -Z), in face order of the obj export.

use crate::formats::Export;
use anyhow::Context;
use dualcube::prelude::*;
use std::path::Path;

pub struct Flag;

impl Export for Flag {
    fn export(solution: &Solution, path: &Path) -> anyhow::Result<()> {
        let layout = solution.layout.as_ref().context("no layout")?;
        // (As the quality's labeling fidelity and corners see it; a face in no patch is -1.)
        let labels = face_labels(layout);
        let path = path.with_extension("flag");
        let text = labels.iter().map(|label| label.map_or_else(|| "-1".to_owned(), |l| l.to_string())).collect::<Vec<_>>().join("\n");
        std::fs::write(&path, text).with_context(|| format!("writing FLAG to {}", path.display()))
    }
}
