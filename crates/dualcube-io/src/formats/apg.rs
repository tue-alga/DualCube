//! The polycube as an abstract polycube graph: its faces, and its edges with axis labels and integer target lengths
//! (the lengths of their layout paths, relative to the shortest).

use crate::formats::Export;
use dualcube::prelude::*;
use std::io::Write;
use std::path::Path;

/// Export as an abstract polycube graph.
pub struct Apg;

impl Export for Apg {
    fn export(solution: &Solution, path: &Path) -> anyhow::Result<()> {
        let dual = solution.dual.as_ref().map_err(|e| anyhow::anyhow!("{e:?}"))?;
        let layout = solution.layout.as_ref().ok_or_else(|| anyhow::anyhow!("no layout"))?;
        let mut file = std::fs::File::create(path.with_extension("apg"))?;

        let mut polycube = Polycube::from_dual(dual);
        polycube.resize(dual, Some(layout));
        let structure = &polycube.structure;
        let vert_ids = ids::DenseIndex::of(&structure.vert_ids());

        writeln!(file, "/ comments are lines starting with a slash (/), they should be ignored when parsing the file\n/ \n/ number of faces, number of edges, and number of vertices:")?;
        writeln!(file, "{} {} {}", structure.face_ids().len(), structure.edge_ids().len() / 2, structure.vert_ids().len())?;
        writeln!(file, "/ faces in format of:\n/ <VERT_ID> <VERT_ID> <VERT_ID> <VERT_ID>")?;
        for face_id in structure.face_ids() {
            writeln!(file, "{}", structure.vertices(face_id).map(|v| vert_ids[&v]).collect_vec().iter().rev().join(" "))?;
        }

        writeln!(file, "/ edges in format of:\n/ <VERT_ID> <VERT_ID> <AXIS_LABEL> <TARGET_LENGTH>")?;
        // Per edge (one of each twin pair: the one along its positive axis): its line and the length of its path.
        let mut edges = vec![];
        for edge_id in structure.edge_ids() {
            let (direction, orientation) = to_principal_direction(structure.vector(edge_id).normalize());
            if orientation == Sign::Negative {
                continue;
            }
            let Some([v1, v2]) = structure.vertices(edge_id).collect_array::<2>() else {
                anyhow::bail!("polycube edge {edge_id:?} does not have exactly two endpoints");
            };
            let label = ["X", "Y", "Z"][direction as usize];
            let path = layout.edge_to_path.get(&edge_id).ok_or_else(|| anyhow::anyhow!("layout has no path for polycube edge {edge_id:?}"))?;
            let length = path.windows(2).map(|w| layout.granulated_mesh.distance(w[0], w[1])).sum::<f64>();
            edges.push((format!("{} {} {label}", vert_ids[&v1], vert_ids[&v2]), length));
        }

        let min_edge_length = edges.iter().map(|(_, length)| *length).fold(f64::MAX, f64::min);
        if !(min_edge_length > 0.0 && min_edge_length.is_finite()) {
            anyhow::bail!("degenerate layout: shortest edge path has length {min_edge_length}");
        }
        for (line, length) in edges {
            writeln!(file, "{line} {}", (length / min_edge_length).ceil() as u32)?;
        }
        Ok(())
    }
}
