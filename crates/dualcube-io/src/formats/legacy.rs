//! Loops as older files store them (`.dc` version 4, `.loops` versions 1 and 2): the half-edges they cross (in pairs:
//! leaving a face, entering the next), with the positions of the crossings along them, or as explicit segments in faces;
//! read as curve points.

use dualcube::prelude::*;
use serde::{Deserialize, Serialize};
use slotmap::SlotMap;
use std::sync::Arc;

/// A segment of an older explicit curve: its face, and its start (see `CurvePoint::Face`; it ends where the next
/// starts).
#[derive(Clone, Debug, Deserialize)]
pub(crate) struct LegacyArc {
    pub face: FaceID,
    pub from: [f64; 2],
}

/// A loop of an older file.
#[derive(Clone, Debug, Deserialize)]
pub(crate) struct LegacyLoop {
    pub edges: Vec<EdgeID>,
    pub direction: Direction,
    #[serde(default)]
    pub surface: Vec<LegacyArc>,
    #[serde(default)]
    pub offsets: Vec<f64>,
}

/// A slot of a map of loops, as `slotmap` stores it (an odd version when it holds a loop).
#[derive(Deserialize, Serialize)]
pub(crate) struct Slot<T> {
    pub value: Option<T>,
    pub version: u32,
}

impl LegacyLoop {
    // Its points, if the file has them: where every segment starts (on an edge where the curve enters its face from
    // another face: on the side of the face its start is closest to), or where it crosses every edge.
    fn points(&self, mesh: &Mesh<INPUT>) -> Option<Vec<CurvePoint>> {
        let arcs = &self.surface;
        if !arcs.is_empty() {
            let n = arcs.len();
            let point = |i: usize| {
                let arc = &arcs[i];
                if arcs[(i + n - 1) % n].face == arc.face {
                    return CurvePoint::Face { face: arc.face, uv: arc.from };
                }
                let weights = geom::triangle_weights(arc.from);
                // (Side `k` lies opposite corner `k + 2`.)
                let k = (0..3).min_by(|&a, &b| weights[(a + 2) % 3].abs().total_cmp(&weights[(b + 2) % 3].abs())).expect("three sides");
                edge_point(mesh, mesh.edges(arc.face).nth(k).expect("a triangle"), geom::triangle_side_parameter(arc.from, k))
            };
            return Some((0..n).map(point).collect());
        }
        (!self.offsets.is_empty() && self.offsets.len() == self.edges.len()).then(|| loop_exits(mesh, &self.edges).into_iter().map(|i| edge_point(mesh, self.edges[i], self.offsets[i])).collect())
    }
}

/// The loops of an older map as curves, with the same keys: those with positions by them; those without placed along
/// their edges after them (with new keys, see `Solution::add_path`).
pub(crate) fn curve_loops(mesh: &Arc<Mesh<INPUT>>, slots: Vec<Slot<LegacyLoop>>) -> anyhow::Result<SlotMap<LoopID, Loop>> {
    let mut paths = vec![];
    let mut converted = vec![];
    for Slot { value, version } in slots {
        converted.push(match value.map(|l| (l.points(mesh), l)) {
            Some((Some(points), l)) => Slot { value: Some(Loop::new(points, l.direction)), version },
            Some((None, l)) => {
                paths.push(l);
                Slot { value: None, version: version + 1 }
            }
            None => Slot { value: None, version },
        });
    }
    // (Through the stored form of the map, which keeps the keys.)
    let loops = rmp_serde::from_slice(&rmp_serde::to_vec_named(&converted)?)?;
    let mut solution = Solution::new(mesh.clone());
    solution.replace_loops(loops);
    for l in paths {
        if solution.add_path(&l.edges, l.direction, None).is_none() {
            warn!("legacy loops: a loop cannot be placed");
        }
    }
    Ok(solution.loops)
}
