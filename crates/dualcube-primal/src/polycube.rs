//! The polycube dual to a loop structure, with integer corner coordinates from the levels of the loops.

use crate::layout::Layout;
use dualcube_dual::prelude::*;
use serde::{Deserialize, Serialize};

/// The polycube dual to a loop structure ([Snoep et al. 2025](https://doi.org/10.1137/1.9781611978575.7)): a corner per
/// loop region, a face per loop intersection.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Polycube {
    pub structure: Mesh<POLYCUBE>,
    /// The corner of every loop region.
    pub region_to_vertex: BiHashMap<LoopRegionID, VertKey<POLYCUBE>>,
}

impl Polycube {
    /// Whether a face has no normal.
    #[must_use]
    pub fn is_degenerate(&self) -> bool {
        let structure = &self.structure;
        structure.face_ids().into_iter().any(|face| structure.normal(face).iter().any(|c| c.is_nan()))
    }

    /// The polycube of `dual`, with corner coordinates from its levels (see `resize`).
    pub fn from_dual(dual: &Dual) -> Self {
        let regions = dual.loop_structure.face_ids();
        let region_index = ids::DenseIndex::of(&regions);

        // A face per vertex of the loop structure, through the regions around it (orientation reversed).
        let faces = dual
            .loop_structure
            .vert_ids()
            .into_iter()
            .map(|vert| {
                let mut face = dual.loop_structure.faces(vert).map(|region| region_index[&region]).collect_vec();
                face.reverse();
                face
            })
            .collect_vec();
        let (structure, vert_map, _) = Mesh::<POLYCUBE>::from(&faces, &vec![Vector3D::zeros(); regions.len()]).unwrap();

        let mut region_to_vertex = BiHashMap::default();
        for vert in structure.vert_ids() {
            region_to_vertex.insert(regions[*vert_map.id(&vert).unwrap()], vert);
        }
        let mut polycube = Self { structure, region_to_vertex };
        polycube.resize(dual, None);
        polycube
    }

    /// Corner coordinates from the levels of the dual (per direction, the corners of a level share its coordinate):
    /// one apart per level; with `layout`, its paths' lengths: every gap between consecutive levels is the mean, over
    /// the polycube edges that span it, of an equal share of their path's length (positive, so the levels keep their
    /// order; no edge spans no gap, as the edges of a direction connect all its levels).
    pub fn resize(&mut self, dual: &Dual, layout: Option<&Layout>) {
        let structure = &self.structure;
        // The level of every corner per direction.
        let mut level_of: HashMap<VertKey<POLYCUBE>, [usize; 3]> = HashMap::default();
        for direction in DIRECTIONS {
            for (level, zones) in dual.level_graphs.levels[direction as usize].iter().enumerate() {
                for region in zones.iter().flat_map(|&zone| &dual.level_graphs.zones[zone].regions) {
                    let vert = *self.region_to_vertex.get_by_left(region).expect("every region has a corner");
                    level_of.entry(vert).or_default()[direction as usize] = level;
                }
            }
        }
        let gaps = DIRECTIONS.map(|direction| {
            let d = direction as usize;
            let n = dual.level_graphs.levels[d].len().saturating_sub(1);
            let Some(layout) = layout else {
                return vec![1.; n];
            };
            let (mut sum, mut count) = (vec![0.; n], vec![0usize; n]);
            for edge in structure.edge_ids().into_iter().filter(|&e| e.raw() < structure.twin(e).raw()) {
                let (a, b) = (level_of[&structure.root(edge)][d], level_of[&structure.toor(edge)][d]);
                let (lo, hi) = (a.min(b), a.max(b));
                let Some(length) = (lo < hi).then(|| layout.path_length(edge)).flatten() else {
                    continue;
                };
                for k in lo..hi {
                    sum[k] += length / (hi - lo) as f64;
                    count[k] += 1;
                }
            }
            (0..n).map(|k| sum[k] / count[k].max(1) as f64).collect_vec()
        });
        // (Diagnostics: a polycube far more stretched than its levels: some gap far larger than the smallest.)
        let all = gaps.iter().flatten().copied();
        let (smallest, largest) = all.clone().fold((f64::INFINITY, 0f64), |(lo, hi), g| (lo.min(g), hi.max(g)));
        if !(largest <= 100. * smallest) && largest > 0. {
            warn!("polycube resize: gaps from {smallest:.4e} to {largest:.4e} (layout: {}); per direction: {gaps:?}", layout.is_some());
        }
        for vert in self.structure.vert_ids() {
            let coordinate = |d: usize| gaps[d][..level_of[&vert][d]].iter().sum::<f64>();
            self.structure.set_position(vert, Vector3D::new(coordinate(0), coordinate(1), coordinate(2)));
        }
    }
}
