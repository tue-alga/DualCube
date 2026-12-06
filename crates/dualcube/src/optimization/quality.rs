//! Quality criteria for polycube segmentations.
//!
//! A [`QualityReport`] collects the terms. With the weights in [`QualityParams`], the penalty is
//! `P = w_F fidelity + w_D distortion + beta #loops + w_features features`,
//! and the score `1 / (1 + P)` lies in (0, 1] (`Score::Penalty`). `Score::Alignment` is that of the paper: `alignment -
//! beta #loops`.
//!
//! - *alignment*: area-weighted mean of n(t) · l(t), as in
//!   [PolyCut](https://doi.org/10.1145/2508363.2508388) and [Evocube](https://doi.org/10.1111/cgf.14649).
//! - *fidelity*: area-weighted mean of (1/c - c)^2 with c = n(t) · l(t): the symmetric Dirichlet energy
//!   ([Smith & Schaefer 2015](https://doi.org/10.1145/2766947)) of flattening a triangle onto its label plane.
//! - *distortion*: the distortion of the quick polycube map on the intrinsic triangulation of the layout
//!   (`Layout::intrinsic_polycube_map`, its mean symmetric Dirichlet energy), minus 1 (0 if isometric).
//! - *features*: how far the loops are from separating every protrusion (`Solution::unseparated_features`).
//!
//! Besides, as the meshes dataset benchmark scores a polycube segmentation (`score` in polycube-to-hexmesh's
//! `benchmark.py`), on its labeling per triangle of the layout's mesh (as exported as obj and flag, see
//! [`face_labels`]):
//! - *labeling fidelity*: area-weighted mean of n(t) · l(t) over those triangles (at most 1, higher is better);
//! - *labeling corners* (the benchmark's compactness): the vertices on triangles of three or more labels (lower is
//!   better).

use crate::prelude::*;
use serde::{Deserialize, Serialize};

// Triangles whose normal deviates more than this from their label count as folded (distortion is capped).
const MAX_DISTORTION_ANGLE: f64 = 80f64.to_radians();

/// What a solution is scored by (see the module docs).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Score {
    /// `1 / (1 + P)`, by all weights.
    #[default]
    Penalty,
    /// The alignment minus the penalty per loop.
    Alignment,
}

/// Weights of the quality terms (all terms are penalties), and how they make up the score.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct QualityWeights {
    pub score: Score,
    pub fidelity: f64,
    /// Penalty per loop (beta).
    pub complexity: f64,
    /// Penalty per protrusion not separated by loops of all three axes (a third per missing axis).
    pub features: f64,
    /// The fast estimate of the distortion of the polycube map.
    pub distortion: f64,
}

impl Default for QualityWeights {
    fn default() -> Self {
        Self { score: Score::Penalty, fidelity: 1., complexity: 0.01, features: 0.05, distortion: 0.5 }
    }
}

/// The quality criterion.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct QualityParams {
    pub weights: QualityWeights,
}

/// Which terms to compute.
#[derive(Clone, Copy, Debug, Default)]
pub struct QualityTerms {
    pub fidelity: bool,
    pub corners: bool,
    pub features: bool,
    pub distortion: bool,
    /// The labeling fidelity and corners (see `labeling_scores`): shown, not scored.
    pub labeling: bool,
}

impl QualityTerms {
    #[must_use]
    pub const fn all() -> Self {
        Self { fidelity: true, corners: true, features: true, distortion: true, labeling: true }
    }

    /// Only the terms with a nonzero weight.
    #[must_use]
    pub fn needed(weights: &QualityWeights) -> Self {
        if weights.score == Score::Alignment {
            return Self::default();
        }
        Self { fidelity: weights.fidelity != 0., corners: false, features: weights.features != 0., distortion: weights.distortion != 0., labeling: false }
    }
}

/// All quality terms of a solution (`None` if not computed or not available).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct QualityReport {
    /// Area-weighted mean alignment of the triangles with their labels.
    pub alignment: Option<f64>,
    pub fidelity: Option<f64>,
    pub loops: usize,
    pub corners: Option<usize>,
    /// See `Solution::unseparated_features`.
    #[serde(default)]
    pub features: Option<f64>,
    /// See `IntrinsicMap::distortion` (minus 1).
    #[serde(default)]
    pub distortion: Option<f64>,
    /// The benchmark's fidelity and compactness of the labeling per triangle (see the module docs).
    #[serde(default)]
    pub labeling_fidelity: Option<f64>,
    #[serde(default)]
    pub labeling_corners: Option<usize>,
}

impl QualityReport {
    /// The score for the given weights (higher is better), or `None` if a term with a nonzero weight is missing.
    #[must_use]
    pub fn score(&self, w: &QualityWeights) -> Option<f64> {
        match w.score {
            Score::Penalty => Some(1. / (1. + self.penalty(w)?.max(0.))),
            Score::Alignment => Some(self.alignment? - w.complexity * self.loops as f64),
        }
    }

    /// The penalty P (see the module docs), or `None` if a term with a nonzero weight is missing.
    #[must_use]
    pub fn penalty(&self, w: &QualityWeights) -> Option<f64> {
        let mut sum = 0.;
        for (weight, value) in [(w.fidelity, self.fidelity), (w.features, self.features), (w.distortion, self.distortion)] {
            if weight != 0. {
                sum += weight * value?;
            }
        }
        Some(sum + w.complexity * self.loops as f64)
    }

    /// Compute the given terms for a complete layout, as it is (its paths are straightened only at the end of a cycle,
    /// see `Solution::post_processed`). Alignment is always included.
    #[must_use]
    pub fn compute(loops: usize, features: f64, layout: &Layout, terms: QualityTerms) -> Self {
        let fidelity = terms.fidelity.then(|| layout_distortion(layout)).flatten();
        let distortion = terms.distortion.then(|| layout.intrinsic_distortion(&layout.resized_polycube()).map(|(distortion, _)| distortion - 1.)).flatten();
        let (labeling_fidelity, labeling_corners) = terms.labeling.then(|| labeling_scores(layout)).flatten().unzip();
        Self { alignment: layout.alignment, fidelity, loops, corners: terms.corners.then(|| corner_count(&layout.polycube_ref)), features: terms.features.then_some(features), distortion, labeling_fidelity, labeling_corners }
    }
}

/// The label of every face of the layout's mesh (0 to 5: +X, -X, +Y, -Y, +Z, -Z), in its face order (that of its obj
/// export), as its patch's polycube face is labeled; `None` for a face in no patch.
#[must_use]
pub fn face_labels(layout: &Layout) -> Vec<Option<usize>> {
    let mesh = &layout.granulated_mesh;
    let index = ids::DenseIndex::of(&mesh.face_ids());
    let mut labels = vec![None; mesh.face_ids().len()];
    for (&patch_id, patch) in &layout.face_to_patch {
        let (direction, sign) = to_principal_direction(layout.polycube_ref.structure.normal(patch_id).normalize());
        for face in &patch.faces {
            labels[index[face]] = Some(2 * direction as usize + usize::from(sign == Sign::Negative));
        }
    }
    labels
}

/// The labeling fidelity and corners of the layout (see the module docs), as the benchmark computes them from the obj
/// and flag exports; `None` if a face has no label.
#[must_use]
pub fn labeling_scores(layout: &Layout) -> Option<(f64, usize)> {
    let mesh = &layout.granulated_mesh;
    let labels = face_labels(layout).into_iter().collect::<Option<Vec<_>>>()?;
    let (mut dot, mut area) = (0., 0.);
    let mut at_vertex: HashMap<VertID, u8> = HashMap::default();
    for (face, &label) in mesh.face_ids().into_iter().zip(&labels) {
        let [a, b, c] = mesh.triangle(face);
        let cross = (b - a).cross(&(c - a));
        let axis = to_vector(DIRECTIONS[label / 2], if label % 2 == 0 { Sign::Positive } else { Sign::Negative });
        // (Twice the area times the unit normal, and twice the area: the factors cancel.)
        dot += cross.dot(&axis);
        area += cross.norm();
        for v in mesh.vertices(face) {
            *at_vertex.entry(v).or_default() |= 1 << label;
        }
    }
    let corners = at_vertex.values().filter(|labels| labels.count_ones() >= 3).count();
    Some((if area > 0. { dot / area } else { 0. }, corners))
}

/// The share of the penalty per path and corner, to target mutations: a path gets half of its two patches, and a
/// corner a quarter of its patches.
#[derive(Clone, Debug, Default)]
pub(crate) struct ElementPenalties {
    /// Per polycube edge (both orientations).
    pub(crate) paths: HashMap<EdgeKey<POLYCUBE>, f64>,
    pub(crate) corners: HashMap<VertKey<POLYCUBE>, f64>,
}

/// The penalty of every path and corner of a layout.
pub(crate) fn element_penalties(layout: &Layout, weights: &QualityWeights) -> ElementPenalties {
    let structure = &layout.polycube_ref.structure;
    let total_area: f64 = layout.patch_triangles.values().flat_map(|triangles| triangles.iter().map(|(a, _)| a)).sum::<f64>().max(1e-300);
    // Patches: fidelity.
    let mut patches: HashMap<FaceKey<POLYCUBE>, f64> = HashMap::default();
    for (patch, triangles) in &layout.patch_triangles {
        let fidelity: f64 = triangles.iter().map(|&(a, c)| a * flattening_distortion(c)).sum();
        *patches.entry(*patch).or_default() += weights.fidelity * fidelity / total_area;
    }
    // Paths: half of their patches.
    let mut paths = HashMap::default();
    for edge in structure.edge_ids() {
        let adjacent = [structure.face(edge), structure.face(structure.twin(edge))].iter().map(|patch| patches.get(patch).copied().unwrap_or(0.)).sum::<f64>();
        paths.insert(edge, 0.5 * adjacent);
    }
    // Corners: a quarter of their patches.
    let mut corners = HashMap::default();
    for corner in structure.vert_ids() {
        corners.insert(corner, structure.faces(corner).map(|patch| 0.25 * patches.get(&patch).copied().unwrap_or(0.)).sum());
    }
    ElementPenalties { paths, corners }
}

/// The area-weighted penalty of every input face, to target loops.
pub(crate) fn penalty_per_input_face(layout: &Layout, weights: &QualityWeights) -> Vec<(FaceID, f64)> {
    // The weighted fidelity penalty of every triangle of the refined mesh.
    let mut penalties = HashMap::default();
    for Patch { faces } in layout.face_to_patch.values() {
        for &face in faces {
            penalties.insert(face, weights.fidelity * layout.alignment_per_triangle.get(&face).map_or(0., |&c| flattening_distortion(c)));
        }
    }
    let surface = &layout.granulated_mesh;
    let mut sums: HashMap<FaceID, f64> = HashMap::default();
    for (face, penalty) in penalties {
        *sums.entry(surface.input_face(face)).or_default() += surface.size(face) * penalty;
    }
    sums.into_iter().filter(|&(_, w)| w > 0.).collect()
}

/// Symmetric Dirichlet energy (1/c - c)^2 of flattening a triangle at cosine `c` to its label; capped when folded.
pub(crate) fn flattening_distortion(c: f64) -> f64 {
    let c = c.max(MAX_DISTORTION_ANGLE.cos());
    (1. / c - c).powi(2)
}

// Number of corners (polycube vertices with at least three different labels around them).
fn corner_count(polycube: &Polycube) -> usize {
    let structure = &polycube.structure;
    structure.vert_ids().into_iter().filter(|&v| structure.faces(v).map(|face| to_principal_direction(structure.normal(face))).unique().count() >= 3).count()
}

fn layout_distortion(layout: &Layout) -> Option<f64> {
    // From the triangle areas and alignments computed with the patches.
    let (mut distortion, mut total) = (0., 0.);
    for triangles in layout.patch_triangles.values() {
        for &(area, c) in triangles.iter() {
            distortion += area * flattening_distortion(c);
            total += area;
        }
    }
    (total > 0.).then(|| distortion / total)
}
