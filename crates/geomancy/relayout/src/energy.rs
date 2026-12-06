//! The distortion of a layout, as in "Embedding Optimization of Layouts via Distortion Minimization": every patch is
//! mapped harmonically onto a rectangle whose sides are the means of its opposite sides (by arc length along every
//! side), and every triangle contributes `area * (w_aiap (s_max^2 + 1 / s_min^2) + w_area (1 - s_max s_min)^2)` for
//! the singular values `s` of its map. Triangles that are degenerate or flipped by the map contribute nothing (as in
//! the authors' implementation), and are counted.

use crate::{Map, V2, cut::Cut, layout::Layout, param};
use rayon::prelude::*;

#[derive(Clone, Copy, Debug)]
pub struct Weights {
    pub aiap: f64,
    pub area: f64,
}

impl Default for Weights {
    fn default() -> Self {
        Self { aiap: 0.5, area: 0.5 }
    }
}

#[derive(Clone, Debug, Default)]
pub struct Energy {
    /// The sum over the triangles, divided by the area of the surface (1 for a perfect isometry).
    pub total: f64,
    pub per_patch: Vec<f64>,
    /// Triangles flipped by their patch's map, and their area (relative to the surface).
    pub flipped: usize,
    pub flipped_area: f64,
    /// The area-weighted mean of the larger singular value over the smaller (1 for a conformal map).
    pub stretch: f64,
}

/// The rectangle of a patch: its width (along sides 0 and 2) and height (along sides 1 and 3).
pub fn rectangle(cut: &Cut, layout: &Layout, p: usize, floor: f64) -> (f64, f64) {
    let lengths = layout.patches[p].map(|s| cut.length(&cut.arc_vertices[s.arc]));
    (((lengths[0] + lengths[2]) / 2.).max(floor), ((lengths[1] + lengths[3]) / 2.).max(floor))
}

/// The positions of the boundary of a patch on its rectangle (side 0 along the x axis from the origin).
pub fn patch_boundary(cut: &Cut, layout: &Layout, p: usize, floor: f64) -> Map<usize, V2> {
    let (w, h) = rectangle(cut, layout, p, floor);
    let corners = [V2::new(0., 0.), V2::new(w, 0.), V2::new(w, h), V2::new(0., h)];
    let mut fixed = Map::default();
    for (k, &side) in layout.patches[p].iter().enumerate() {
        param::along(cut, &cut.side_vertices(side), corners[k], corners[(k + 1) % 4], &mut fixed);
    }
    fixed
}

/// The map of every patch onto its rectangle.
pub fn patch_map(cut: &Cut, layout: &Layout, p: usize, floor: f64) -> Result<Map<usize, V2>, String> {
    param::harmonic(cut, &cut.patch_triangles[p], &patch_boundary(cut, layout, p, floor), param::Weights::Cotan)
}

/// The singular values of the map of a triangle (from its plane) and the areas before and after.
pub fn triangle_map(cut: &Cut, t: usize, uv: &Map<usize, V2>) -> ([f64; 2], f64, f64) {
    let tri = cut.triangles[t];
    let p = tri.map(|v| cut.positions[v]);
    let (ab, ac) = (p[1] - p[0], p[2] - p[0]);
    let lab = ab.norm();
    let x = ab / lab.max(1e-300);
    let rc = V2::new(ac.dot(&x), ab.cross(&ac).norm() / lab.max(1e-300));
    let r = nalgebra::Matrix2::new(lab, rc.x, 0., rc.y);
    let q = tri.map(|v| uv[&v]);
    let m = nalgebra::Matrix2::from_columns(&[q[1] - q[0], q[2] - q[0]]);
    let ref_area = r.determinant() / 2.;
    let param_area = m.determinant() / 2.;
    let Some(inv) = r.try_inverse() else {
        return ([0., 0.], ref_area, param_area);
    };
    let j = m * inv;
    let frob = j.norm_squared();
    let det = j.determinant();
    let disc = (frob * frob - 4. * det * det).max(0.).sqrt();
    let s_max = ((frob + disc) / 2.).max(0.).sqrt();
    let s_min = ((frob - disc) / 2.).max(0.).sqrt();
    ([s_max, s_min], ref_area, param_area)
}

/// The constants of an evaluation on a surface: its area, the smallest side of a rectangle, and the area below which a
/// triangle (or its image) is degenerate.
#[derive(Clone, Debug)]
pub struct Setup {
    pub area: f64,
    pub floor: f64,
    pub eps: f64,
    pub weights: Weights,
    /// Per patch, the direction it should face (a polycube label), with the weight of `area * (1 - normal . label)`.
    pub labels: Option<(Vec<crate::V3>, f64)>,
    /// The cost of a flipped triangle per area (the paper's energy ignores flipped triangles; while optimizing, flipping
    /// must not pay).
    pub flip_penalty: f64,
    /// Above this inner angle (degrees) at a corner of a patch (between its sides a tenth along them), the patch pays
    /// `corner_penalty * its area * (excess / 20)^2` (while optimizing; `None`: no limit).
    pub corner_limit: Option<f64>,
    pub corner_penalty: f64,
    /// The creases of the surface, and the weight of the crease length inside a patch (relative to the square root of
    /// the area of the surface): a patch pays `weight * sqrt(area) * length` (see `features`).
    pub features: Option<(std::sync::Arc<crate::features::Features>, f64)>,
}

impl Setup {
    pub fn new(cut: &Cut, weights: Weights) -> Self {
        let area: f64 = (0..cut.triangles.len())
            .map(|t| {
                let p = cut.triangles[t].map(|v| cut.positions[v]);
                (p[1] - p[0]).cross(&(p[2] - p[0])).norm() / 2.
            })
            .sum();
        // (As in the authors' implementation: the floor 0.02 and `EPS` 1e-9 for the unit area.)
        Self { area, floor: 0.02 * area.sqrt(), eps: 1e-9 * area, weights, labels: None, flip_penalty: 0., corner_limit: None, corner_penalty: 0., features: None }
    }
}

/// The energy of one patch (not divided by the area), its flipped triangles and their area, and its stretch (summed
/// over its area).
#[derive(Clone, Copy, Debug, Default)]
pub struct PatchEnergy {
    pub energy: f64,
    pub flipped: usize,
    pub flipped_area: f64,
    pub stretch: f64,
    /// The parts of `energy` that are not distortion: flips, corners, creases and labels.
    pub terms: [f64; 4],
}

pub fn patch_energy(cut: &Cut, layout: &Layout, p: usize, setup: &Setup) -> Result<PatchEnergy, String> {
    let uv = patch_map(cut, layout, p, setup.floor)?;
    let mut result = PatchEnergy::default();
    let w = setup.weights;
    for &t in &cut.patch_triangles[p] {
        let ([s_max, s_min], ref_area, param_area) = triangle_map(cut, t, &uv);
        if param_area < 0. {
            result.flipped += 1;
            result.flipped_area += ref_area;
            result.energy += setup.flip_penalty * ref_area;
            result.terms[0] += setup.flip_penalty * ref_area;
        }
        if ref_area < setup.eps || param_area < setup.eps {
            continue;
        }
        result.energy += ref_area * (w.aiap * (s_max * s_max + 1. / (s_min * s_min)) + w.area * (1. - s_max * s_min).powi(2));
        result.stretch += ref_area * s_max / s_min;
    }
    if let Some(limit) = setup.corner_limit {
        let patch_area: f64 = cut.patch_triangles[p]
            .iter()
            .map(|&t| {
                let q = cut.triangles[t].map(|v| cut.positions[v]);
                (q[1] - q[0]).cross(&(q[2] - q[0])).norm() / 2.
            })
            .sum();
        let sides = layout.patches[p];
        for (k, angle) in corner_angles(cut, layout, p).into_iter().enumerate() {
            // (At a crease, the angle in the plane of the surface means nothing: the creases shape the patch there.)
            let on_crease = setup.features.as_ref().is_some_and(|(f, _)| f.near(cut.origins[cut.side_vertices(sides[k])[0]]));
            if angle > limit && !on_crease {
                let penalty = setup.corner_penalty * patch_area * ((angle - limit) / 20.).powi(2);
                result.energy += penalty;
                result.terms[1] += penalty;
            }
        }
    }
    if let Some((features, weight)) = &setup.features {
        let penalty = weight * setup.area.sqrt() * features.inside(cut, p);
        result.energy += penalty;
        result.terms[2] += penalty;
    }
    if let Some((labels, weight)) = &setup.labels {
        for &t in &cut.patch_triangles[p] {
            let q = cut.triangles[t].map(|v| cut.positions[v]);
            let n = (q[1] - q[0]).cross(&(q[2] - q[0]));
            let a = n.norm() / 2.;
            if a > 0. {
                result.energy += weight * a * (1. - n.normalize().dot(&labels[p]));
                result.terms[3] += weight * a * (1. - n.normalize().dot(&labels[p]));
            }
        }
    }
    Ok(result)
}

pub fn evaluate(cut: &Cut, layout: &Layout, weights: Weights) -> Result<Energy, String> {
    let setup = Setup::new(cut, weights);
    let results: Vec<Result<PatchEnergy, String>> = (0..layout.patches.len()).into_par_iter().map(|p| patch_energy(cut, layout, p, &setup)).collect();
    let mut energy = Energy::default();
    let mut stretch = 0.;
    for r in results {
        let r = r?;
        energy.per_patch.push(r.energy / setup.area);
        energy.total += r.energy / setup.area;
        energy.flipped += r.flipped;
        energy.flipped_area += r.flipped_area / setup.area;
        stretch += r.stretch;
    }
    energy.stretch = stretch / setup.area;
    Ok(energy)
}

/// The inner angles (degrees, in 0..360) of a patch at its corners, between its sides a tenth along them, in the plane
/// of the surface there.
pub fn corner_angles(cut: &Cut, layout: &Layout, p: usize) -> [f64; 4] {
    let sides = layout.patches[p];
    std::array::from_fn(|k| {
        let out = cut.side_vertices(sides[k]);
        let incoming = cut.side_vertices(sides[(k + 3) % 4]);
        let corner = out[0];
        let c = cut.positions[corner];
        let a = crate::cut::at_length(cut, &out, 0.1) - c;
        let b = crate::cut::at_length(cut, &incoming, 0.9) - c;
        let n = cut.patch_triangles[p]
            .iter()
            .filter(|&&t| cut.triangles[t].contains(&corner))
            .map(|&t| {
                let q = cut.triangles[t].map(|v| cut.positions[v]);
                (q[1] - q[0]).cross(&(q[2] - q[0]))
            })
            .fold(crate::V3::zeros(), |s, x| s + x);
        let mut angle = a.cross(&b).dot(&n.normalize()).atan2(a.dot(&b)).to_degrees();
        if angle < 0. {
            angle += 360.;
        }
        angle
    })
}
