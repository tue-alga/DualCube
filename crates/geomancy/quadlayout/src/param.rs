//! Harmonic maps of regions of the cut, with Dirichlet boundary: cotangent weights (symmetric, solved by sparse
//! Cholesky; can be negative, so the map can fold) or mean-value weights (Floater 2003; positive, so onto a convex
//! boundary the map has no folds (Tutte, Floater); solved by sparse LU).

use crate::{Map, V2, cut::Cut};
use faer::linalg::solvers::Solve;
use faer::sparse::{SparseColMat, Triplet};
use std::cmp::Ordering;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Weights {
    /// Pinkall and Polthier 1993: the discrete Dirichlet energy.
    Cotan,
    /// Floater 2003.
    #[default]
    MeanValue,
}

/// The cotangent weights of the edges of `triangles` (half the cotangents of the opposite angles, summed).
pub fn cotan_weights(cut: &Cut, triangles: &[usize]) -> Map<(usize, usize), f64> {
    let mut weights: Map<(usize, usize), f64> = Map::default();
    for &t in triangles {
        let tri = cut.triangles[t];
        let p = tri.map(|v| cut.positions[v]);
        let double_area = (p[1] - p[0]).cross(&(p[2] - p[0])).norm();
        let scale = (p[1] - p[0]).norm_squared().max((p[2] - p[1]).norm_squared()).max((p[0] - p[2]).norm_squared());
        // (Degenerate, or not a number.)
        if double_area.partial_cmp(&(1e-12 * scale)) != Some(Ordering::Greater) {
            continue;
        }
        for i in 0..3 {
            let (a, b, c) = (p[i], p[(i + 1) % 3], p[(i + 2) % 3]);
            let cot = (b - a).dot(&(c - a)) / double_area;
            let (u, v) = (tri[(i + 1) % 3], tri[(i + 2) % 3]);
            *weights.entry((u.min(v), u.max(v))).or_default() += cot / 2.;
        }
    }
    weights
}

/// The mean-value weights of the directed edges of `triangles`: from `i` to `j`, the sum over the triangles at the edge
/// of `tan(angle at i / 2) / |x_j - x_i|`.
pub fn mean_value_weights(cut: &Cut, triangles: &[usize]) -> Map<(usize, usize), f64> {
    let mut weights: Map<(usize, usize), f64> = Map::default();
    for &t in triangles {
        let tri = cut.triangles[t];
        let p = tri.map(|v| cut.positions[v]);
        for i in 0..3 {
            let (a, b, c) = (p[i], p[(i + 1) % 3], p[(i + 2) % 3]);
            let (ab, ac) = (b - a, c - a);
            let (lb, lc) = (ab.norm(), ac.norm());
            if lb <= 0. || lc <= 0. {
                continue;
            }
            let angle = ab.cross(&ac).norm().atan2(ab.dot(&ac));
            let half = (angle / 2.).tan();
            *weights.entry((tri[i], tri[(i + 1) % 3])).or_default() += half / lb;
            *weights.entry((tri[i], tri[(i + 2) % 3])).or_default() += half / lc;
        }
    }
    weights
}

/// The harmonic map of `triangles` with the vertices of `fixed` at their positions; every vertex of the triangles.
pub fn harmonic(cut: &Cut, triangles: &[usize], fixed: &Map<usize, V2>, weights: Weights) -> Result<Map<usize, V2>, String> {
    let mut index: Map<usize, usize> = Map::default();
    let mut free = vec![];
    for &t in triangles {
        for v in cut.triangles[t] {
            if !fixed.contains_key(&v) && !index.contains_key(&v) {
                index.insert(v, free.len());
                free.push(v);
            }
        }
    }
    let n = free.len();
    let mut result: Map<usize, V2> = fixed.iter().map(|(&v, &p)| (v, p)).collect();
    if n == 0 {
        return Ok(result);
    }
    let mut entries: Map<(usize, usize), f64> = Map::default();
    let mut rhs = faer::Mat::<f64>::zeros(n, 2);
    // (Row i: the sum over j of w_ij (x_i - x_j) is zero.)
    let mut add = |i: usize, other: usize, w: f64, entries: &mut Map<(usize, usize), f64>| {
        *entries.entry((i, i)).or_default() += w;
        match index.get(&other) {
            Some(&j) => *entries.entry((i, j)).or_default() -= w,
            None => {
                if let Some(p) = fixed.get(&other) {
                    rhs[(i, 0)] += w * p.x;
                    rhs[(i, 1)] += w * p.y;
                }
            }
        }
    };
    match weights {
        Weights::Cotan => {
            for ((u, v), w) in cotan_weights(cut, triangles) {
                if let Some(&i) = index.get(&u) {
                    add(i, v, w, &mut entries);
                }
                if let Some(&j) = index.get(&v) {
                    add(j, u, w, &mut entries);
                }
            }
        }
        Weights::MeanValue => {
            for ((u, v), w) in mean_value_weights(cut, triangles) {
                if let Some(&i) = index.get(&u) {
                    add(i, v, w, &mut entries);
                }
            }
        }
    }
    // (A free vertex without weights, in degenerate triangles only, stays at the origin.)
    for i in 0..n {
        let d = entries.entry((i, i)).or_insert(0.);
        if *d <= 0. {
            *d = 1.;
        }
    }
    let matrix = SparseColMat::<usize, f64>::try_new_from_triplets(n, n, &entries.into_iter().map(|((r, c), v)| Triplet::new(r, c, v)).collect::<Vec<_>>()).map_err(|e| format!("{e:?}"))?;
    let x = match weights {
        Weights::Cotan => matrix.sp_cholesky(faer::Side::Lower).map_err(|e| format!("the Laplacian is not positive definite: {e:?}"))?.solve(&rhs),
        Weights::MeanValue => matrix.sp_lu().map_err(|e| format!("the Laplacian is singular: {e:?}"))?.solve(&rhs),
    };
    for (i, &v) in free.iter().enumerate() {
        let p = V2::new(x[(i, 0)], x[(i, 1)]);
        if !p.x.is_finite() || !p.y.is_finite() {
            return Err("the harmonic map is not finite".into());
        }
        result.insert(v, p);
    }
    Ok(result)
}

/// Positions along a polyline of the cut from `a` to `b`, by arc length.
pub fn along(cut: &Cut, vertices: &[usize], a: V2, b: V2, out: &mut Map<usize, V2>) {
    let total = cut.length(vertices);
    let mut walked = 0.;
    for (k, &v) in vertices.iter().enumerate() {
        if k > 0 {
            walked += (cut.positions[v] - cut.positions[vertices[k - 1]]).norm();
        }
        let s = if total > 0. { walked / total } else { k as f64 / (vertices.len() - 1).max(1) as f64 };
        out.insert(v, a + (b - a) * s);
    }
}

/// The barycentric coordinates of `p` in triangle `t` of the map (`None` where `t` is flipped or `p` is outside).
pub fn inside(cut: &Cut, uv: &Map<usize, V2>, t: usize, p: V2) -> Option<[f64; 3]> {
    let [a, b, c] = cut.triangles[t].map(|v| uv[&v]);
    let area = (b - a).perp(&(c - a));
    if area <= 0. {
        return None;
    }
    let bary = [(b - p).perp(&(c - p)) / area, (c - p).perp(&(a - p)) / area, (a - p).perp(&(b - p)) / area];
    (bary.iter().all(|&x| x >= -1e-9)).then_some(bary.map(|x| x.max(0.)))
}

/// The triangle of `region` that contains `p` (the one with the largest smallest barycentric coordinate), and the
/// barycentric coordinates of `p` in it.
pub fn locate(cut: &Cut, region: &[usize], uv: &Map<usize, V2>, p: V2) -> Option<(usize, [f64; 3])> {
    let mut best: Option<(f64, usize, [f64; 3])> = None;
    for &t in region {
        let [a, b, c] = cut.triangles[t].map(|v| uv[&v]);
        let area = (b - a).perp(&(c - a));
        if area <= 0. {
            continue;
        }
        let bary = [(b - p).perp(&(c - p)) / area, (c - p).perp(&(a - p)) / area, (a - p).perp(&(b - p)) / area];
        let m = bary[0].min(bary[1]).min(bary[2]);
        if best.is_none_or(|(bm, ..)| m > bm) {
            best = Some((m, t, bary));
        }
    }
    let (m, t, b) = best?;
    (m > -1e-6).then_some((t, b.map(|x| x.max(0.))))
}

/// The harmonic map of a triangulated disk (`positions`, `triangles` counterclockwise) with the vertices of `fixed` at
/// their positions: every vertex's position (by index).
pub fn harmonic_disk(positions: &[crate::V3], triangles: &[[usize; 3]], fixed: &Map<usize, V2>, weights: Weights) -> Result<Vec<V2>, String> {
    let n = positions.len();
    let mut index = vec![usize::MAX; n];
    let mut free = vec![];
    for t in triangles {
        for &v in t {
            if index[v] == usize::MAX && !fixed.contains_key(&v) {
                index[v] = free.len();
                free.push(v);
            }
        }
    }
    let mut uv = vec![V2::zeros(); n];
    for (&v, &p) in fixed {
        uv[v] = p;
    }
    if free.is_empty() {
        return Ok(uv);
    }
    // Directed weights: row i, the sum over j of w_ij (x_i - x_j) is zero.
    let mut w: Vec<(usize, usize, f64)> = Vec::with_capacity(6 * triangles.len());
    for t in triangles {
        let p = t.map(|v| positions[v]);
        match weights {
            Weights::Cotan => {
                let double_area = (p[1] - p[0]).cross(&(p[2] - p[0])).norm();
                let scale = (p[1] - p[0]).norm_squared().max((p[2] - p[1]).norm_squared()).max((p[0] - p[2]).norm_squared());
                // (Degenerate, or not a number.)
                if double_area.partial_cmp(&(1e-12 * scale)) != Some(Ordering::Greater) {
                    continue;
                }
                for i in 0..3 {
                    let (a, b, c) = (p[i], p[(i + 1) % 3], p[(i + 2) % 3]);
                    let half = (b - a).dot(&(c - a)) / double_area / 2.;
                    let (u, v) = (t[(i + 1) % 3], t[(i + 2) % 3]);
                    w.push((u, v, half));
                    w.push((v, u, half));
                }
            }
            Weights::MeanValue => {
                for i in 0..3 {
                    let (a, b, c) = (p[i], p[(i + 1) % 3], p[(i + 2) % 3]);
                    let (ab, ac) = (b - a, c - a);
                    let (lb, lc) = (ab.norm(), ac.norm());
                    if lb <= 0. || lc <= 0. {
                        continue;
                    }
                    let half = (ab.cross(&ac).norm().atan2(ab.dot(&ac)) / 2.).tan();
                    w.push((t[i], t[(i + 1) % 3], half / lb));
                    w.push((t[i], t[(i + 2) % 3], half / lc));
                }
            }
        }
    }
    let m = free.len();
    let mut entries: Map<(usize, usize), f64> = Map::default();
    let mut rhs = faer::Mat::<f64>::zeros(m, 2);
    for (u, v, x) in w {
        let i = index[u];
        if i == usize::MAX {
            continue;
        }
        *entries.entry((i, i)).or_default() += x;
        let j = index[v];
        if j != usize::MAX {
            *entries.entry((i, j)).or_default() -= x;
        } else {
            rhs[(i, 0)] += x * uv[v].x;
            rhs[(i, 1)] += x * uv[v].y;
        }
    }
    for i in 0..m {
        let d = entries.entry((i, i)).or_insert(0.);
        if *d <= 0. {
            *d = 1.;
        }
    }
    let matrix = SparseColMat::<usize, f64>::try_new_from_triplets(m, m, &entries.into_iter().map(|((r, c), v)| Triplet::new(r, c, v)).collect::<Vec<_>>()).map_err(|e| format!("{e:?}"))?;
    let x = match weights {
        Weights::Cotan => matrix.sp_cholesky(faer::Side::Lower).map_err(|e| format!("the Laplacian is not positive definite: {e:?}"))?.solve(&rhs),
        Weights::MeanValue => matrix.sp_lu().map_err(|e| format!("the Laplacian is singular: {e:?}"))?.solve(&rhs),
    };
    for (i, &v) in free.iter().enumerate() {
        uv[v] = V2::new(x[(i, 0)], x[(i, 1)]);
        if !uv[v].x.is_finite() || !uv[v].y.is_finite() {
            return Err("the harmonic map is not finite".into());
        }
    }
    Ok(uv)
}
