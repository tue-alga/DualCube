//! Intrinsic triangulations: triangle meshes given by the lengths of their edges, whose edges may be flipped and split
//! while keeping exactly how they lie over the triangulation they were made from (its input): the crossings with the
//! input are bookkept exactly ("Integer Coordinates for Intrinsic Geometry Processing", Gillespie, Sharp & Crane 2021).
//! Intrinsic Delaunay flips make the cotangent weights at least zero.
//!
//! Everything works on dense indices: halfedges `0..n` (twins, faces as cycles of `next`) and vertices `0..m`.

use nalgebra::Vector2;
use rustc_hash::{FxHashMap as HashMap, FxHashSet as HashSet};
use std::f64::consts::PI;

mod dyadic;
mod exact;
mod network;
mod removal;

use exact::Crossed;
pub use exact::{Location, OnInput, Traced, trace_over_input, trace_path, trace_paths};
pub use network::Network;
pub use removal::{Removed, Renumbering};

type Vector2D = Vector2<f64>;

/// A triangulation in halfedge representation with edge lengths. Faces are implicit (cycles of `next`).
/// (The default is empty.)
#[derive(Debug, Default)]
pub struct Intrinsic {
    next: Vec<usize>,
    twin: Vec<usize>,
    root: Vec<usize>,
    length: Vec<f64>,
    // Some outgoing halfedge of every vertex.
    out: Vec<usize>,
    // How every edge (by its smallest halfedge) lies over the edges of the triangulation it was made from (see `exact`).
    crossed: Vec<Crossed>,
    // Where every vertex lies on the triangulation this one was made from.
    location: Vec<Location>,
}

// A copy with room to grow: copies are usually split further, and growing a full vector copies it again.
#[doc(hidden)]
pub fn with_room<T: Clone>(v: &[T]) -> Vec<T> {
    let mut copy = Vec::with_capacity(v.len() + v.len() / 4 + 16);
    copy.extend_from_slice(v);
    copy
}

impl Clone for Intrinsic {
    fn clone(&self) -> Self {
        Self { next: with_room(&self.next), twin: with_room(&self.twin), root: with_room(&self.root), length: with_room(&self.length), out: with_room(&self.out), crossed: with_room(&self.crossed), location: with_room(&self.location) }
    }
}

// The state of the halfedges and vertices touched by a flip, to undo it.
#[doc(hidden)]
pub struct FlipRecord {
    halfedges: [(usize, usize, usize, f64); 6],
    verts: [(usize, usize); 2],
    crossed: (usize, Crossed),
}

fn law_of_cosines(a: f64, b: f64, opposite: f64) -> f64 {
    ((a * a + b * b - opposite * opposite) / (2. * a * b)).clamp(-1., 1.).acos()
}

/// Why [`Intrinsic::from_triangles`] failed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MeshError {
    /// A triangle refers to a vertex that does not exist.
    VertexOutOfRange,
    /// Two triangles share a directed edge: the mesh is non-manifold or not consistently oriented.
    NonManifold,
    /// An edge has only one triangle: the mesh has a boundary.
    Boundary,
    /// A triangle has a side of zero length.
    ZeroLength,
}

impl std::fmt::Display for MeshError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::VertexOutOfRange => "a triangle refers to a vertex that does not exist",
            Self::NonManifold => "the mesh is non-manifold or not consistently oriented",
            Self::Boundary => "the mesh has a boundary",
            Self::ZeroLength => "a triangle has a side of zero length",
        })
    }
}

impl std::error::Error for MeshError {}

impl Intrinsic {
    /// The triangulation of a closed, consistently oriented triangle mesh, with the lengths of its edges. Halfedge
    /// `3 * f + k` runs from corner `k` to corner `k + 1` of triangle `f`.
    pub fn from_triangles(positions: &[[f64; 3]], triangles: &[[usize; 3]]) -> Result<Self, MeshError> {
        let n = 3 * triangles.len();
        let corner = |h: usize, k: usize| triangles[h / 3][(h % 3 + k) % 3];
        if triangles.iter().flatten().any(|&v| v >= positions.len()) {
            return Err(MeshError::VertexOutOfRange);
        }
        let mut halfedges = HashMap::default();
        for h in 0..n {
            if halfedges.insert((corner(h, 0), corner(h, 1)), h).is_some() {
                return Err(MeshError::NonManifold);
            }
        }
        let twin = (0..n).map(|h| halfedges.get(&(corner(h, 1), corner(h, 0))).copied().ok_or(MeshError::Boundary)).collect::<Result<Vec<_>, _>>()?;
        let distance = |a: [f64; 3], b: [f64; 3]| (0..3).map(|d| (a[d] - b[d]).powi(2)).sum::<f64>().sqrt();
        let length: Vec<f64> = (0..n).map(|h| distance(positions[corner(h, 0)], positions[corner(h, 1)])).collect();
        if length.iter().any(|&l| !l.is_finite() || l <= 0.) {
            return Err(MeshError::ZeroLength);
        }
        Ok(Self::new((0..n).map(|h| 3 * (h / 3) + (h + 1) % 3).collect(), twin, (0..n).map(|h| corner(h, 0)).collect(), length))
    }

    /// The next halfedge in the face of `h`.
    pub fn next(&self, h: usize) -> usize {
        self.next[h]
    }

    /// The vertex where `h` starts.
    pub fn root(&self, h: usize) -> usize {
        self.root[h]
    }

    /// The vertex where `h` ends.
    pub fn tip(&self, h: usize) -> usize {
        self.root[self.next[h]]
    }

    /// The opposite halfedge of `h`.
    pub fn twin(&self, h: usize) -> usize {
        self.twin[h]
    }

    /// The (intrinsic) length of `h`.
    pub fn length(&self, h: usize) -> f64 {
        self.length[h]
    }

    /// Where to put a point that a caller chooses on the edge of `h`, near `fraction` of its length from its root: the
    /// nearest point at least `SEPARATION` (of the edge's length) from the ends of the edge and from the feet of the
    /// opposite corners that lie that close to it; where there is no such point, the middle of the longest stretch
    /// between them. So chosen points stay apart from every vertex, and no triangle becomes flat or degenerate. (A
    /// fraction that is not a number counts as the middle.)
    #[must_use]
    pub fn placed(&self, h: usize, fraction: f64) -> f64 {
        let fraction = if fraction.is_nan() { 0.5 } else { fraction };
        let g = self.twin[h];
        let ab = self.length[h];
        let mut stops = vec![0., 1.];
        for (to_a, to_b) in [(self.length[self.prev(h)], self.length[self.next[h]]), (self.length[self.next[g]], self.length[self.prev(g)])] {
            // (The foot of the corner on the edge, and its distance from the edge, without cancellation.)
            let along = (ab + (to_a - to_b) * (to_a + to_b) / ab) / 2.;
            let height = 2. * triangle_area(ab, to_a, to_b) / ab;
            if height < SEPARATION * ab && 0. < along && along < ab {
                stops.push(along / ab);
            }
        }
        stops.sort_by(f64::total_cmp);
        let allowed = stops.windows(2).map(|w| (w[0] + SEPARATION, w[1] - SEPARATION)).filter(|(lo, hi)| lo <= hi);
        allowed.map(|(lo, hi)| fraction.clamp(lo, hi)).min_by(|x, y| (x - fraction).abs().total_cmp(&(y - fraction).abs())).unwrap_or_else(|| {
            let (lo, hi) = stops.windows(2).map(|w| (w[0], w[1])).max_by(|p, q| (p.1 - p.0).total_cmp(&(q.1 - q.0))).expect("two stops");
            (lo + hi) / 2.
        })
    }

    /// Set the length of the edge of `h` (both its halfedges), for a caller that knows it more precisely.
    pub fn set_length(&mut self, h: usize, length: f64) {
        self.length[h] = length;
        let g = self.twin[h];
        self.length[g] = length;
    }

    /// The halfedge from `a` to `b`, if they are joined by an edge.
    pub fn halfedge(&self, a: usize, b: usize) -> Option<usize> {
        let start = *self.out.get(a)?;
        let mut h = start;
        for _ in 0..10_000 {
            if self.tip(h) == b {
                return Some(h);
            }
            h = self.ccw(h);
            if h == start {
                return None;
            }
        }
        None
    }

    /// An outgoing halfedge of vertex `v`.
    #[must_use]
    pub fn out(&self, v: usize) -> usize {
        self.out[v]
    }

    #[doc(hidden)]
    pub fn prev(&self, h: usize) -> usize {
        self.next[self.next[h]]
    }

    // Next outgoing halfedge (counter-clockwise) around the root of `h`.
    #[doc(hidden)]
    pub fn ccw(&self, h: usize) -> usize {
        self.twin[self.prev(h)]
    }

    /// The (undirected) edge of `h`: its smallest halfedge.
    pub fn edge(&self, h: usize) -> usize {
        h.min(self.twin[h])
    }

    // Angle at the root of `h`, in the face of `h`.
    #[doc(hidden)]
    pub fn corner(&self, h: usize) -> f64 {
        law_of_cosines(self.length[h], self.length[self.prev(h)], self.length[self.next[h]])
    }

    #[doc(hidden)]
    pub fn degree(&self, v: usize) -> usize {
        let start = self.out[v];
        let mut h = start;
        let mut degree = 0;
        loop {
            degree += 1;
            h = self.ccw(h);
            if h == start || degree > 10_000 {
                return degree;
            }
        }
    }

    // Outgoing halfedges of the root of `start`, counter-clockwise from `start` up to (and including) `end`.
    #[doc(hidden)]
    pub fn sweep(&self, start: usize, end: usize) -> Option<Vec<usize>> {
        let mut sweep = vec![start];
        let mut h = start;
        while h != end {
            h = self.ccw(h);
            if h == start || sweep.len() > 10_000 {
                return None;
            }
            sweep.push(h);
        }
        Some(sweep)
    }

    #[doc(hidden)]
    pub fn sweep_angle(&self, sweep: &[usize]) -> f64 {
        sweep[..sweep.len() - 1].iter().map(|&h| self.corner(h)).sum()
    }

    /// The triangulation of the given halfedges (with the given lengths). The vertices are `0..=max(root)`, and every
    /// vertex needs an outgoing halfedge.
    pub fn new(next: Vec<usize>, twin: Vec<usize>, root: Vec<usize>, length: Vec<f64>) -> Self {
        let halfedges = next.len();
        let verts = root.iter().max().map_or(0, |&v| v + 1);
        let mut triangulation = Self { next, twin, root, length, out: vec![usize::MAX; verts], crossed: vec![], location: (0..verts).map(Location::Vertex).collect() };
        // (Every edge lies along itself.)
        triangulation.crossed = (0..halfedges).map(|h| Crossed::Along(triangulation.edge(h) as u32)).collect();
        for h in 0..halfedges {
            triangulation.out[triangulation.root[h]] = h;
        }
        triangulation
    }

    // Flip the edge of `h` (in its diamond). `h` and its twin are reused for the new edge.
    #[doc(hidden)]
    pub fn flip(&mut self, h0: usize) -> FlipRecord {
        let (h1, h2) = (self.next[h0], self.prev(h0));
        let g0 = self.twin[h0];
        let (g1, g2) = (self.next[g0], self.prev(g0));
        let (b, n) = (self.root[h0], self.root[g0]);
        let (p, q) = (self.root[h2], self.root[g2]);

        let record = FlipRecord { halfedges: [h0, h1, h2, g0, g1, g2].map(|h| (h, self.next[h], self.root[h], self.length[h])), verts: [(b, self.out[b]), (n, self.out[n])], crossed: (self.edge(h0), self.crossed[self.edge(h0)].clone()) };
        let crossed = self.crossed_after_flip(h0);

        // Unfold the diamond: b at the origin, n on the x-axis, p above, q below.
        let l = self.length[h0];
        let place = |to_b: f64, to_n: f64, side: f64| {
            // (As `apex`: without cancellation.)
            let x = (l + (to_b - to_n) * (to_b + to_n) / l) / 2.;
            let y = side * 2. * triangle_area(l, to_b, to_n) / l;
            (x, y)
        };
        let pp = place(self.length[h2], self.length[h1], 1.);
        let qq = place(self.length[g1], self.length[g2], -1.);
        // (Within what the triangle inequality allows in both new triangles, (q, n, p) and (p, b, q), as the true length
        // is: rounding must not make either break it.)
        let (np, qn, pb, bq) = (self.length[h1], self.length[g2], self.length[h2], self.length[g1]);
        let (low, high) = ((np - qn).abs().max((pb - bq).abs()), (np + qn).min(pb + bq));
        let new_length = ((pp.0 - qq.0).powi(2) + (pp.1 - qq.1).powi(2)).sqrt().max(low).min(high);

        // New faces (q, n, p) and (p, b, q).
        self.root[h0] = p;
        self.root[g0] = q;
        self.next[g2] = h1;
        self.next[h1] = h0;
        self.next[h0] = g2;
        self.next[h2] = g1;
        self.next[g1] = g0;
        self.next[g0] = h2;
        self.length[h0] = new_length;
        self.length[g0] = new_length;
        if self.out[b] == h0 {
            self.out[b] = g1;
        }
        if self.out[n] == g0 {
            self.out[n] = h1;
        }
        // (The new edge keeps the smallest halfedge of the old one: `h0` and `g0` are reused.)
        let edge = self.edge(h0);
        self.crossed[edge] = if edge == h0 { crossed } else { crossed.reversed() };

        record
    }

    /// Flip the edges that are not `fixed` (by [`Intrinsic::edge`]) until every such edge is Delaunay (its opposite
    /// angles sum to at most pi), which always ends in exact arithmetic (Bobenko and Springborn 2007). Cotan weights are
    /// then at least zero on those edges. Returns the number of flips; `None` if an angle is not a number or the flips
    /// do not end (in floating point they can cycle), leaving the triangulation valid but not Delaunay.
    pub fn make_delaunay(&mut self, fixed: &HashSet<usize>) -> Option<usize> {
        let start = (0..self.next.len()).filter(|&h| self.edge(h) == h && !fixed.contains(&h)).collect();
        self.make_delaunay_from(start, |e| fixed.contains(&e))
    }

    /// As [`Intrinsic::make_delaunay`], from the edges `start` (by [`Intrinsic::edge`], in order; the last first) and
    /// those whose triangles their flips change: so only edges that `start` reaches without crossing a `fixed` edge
    /// are flipped, and a part enclosed by fixed edges is flipped exactly as by `make_delaunay`.
    pub fn make_delaunay_from(&mut self, start: Vec<usize>, fixed: impl Fn(usize) -> bool) -> Option<usize> {
        let budget = 100 * self.next.len() + 1000;
        let mut queue = start;
        let mut queued = vec![false; self.next.len()];
        for &h in &queue {
            queued[h] = true;
        }
        let mut flips = 0;
        while let Some(h) = queue.pop() {
            queued[h] = false;
            let g = self.twin[h];
            // The angles opposite to the edge in its two triangles.
            let opposite = self.corner(self.prev(h)) + self.corner(self.prev(g));
            if opposite.is_nan() {
                return None;
            }
            let (a, b) = (self.root[self.prev(h)], self.root[self.prev(g)]);
            if opposite <= PI + 1e-12 || a == b || self.flip_is_degenerate(h) {
                continue;
            }
            let neighbors = [self.next[h], self.prev(h), self.next[g], self.prev(g)];
            self.flip(h);
            flips += 1;
            if flips > budget {
                return None;
            }
            for n in neighbors {
                let e = self.edge(n);
                if !fixed(e) && !queued[e] {
                    queued[e] = true;
                    queue.push(e);
                }
            }
        }
        Some(flips)
    }

    /// Total angle around vertex `v` (2 pi where the surface is flat).
    pub fn angle_sum(&self, v: usize) -> f64 {
        self.around(v).into_iter().map(|h| self.corner(h)).sum()
    }

    /// Trace the geodesic from vertex `v` that leaves at `angle` (counter-clockwise from its first outgoing halfedge, in
    /// (0, `angle_sum`]) for `length`, by unfolding the faces it passes into the plane: where it ends, as a face (one of
    /// its halfedges `h`) with barycentric coordinates for the roots of `h`, of the next halfedge and of the previous
    /// one. `None` if it would cross an edge that is `blocked` (by [`Intrinsic::edge`]). (A vertex on the geodesic, up
    /// to rounding, counts as left of it, so it never passes through one.)
    pub fn trace_geodesic(&self, v: usize, angle: f64, length: f64, blocked: impl Fn(usize) -> bool) -> Option<(usize, [f64; 3])> {
        // The face around `v` the direction lies in (from `h` turning counter-clockwise by `phi`).
        let around = self.around(v);
        let mut before = 0.;
        let (mut h, mut phi) = (*around.last()?, 0.);
        for &k in &around {
            let corner = self.corner(k);
            if angle <= before + corner {
                (h, phi) = (k, angle - before);
                break;
            }
            (h, phi) = (k, corner);
            before += corner;
        }
        // The face in the plane: `v` at the origin, the tip of `h` on the x axis.
        let corner = self.corner(h);
        let direction = Vector2::new(phi.cos(), phi.sin());
        let side = |p: Vector2D| direction.perp(&p);
        // (On the geodesic up to rounding.)
        let on = |p: Vector2D| side(p).abs() <= 1e-12 * p.norm();
        // The point at the end, in a face with these corners in the plane (barycentric coordinates for them).
        let end = direction * length;
        let barycentric = |[a, b, c]: [Vector2D; 3]| {
            let area = |p: Vector2D, q: Vector2D, r: Vector2D| (q - p).perp(&(r - p));
            let total = area(a, b, c);
            [area(end, b, c) / total, area(a, end, c) / total, area(a, b, end) / total]
        };
        // The side the geodesic crosses next, from its end right of the geodesic to its end left of it, with the corners
        // of its face in the plane: the roots of `g`, of the next halfedge and of the previous one. (By corner, not by
        // vertex: a face may have a vertex twice.)
        let mut g = self.next[h];
        let mut corners = [Vector2::new(self.length[h], 0.), Vector2::new(corner.cos(), corner.sin()) * self.length[self.prev(h)], Vector2::zeros()];
        for _ in 0..self.next.len() {
            let [r, l, _] = corners;
            // (A side along the geodesic, up to rounding, is crossed at its far end.)
            let crossing = if on(r) && on(l) { if r.dot(&direction) > l.dot(&direction) { r } else { l } } else { r + (l - r) * (side(r) / (side(r) - side(l))).clamp(0., 1.) };
            if crossing.dot(&direction) >= length {
                return Some((g, barycentric(corners)));
            }
            if blocked(self.edge(g)) {
                return None;
            }
            // Into the face on the other side: its third corner unfolded to the left of the twin (from `l` to `r`).
            let e = self.twin[g];
            let (to_r, to_z_from_l, to_z_from_r) = (self.length[e], self.length[self.prev(e)], self.length[self.next[e]]);
            let u = (r - l) / (r - l).norm();
            // (As `apex`: without cancellation.)
            let along = (to_r + (to_z_from_l - to_z_from_r) * (to_z_from_l + to_z_from_r) / to_r) / 2.;
            let height = 2. * triangle_area(to_r, to_z_from_l, to_z_from_r) / to_r;
            let z = l + u * along + Vector2::new(-u.y, u.x) * height;
            (g, corners) = if side(z) >= 0. || on(z) { (self.next[e], [r, z, l]) } else { (self.prev(e), [z, l, r]) };
        }
        None
    }

    #[doc(hidden)]
    pub fn undo(&mut self, record: &FlipRecord) {
        for &(h, next, root, length) in &record.halfedges {
            self.next[h] = next;
            self.root[h] = root;
            self.length[h] = length;
        }
        for &(v, out) in &record.verts {
            self.out[v] = out;
        }
        self.crossed[record.crossed.0] = record.crossed.1.clone();
    }
}

/// Where a traced intrinsic edge crosses an edge of the input triangulation: the input halfedge (of the face that is
/// exited) and the position along it.
pub type Crossing = (usize, f64);

// Intersection of the ray `p + s * d` with the segment `a + t * (b - a)`: (s, t).
fn ray_segment(p: Vector2D, d: Vector2D, a: Vector2D, b: Vector2D) -> Option<(f64, f64)> {
    let e = b - a;
    let denom = d.perp(&e);
    if denom == 0. {
        return None;
    }
    let ap = a - p;
    Some((ap.perp(&e) / denom, ap.perp(&d) / denom))
}

// Third vertex of a triangle, on the left of the segment from `a` to `b`, at distances `to_a` and `to_b`.
fn apex(a: Vector2D, b: Vector2D, to_a: f64, to_b: f64) -> Vector2D {
    let ab = b - a;
    let l = ab.norm();
    // (Without cancellation: the height from the area by Kahan's form of Heron's formula, accurate also for a thin
    // triangle, so the apex lies off the line unless the triangle is flat.)
    let x = (l + (to_a - to_b) * (to_a + to_b) / l) / 2.;
    let y = 2. * triangle_area(l, to_a, to_b) / l;
    let (ux, uy) = (ab.x / l, ab.y / l);
    Vector2D::new(a.x + x * ux - y * uy, a.y + x * uy + y * ux)
}

/// The distance from the point at fraction `along` of a side of length `ab` (from its end a) to the opposite corner c,
/// of a triangle with sides `to_a` = |ca| and `to_b` = |cb|: exactly from these numbers by Stewart's theorem,
/// |mc|^2 = (1 - f) |ac|^2 + f |bc|^2 - f (1 - f) |ab|^2 (in exact sums and products of floats, see `dyadic`), then
/// rounded. (The lengths of a nearly flat triangle can break the triangle inequality by their rounding; the distance is
/// at least what the triangle inequality gives, | |ac| - |am| | and | |bc| - |bm| |.) It is 0 only if the point is at c.
#[must_use]
pub fn split_distance(ab: f64, along: f64, to_a: f64, to_b: f64) -> f64 {
    use dyadic::Dyadic;
    let (ab, f, ac, bc) = (Dyadic::new(ab), Dyadic::new(along), Dyadic::new(to_a), Dyadic::new(to_b));
    let rest = Dyadic::new(1.).sub(&f);
    let stewart = rest.mul(&ac).mul(&ac).add(&f.mul(&bc).mul(&bc)).sub(&f.mul(&rest).mul(&ab).mul(&ab));
    let low = ac.sub(&f.mul(&ab)).abs().max(bc.sub(&rest.mul(&ab)).abs());
    let squared = stewart.max(low.mul(&low));
    squared.to_f64().sqrt()
}

/// The least distance, as a fraction of the length of an edge, that a point chosen on it keeps from its ends and from
/// the corners that lie (nearly) on it (see `Intrinsic::placed`).
pub const SEPARATION: f64 = 1e-2;

// The area of a triangle with sides `a`, `b` and `c`, by Kahan's form of Heron's formula (accurate for thin triangles);
// 0 if they violate the triangle inequality.
pub fn triangle_area(a: f64, b: f64, c: f64) -> f64 {
    let mut s = [a, b, c];
    s.sort_by(|x, y| y.total_cmp(x));
    let [a, b, c] = s;
    ((a + (b + c)) * (c - (a - b)) * (c + (a - b)) * (a + (b - c))).max(0.).sqrt() / 4.
}

#[cfg(test)]
mod tests;
