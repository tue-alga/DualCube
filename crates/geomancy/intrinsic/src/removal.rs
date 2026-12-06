//! Removal of vertices that were added inside a face of the input or on one of its edges (by splits): edges at the
//! vertex are flipped until it has three neighbors (four on an input edge, two of them along it), then its triangles
//! are joined into one (two on an input edge, on both sides of it). The flips and joins keep how the edges lie over the
//! input exactly. Every flip stays in the triangles around the vertex, so in a triangulation made by splits only (whose
//! triangles around such a vertex lie in one face of the input; on an input edge: in one of its two faces) every
//! triangle still lies in one input face.

use super::exact::Crossed;
use super::{Intrinsic, Location};
use std::f64::consts::PI;

/// The parts of a triangulation left unused by vertex removals (see [`Intrinsic::remove_vertex`]), and the new
/// numbers of the others (see [`Intrinsic::compacted`]).
#[derive(Clone, Debug, Default)]
pub struct Removed {
    halfedges: Vec<usize>,
    vertices: Vec<usize>,
}

/// The new numbers of the vertices and halfedges after [`Intrinsic::compacted`] (`None`: removed).
#[derive(Clone, Debug)]
pub struct Renumbering {
    pub vertices: Vec<Option<usize>>,
    pub halfedges: Vec<Option<usize>>,
}

impl Intrinsic {
    /// Remove vertex `v` if it lies inside an input face or on an input edge (see the module docs); its halfedges and
    /// itself are then unused (recorded in `removed`, see [`Intrinsic::compacted`]). The edges that are `kept` (by
    /// [`Intrinsic::edge`], e.g., of curves) stay: a vertex inside an input face with two of them (a curve through it)
    /// is removed as one on an input edge, the curve then straight from the one neighbor to the other (inside the
    /// face; only if the triangles beside it stay proper, so nothing else is crossed). Returns the halfedges whose face
    /// changed, with a halfedge of the face they now belong to (the faces keep their input face); `None` (nothing
    /// changed but flips that keep the triangulation valid) if it is an input vertex, has other kept edges, or no edge
    /// at it can be flipped.
    pub fn remove_vertex(&mut self, input: &Intrinsic, v: usize, kept: &dyn Fn(usize) -> bool, removed: &mut Removed) -> Option<Vec<(usize, usize)>> {
        // Whether three vertices lie on one input edge (exactly: by where they lie), so their triangle is flat.
        let on_one_edge = |t: &Self, corners: [usize; 3]| {
            let edges = |x: usize| match t.location[x] {
                Location::Edge(e, _) => vec![e],
                Location::Vertex(u) => input.around(u).into_iter().map(|h| input.edge(h)).collect(),
                Location::Face(..) => vec![],
            };
            let [a, b, c] = corners.map(edges);
            a.iter().any(|e| b.contains(e) && c.contains(e))
        };
        // The edges at `v` that stay: along an input edge, or kept (a vertex on an input edge with a kept edge stays).
        let along = |t: &Self, h: usize| matches!(t.crossed[t.edge(h)], Crossed::Along(_)) || kept(t.edge(h));
        let fixed = self.around(v).into_iter().filter(|&h| along(self, h)).count();
        let on_edge = match self.location[v] {
            Location::Vertex(_) => return None,
            Location::Edge(..) if fixed == 2 => true,
            Location::Face(..) if fixed == 2 => true,
            Location::Face(..) if fixed == 0 => false,
            _ => return None,
        };
        let target = if on_edge { 4 } else { 3 };
        let mut changed = vec![];
        // Flip edges at `v` (not along an input edge) whose diamond is convex: the angles at both of its ends sum to
        // less than pi, and its other corners are not yet joined.
        while self.degree(v) > target {
            let flippable = self.around(v).into_iter().find(|&h| {
                if along(self, h) {
                    return false;
                }
                let g = self.twin[h];
                let (p, q) = (self.root[self.prev(h)], self.root[self.prev(g)]);
                let (b, n) = (self.root[h], self.root[g]);
                let flat = on_one_edge(self, [q, n, p]) || on_one_edge(self, [p, b, q]);
                self.corner(h) + self.corner(self.next[g]) < PI && self.corner(self.next[h]) + self.corner(g) < PI && p != q && self.halfedge(p, q).is_none() && !flat
            })?;
            let g = self.twin[flippable];
            let touched = [flippable, self.next[flippable], self.prev(flippable), g, self.next[g], self.prev(g)];
            self.flip(flippable);
            changed.extend(touched.map(|h| (h, h)));
        }
        let out = self.around(v);
        if out.len() != target {
            return None;
        }
        if on_edge {
            // Around `v`: a and b along the input edge, c and d on both sides of it (counter-clockwise a, c, b, d).
            let i = out.iter().position(|&h| along(self, h))?;
            let [ha, hc, hb, hd] = [0, 1, 2, 3].map(|k| out[(i + k) % 4]);
            if !along(self, hb) {
                return None;
            }
            let [lac, lcb, lbd, lda] = [ha, hc, hb, hd].map(|h| self.next[h]);
            let (a, b) = (self.tip(ha), self.tip(hb));
            // (The new triangles have angles below pi at c and d; inside an input face, the new edge does not lie along an
            // input edge and is new.)
            let (c, d) = (self.tip(hc), self.tip(hd));
            let inside_face = matches!(self.location[v], Location::Face(..));
            if on_one_edge(self, [a, c, b]) || on_one_edge(self, [b, d, a]) || self.corner(self.prev(ha)) + self.corner(lcb) >= PI || self.corner(self.prev(hb)) + self.corner(lda) >= PI {
                return None;
            }
            if inside_face && (on_one_edge(self, [a, b, b]) || self.halfedge(a, b).is_some()) {
                return None;
            }
            // The new edge from b to a (on the side of c) and from a to b (on the side of d): `ha` and its twin. Its
            // length: along an input edge, the sum; inside a face, by the angle at `v` between a and b.
            let (n1, n2) = (ha, self.twin[ha]);
            let (la, lb) = (self.length[ha], self.length[hb]);
            // (By the half angle, without cancellation: |ab|^2 = (la - lb)^2 + 4 la lb sin^2(angle / 2).)
            let length = if inside_face { ((la - lb).powi(2) + 4. * la * lb * ((self.corner(ha) + self.corner(hc)) / 2.).sin().powi(2)).sqrt() } else { la + lb };
            // (Along an input edge, that edge; inside a face, as the edge that the flip of the edge to c makes, from b.)
            let crossed = if inside_face {
                let from_b = self.crossed_after_flip(hc);
                if self.edge(n1) == n1 { from_b } else { from_b.reversed() }
            } else {
                self.crossed[self.edge(ha)].clone()
            };
            self.root[n1] = b;
            self.root[n2] = a;
            self.length[n1] = length;
            self.length[n2] = length;
            self.next[lac] = lcb;
            self.next[lcb] = n1;
            self.next[n1] = lac;
            self.next[lbd] = lda;
            self.next[lda] = n2;
            self.next[n2] = lbd;
            let edge = self.edge(n1);
            self.crossed[edge] = crossed;
            for (x, h) in [(a, n2), (b, n1), (self.tip(hc), lcb), (self.tip(hd), lda)] {
                self.out[x] = h;
            }
            for h in [hc, hb, hd] {
                removed.halfedges.extend([h, self.twin[h]]);
            }
            changed.extend([lac, lcb, n1].map(|h| (h, lac)));
            changed.extend([lbd, lda, n2].map(|h| (h, lbd)));
        } else {
            // Around `v`: three neighbors; the sides opposite `v` become one triangle.
            let links = out.iter().map(|&h| self.next[h]).collect::<Vec<_>>();
            // (The new triangle has angles below pi.)
            if on_one_edge(self, [0, 1, 2].map(|k| self.tip(out[k]))) || (0..3).any(|k| self.corner(self.prev(out[(k + 2) % 3])) + self.corner(links[k]) >= PI) {
                return None;
            }
            for k in 0..3 {
                self.next[links[k]] = links[(k + 1) % 3];
                self.out[self.root[links[k]]] = links[k];
            }
            for &h in &out {
                removed.halfedges.extend([h, self.twin[h]]);
            }
            changed.extend(links.iter().map(|&h| (h, links[0])));
        }
        removed.vertices.push(v);
        Some(changed)
    }

    /// This triangulation without the vertices and halfedges in `removed` (see [`Intrinsic::remove_vertex`]),
    /// renumbered in order, and the new numbers.
    #[must_use]
    pub fn compacted(&self, removed: &Removed) -> (Self, Renumbering) {
        let mut dead_halfedge = vec![false; self.next.len()];
        for &h in &removed.halfedges {
            dead_halfedge[h] = true;
        }
        let mut dead_vertex = vec![false; self.out.len()];
        for &v in &removed.vertices {
            dead_vertex[v] = true;
        }
        let number = |dead: &[bool]| {
            let mut next = 0;
            dead.iter()
                .map(|&d| {
                    (!d).then(|| {
                        next += 1;
                        next - 1
                    })
                })
                .collect::<Vec<_>>()
        };
        let (halfedges, vertices) = (number(&dead_halfedge), number(&dead_vertex));
        let live = (0..self.next.len()).filter(|&h| !dead_halfedge[h]).collect::<Vec<_>>();
        let h = |old: usize| halfedges[old].expect("a live halfedge");
        let v = |old: usize| vertices[old].expect("a live vertex");
        let mut t = Self { next: live.iter().map(|&k| h(self.next[k])).collect(), twin: live.iter().map(|&k| h(self.twin[k])).collect(), root: live.iter().map(|&k| v(self.root[k])).collect(), length: live.iter().map(|&k| self.length[k]).collect(), out: (0..self.out.len()).filter(|&x| !dead_vertex[x]).map(|x| h(self.out[x])).collect(), crossed: vec![], location: (0..self.out.len()).filter(|&x| !dead_vertex[x]).map(|x| self.location[x]).collect() };
        // (How an edge lies over the input is kept for its smallest halfedge, which may now be the other one.)
        t.crossed = live
            .iter()
            .enumerate()
            .map(|(new, &old)| {
                let crossed = self.crossed[self.edge(old)].clone();
                let new_edge_is_old_edge = (new == t.edge(new)) == (old == self.edge(old));
                if new_edge_is_old_edge { crossed } else { crossed.reversed() }
            })
            .collect();
        (t, Renumbering { vertices, halfedges })
    }
}
