//! How an intrinsic triangulation lies over the triangulation it was made from (its *input*), exactly.
//!
//! For every edge, the input edges it crosses are kept in order (or the one it lies along), and updated by counting with
//! every flip and edge split, as with the normal coordinates of "Integer Coordinates for Intrinsic Geometry Processing"
//! (Gillespie, Sharp & Crane 2021). Inside a triangle, the input edges are arcs between points of its boundary: around a
//! corner, or from a corner to the opposite side. A new edge (after a flip or a split) is a chord of a disk (a diamond
//! or a triangle), and it crosses exactly the arcs that separate its ends, in the order of their ends along the
//! boundary. Every vertex has a location on the input. So tracing an edge over the input, or walking an input edge over
//! the triangulation, never depends on rounding: only the positions along the edges are computed.

use super::*;
use std::cmp::Reverse;
use std::collections::hash_map::Entry;

/// Where a vertex of an intrinsic triangulation lies on its input.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Location {
    /// An input vertex.
    Vertex(usize),
    /// A point of an input edge (its smallest halfedge), at a position along it from its root, in (0, 1).
    Edge(usize, f64),
    /// A point inside an input face (given by one of its halfedges `h`), by its barycentric coordinates for the roots of
    /// `h`, of the next halfedge, and of the previous one.
    Face(usize, [f64; 3]),
}

// How an edge lies over the input: along one input edge, or across the ones it crosses, in order from the root of the
// edge's smallest halfedge.
#[derive(Clone, Debug)]
pub(crate) enum Crossed {
    Along(u32),
    // (Shared: a triangulation is cloned often, its lists of crossings rarely change.)
    Across(std::sync::Arc<[u32]>),
}

impl Crossed {
    pub(crate) fn reversed(self) -> Self {
        match self {
            Self::Along(edge) => Self::Along(edge),
            Self::Across(edges) => {
                let mut edges = edges.to_vec();
                edges.reverse();
                Self::Across(edges.into())
            }
        }
    }
}

/// A point along an input edge where it meets the triangulation (see [`Intrinsic::try_walk_input_edge`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum OnInput {
    /// It crosses an edge (its smallest halfedge) at the crossing with this index from the edge's root.
    Crossing(usize, usize),
    /// It passes a vertex (one that lies on it, not one of its ends).
    Vertex(usize),
}

/// An edge traced over the input (see [`trace_over_input`]).
#[derive(Clone, Debug, PartialEq)]
pub struct Traced {
    /// The vertex where it ends.
    pub end: usize,
    /// Where it crosses input edges: the input halfedge of the face that is left, and the position along it.
    pub crossings: Vec<Crossing>,
    /// The input face (one of its halfedges) of every piece between consecutive points (start, crossings, end). Empty
    /// along an input edge.
    pub faces: Vec<usize>,
}

// A point on the boundary of a triangle (its halfedges `0..3` in order, `s` from vertex `s` to vertex `s + 1`): a vertex,
// or the crossing of an input edge with a side at a position counted from the side's first vertex.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TrianglePoint {
    Vertex(usize),
    Side(usize, usize),
}

// The arcs of the input edges in a triangle that its sides cross `n` times: the arcs around every corner, and the arcs
// from one vertex (`(s, count)`: from vertex `s` to the opposite side `s + 1`). Input edges do not cross, so at most one
// vertex has arcs to the opposite side, and then none around itself.
pub(crate) struct Arcs {
    n: [usize; 3],
    corner: [usize; 3],
    from_vertex: Option<(usize, usize)>,
}

impl Arcs {
    fn new(n: [usize; 3]) -> Self {
        for s in 0..3 {
            let (own, opposite, before) = (n[s], n[(s + 1) % 3], n[(s + 2) % 3]);
            if opposite > own + before {
                let mut corner = [0; 3];
                corner[(s + 1) % 3] = own;
                corner[(s + 2) % 3] = before;
                return Self { n, corner, from_vertex: Some((s, opposite - own - before)) };
            }
        }
        let corner = [0, 1, 2].map(|s| (n[(s + 2) % 3] + n[s] - n[(s + 1) % 3]) / 2);
        Self { n, corner, from_vertex: None }
    }

    // The other end of the arc through crossing `q` of side `s`. Along side `s` (from vertex `s`) lie: the arcs around
    // corner `s`, the arcs from the opposite vertex, then the arcs around corner `s + 1`.
    fn other_end(&self, s: usize, q: usize) -> TrianglePoint {
        let before = (s + 2) % 3;
        if q < self.corner[s] {
            return TrianglePoint::Side(before, self.n[before] - 1 - q);
        }
        let from_opposite = match self.from_vertex {
            Some((v, count)) if v == before => count,
            _ => 0,
        };
        if q < self.corner[s] + from_opposite {
            return TrianglePoint::Vertex(before);
        }
        TrianglePoint::Side((s + 1) % 3, self.n[s] - 1 - q)
    }

    // All arcs, as pairs of ends (the first one a crossing of a side).
    fn all(&self) -> Vec<(TrianglePoint, TrianglePoint)> {
        let mut arcs = vec![];
        for s in 0..3 {
            let before = (s + 2) % 3;
            arcs.extend((0..self.corner[s]).map(|m| (TrianglePoint::Side(s, m), TrianglePoint::Side(before, self.n[before] - 1 - m))));
        }
        if let Some((v, count)) = self.from_vertex {
            let s = (v + 1) % 3;
            let first = self.corner[s];
            arcs.extend((first..first + count).map(|q| (TrianglePoint::Side(s, q), TrianglePoint::Vertex(v))));
        }
        arcs
    }
}

// A disk with points on its boundary, numbered counter-clockwise, and the arcs of input edges between them.
struct Disk {
    points: usize,
    arcs: Vec<(usize, usize, u32)>,
}

impl Disk {
    // How a chord from `from` to `to` lies over the input edges: along the one whose arc joins its ends, or across the
    // arcs that separate them, in order from `from`. Positions are doubled: `2 i` is point `i`, `2 i + 1` lies between
    // points `i` and `i + 1`.
    fn chord(&self, from: usize, to: usize) -> Crossed {
        let size = 2 * self.points;
        let distance = |x: usize| (x + size - from) % size;
        let end = distance(to);
        let inside = |x: usize| (1..end).contains(&distance(x));
        let mut across = vec![];
        for &(a, b, edge) in &self.arcs {
            let (a, b) = (2 * a, 2 * b);
            if (a, b) == (from, to) || (a, b) == (to, from) {
                return Crossed::Along(edge);
            }
            if [a, b].contains(&from) || [a, b].contains(&to) {
                continue;
            }
            // (Arcs from one point inside: the one whose other end is nearer to `from` (backwards) is crossed first.)
            match (inside(a), inside(b)) {
                (true, false) => across.push(((distance(a), Reverse(distance(b))), edge)),
                (false, true) => across.push(((distance(b), Reverse(distance(a))), edge)),
                _ => {}
            }
        }
        across.sort_unstable_by_key(|&(key, _)| key);
        Crossed::Across(across.into_iter().map(|(_, edge)| edge).collect::<Vec<_>>().into())
    }
}

impl Intrinsic {
    /// Where vertex `v` lies on the input.
    pub fn location(&self, v: usize) -> Location {
        self.location[v]
    }

    /// The position of vertex `v`, given the `positions` of the vertices of `input`.
    pub fn position(&self, v: usize, input: &Intrinsic, positions: &[[f64; 3]]) -> [f64; 3] {
        input.position_at(self.location[v], positions)
    }

    /// The position of a point on this triangulation, given the `positions` of its vertices.
    pub fn position_at(&self, location: Location, positions: &[[f64; 3]]) -> [f64; 3] {
        let at = |u: usize| positions[u];
        let combine = |points: &[([f64; 3], f64)]| [0, 1, 2].map(|d| points.iter().map(|(p, w)| p[d] * w).sum::<f64>());
        match location {
            Location::Vertex(u) => at(u),
            Location::Edge(e, along) => combine(&[(at(self.root(e)), 1. - along), (at(self.tip(e)), along)]),
            Location::Face(f, weights) => {
                let corners = self.face(f).map(|h| at(self.root(h)));
                combine(&[(corners[0], weights[0]), (corners[1], weights[1]), (corners[2], weights[2])])
            }
        }
    }

    /// The number of vertices.
    pub fn vertices(&self) -> usize {
        self.out.len()
    }

    /// The number of halfedges.
    pub fn halfedges(&self) -> usize {
        self.next.len()
    }

    // The number of input edges that cross the edge of `h` (0 if it lies along one).
    pub(crate) fn crossings(&self, h: usize) -> usize {
        match &self.crossed[self.edge(h)] {
            Crossed::Along(_) => 0,
            Crossed::Across(edges) => edges.len(),
        }
    }

    // The input edge that crosses `h` at crossing `q`, counted from the root of `h`.
    pub(crate) fn crossing(&self, h: usize, q: usize) -> u32 {
        let Crossed::Across(edges) = &self.crossed[self.edge(h)] else { unreachable!("an edge along an input edge has no crossings") };
        if self.edge(h) == h { edges[q] } else { edges[edges.len() - 1 - q] }
    }

    // The crossing `q` (from the root of `h`) of the edge of `h`, by its smallest halfedge and the index from its root.
    fn canonical(&self, h: usize, q: usize) -> (usize, usize) {
        if self.edge(h) == h { (h, q) } else { (self.twin[h], self.crossings(h) - 1 - q) }
    }

    /// The halfedges of the face of `h`, starting with `h`.
    pub fn face(&self, h: usize) -> [usize; 3] {
        [h, self.next[h], self.prev(h)]
    }

    fn arcs(&self, face: [usize; 3]) -> Arcs {
        Arcs::new(face.map(|h| self.crossings(h)))
    }

    // The arcs of a triangle with their input edges, and where its vertices and sides start in the counter-clockwise
    // numbering of its boundary points (vertex `s`, then the crossings of side `s` from it).
    fn arcs_with_edges(&self, face: [usize; 3]) -> (Vec<(TrianglePoint, TrianglePoint, u32)>, [usize; 3]) {
        let n = face.map(|h| self.crossings(h));
        let offsets = [0, 1 + n[0], 2 + n[0] + n[1]];
        let arcs = self
            .arcs(face)
            .all()
            .into_iter()
            .map(|(side, other)| {
                let TrianglePoint::Side(s, q) = side else { unreachable!("the first end of an arc is a crossing") };
                (side, other, self.crossing(face[s], q))
            })
            .collect();
        (arcs, offsets)
    }

    // The disk of a triangle (see `arcs_with_edges`).
    fn triangle_disk(&self, face: [usize; 3]) -> (Disk, [usize; 3]) {
        let (arcs, offsets) = self.arcs_with_edges(face);
        let at = |point: TrianglePoint| match point {
            TrianglePoint::Vertex(v) => offsets[v],
            TrianglePoint::Side(s, q) => offsets[s] + 1 + q,
        };
        let points = 3 + face.iter().map(|&h| self.crossings(h)).sum::<usize>();
        let arcs = arcs.into_iter().map(|(a, b, edge)| (at(a), at(b), edge)).collect();
        (Disk { points, arcs }, offsets)
    }

    // How the edge that replaces the edge of `h0` in a flip lies over the input edges, from the vertex opposite to `h0`
    // in its face (the root of the new `h0`): a chord of the diamond.
    /// Whether flipping the edge of `h0` is degenerate: its new edge would join two points of one input edge without
    /// lying along it (it crosses nothing), so the side of the input edge it lies on is lost. Only on diamonds that are
    /// flat up to rounding; such an edge is never flipped.
    pub fn flip_is_degenerate(&self, h0: usize) -> bool {
        let (p, q) = (self.root[self.prev(h0)], self.root[self.prev(self.twin[h0])]);
        match (self.location[p], self.location[q]) {
            (Location::Edge(e, _), Location::Edge(f, _)) if e == f => {
                matches!(self.crossed_after_flip(h0), Crossed::Across(edges) if edges.is_empty())
            }
            _ => false,
        }
    }

    pub(crate) fn crossed_after_flip(&self, h0: usize) -> Crossed {
        let g0 = self.twin[h0];
        let (first, second) = (self.face(h0), self.face(g0));
        let count = |h: usize| self.crossings(h);
        // The diamond i (root of h0), l, j, k counter-clockwise: vertex i, side i-l (from i), vertex l, side l-j (from
        // l), vertex j, side j-k (from j), vertex k, side k-i (from k).
        let (il, lj, jk, ki) = (count(second[1]), count(second[2]), count(first[1]), count(first[2]));
        let i = 0;
        let l = 1 + il;
        let j = l + 1 + lj;
        let k = j + 1 + jk;
        let points = k + 1 + ki;
        let on_diamond = |second_face: bool, point: TrianglePoint| match (second_face, point) {
            (false, TrianglePoint::Vertex(v)) => Some([i, j, k][v]),
            (false, TrianglePoint::Side(1, q)) => Some(j + 1 + q),
            (false, TrianglePoint::Side(2, q)) => Some(k + 1 + q),
            (true, TrianglePoint::Vertex(v)) => Some([j, i, l][v]),
            (true, TrianglePoint::Side(1, q)) => Some(i + 1 + q),
            (true, TrianglePoint::Side(2, q)) => Some(l + 1 + q),
            (_, _) => None,
        };
        let n = count(h0);
        let mut through = vec![[None, None]; n];
        let mut arcs = vec![];
        for (second_face, face) in [(false, first), (true, second)] {
            for (a, b, edge) in self.arcs_with_edges(face).0 {
                // (Arcs through side 0, the diagonal, are glued by their crossing.)
                for (end, other) in [(a, b), (b, a)] {
                    if let TrianglePoint::Side(0, q) = end {
                        let p = if second_face { n - 1 - q } else { q };
                        through[p][usize::from(second_face)] = Some((on_diamond(second_face, other), edge));
                    }
                }
                if let (Some(a), Some(b)) = (on_diamond(second_face, a), on_diamond(second_face, b)) {
                    arcs.push((a, b, edge));
                }
            }
        }
        for ends in through {
            if let [Some((Some(a), edge)), Some((Some(b), _))] = ends {
                arcs.push((a, b, edge));
            }
        }
        if let Crossed::Along(edge) = self.crossed[self.edge(h0)] {
            arcs.push((i, j, edge));
        }
        Disk { points, arcs }.chord(2 * k, 2 * l)
    }

    /// How the edge of `h` lies over the input: along an input edge (`Ok`, its smallest halfedge), or across input
    /// edges (`Err`, their smallest halfedges, in order from the root of `h`). Exact: it never depends on rounding.
    pub fn over_input(&self, h: usize) -> Result<usize, Vec<usize>> {
        match &self.crossed[self.edge(h)] {
            &Crossed::Along(edge) => Ok(edge as usize),
            Crossed::Across(edges) => {
                let mut edges = edges.iter().map(|&e| e as usize).collect::<Vec<_>>();
                if self.edge(h) != h {
                    edges.reverse();
                }
                Err(edges)
            }
        }
    }

    // From crossing `q` (from the root of `h`) of the edge of `h`, into the face of `h`, along the input edge up to a
    // vertex: the crossings after the first, and the vertex with the face (one of its halfedges) it is reached in.
    fn walk_arc(&self, mut h: usize, mut q: usize) -> (Vec<(usize, usize)>, usize) {
        let mut crossings = vec![];
        loop {
            let face = self.face(h);
            match self.arcs(face).other_end(0, q) {
                TrianglePoint::Vertex(v) => return (crossings, face[v]),
                TrianglePoint::Side(s, at) => {
                    crossings.push(self.canonical(face[s], at));
                    (h, q) = (self.twin[face[s]], self.crossings(face[s]) - 1 - at);
                }
            }
        }
    }

    /// Input edge `e` (its smallest halfedge) over this triangulation, from the root of `e` to its tip: the edges it
    /// crosses and the vertices it passes, in order. Exact, like [`Intrinsic::over_input`]. `None` where the input edge
    /// does not continue through a vertex on it (which only a bug or rounding in the bookkeeping can cause).
    pub fn try_walk_input_edge(&self, e: usize, input: &Intrinsic) -> Option<Vec<OnInput>> {
        let (from, to) = (input.root(e), input.tip(e));
        let mut points = vec![];
        let mut v = from;
        // How the walk arrived at `v`: along an edge (its halfedge from `v`), or in a face (its halfedge from `v`).
        let mut arrived: Option<usize> = None;
        while v != to {
            let mut next = None;
            for g in self.around(v) {
                if arrived == Some(g) {
                    continue;
                }
                if matches!(self.crossed[self.edge(g)], Crossed::Along(edge) if edge as usize == e) {
                    next = Some((Vec::new(), self.tip(g), self.twin[g]));
                    break;
                }
                // Arcs from `v` (corner 0 of the face of `g`) across the opposite side.
                let face = self.face(g);
                let arcs = self.arcs(face);
                if let Some((0, count)) = arcs.from_vertex {
                    let first = arcs.corner[1];
                    if let Some(q) = (first..first + count).find(|&q| self.crossing(face[1], q) as usize == e) {
                        let (mut crossings, reached) = self.walk_arc(self.twin[face[1]], self.crossings(face[1]) - 1 - q);
                        crossings.insert(0, self.canonical(face[1], q));
                        next = Some((crossings, self.root[reached], reached));
                        break;
                    }
                }
            }
            let (crossings, reached, back) = next?;
            points.extend(crossings.into_iter().map(|(h, q)| OnInput::Crossing(h, q)));
            if reached != to {
                points.push(OnInput::Vertex(reached));
            }
            v = reached;
            arrived = Some(back);
        }
        Some(points)
    }

    /// The outgoing halfedges of `v`, counter-clockwise (the face of each lies between it and the next).
    pub fn around(&self, v: usize) -> Vec<usize> {
        let start = self.out[v];
        let mut halfedges = vec![start];
        let mut h = self.ccw(start);
        while h != start {
            halfedges.push(h);
            h = self.ccw(h);
        }
        halfedges
    }

    /// Split the edge of `h` into two at `along` (a fraction strictly between 0 and 1) of its length from the root of
    /// `h`, with a new vertex that is joined to the opposite vertices of both faces. Along an input edge, the new vertex
    /// lies on it; across input edges, in the input face of the piece of the edge (between consecutive crossings, or a
    /// crossing and an end) that contains it, a point exactly at a crossing counting as before it. Exact: the halves
    /// keep the crossings before and after the new vertex, and the new edges cross the arcs that separate their ends.
    /// Returns the new vertex; `h` then runs from its root to it.
    pub fn split_edge(&mut self, input: &Intrinsic, h: usize, along: f64) -> usize {
        assert!(0. < along && along < 1., "a split strictly inside the edge, not at {along}");
        let g = self.twin[h];
        let a = self.root[h];
        let total = self.length[h];

        // Where the new vertex lies, and how many crossings come before it.
        let crossed_from_a = self.over_input(h);
        let (location, before) = match &crossed_from_a {
            Ok(edge) => {
                // (The edge may be a part of the input edge, between vertices on it.)
                let on_edge = |v: usize| match self.location[v] {
                    Location::Edge(_, along) => along,
                    Location::Vertex(u) if u == input.root(*edge) => 0.,
                    Location::Vertex(_) => 1.,
                    Location::Face(..) => {
                        unreachable!("an edge along an input edge has its ends on it")
                    }
                };
                let (from, to) = (on_edge(a), on_edge(self.root[g]));
                (Location::Edge(*edge, from + (to - from) * along), 0)
            }
            Err(_) => {
                let strip = Strip::new(input, self, h).unwrap_or_else(|| panic!("an edge traces over its input: halfedge {h} from {:?} to {:?} over {:?}", self.location[a], self.location[self.root[g]], self.over_input(h)));
                strip.locate(along)
            }
        };

        // The new edges from the new vertex to the opposite vertices: chords of both triangles.
        let (first, second) = (self.face(h), self.face(g));
        let n = self.crossings(h);
        let chord = |face: [usize; 3], before: usize| {
            let (disk, offsets) = self.triangle_disk(face);
            disk.chord(2 * (offsets[0] + before) + 1, 2 * offsets[2])
        };
        let to_c = chord(first, before);
        let to_d = chord(second, n - before);
        let (halves_a, halves_b) = match crossed_from_a {
            Ok(edge) => (Crossed::Along(edge as u32), Crossed::Along(edge as u32)),
            Err(edges) => {
                let to_u32 = |edges: &[usize]| edges.iter().map(|&e| e as u32).collect::<Vec<_>>();
                let mut from_b = to_u32(&edges[before..]);
                from_b.reverse();
                (Crossed::Across(to_u32(&edges[..before]).into()), Crossed::Across(from_b.into()))
            }
        };

        // The new halfedges: m→a (twin of h), m→b (twin of g), m→c, c→m, m→d, d→m.
        let (h1, h2) = (first[1], first[2]);
        let (g1, g2) = (second[1], second[2]);
        let c = self.root[h2];
        let d = self.root[g2];
        let m = self.out.len();
        let base = self.next.len();
        let (x0, x1, y0, y1, z0, z1) = (base, base + 1, base + 2, base + 3, base + 4, base + 5);

        // Lengths to the opposite corners, exactly from the lengths of both triangles (see `split_distance`).
        let to_c_length = split_distance(total, along, self.length[h2], self.length[h1]);
        let to_d_length = split_distance(total, along, self.length[g1], self.length[g2]);

        let len = self.next.len() + 6;
        self.next.resize(len, 0);
        self.twin.resize(len, 0);
        self.root.resize(len, 0);
        self.length.resize(len, 0.);
        self.crossed.resize(len, Crossed::Across(std::sync::Arc::from([])));

        // Faces (a, m, c), (m, b, c), (b, m, d), (m, a, d).
        for (u, v, w) in [(h, y0, h2), (x1, h1, y1), (g, z0, g2), (x0, g1, z1)] {
            self.next[u] = v;
            self.next[v] = w;
            self.next[w] = u;
        }
        for (u, v) in [(h, x0), (g, x1), (y0, y1), (z0, z1)] {
            self.twin[u] = v;
            self.twin[v] = u;
        }
        for (u, v) in [(x0, m), (x1, m), (y0, m), (y1, c), (z0, m), (z1, d)] {
            self.root[u] = v;
        }
        for (u, v) in [(h, total * along), (x0, total * along), (g, total * (1. - along)), (x1, total * (1. - along)), (y0, to_c_length), (y1, to_c_length), (z0, to_d_length), (z1, to_d_length)] {
            self.length[u] = v;
        }
        self.out.push(x1);
        self.location.push(location);

        // How the edges lie over the input (stored from the root of their smallest halfedge).
        let mut store = |h: usize, crossed: Crossed| {
            let edge = h.min(self.twin[h]);
            self.crossed[edge] = if edge == h { crossed } else { crossed.reversed() };
        };
        store(h, halves_a);
        store(g, halves_b);
        store(y0, to_c);
        store(z0, to_d);
        m
    }
}

// The input faces along an edge, laid out in the plane (from the edge's root at the origin when that is an input
// vertex), with the start and the end of the edge.

struct Strip {
    start: Vector2D,
    end: Vector2D,
    // Every crossed input halfedge (of the face that is left), with the layout of its ends.
    sides: Vec<(usize, Vector2D, Vector2D)>,
    // Every face along the edge (one of its halfedges, `h`) with the layout of the roots of `h`, the next and the
    // previous halfedge.
    faces: Vec<(usize, [Vector2D; 3])>,
}

impl Strip {
    // `None` only if `triangulation` was not made from `input`. (An end that rounding put on a side or at a corner of its
    // face, moved inside (see `strictly_inside`), lies on the input faces around as well, and the edge may leave it into
    // one of those: then the strip starts from that side or corner.)
    fn new(input: &Intrinsic, triangulation: &Intrinsic, h: usize) -> Option<Self> {
        let edges = triangulation.over_input(h).err()?;
        let (from, to) = (triangulation.location(triangulation.root(h)), triangulation.location(triangulation.tip(h)));
        Self::between(input, &edges, from, to).or_else(|| Self::between(input, &edges, snapped(input, from), snapped(input, to)))
    }

    // The strip of an edge from `from` to `to` across the input `edges`, in order.
    fn between(input: &Intrinsic, edges: &[usize], from: Location, to: Location) -> Option<Self> {
        // The first face: the one at the start of the edge with the first crossed edge on its side.
        let faces_at = |location: Location| -> Vec<usize> {
            match location {
                Location::Vertex(v) => input.around(v),
                Location::Edge(e, _) => vec![e, input.twin[e]],
                Location::Face(f, _) => vec![f],
            }
        };
        let layout = |f: usize| {
            let a = Vector2D::zeros();
            let b = Vector2D::new(input.length[f], 0.);
            let c = apex(a, b, input.length[input.prev(f)], input.length[input.next[f]]);
            [a, b, c]
        };
        let point_in = |location: Location, face: usize, corners: [Vector2D; 3]| -> Option<Vector2D> {
            let halfedges = input.face(face);
            match location {
                Location::Vertex(v) => (0..3).find(|&k| input.root(halfedges[k]) == v).map(|k| corners[k]),
                Location::Edge(e, along) => (0..3).find_map(|k| {
                    let side = halfedges[k];
                    let (p, q) = (corners[k], corners[(k + 1) % 3]);
                    if side == e {
                        Some(p + (q - p) * along)
                    } else if input.twin[side] == e {
                        Some(q + (p - q) * along)
                    } else {
                        None
                    }
                }),
                Location::Face(f, weights) => {
                    let k = (0..3).find(|&k| halfedges[k] == f)?;
                    let corner = |i: usize| corners[(k + i) % 3];
                    Some(corner(0) * weights[0] + corner(1) * weights[1] + corner(2) * weights[2])
                }
            }
        };
        let candidates = faces_at(from);
        let Some(&first_edge) = edges.first() else {
            // Inside one face: the one both ends lie in (by the faces at either end).
            return candidates.into_iter().chain(faces_at(to)).find_map(|face| {
                let corners = layout(face);
                Some(Self { start: point_in(from, face, corners)?, end: point_in(to, face, corners)?, sides: vec![], faces: vec![(face, corners)] })
            });
        };
        // (From every face at the start with the first crossed edge on its side, until the strip reaches the end: a start
        // on that edge lies on both faces, and only one leads to the end.)
        let position = |corners: [Vector2D; 3], face: usize, halfedge: usize| {
            let k = input.face(face).iter().position(|&x| x == halfedge).expect("a side of the face");
            (corners[k], corners[(k + 1) % 3])
        };
        let strip_from = |face: usize| -> Option<Self> {
            let halfedges = input.face(face);
            let k = (0..3).find(|&k| input.edge(halfedges[k]) == first_edge)?;
            let mut corners = layout(face);
            let start = point_in(from, face, corners)?;
            let (mut face, mut e) = (face, halfedges[k]);
            let mut faces = vec![(face, corners)];
            let mut sides = vec![];
            for index in 0..edges.len() {
                let (a, b) = position(corners, face, e);
                sides.push((e, a, b));
                // The next face: across `e`, laid out on the same side.
                let g = input.twin[e];
                let c = apex(b, a, input.length[input.prev(g)], input.length[input.next[g]]);
                face = g;
                corners = [b, a, c];
                faces.push((face, corners));
                if let Some(&next) = edges.get(index + 1) {
                    e = [input.next[g], input.prev(g)].into_iter().find(|&x| input.edge(x) == next)?;
                }
            }
            let end = point_in(to, face, corners)?;
            Some(Self { start, end, sides, faces })
        };
        candidates.into_iter().find_map(strip_from)
    }

    // The positions of the crossings along the input edges.
    fn crossings(&self) -> Vec<Crossing> {
        self.sides
            .iter()
            .map(|&(e, a, b)| {
                let along = ray_segment(self.start, self.end - self.start, a, b).map_or(0.5, |(_, t)| t);
                (e, along.clamp(0., 1.))
            })
            .collect()
    }

    // The point at fraction `along` of the edge, in the piece of the edge (between consecutive crossings, or a crossing
    // and an end) that contains it (at a crossing: the piece before it): where it lies, and the number of crossings
    // before it.
    fn locate(&self, along: f64) -> (Location, usize) {
        // Where the edge crosses each side: its distance along the edge (kept in order) and its fraction of the side.
        let mut crossings = self.sides.iter().map(|&(_, a, b)| ray_segment(self.start, self.end - self.start, a, b).map_or((0.5, 0.5), |(s, t)| (s, t.clamp(0., 1.)))).collect::<Vec<_>>();
        for i in 1..crossings.len() {
            crossings[i].0 = crossings[i].0.max(crossings[i - 1].0);
        }
        let before = crossings.iter().filter(|&&(d, _)| d < along).count();
        let from = if before == 0 { 0. } else { crossings[before - 1].0 };
        let to = crossings.get(before).map_or(1., |&(d, _)| d);
        let (face, corners) = self.faces[before];
        // The ends of the piece in its face, by barycentric coordinates (for the corners in the order of `corners`).
        let s = (along - from) / (to - from);
        let at_point = |point: Vector2D| {
            let [p, q, r] = corners;
            let area = |a: Vector2D, b: Vector2D, c: Vector2D| (b - a).perp(&(c - a));
            let total = area(p, q, r);
            [area(point, q, r), area(p, point, r), area(p, q, point)].map(|w| (w / total).max(0.))
        };
        let on_side = |k: usize, t: f64| {
            let mut weights = [0.; 3];
            weights[k] = 1. - t;
            weights[(k + 1) % 3] = t;
            weights
        };
        // (A face after the first is laid out with the side it is entered by first, from its second corner to its
        // first.)
        let entry = if before == 0 { at_point(self.start) } else { on_side(0, 1. - crossings[before - 1].1) };
        let exit = match self.sides.get(before) {
            None => at_point(self.end),
            Some(&(_, a, _)) => {
                let k = (0..3).find(|&k| corners[k] == a).unwrap_or(0);
                on_side(k, crossings[before].1)
            }
        };
        let weights = [0, 1, 2].map(|k| (1. - s) * entry[k] + s * exit[k]);
        (Location::Face(face, strictly_inside(weights)), before)
    }
}

// A location inside an input face that is all but on a side or at a corner (as `strictly_inside` leaves a point that
// rounding put there), on that side or corner; any other location as it is.
fn snapped(input: &Intrinsic, location: Location) -> Location {
    const NEAR: f64 = 1e-8;
    let Location::Face(f, weights) = location else {
        return location;
    };
    let halfedges = input.face(f);
    let near = (0..3).filter(|&k| weights[k] < NEAR).collect::<Vec<_>>();
    match near[..] {
        // (At the corner of the other weight.)
        [a, b] => Location::Vertex(input.root(halfedges[3 - a - b])),
        // (On the side opposite the corner of the small weight: from the next corner to the one after.)
        [k] => {
            let (i, j) = ((k + 1) % 3, (k + 2) % 3);
            let (side, along) = (halfedges[i], weights[j] / (weights[i] + weights[j]));
            if input.edge(side) == side { Location::Edge(side, along) } else { Location::Edge(input.twin[side], 1. - along) }
        }
        _ => location,
    }
}

// Barycentric coordinates (normalized) of a point strictly inside its face: a point that rounding puts on a side or at a
// corner (a weight of 0) is moved inside by `INSIDE` toward the middle. The bookkeeping (see `Intrinsic::split_edge`)
// has it inside the face; on a side, it would also lie in the face across, and an edge from it could not be traced.
fn strictly_inside(weights: [f64; 3]) -> [f64; 3] {
    const INSIDE: f64 = 1e-9;
    let sum: f64 = weights.iter().sum();
    let weights = weights.map(|w| w / sum);
    if weights.iter().all(|&w| w > INSIDE) {
        return weights;
    }
    weights.map(|w| (1. - INSIDE) * w + INSIDE / 3.)
}

// How a triangle (its halfedges `0..3` in order) lies over the input: inside one input face (one of its halfedges), or
// over the input faces along its sides, laid out in its plane with its corners (each face by one of its halfedges, with
// the layout of the roots of it, the next and the previous halfedge).
enum Over {
    One(usize),
    Faces([Vector2D; 3], Vec<(usize, [Vector2D; 3])>),
}

// The smallest halfedge of the input face of `f`.
fn canonical(input: &Intrinsic, f: usize) -> usize {
    f.min(input.next[f]).min(input.prev(f))
}

// The triangle of `h` in the plane: the root of `h` at the origin, its tip on the x-axis.
fn triangle_layout(t: &Intrinsic, h: usize) -> [Vector2D; 3] {
    let sides = t.face(h);
    let a = Vector2D::zeros();
    let b = Vector2D::new(t.length[h], 0.);
    let c = apex(a, b, t.length[sides[2]], t.length[sides[1]]);
    [a, b, c]
}

// How the triangle of `h` lies over the input (see `Over`), with the strips of the edges (by their smallest halfedge)
// made so far. `None` only if `triangulation` was not made from `input`.
fn triangle_over(input: &Intrinsic, triangulation: &Intrinsic, h: usize, strips: &mut HashMap<usize, Option<Strip>>) -> Option<Over> {
    let t = triangulation;
    let sides = t.face(h);
    let corners = triangle_layout(t, h);
    // (Fast: a triangle whose sides cross no input edge lies in one input face, the one that all its corners touch.)
    if sides.iter().all(|&side| t.crossings(side) == 0) {
        let [a, b, c] = sides.map(|side| t.root[side]);
        // Whether a vertex lies on (the closure of) an input face.
        let touches = |v: usize, face: usize| {
            let halfedges = [face, input.next[face], input.prev(face)];
            match t.location[v] {
                Location::Vertex(u) => halfedges.iter().any(|&k| input.root[k] == u),
                Location::Edge(e, _) => halfedges.iter().any(|&k| input.edge(k) == e),
                Location::Face(f, _) => canonical(input, f) == face,
            }
        };
        let candidates = |v: usize| -> [Option<usize>; 2] {
            match t.location[v] {
                Location::Face(f, _) => [Some(canonical(input, f)), None],
                Location::Edge(e, _) => [Some(canonical(input, e)), Some(canonical(input, input.twin[e]))],
                Location::Vertex(_) => [None, None],
            }
        };
        let mut found = [a, b, c].into_iter().flat_map(candidates).flatten().filter(|&face| touches(a, face) && touches(b, face) && touches(c, face));
        let face = match found.next() {
            Some(face) => Some(face),
            // All corners at input vertices: the input face with these corners.
            None => match [a, b, c].map(|v| t.location[v]) {
                [Location::Vertex(x), Location::Vertex(y), Location::Vertex(z)] => input.halfedge(x, y).filter(|&k| input.root[input.prev(k)] == z).map(|k| canonical(input, k)),
                _ => None,
            },
        };
        if let Some(face) = face {
            return Some(Over::One(face));
        }
    }
    // The input faces along the sides, in the plane of the triangle.
    let mut faces: Vec<(usize, [Vector2D; 3])> = vec![];
    let mut along = None;
    for (k, &side) in sides.iter().enumerate() {
        if let Crossed::Along(edge) = t.crossed[t.edge(side)] {
            along = Some((side, edge as usize));
            continue;
        }
        let e = t.edge(side);
        let Some(edge) = strips.entry(e).or_insert_with(|| Strip::new(input, t, e)) else {
            return None;
        };
        // (From the layout of the strip, of the edge in either direction, to that of the triangle: its ends onto the
        // corners of the side.)
        let (start, end) = if side == e { (edge.start, edge.end) } else { (edge.end, edge.start) };
        let (p, q) = (corners[k], corners[(k + 1) % 3]);
        let (u, v) = (end - start, q - p);
        let denominator = u.norm_squared();
        let (cos, sin) = (u.dot(&v) / denominator, u.perp(&v) / denominator);
        let map = |z: Vector2D| {
            let d = z - start;
            p + Vector2D::new(cos * d.x - sin * d.y, sin * d.x + cos * d.y)
        };
        for &(face, layout) in &edge.faces {
            let known = faces.iter().any(|&(f, _)| canonical(input, f) == canonical(input, face));
            if !known {
                faces.push((face, layout.map(map)));
            }
        }
    }
    if faces.is_empty() {
        // Along input edges only: the input face to the left of a side (as the side runs along its input edge).
        let (side, edge) = along?;
        let at = |v: usize| match t.location[v] {
            Location::Vertex(u) => Some(if u == input.root(edge) { 0. } else { 1. }),
            Location::Edge(e, x) if e == edge => Some(x),
            _ => None,
        };
        let forward = at(t.root[side])? < at(t.root[t.twin[side]])?;
        let face = if forward { edge } else { input.twin[edge] };
        return Some(Over::One(canonical(input, face)));
    }
    Some(Over::Faces(corners, faces))
}

// The barycentric coordinates of a point on (the closure of) the input face of `face`, for the roots of `face`, the next
// and the previous halfedge. `None` if it does not lie on it.
fn weights_in(input: &Intrinsic, location: Location, face: usize) -> Option<[f64; 3]> {
    let halfedges = input.face(face);
    let mut weights = [0.; 3];
    match location {
        Location::Vertex(u) => {
            let k = (0..3).find(|&k| input.root[halfedges[k]] == u)?;
            weights[k] = 1.;
        }
        Location::Edge(e, along) => {
            let k = (0..3).find(|&k| input.edge(halfedges[k]) == e)?;
            let along = if halfedges[k] == e { along } else { 1. - along };
            weights[k] = 1. - along;
            weights[(k + 1) % 3] = along;
        }
        Location::Face(f, w) => {
            let k = (0..3).find(|&k| halfedges[k] == f)?;
            for i in 0..3 {
                weights[(k + i) % 3] = w[i];
            }
        }
    }
    Some(weights)
}

impl Intrinsic {
    /// Where points of this triangulation (made from `input` by flips and splits) lie on `input`: every point given by
    /// a halfedge `h` of its triangle and its barycentric coordinates (in the triangle's intrinsic plane) for the roots
    /// of `h`, of the next halfedge and of the previous one. The input faces along the sides of its triangle are laid
    /// out in the triangle's plane (by the layouts of [`trace_over_input`]), and the point goes into the one that
    /// contains it.
    /// `None` only if this triangulation was not made from `input`.
    pub fn locate_on_input(&self, input: &Intrinsic, points: &[(usize, [f64; 3])]) -> Option<Vec<Location>> {
        let t = self;
        let (mut strips, mut triangles) = (HashMap::default(), HashMap::default());
        points
            .iter()
            .map(|&(h, weights)| {
                let sides = t.face(h);
                let k = (0..3).min_by_key(|&k| sides[k])?;
                let first = sides[k];
                // The weights for the corners from the root of `first`.
                let w = [0, 1, 2].map(|i| weights[(k + i) % 3]);
                let over = match triangles.entry(first) {
                    Entry::Occupied(entry) => entry.into_mut(),
                    Entry::Vacant(entry) => entry.insert(triangle_over(input, t, first, &mut strips)?),
                };
                match over {
                    // (In one flat face: the coordinates of the corners in it, mixed.)
                    Over::One(face) => {
                        let mut mixed = [0.; 3];
                        for (i, &side) in t.face(first).iter().enumerate() {
                            let corner = weights_in(input, t.location[t.root[side]], *face)?;
                            for j in 0..3 {
                                mixed[j] += w[i] * corner[j];
                            }
                        }
                        Some(Location::Face(*face, mixed))
                    }
                    // (The face whose layout contains the point, allowing for rounding.)
                    Over::Faces(corners, faces) => {
                        let p = corners[0] * w[0] + corners[1] * w[1] + corners[2] * w[2];
                        let area = |x: Vector2D, y: Vector2D, z: Vector2D| (y - x).perp(&(z - x));
                        let at = |[a, b, c]: [Vector2D; 3]| {
                            let total = area(a, b, c);
                            [area(p, b, c), area(a, p, c), area(a, b, p)].map(|x| x / total)
                        };
                        let min = |w: &[f64; 3]| w.iter().copied().fold(f64::INFINITY, f64::min);
                        let (face, w) = faces.iter().map(|&(face, layout)| (face, at(layout))).filter(|(_, w)| w.iter().all(|x| x.is_finite())).max_by(|(_, a), (_, b)| min(a).total_cmp(&min(b)))?;
                        Some(Location::Face(face, strictly_inside(w.map(|x| x.max(0.)))))
                    }
                }
            })
            .collect()
    }
}

/// A path of `t` (a chain of its halfedges; `t` made from `input` by flips and splits) traced exactly over `input`:
/// its vertices and its crossings of input edges, in order (see `trace_over_input`). `None` if it cannot be traced.
pub fn trace_path(input: &Intrinsic, t: &Intrinsic, path: &[usize]) -> Option<Vec<Location>> {
    let mut points = vec![t.location(t.root(*path.first()?))];
    for &h in path {
        let traced = trace_over_input(input, t, h)?;
        for &(e, along) in &traced.crossings {
            let twin = input.twin(e);
            points.push(if e < twin { Location::Edge(e, along) } else { Location::Edge(twin, 1. - along) });
        }
        points.push(t.location(traced.end));
    }
    Some(points)
}

/// Paths of `t` traced over `input` as by [`trace_path`], together: where several points of them lie on one input edge,
/// their positions along it are in the exact order in which the input edge meets them (see
/// [`Intrinsic::try_walk_input_edge`]), each distinct. (Positions are rounded: of paths that run very close, two points
/// could get the same position, or swap, and the paths would touch or cross when inserted into the input. Points out of
/// order are moved by the least amount, `SEPARATION` of the input edge.) `None` if a path cannot be traced.
pub fn trace_paths(input: &Intrinsic, t: &Intrinsic, paths: &[Vec<usize>]) -> Option<Vec<Vec<Location>>> {
    const SEPARATION: f64 = 1e-12;
    let mut traced: Vec<Vec<Location>> = vec![];
    // The points on every input edge (its smallest halfedge): how the edge meets it, and the path and the index of the
    // point.
    let mut on_edge: HashMap<usize, Vec<(OnInput, usize, usize)>> = HashMap::default();
    for (p, path) in paths.iter().enumerate() {
        let mut points = vec![];
        let vertex = |v: usize, points: &mut Vec<Location>, on_edge: &mut HashMap<usize, Vec<(OnInput, usize, usize)>>| {
            let location = t.location(v);
            if let Location::Edge(e, _) = location {
                on_edge.entry(e).or_default().push((OnInput::Vertex(v), p, points.len()));
            }
            points.push(location);
        };
        vertex(t.root(*path.first()?), &mut points, &mut on_edge);
        for &h in path {
            let crossed = trace_over_input(input, t, h)?;
            for (k, &(e, along)) in crossed.crossings.iter().enumerate() {
                let twin = input.twin(e);
                let (edge, x) = if e < twin { (e, along) } else { (twin, 1. - along) };
                let (g, q) = t.canonical(h, k);
                on_edge.entry(edge).or_default().push((OnInput::Crossing(g, q), p, points.len()));
                points.push(Location::Edge(edge, x));
            }
            vertex(crossed.end, &mut points, &mut on_edge);
        }
        traced.push(points);
    }
    for (e, mut items) in on_edge {
        if items.len() < 2 {
            continue;
        }
        // (Where the walk fails, the positions stay as rounded.)
        let Some(walk) = t.try_walk_input_edge(e, input) else {
            continue;
        };
        let rank: HashMap<OnInput, usize> = walk.into_iter().enumerate().map(|(i, point)| (point, i)).collect();
        items.sort_by_key(|(point, ..)| rank.get(point).copied().unwrap_or(usize::MAX));
        // The distinct points in order, with their positions (a vertex shared by several paths once).
        let mut distinct: Vec<(OnInput, f64)> = vec![];
        for &(point, p, i) in &items {
            if distinct.last().is_none_or(|&(last, _)| last != point) {
                let Location::Edge(_, x) = traced[p][i] else { unreachable!("a point on an input edge") };
                distinct.push((point, x));
            }
        }
        let n = distinct.len();
        let mut xs = distinct.iter().enumerate().map(|(i, &(_, x))| x.clamp((i + 1) as f64 * SEPARATION, 1. - (n - i) as f64 * SEPARATION)).collect::<Vec<_>>();
        for i in 1..n {
            xs[i] = xs[i].max(xs[i - 1] + SEPARATION);
        }
        for i in (0..n.saturating_sub(1)).rev() {
            xs[i] = xs[i].min(xs[i + 1] - SEPARATION);
        }
        let position: HashMap<OnInput, f64> = distinct.iter().zip(xs).map(|(&(point, _), x)| (point, x)).collect();
        for (point, p, i) in items {
            traced[p][i] = Location::Edge(e, position[&point]);
        }
    }
    Some(traced)
}

/// Trace the edge of `h` in `triangulation` (made from `input` by flips and splits) over `input`, exactly: the input
/// edges it crosses come from [`Intrinsic::over_input`], so only the positions of the crossings are computed (in the
/// input faces along the edge, laid out in the plane). `None` only if `triangulation` was not made from `input`.
pub fn trace_over_input(input: &Intrinsic, triangulation: &Intrinsic, h: usize) -> Option<Traced> {
    let end = triangulation.tip(h);
    if triangulation.over_input(h).is_ok() {
        return Some(Traced { end, crossings: vec![], faces: vec![] });
    }
    let strip = Strip::new(input, triangulation, h)?;
    Some(Traced { end, crossings: strip.crossings(), faces: strip.faces.iter().map(|&(face, _)| face).collect() })
}
