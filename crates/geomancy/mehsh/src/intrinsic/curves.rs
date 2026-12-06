//! Curves on a triangle mesh inserted into an exact intrinsic triangulation of it as chains of its edges.
//!
//! The triangulation starts as the mesh (see `InputMesh`), and is split, and flipped only inside faces of the mesh, so
//! every triangle lies in one face of the mesh, in which the curves are straight (chords between points of its sides,
//! or inside it). A chord is inserted by splitting the edges of earlier curves that it crosses, so crossings of curves
//! are shared vertices (see `Curves::intersections`), and by flipping away the other edges it crosses (see
//! `Curves::chord`): so the vertices are the points of the curves, their crossings, and where they cross the mesh. The
//! faces between the curves form the regions (`Curves::regions`).
//!
//! Exact: every vertex has exact coordinates (fractions) in the frames of the input faces it lies in, since it is a
//! given point (a float is a fraction) or where two straight lines through such points cross. So where a point lies
//! (on a side, at a vertex, which side of a chord) is decided exactly; only the lengths of the triangulation are floats.
//! The coordinates are `Lazy` numbers: decided from float bounds, and computed exactly only where those cannot decide
//! (the exact fractions grow with every split of an edge between split vertices, to thousands of digits).

use super::lazy::Lazy;
use super::{InputMesh, Intrinsic, Location};
use crate::prelude::*;
use std::cmp::Ordering;
use std::sync::{Arc, LazyLock};

/// An exact number.
pub type Exact = dashu_ratio::RBig;
/// An exact point in the frame of an input face (see `Curves::coordinates`).
pub type ExactPoint = [Exact; 2];

/// A float as the exact number it is.
#[must_use]
pub fn exact(x: f64) -> Exact {
    Exact::try_from(x).expect("a finite number")
}

// A point in the frame of an input face, as lazy exact numbers.
type LazyPoint = [Lazy; 2];

static ZERO: LazyLock<Lazy> = LazyLock::new(|| Lazy::float(0.));
static ONE: LazyLock<Lazy> = LazyLock::new(|| Lazy::float(1.));

// Where a vertex lies on the mesh, exactly: an input vertex, a point of an input edge (its smallest halfedge, at a
// fraction from its root), or a point inside an input face (its smallest halfedge, in its frame).
#[derive(Clone, Debug)]
enum Place {
    Vertex(usize),
    Edge(usize, Lazy),
    Face(usize, LazyPoint),
}

fn corner(k: usize) -> LazyPoint {
    let (zero, one) = (ZERO.clone(), ONE.clone());
    match k {
        0 => [zero.clone(), zero],
        1 => [one, zero],
        _ => [zero, one],
    }
}

fn lerp(a: &LazyPoint, b: &LazyPoint, t: &Lazy) -> LazyPoint {
    [Lazy::lerp(&a[0], &b[0], t), Lazy::lerp(&a[1], &b[1], t)]
}

// A fraction strictly between 0 and 1 as a float for a split (see `split_fraction`).
fn lazy_split_fraction(t: &Lazy) -> f64 {
    t.approximate().clamp(0f64.next_up(), 1f64.next_down())
}

/// The exact point `a + t (b - a)`.
#[must_use]
pub fn lerp_exact(a: &ExactPoint, b: &ExactPoint, t: &Exact) -> ExactPoint {
    [&a[0] + (&b[0] - &a[0]) * t, &a[1] + (&b[1] - &a[1]) * t]
}

/// Twice the signed area of the triangle `a`, `b`, `c` (positive counter-clockwise), exactly.
#[must_use]
pub fn orient_exact(a: &ExactPoint, b: &ExactPoint, c: &ExactPoint) -> Exact {
    (&b[0] - &a[0]) * (&c[1] - &a[1]) - (&b[1] - &a[1]) * (&c[0] - &a[0])
}

/// A fraction strictly between 0 and 1 as a float for a split: the nearest float strictly between them. (Only the
/// geometry of the split is rounded; the new vertex lies exactly at the fraction.)
#[must_use]
pub fn split_fraction(t: &Exact) -> f64 {
    t.to_f64().value().clamp(0f64.next_up(), 1f64.next_down())
}

/// The corners of a face of the mesh in its frame (see `Curves::coordinates`).
const CORNERS: [[f64; 2]; 3] = [[0., 0.], [1., 0.], [0., 1.]];

/// The face of an input halfedge, as its smallest halfedge.
#[must_use]
pub fn canonical_face(input: &Intrinsic, h: usize) -> usize {
    let (a, b) = (input.next(h), input.prev(h));
    h.min(a).min(b)
}

fn key(a: usize, b: usize) -> (usize, usize) {
    (a.min(b), a.max(b))
}

/// Curves (numbered from 0 in the order they were added) inserted into an intrinsic triangulation of a mesh.
#[derive(Clone, Debug)]
pub struct Curves<M: Tag> {
    mesh: Arc<InputMesh<M>>,
    /// The triangulation (the mesh, split along the curves).
    pub t: Intrinsic,
    // The input face (its smallest halfedge) of every halfedge.
    face_of: Vec<u32>,
    // Where every vertex lies, exactly.
    places: Vec<Place>,
    // The vertices inside every input edge (by its smallest halfedge), by their fraction along it.
    on_edge: HashMap<usize, Vec<(Lazy, usize)>>,
    // The curve of every edge of a curve (by its ends, the smaller first).
    curve_edges: HashMap<(usize, usize), usize>,
    /// The crossings of curves: the curve crossed, the curve crossing it, and the vertex (a curve passing a vertex of
    /// another crosses it there).
    pub intersections: Vec<(usize, usize, usize)>,
    /// Why the last insertion failed.
    pub failure: Option<&'static str>,
    // The vertices of every curve in order.
    chains: Vec<Vec<usize>>,
}

// Where a walk along a chord stops (see `Curves::walk`): at a vertex, or where it crosses the curve edge of a
// halfedge, at a fraction from its root.
enum Station {
    Vertex(usize),
    Curve(usize, Lazy),
}

const OVERLAP: &str = "the curve runs along an edge that is already on a curve (it overlaps one, or retraces itself)";

fn fail<T>(failure: &mut Option<&'static str>, why: &'static str) -> Option<T> {
    *failure = Some(why);
    None
}

impl<M: Tag> Curves<M> {
    /// No curves yet: the triangulation is the mesh itself.
    #[must_use]
    pub fn new(mesh: Arc<InputMesh<M>>) -> Self {
        let t = mesh.triangulation.clone();
        let face_of = (0..t.halfedges()).map(|h| canonical_face(&t, h) as u32).collect();
        let places = (0..t.vertices()).map(Place::Vertex).collect();
        Self { mesh, t, face_of, places, on_edge: HashMap::default(), curve_edges: HashMap::default(), intersections: vec![], failure: None, chains: vec![] }
    }

    /// The mesh the curves are on.
    #[must_use]
    pub fn mesh(&self) -> &InputMesh<M> {
        &self.mesh
    }

    /// The mesh as the input triangulation.
    #[must_use]
    pub fn input(&self) -> &Intrinsic {
        &self.mesh.triangulation
    }

    /// The input face (its smallest halfedge) that the face of halfedge `h` lies in.
    #[must_use]
    pub fn input_face(&self, h: usize) -> usize {
        self.face_of[h] as usize
    }

    /// The face of the mesh that the face of halfedge `h` lies in.
    #[must_use]
    pub fn face(&self, h: usize) -> FaceKey<M> {
        self.mesh.face(self.input_face(h))
    }

    /// The vertices of every curve, in order (closed curves without their first vertex repeated at the end).
    #[must_use]
    pub fn chain(&self, curve: usize) -> &[usize] {
        &self.chains[curve]
    }

    /// The number of curves.
    #[must_use]
    pub fn curves(&self) -> usize {
        self.chains.len()
    }

    /// Whether vertex `v` lies on a curve.
    #[must_use]
    pub fn on_curve(&self, v: usize) -> bool {
        self.t.around(v).into_iter().any(|h| self.curve_edges.contains_key(&key(v, self.t.tip(h))))
    }

    /// The position of a vertex.
    #[must_use]
    pub fn position(&self, v: usize) -> Vector3D {
        let p = self.t.position(v, self.input(), &self.mesh.positions);
        Vector3D::new(p[0], p[1], p[2])
    }

    /// The point of vertex `v` in the frame of input face `face` (its smallest halfedge), whose corners (from the root
    /// of `face`) are (0, 0), (1, 0) and (0, 1).
    #[must_use]
    pub fn coordinates(&self, v: usize, face: usize) -> Option<[f64; 2]> {
        self.lazy_coordinates(v, face).map(|p| p.map(|x| x.approximate()))
    }

    /// The exact point of vertex `v` in the frame of input face `face` (see `coordinates`).
    #[must_use]
    pub fn exact_coordinates(&self, v: usize, face: usize) -> Option<ExactPoint> {
        self.lazy_coordinates(v, face).map(|p| p.map(|x| x.value()))
    }

    // The point of vertex `v` in the frame of input face `face`, lazily exact.
    fn lazy_coordinates(&self, v: usize, face: usize) -> Option<LazyPoint> {
        let input = self.input();
        let sides = [face, input.next(face), input.prev(face)];
        match &self.places[v] {
            &Place::Vertex(u) => (0..3).find(|&k| input.root(sides[k]) == u).map(corner),
            Place::Edge(e, along) => (0..3).find_map(|k| {
                let (p, q) = (corner(k), corner((k + 1) % 3));
                if sides[k] == *e {
                    Some(lerp(&p, &q, along))
                } else if input.twin(sides[k]) == *e {
                    Some(lerp(&q, &p, along))
                } else {
                    None
                }
            }),
            Place::Face(f, p) => (*f == face).then(|| p.clone()),
        }
    }

    // The length of the segment between exact points `p` and `q` in the frame of input face `face`: the square root of its
    // squared length (by the lengths of the sides of the face), from its float bounds where they show it is positive, else
    // exactly; so it is 0 only if they coincide.
    fn exact_length(&self, face: usize, p: &LazyPoint, q: &LazyPoint) -> f64 {
        let input = self.input();
        // The sides from corner 0 to 1, from 1 to 2, and from 2 to 0.
        let [a, b, c] = [face, input.next(face), input.prev(face)].map(|k| Lazy::float(input.length(k)));
        let (aa, cc) = (&a * &a, &c * &c);
        // The dot product of the sides from corner 0 to corners 1 and 2.
        let dot = &(&(&aa + &cc) - &(&b * &b)) / &Lazy::float(2.);
        let (u, v) = (&q[0] - &p[0], &q[1] - &p[1]);
        let squared = &(&(&(&u * &u) * &aa) + &(&(&(&Lazy::float(2.) * &u) * &v) * &dot)) + &(&(&v * &v) * &cc);
        let (lo, hi) = squared.interval();
        if lo > 0. && hi.is_finite() {
            squared.approximate().sqrt()
        } else {
            squared.value().to_f64().value().sqrt()
        }
    }

    // The exact fraction of a vertex on input edge `e` (its smallest halfedge) from its root, if it lies on it.
    fn along_input(&self, v: usize, e: usize) -> Option<Lazy> {
        let input = self.input();
        match &self.places[v] {
            &Place::Vertex(u) if u == input.root(e) => Some(ZERO.clone()),
            &Place::Vertex(u) if u == input.tip(e) => Some(ONE.clone()),
            Place::Edge(x, along) if *x == e => Some(along.clone()),
            _ => None,
        }
    }

    // Split the edge of `h` at `fraction` (strictly between 0 and 1) from its root, exactly, keeping the places, the
    // faces, the vertices on input edges and the curve edges up to date (a curve edge that is split is crossed by curve
    // `crossing`, if given).
    fn split(&mut self, h: usize, fraction: &Lazy, crossing: Option<usize>) -> usize {
        let g = self.t.twin(h);
        let (a, b) = (self.t.root(h), self.t.tip(h));
        // (The new faces with the opposite corner of `h` lie in its face, the others in the face of `g`.)
        let c = self.t.tip(self.t.next(h));
        let (fh, fg) = (self.face_of[h], self.face_of[g]);
        // Where it lies: on the input edge the edge runs along, or inside the input face of the edge.
        let place = match self.t.over_input(h) {
            Ok(e) => {
                let (x, y) = (self.along_input(a, e).expect("on its input edge"), self.along_input(b, e).expect("on its input edge"));
                Place::Edge(e, Lazy::lerp(&x, &y, fraction))
            }
            Err(_) => {
                let face = fh as usize;
                let (p, q) = (self.lazy_coordinates(a, face).expect("in its face"), self.lazy_coordinates(b, face).expect("in its face"));
                Place::Face(face, lerp(&p, &q, fraction))
            }
        };
        let split_curve = self.curve_edges.remove(&key(a, b));
        let m = self.t.split_edge(&self.mesh.triangulation, h, lazy_split_fraction(fraction));
        if let Place::Edge(e, along) = &place {
            let list = self.on_edge.entry(*e).or_default();
            let i = list.partition_point(|(x, _)| x.compare(along) == Ordering::Less);
            list.insert(i, (along.clone(), m));
        }
        self.places.push(place);
        self.face_of.resize(self.t.halfedges(), u32::MAX);
        for k in self.t.around(m) {
            let (x, y) = (self.t.tip(k), self.t.tip(self.t.next(k)));
            let face = if x == c || y == c { fh } else { fg };
            let (n, p) = (self.t.next(k), self.t.prev(k));
            for e in [k, n, p] {
                self.face_of[e] = face;
            }
        }
        // The lengths of its edges from the exact places (the split rounds them from the fraction: on a thin triangle
        // an edge to the opposite corner could round to 0).
        for k in self.t.around(m) {
            let face = self.face_of[k] as usize;
            let (p, q) = (self.lazy_coordinates(m, face).expect("in its face"), self.lazy_coordinates(self.t.tip(k), face).expect("in its face"));
            let length = self.exact_length(face, &p, &q);
            self.t.set_length(k, length);
        }
        if let Some(other) = split_curve {
            self.curve_edges.insert(key(a, m), other);
            self.curve_edges.insert(key(m, b), other);
            let chain = &mut self.chains[other];
            let n = chain.len();
            if let Some(i) = (0..n).find(|&i| key(chain[i], chain[(i + 1) % n]) == key(a, b)) {
                chain.insert(i + 1, m);
            }
            if let Some(this) = crossing {
                self.intersections.push((other, this, m));
            }
        }
        m
    }

    // Curve `id` passes vertex `v`: it crosses the other curves through it there.
    pub fn through(&mut self, id: usize, v: usize) {
        let mut others = self.t.around(v).into_iter().filter_map(|h| self.curve_edges.get(&key(v, self.t.tip(h))).copied()).filter(|&other| other != id).collect::<Vec<_>>();
        others.sort_unstable();
        others.dedup();
        for other in others {
            self.intersections.push((other, id, v));
        }
    }

    /// The vertex at fraction `along` of input edge `e` (its smallest halfedge): an existing one, or a new one.
    pub fn vertex_on_input(&mut self, e: usize, along: f64) -> Option<usize> {
        self.vertex_on_input_exact(e, Lazy::float(along))
    }

    // The vertex at exact fraction `along` of input edge `e` (its smallest halfedge).
    fn vertex_on_input_exact(&mut self, e: usize, along: Lazy) -> Option<usize> {
        let input = self.input();
        let (root, tip) = (input.root(e), input.tip(e));
        let mut points = vec![(ZERO.clone(), root)];
        points.extend(self.on_edge.get(&e).into_iter().flatten().cloned());
        points.push((ONE.clone(), tip));
        // (In order along the edge: the first not before `along` is it, or the one after it.)
        let i = points.partition_point(|(x, _)| x.compare(&along) == Ordering::Less);
        if points.get(i).is_some_and(|(x, _)| x.compare(&along) == Ordering::Equal) {
            return Some(points[i].1);
        }
        let ((x, p), (y, q)) = (points[i - 1].clone(), points[i].clone());
        // (The piece of the input edge between them.)
        let h = self.t.around(p).into_iter().find(|&h| self.t.tip(h) == q && self.t.over_input(h) == Ok(e));
        let Some(h) = h else {
            return fail(&mut self.failure, "no piece of the input edge");
        };
        Some(self.split(h, &(&(&along - &x) / &(&y - &x)), None))
    }

    /// The vertex at `offset` from the root of an edge of the mesh (an existing one, or a new one).
    pub fn vertex_on_edge(&mut self, edge: EdgeKey<M>, offset: f64) -> Option<usize> {
        let h = self.mesh.edge_index.get(&edge)?;
        let e = self.input().edge(h);
        let offset = Lazy::float(offset);
        self.vertex_on_input_exact(e, if h == e { offset } else { &*ONE - &offset })
    }

    /// The input face (its smallest halfedge) of a face of the mesh, and a point in it (by its weights for the
    /// vertices of the face, in the order of `Mesh::vertices`) in the frame of `coordinates`.
    #[must_use]
    pub fn face_point(&self, mesh: &Mesh<M>, face: FaceKey<M>, weights: [f64; 3]) -> Option<(usize, [f64; 2])> {
        let input = self.input();
        let h = self.mesh.edge_index.get(&mesh.edges(face).next()?)?;
        let canonical = canonical_face(input, h);
        let corners = [canonical, input.next(canonical), input.prev(canonical)].map(|k| input.root(k));
        let mut point = [0., 0.];
        for (vert, w) in mesh.vertices(face).zip(weights) {
            let u = self.mesh.vert_index.get(&vert)?;
            let k = corners.iter().position(|&c| c == u)?;
            point[0] += w * CORNERS[k][0];
            point[1] += w * CORNERS[k][1];
        }
        Some((canonical, point))
    }

    /// The vertex at point `p` (in the frame of input face `face`): an existing one, a new one on an input edge, or a
    /// new one inside the face (by two splits: of the side of its triangle opposite a corner, on the line from that
    /// corner through `p`, then of the new edge from the corner, at `p`).
    pub fn vertex_at(&mut self, face: usize, p: [f64; 2]) -> Option<usize> {
        self.vertex_at_lazy(face, &p.map(Lazy::float))
    }

    /// The vertex at exact point `p` (see `vertex_at`).
    pub fn vertex_at_exact(&mut self, face: usize, p: &ExactPoint) -> Option<usize> {
        self.vertex_at_lazy(face, &p.clone().map(Lazy::exact))
    }

    // The vertex at a lazily exact point (see `vertex_at`).
    fn vertex_at_lazy(&mut self, face: usize, p: &LazyPoint) -> Option<usize> {
        let input = self.input();
        let sides = [face, input.next(face), input.prev(face)];
        // On a side of the input face: on the input edge (at its fraction along the side).
        if let Some(k) = (0..3).find(|&k| Lazy::orient(&corner(k), &corner((k + 1) % 3), p).is_zero()) {
            let along = match k {
                0 => p[0].clone(),
                1 => p[1].clone(),
                _ => &*ONE - &p[1],
            };
            let side = sides[k];
            let e = input.edge(side);
            return self.vertex_on_input_exact(e, if side == e { along } else { &*ONE - &along });
        }
        // The triangle of the face that contains it, with the signed areas of `p` with its sides (opposite each corner).
        let t = &self.t;
        let mut found = None;
        for h in self.triangles_in(face) {
            let halfedges = [h, t.next(h), t.prev(h)];
            let c = halfedges.map(|k| self.lazy_coordinates(t.root(k), face));
            let [Some(a), Some(b), Some(c)] = c else {
                continue;
            };
            let areas = [Lazy::orient(p, &b, &c), Lazy::orient(&a, p, &c), Lazy::orient(&a, &b, p)];
            if areas.iter().all(|x| !x.is_negative()) {
                found = Some((halfedges, areas));
                break;
            }
        }
        let (halfedges, w) = found?;
        // At a corner (on two sides), or on a side (opposite corner `k`, from corner `k + 1`), of the triangle.
        match (0..3).filter(|&k| w[k].is_zero()).collect::<Vec<_>>()[..] {
            [_, _] => return Some(self.t.root(halfedges[(0..3).find(|&k| !w[k].is_zero())?])),
            [k] => {
                let (from, to) = (&w[(k + 1) % 3], &w[(k + 2) % 3]);
                return Some(self.split(halfedges[(k + 1) % 3], &(to / &(from + to)), None));
            }
            _ => {}
        }
        // Inside: from the first corner through `p` to its opposite side, then from the corner to `p`.
        let corner_vertex = self.t.root(halfedges[0]);
        let m = self.split(halfedges[1], &(&w[2] / &(&w[1] + &w[2])), None);
        let g = self.t.halfedge(corner_vertex, m)?;
        let total = &(&w[0] + &w[1]) + &w[2];
        Some(self.split(g, &(&(&w[1] + &w[2]) / &total), None))
    }

    // The triangles in input face `face` (its smallest halfedge), each by a halfedge: those connected to the one of the
    // face's own halfedge (which keeps lying in it) across edges inside the face.
    fn triangles_in(&self, face: usize) -> Vec<usize> {
        let t = &self.t;
        let mut seen = HashSet::default();
        let mut stack = vec![face];
        let mut triangles = vec![];
        while let Some(h) = stack.pop() {
            let halfedges = [h, t.next(h), t.prev(h)];
            if !seen.insert(halfedges.into_iter().min().expect("three")) {
                continue;
            }
            triangles.push(h);
            for k in halfedges {
                if t.over_input(k).is_err() {
                    stack.push(t.twin(k));
                }
            }
        }
        triangles
    }

    /// A new curve, starting at vertex `v`: its number.
    pub fn start(&mut self, v: usize) -> usize {
        let id = self.chains.len();
        self.chains.push(vec![v]);
        self.through(id, v);
        id
    }

    /// Close curve `id` (when it ends where it began).
    pub fn close(&mut self, id: usize) {
        let chain = &mut self.chains[id];
        if chain.len() > 1 && chain.last() == chain.first() {
            chain.pop();
        }
    }

    /// Insert the chord of curve `id` in input face `face` (its smallest halfedge) from vertex `from` to vertex `to`
    /// (both in the face): a straight line in the frame of the face. Along a side of the face, it is the pieces of that
    /// input edge between them. Else it is made of edges: it is split where it crosses curves (a vertex of both), and the
    /// other edges it crosses (found by the sides of the chord their ends lie on, exactly; see `walk`) are flipped away
    /// (see `flip_until_edge`), so it adds no other vertices. When it reaches a vertex on it, it passes through that
    /// vertex and goes on from there. Curves cross at vertices, but do not overlap: it fails where it would run along an
    /// edge that is already on a curve (another one, or itself retraced).
    pub fn chord(&mut self, id: usize, face: usize, from: usize, to: usize) -> Option<()> {
        self.chord_on(id, face, from, to, None)
    }

    // The chord from `from` to `to` (see `chord`), on the line through `line` if given (the line of the whole chord,
    // when `from` is a point on it).
    fn chord_on(&mut self, id: usize, face: usize, from: usize, to: usize, line: Option<(LazyPoint, LazyPoint)>) -> Option<()> {
        if from == to {
            return Some(());
        }
        if let Some(along) = self.along_side(face, from, to) {
            if along.windows(2).any(|w| self.curve_edges.contains_key(&key(w[0], w[1]))) {
                return fail(&mut self.failure, OVERLAP);
            }
            for w in along.into_iter().skip(1) {
                let v = *self.chains[id].last()?;
                if w != to {
                    self.through(id, w);
                }
                self.curve_edges.insert(key(v, w), id);
                self.chains[id].push(w);
            }
            return Some(());
        }
        if self.t.halfedge(from, to).is_some_and(|h| self.face_of[h] as usize == face) {
            if self.curve_edges.contains_key(&key(from, to)) {
                return fail(&mut self.failure, OVERLAP);
            }
            self.curve_edges.insert(key(from, to), id);
            self.chains[id].push(to);
            return Some(());
        }
        // (Every vertex the chord is made of lies on the line through its ends, exactly.)
        let (p, q) = match line {
            Some(line) => line,
            None => (self.lazy_coordinates(from, face)?, self.lazy_coordinates(to, face)?),
        };
        // From `from` to the next point of the chord: where it crosses a curve (split there: a crossing of both), a
        // vertex on it, or its end. The other edges it crosses on the way are flipped away, so that it is an edge.
        let (station, crossed) = match self.walk(face, &p, &q, from, to) {
            Ok(found) => found,
            Err(why) => return fail(&mut self.failure, why),
        };
        let (w, passed) = match station {
            Station::Vertex(w) => (w, true),
            Station::Curve(g, fraction) => (self.split(g, &fraction, Some(id)), false),
        };
        if let Err(why) = self.flip_until_edge(face, &p, &q, from, w, crossed) {
            return fail(&mut self.failure, why);
        }
        if self.curve_edges.contains_key(&key(from, w)) {
            return fail(&mut self.failure, OVERLAP);
        }
        self.curve_edges.insert(key(from, w), id);
        self.chains[id].push(w);
        if w == to {
            return Some(());
        }
        // (A vertex on the chord: it crosses the curves through it there; a split records its crossing itself.)
        if passed {
            self.through(id, w);
        }
        self.chord_on(id, face, w, to, Some((p, q)))
    }

    // Along the chord through `p` and `q` (in the frame of input face `face`) from its vertex `s` towards its end `to`:
    // the first point where it meets a curve edge (crossing it), a vertex (on the chord), or `to`; with the other
    // edges it crosses before that, in order (each by a halfedge). A vertex on the chord counts as left of it, so in
    // every triangle it enters, exactly one of the two other sides has its ends on different sides, and that is the side
    // it leaves through.
    fn walk(&self, face: usize, p: &LazyPoint, q: &LazyPoint, s: usize, to: usize) -> Result<(Station, Vec<usize>), &'static str> {
        const OUTSIDE: &str = "a vertex of the chord's face is not in it";
        let level = |v: usize| self.lazy_coordinates(v, face).map(|c| Lazy::orient(p, q, &c)).ok_or(OUTSIDE);
        let left = |v: usize| level(v).map(|l| !l.is_negative());
        let t = &self.t;
        // First: the side opposite `s` in the triangle around it that the chord enters.
        let mut first = None;
        for h in t.around(s).into_iter().filter(|&h| self.face_of[h] as usize == face) {
            if !left(t.tip(h))? && left(t.tip(t.next(h)))? {
                first = Some(h);
                break;
            }
        }
        let first = first.ok_or("the chord does not leave its start")?;
        let mut g = t.next(first);
        let mut crossed = vec![];
        loop {
            if t.over_input(g).is_ok() {
                return Err("the chord reaches a side before its end");
            }
            let (right, left_end) = (level(t.root(g))?, level(t.tip(g))?);
            if left_end.is_zero() {
                return Ok((Station::Vertex(t.tip(g)), crossed));
            }
            if self.curve_edges.contains_key(&key(t.root(g), t.tip(g))) {
                return Ok((Station::Curve(g, Lazy::ratio(&right, &left_end)), crossed));
            }
            crossed.push(g);
            let e = t.twin(g);
            let o = t.tip(t.next(e));
            if o == to {
                return Ok((Station::Vertex(to), crossed));
            }
            // (`e` runs from the left end to the right one: the chord leaves through the side whose ends differ.)
            g = if left(o)? { t.next(e) } else { t.prev(e) };
            if crossed.len() > t.halfedges() {
                return Err("the chord does not reach its end");
            }
        }
    }

    // Make the segment from `s` to `w` of the chord through `p` and `q` (in input face `face`) an edge, by flipping the
    // edges it crosses (`crossed`: on no curve, inside the face), as Sloan (1993) does: an edge whose two triangles form
    // a convex quadrilateral is flipped, and its new edge is crossed again if its ends lie on both sides of the chord;
    // an edge in a quadrilateral that is not convex waits until its neighbors are flipped. The new edges lie in the
    // face, between the same input edges, so only their lengths change.
    fn flip_until_edge(&mut self, face: usize, p: &LazyPoint, q: &LazyPoint, s: usize, w: usize, crossed: Vec<usize>) -> Result<(), &'static str> {
        const OUTSIDE: &str = "a vertex of the chord's face is not in it";
        let mut queue: std::collections::VecDeque<usize> = crossed.into();
        let mut budget = 100 * (queue.len() + 1).pow(2);
        while let Some(h) = queue.pop_front() {
            budget -= 1;
            if budget == 0 {
                return Err("the edges across a chord cannot be flipped away");
            }
            let t = &self.t;
            let g = t.twin(h);
            let (a, b, c, d) = (t.root(h), t.tip(h), t.tip(t.next(h)), t.tip(t.next(g)));
            let [pa, pb, pc, pd] = [a, b, c, d].map(|v| self.lazy_coordinates(v, face));
            let (Some(pa), Some(pb), Some(pc), Some(pd)) = (pa, pb, pc, pd) else {
                return Err(OUTSIDE);
            };
            // (Convex: `a` and `b` lie strictly on both sides of the other diagonal.)
            let convex = Lazy::orient(&pc, &pd, &pa).signum().reverse() == Lazy::orient(&pc, &pd, &pb).signum() && !Lazy::orient(&pc, &pd, &pa).is_zero();
            if !convex {
                queue.push_back(h);
                continue;
            }
            // (The halfedge `h` is kept, from `c` to `d`.)
            self.t.flip(h);
            let length = self.exact_length(face, &pc, &pd);
            self.t.set_length(h, length);
            let ends = [s, w];
            let (side_c, side_d) = (Lazy::orient(p, q, &pc).signum(), Lazy::orient(p, q, &pd).signum());
            if !ends.contains(&c) && !ends.contains(&d) && side_c != Ordering::Equal && side_c.reverse() == side_d {
                queue.push_back(h);
            }
        }
        self.t.halfedge(s, w).map(|_| ()).ok_or("the chord is not an edge after the flips")
    }

    // The vertices from `from` to `to` along an input edge that is a side of input face `face` and has both on it, in
    // order; `None` if there is none.
    fn along_side(&self, face: usize, from: usize, to: usize) -> Option<Vec<usize>> {
        let input = self.input();
        let sides = [face, input.next(face), input.prev(face)].map(|h| input.edge(h));
        let e = sides.into_iter().find(|&e| self.along_input(from, e).is_some() && self.along_input(to, e).is_some())?;
        let mut points = vec![(ZERO.clone(), input.root(e))];
        points.extend(self.on_edge.get(&e).into_iter().flatten().cloned());
        points.push((ONE.clone(), input.tip(e)));
        let (i, j) = (points.iter().position(|(_, v)| *v == from)?, points.iter().position(|(_, v)| *v == to)?);
        let vertices = points.into_iter().map(|(_, v)| v).collect::<Vec<_>>();
        Some(if i <= j { vertices[i..=j].to_vec() } else { vertices[j..=i].iter().rev().copied().collect() })
    }

    /// Insert polylines on the mesh as open curves: every polyline as its points (consecutive points lie in a common
    /// face of the mesh, e.g. from `trace_path`), joined by chords. Their numbers, in order; `None` if one cannot be
    /// inserted (e.g., if it overlaps a curve, see `chord`).
    pub fn insert_polylines(&mut self, polylines: &[Vec<Location>]) -> Option<Vec<usize>> {
        let mut ids = vec![];
        for points in polylines {
            let mut from = self.vertex_of(*points.first()?)?;
            let id = self.start(from);
            for (k, pair) in points.windows(2).enumerate() {
                let to = self.vertex_of(pair[1])?;
                if k + 2 < points.len() {
                    self.through(id, to);
                }
                self.chord(id, self.common_face(pair[0], pair[1])?, from, to)?;
                from = to;
            }
            ids.push(id);
        }
        Some(ids)
    }

    /// The vertex at a point of the mesh: an existing one, or a new one.
    pub fn vertex_of(&mut self, location: Location) -> Option<usize> {
        match location {
            Location::Vertex(u) => Some(u),
            Location::Edge(e, along) => self.vertex_on_input(e, along),
            Location::Face(f, weights) => {
                // (Its exact point in the frame of the face, from its weights for the corners, divided by their exact sum:
                // weights that sum to 1 as floats need not do so exactly, and a point on a side must lie on it.)
                let input = self.input();
                let face = canonical_face(input, f);
                let corners = [face, input.next(face), input.prev(face)].map(|k| input.root(k));
                let (mut p, mut total) = ([ZERO.clone(), ZERO.clone()], ZERO.clone());
                for (k, w) in [f, input.next(f), input.prev(f)].into_iter().zip(weights) {
                    let c = corner(corners.iter().position(|&u| u == input.root(k))?);
                    let w = Lazy::float(w);
                    p = [&p[0] + &(&w * &c[0]), &p[1] + &(&w * &c[1])];
                    total = &total + &w;
                }
                if !total.is_positive() {
                    return fail(&mut self.failure, "the weights of a point do not sum to a positive number");
                }
                self.vertex_at_lazy(face, &p.map(|x| &x / &total))
            }
        }
    }

    // An input face (its smallest halfedge) that contains both points.
    fn common_face(&self, a: Location, b: Location) -> Option<usize> {
        let input = self.input();
        let faces = |l: Location| -> Vec<usize> {
            let halfedges = match l {
                Location::Vertex(u) => input.around(u),
                Location::Edge(e, _) => vec![e, input.twin(e)],
                Location::Face(f, _) => vec![f],
            };
            halfedges.into_iter().map(|h| canonical_face(input, h)).collect()
        };
        let of_b = faces(b);
        faces(a).into_iter().find(|f| of_b.contains(f))
    }

    /// The regions between the curves: of every halfedge (the faces connected across edges that are not on curves),
    /// numbered from 0 in the order of their first halfedge, and their number.
    #[must_use]
    pub fn regions(&self) -> (Vec<u32>, usize) {
        let t = &self.t;
        let n = t.halfedges();
        let mut parent: Vec<u32> = (0..n as u32).collect();
        fn find(parent: &mut [u32], mut x: u32) -> u32 {
            while parent[x as usize] != x {
                parent[x as usize] = parent[parent[x as usize] as usize];
                x = parent[x as usize];
            }
            x
        }
        for h in 0..n {
            let g = t.twin(h);
            let across = h < g && !self.curve_edges.contains_key(&key(t.root(h), t.tip(h)));
            for k in [Some(t.next(h)), across.then_some(g)].into_iter().flatten() {
                let (x, y) = (find(&mut parent, h as u32), find(&mut parent, k as u32));
                if x != y {
                    parent[x as usize] = y;
                }
            }
        }
        let mut label = vec![u32::MAX; n];
        let mut region = vec![0; n];
        let mut count = 0;
        for (h, region) in region.iter_mut().enumerate() {
            let root = find(&mut parent, h as u32) as usize;
            if label[root] == u32::MAX {
                label[root] = count;
                count += 1;
            }
            *region = label[root];
        }
        (region, count as usize)
    }

    /// The halfedge (with the face of the mesh's halfedge `edge` on its left) of the piece of `edge` that contains the
    /// point at `along` (from root to tip).
    #[must_use]
    pub fn piece_of_edge(&self, edge: EdgeKey<M>, along: f64) -> Option<usize> {
        let h = self.mesh.edge_index.get(&edge)?;
        let input = self.input();
        let e = input.edge(h);
        let along = Lazy::float(along);
        let x = if h == e { along } else { &*ONE - &along };
        let mut points = vec![(ZERO.clone(), input.root(e))];
        points.extend(self.on_edge.get(&e).into_iter().flatten().cloned());
        points.push((ONE.clone(), input.tip(e)));
        let i = points.partition_point(|(y, _)| y.compare(&x) == Ordering::Less).clamp(1, points.len() - 1);
        let (p, q) = (points[i - 1].1, points[i].1);
        let face = canonical_face(input, h);
        [self.t.halfedge(p, q), self.t.halfedge(q, p)].into_iter().flatten().find(|&g| self.face_of[g] as usize == face && self.t.over_input(g) == Ok(e))
    }
}
