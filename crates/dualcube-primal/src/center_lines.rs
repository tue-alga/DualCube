//! Center lines of a layout on its exact intrinsic triangulation (see `straighten::Exact`). The polycube map
//! (`Layout::intrinsic_polycube_map`) takes every patch onto its unit square without folds, and every path has a
//! vertex at its middle that goes onto the middle of its polycube edge, the same vertex for both patches of the path.
//! A line through a chain of patches runs, in each, straight (in the square) from the middle of its entry side to the
//! middle of its exit side. It is inserted into the triangulation by splitting the edges it crosses, in order, so
//! consecutive points are joined by the splits themselves, and it closes at the vertex it started from.
//!
//! Exact: every vertex has exact (rational) coordinates in the unit squares of its patches (those of the map, as the
//! numbers they are, and of every split, exactly where it lies on its edge). The edges a line crosses are found by the
//! sides of the line the vertices lie on, exactly; a vertex on the line counts as left of it, so in every triangle it
//! enters, exactly one of the two other sides has its ends on different sides of the line, and that is the side it
//! leaves through; when it reaches a vertex on it, it passes through that vertex. Where it crosses an edge is an exact
//! fraction, and the lengths of the new edges of a split come from it exactly (by Stewart's theorem, from the lengths of
//! the triangles), so they are 0 only where two vertices coincide. As the map has no folds, this walk goes from the
//! middle of the entry side to the middle of the exit side. The chains are then traced exactly over the base mesh (its
//! edges crossed, in order).

use crate::intrinsic_map::{intrinsic_map, path_index, side};
use crate::inverse_map::Square;
use crate::layout::Layout;
use crate::straighten::Exact;
use dualcube_dual::prelude::*;
use mehsh::intrinsic::rational::{Exact as Rational, ExactPoint, One, Signed, Zero, exact as rational, lerp_exact, orient_exact, split_fraction};
use mehsh::intrinsic::{Intrinsic, Location, trace_over_input};

/// A step of a center line: through `patch`, from the middle of its side `entry` to the middle of its side `exit`
/// (opposite sides). The steps of a line follow each other around a loop.
pub type CenterStep = (FaceKey<POLYCUBE>, EdgeKey<POLYCUBE>, EdgeKey<POLYCUBE>);

/// The center lines of a layout (see `Layout::center_lines`).
pub struct CenterLines {
    /// Per line, its points on the base mesh, in order (cyclic): where it crosses base edges, and where it bends.
    pub points: Vec<Vec<CurvePoint>>,
    /// Per patch, the base face of the point where its two lines cross.
    pub centers: HashMap<FaceKey<POLYCUBE>, FaceID>,
}

// The triangulation while the lines are inserted, with the patch of every face and the coordinates of the vertices in
// the unit squares of their patches.
struct Lines<'a> {
    exact: &'a Exact,
    base: &'a Mesh<INPUT>,
    t: Intrinsic,
    // The patch of the face of every halfedge.
    patch: Vec<Option<FaceKey<POLYCUBE>>>,
    // The exact coordinates of every vertex in the unit square of each of its patches (a vertex on a path is in several).
    coordinates: Vec<Vec<(FaceKey<POLYCUBE>, ExactPoint)>>,
    // The vertices of every line inserted so far, and their edges (by their ends, the smaller first).
    chains: Vec<Vec<usize>>,
    chain_edges: HashSet<(usize, usize)>,
    centers: HashMap<FaceKey<POLYCUBE>, FaceID>,
}

impl Lines<'_> {
    fn coordinates(&self, patch: FaceKey<POLYCUBE>, v: usize) -> Option<&ExactPoint> {
        self.coordinates.get(v)?.iter().find(|(q, _)| *q == patch).map(|(_, p)| p)
    }

    // Split the edge of `h` (inside `patch`) at exact `fraction` of its length from its root (strictly between 0 and
    // 1): the new vertex. Its faces stay in the patch, it gets the exact coordinates of where it lies along the edge, its
    // edges the lengths from the fraction, and a line along the edge runs through it (then it is where the two lines of
    // the patch cross).
    fn split(&mut self, patch: FaceKey<POLYCUBE>, h: usize, fraction: &Rational) -> Option<usize> {
        let t = &self.t;
        let g = t.twin(h);
        let (a, b, c, d) = (t.root(h), t.tip(h), t.tip(t.next(h)), t.tip(t.next(g)));
        // The lengths of the edge and from its ends to c and d, and their squares, exactly (as the numbers they are).
        let lengths = [h, t.prev(h), t.next(h), t.next(g), t.prev(g)].map(|h| rational(t.length(h)));
        let [ab, ac, bc, ad, bd] = lengths.clone().map(|l| &l * &l);
        let p = lerp_exact(self.coordinates(patch, a)?, self.coordinates(patch, b)?, fraction);
        let m = self.t.split_edge(&self.exact.intrinsic.triangulation, h, split_fraction(fraction));
        // The lengths of its edges, exactly from the fraction (Stewart's theorem: |mx|^2 = (1 - f) |ax|^2 + f |bx|^2 -
        // f (1 - f) |ab|^2 for m = a + f (b - a)), then rounded once. (The lengths of a nearly flat triangle can break the
        // triangle inequality by their rounding; then the distance is at least what the triangle inequality gives:
        // | |ax| - |am| | and | |bx| - |bm| |.)
        let rest = Rational::one() - fraction;
        let across = &(fraction * &rest) * &ab;
        let (am, bm) = (fraction * &lengths[0], &rest * &lengths[0]);
        let at_least = |ax: &Rational, bx: &Rational| {
            let (p, q) = ((ax - &am).abs(), (bx - &bm).abs());
            let low = if p > q { p } else { q };
            &low * &low
        };
        let ends = [(a, &(fraction * fraction) * &ab), (b, &(&rest * &rest) * &ab), (c, (&rest * &ac + fraction * &bc - &across).max(at_least(&lengths[1], &lengths[2]))), (d, (&rest * &ad + fraction * &bd - &across).max(at_least(&lengths[3], &lengths[4])))];
        for (x, squared) in ends {
            if !squared.is_positive() {
                return why("a split coincides with a vertex");
            }
            let k = self.t.halfedge(m, x)?;
            self.t.set_length(k, squared.to_f64().value().sqrt());
        }
        self.patch.resize(self.t.halfedges(), Some(patch));
        self.coordinates.resize(self.t.vertices(), vec![]);
        self.coordinates[m] = vec![(patch, p)];
        if self.chain_edges.remove(&(a.min(b), a.max(b))) {
            self.chain_edges.extend([(a.min(m), a.max(m)), (b.min(m), b.max(m))]);
            let joins = |(&x, &y): (&usize, &usize)| (x, y) == (a, b) || (x, y) == (b, a);
            let chain = self.chains.iter_mut().find(|chain| chain.iter().circular_tuple_windows().any(joins))?;
            let i = chain.iter().circular_tuple_windows().position(joins)?;
            chain.insert(i + 1, m);
            let Location::Face(f, _) = self.t.location(m) else {
                return why("the center of a patch is not inside a base face");
            };
            self.centers.insert(patch, self.base.face(self.exact.intrinsic.edges[f]));
        }
        Some(m)
    }
}

impl Layout {
    /// The center lines of the given chains of patch steps (see `CenterStep`) on the exact state of the layout: every
    /// line runs from the middle of the entry side of each patch to the middle of its exit side (straight in the unit
    /// square of the patch), inserted into the triangulation as a chain of its edges, then traced over the base mesh.
    /// `None` if the layout has no exact state or no polycube map.
    #[must_use]
    pub fn center_lines(&self, steps: &[Vec<CenterStep>]) -> Option<CenterLines> {
        let polycube_edges = self.polycube_edges();
        let exact = self.current_exact(&polycube_edges).ok()?;
        let polycube = self.resized_polycube();
        let structure = &self.polycube_ref.structure;
        let map = intrinsic_map(&exact, &polycube_edges, structure, &polycube).ok()?;
        let t = map.triangulation;
        // The coordinates of every vertex in the unit squares of its patches.
        let squares: HashMap<FaceKey<POLYCUBE>, Square> = structure.face_ids().into_iter().map(|face| Some((face, Square::new(&polycube, face)?))).collect::<Option<_>>()?;
        let mut coordinates: Vec<Vec<(FaceKey<POLYCUBE>, ExactPoint)>> = vec![vec![]; t.vertices()];
        for h in 0..t.halfedges() {
            let patch = map.patch[h]?;
            let v = t.root(h);
            if !coordinates[v].iter().any(|(q, _)| *q == patch) {
                let p = squares[&patch].coordinates(map.image[v]);
                if !p.iter().all(|x| x.is_finite()) {
                    return why("a vertex is mapped to no point");
                }
                coordinates[v].push((patch, p.map(rational)));
            }
        }
        // The vertices of the sides of every patch, exactly: by their exact arc length along each half of the side, from
        // its corner to its middle and on to the next corner (as the map places them, without rounding, so distinct
        // vertices of a side never share a point).
        let index = path_index(&polycube_edges);
        let middles: HashSet<usize> = map.midpoints.iter().copied().collect();
        let corner = |k: usize| [[0, 0], [1, 0], [1, 1], [0, 1]][k % 4].map(Rational::from);
        let half = Rational::one() / Rational::from(2);
        for face in structure.face_ids() {
            for (k, edge) in structure.edges(face).enumerate() {
                let side = side(&t, &map.paths, &index, structure, edge);
                let split = side.iter().position(|&h| middles.contains(&t.tip(h)))?;
                let (from, to) = (corner(k), corner(k + 1));
                let middle = lerp_exact(&from, &to, &half);
                for (part, a, b) in [(&side[..=split], &from, &middle), (&side[split + 1..], &middle, &to)] {
                    let total = part.iter().map(|&h| rational(t.length(h))).fold(Rational::zero(), |sum, l| sum + l);
                    let mut along = Rational::zero();
                    let mut points = vec![(t.root(part[0]), a.clone())];
                    for (i, &h) in part.iter().enumerate() {
                        along += rational(t.length(h));
                        points.push((t.tip(h), if i + 1 == part.len() { b.clone() } else { lerp_exact(a, b, &(&along / &total)) }));
                    }
                    for (v, p) in points {
                        let entry = coordinates[v].iter_mut().find(|(q, _)| *q == face)?;
                        entry.1 = p;
                    }
                }
            }
        }
        // The vertex at the middle of a side.
        let middle = |side: EdgeKey<POLYCUBE>| index.get(&side).or_else(|| index.get(&structure.twin(side))).map(|&p| map.midpoints[p]);
        let mut lines = Lines { exact: &exact, base: &self.dual_ref.mesh_ref, t, patch: map.patch, coordinates, chains: vec![], chain_edges: HashSet::default(), centers: HashMap::default() };
        for line in steps {
            let ends = line.iter().map(|&(patch, entry, exit)| Some((patch, middle(entry)?, middle(exit)?))).collect::<Option<Vec<_>>>()?;
            insert_line(&mut lines, &ends)?;
        }
        let points = lines.chains.iter().map(|chain| base_points(&self.dual_ref.mesh_ref, &exact, &lines.t, chain)).collect::<Option<_>>()?;
        Some(CenterLines { points, centers: lines.centers })
    }
}

// Why a line cannot be inserted (logged), as `None`. (With a map without folds, none of these happen.)
fn why<T>(reason: &str) -> Option<T> {
    warn!("center_lines: {reason}");
    None
}

// Insert one line as a chain of edges: per patch, from the vertex at the middle of its entry side to the one at the
// middle of its exit side (the entry of the next patch; the exit of the last is the entry of the first).
fn insert_line(lines: &mut Lines<'_>, steps: &[(FaceKey<POLYCUBE>, usize, usize)]) -> Option<()> {
    lines.chains.push(vec![]);
    let chain = lines.chains.len() - 1;
    for &(patch, start, to) in steps {
        // (From `start`, or from the last vertex the line passed through, to `to`.)
        let mut from = start;
        lines.chains[chain].push(from);
        while from != to {
            let t = &lines.t;
            let (a, b) = (lines.coordinates(patch, from)?.clone(), lines.coordinates(patch, to)?.clone());
            // How far left of the line a vertex lies, exactly; on the line counts as left.
            let level = |v: usize| lines.coordinates(patch, v).map(|p| orient_exact(&a, &b, p));
            let left = |v: usize| level(v).map(|l| !l.is_negative());
            let in_patch = |h: usize| lines.patch[h] == Some(patch);
            // The edges the line crosses, in order, each by its halfedge (in the face the line leaves) from its end right
            // of the line to its end left of it, with where (as an exact fraction from its root), up to `to` or to a
            // vertex on it, which it passes through. First: the side opposite `from` in the face around it that the line
            // enters.
            let mut crossed = vec![];
            let mut passed = to;
            let first = t.around(from).into_iter().filter(|&h| in_patch(h)).find(|&h| left(t.tip(h)) == Some(false) && left(t.tip(t.next(h))) == Some(true));
            let mut g = t.next(first.or_else(|| why("the line does not enter its patch"))?);
            loop {
                let (right, left_end) = (level(t.root(g))?, level(t.tip(g))?);
                if left_end.is_zero() {
                    passed = t.tip(g);
                    break;
                }
                let fraction = &right / (&right - &left_end);
                crossed.push((g, fraction));
                let e = t.twin(g);
                if !in_patch(e) {
                    return why("the line leaves its patch");
                }
                let o = t.tip(t.next(e));
                if o == to {
                    break;
                }
                // (`e` runs from the left end to the right one: the line leaves through the side whose ends differ.)
                g = if left(o)? { t.next(e) } else { t.prev(e) };
                if crossed.len() > t.halfedges() {
                    return why("the line does not reach the end of its patch");
                }
            }
            // Insert them in order: every split joins its vertex to the one before (the opposite corner of its face).
            for (g, fraction) in crossed {
                let m = lines.split(patch, g, &fraction)?;
                lines.chains[chain].push(m);
            }
            if passed != to {
                lines.chains[chain].push(passed);
            }
            from = passed;
        }
    }
    // Every two consecutive vertices are neighbors.
    let vertices = &lines.chains[chain];
    let n = vertices.len();
    for k in 0..n {
        let (a, b) = (vertices[k], vertices[(k + 1) % n]);
        lines.chain_edges.insert((a.min(b), a.max(b)));
    }
    (n >= 3 && (0..n).all(|k| lines.t.halfedge(vertices[k], vertices[(k + 1) % n]).is_some())).then_some(()).or_else(|| why("consecutive points are not neighbors"))
}

// The points of a closed chain of edges on the base mesh, in order: every vertex of the chain (on a base edge, at a
// base vertex the line passes through, or inside a base face, where the line bends), then where the edge after it
// crosses base edges (traced exactly).
fn base_points(base: &Mesh<INPUT>, exact: &Exact, t: &Intrinsic, chain: &[usize]) -> Option<Vec<CurvePoint>> {
    let input = &exact.intrinsic.triangulation;
    let edge_of = |h: usize| exact.intrinsic.edges[h];
    let n = chain.len();
    let mut points = vec![];
    for k in 0..n {
        points.push(match t.location(chain[k]) {
            Location::Edge(e, along) => edge_point(base, edge_of(e), along),
            Location::Face(f, weights) => {
                let face = base.face(edge_of(f));
                let corners = [f, input.next(f), input.prev(f)].map(|h| base.root(edge_of(h)));
                let weight = |v: VertID| corners.iter().position(|&c| c == v).map(|i| weights[i]);
                let [_, u, v] = base.vertices(face).map(weight).collect::<Option<Vec<_>>>()?.try_into().ok()?;
                // (A bend exactly on a side of its face (a zero weight) is moved strictly inside, so the chords to its
                // neighbours do not run along that side, where another line may already be.)
                const INSIDE: f64 = 1e-9;
                let (mut u, mut v) = (u.max(INSIDE), v.max(INSIDE));
                if u + v > 1. - INSIDE {
                    let scale = (1. - INSIDE) / (u + v);
                    u *= scale;
                    v *= scale;
                }
                CurvePoint::Face { face, uv: [u, v] }
            }
            // (The line passes through the base vertex.)
            Location::Vertex(v) => CurvePoint::Vertex { vert: exact.intrinsic.verts[v] },
        });
        let h = t.halfedge(chain[k], chain[(k + 1) % n])?;
        let traced = trace_over_input(input, t, h).or_else(|| why("an edge cannot be traced"))?;
        // (Along a base edge, it crosses none: see `segment_face`.)
        points.extend(traced.crossings.iter().map(|&(e, along)| edge_point(base, edge_of(e), along)));
    }
    Some(points)
}
