//! The arrangement of a collection of loops on the input mesh.
//!
//! The loops are straight segments between their points, which may bend inside triangles and revisit them. The
//! arrangement gives their crossings, and connected regions from face cells glued across mesh edges.
//!
//! All geometry inside a face is computed in a (orientation preserving) affine frame, in which the
//! corners of the face are (0, 0), (1, 0), and (0, 1).

use crate::loops::{Loop, LoopID};
use crate::prelude::PropertyViolationError;
use crate::prelude::*;
use petgraph::unionfind::UnionFind;
use slotmap::SlotMap;

pub(crate) type Point2 = [f64; 2];

/// The connected components (loop regions) of the cells of an arrangement.
#[derive(Clone, Debug)]
#[doc(hidden)]
pub struct Components {
    /// The component of every (global) cell.
    pub cells: Vec<usize>,
    pub count: usize,
    /// The component of every mesh vertex.
    pub vertices: HashMap<VertID, usize>,
}

const EPS: f64 = 1e-14;

pub(crate) use geom::{TRIANGLE_CORNERS as CORNERS, lerp2 as lerp, orient2 as orient, triangle_side_point as point_on_side};

fn centroid(polygon: &[Point2]) -> Point2 {
    geom::polygon_centroid(polygon, EPS)
}

// A loop passing through a face: a straight chord from where it enters the face to where it exits the face.
#[derive(Clone, Debug)]
pub(crate) struct Chord {
    pub loop_id: LoopID,
    // Index of this chord in the sequence of chords of the loop.
    pub index: usize,
    pub from: Point2,
    pub to: Point2,
    // The sides of the face it enters and exits through.
    pub from_side: usize,
    pub to_side: usize,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct FaceArrangement {
    pub chords: Vec<Chord>,
    // The (global ids of the) cells that the chords cut the face into.
    pub cells: std::ops::Range<usize>,
}

// An intersection of two loops: the crossing of two chords inside a face.
#[derive(Clone, Debug)]
pub(crate) struct Crossing {
    pub face: FaceID,
    // The two chords (indices into the chords of the face), and the parameter along each chord.
    pub chords: [usize; 2],
    pub params: [f64; 2],
    pub point: Point2,
}

#[derive(Clone, Debug)]
#[doc(hidden)]
pub struct Arrangement {
    pub(crate) faces: HashMap<FaceID, FaceArrangement>,
    pub(crate) crossings: Vec<Crossing>,
    // For every loop, its crossings in order along the loop.
    pub(crate) loop_crossings: HashMap<LoopID, Vec<usize>>,
    pub(crate) general: Cells,
}

/// The crossings along every loop, in order: by chord along the loop, then along the chord.
fn loop_crossings(loops: &SlotMap<LoopID, Loop>, faces: &HashMap<FaceID, FaceArrangement>, crossings: &[Crossing]) -> HashMap<LoopID, Vec<usize>> {
    let mut along: HashMap<LoopID, Vec<(usize, OrderedFloat<f64>, usize)>> = loops.keys().map(|loop_id| (loop_id, vec![])).collect();
    for (crossing_id, crossing) in crossings.iter().enumerate() {
        for c in 0..2 {
            let chord = &faces[&crossing.face].chords[crossing.chords[c]];
            along.get_mut(&chord.loop_id).unwrap().push((chord.index, OrderedFloat(crossing.params[c]), crossing_id));
        }
    }
    along
        .into_iter()
        .map(|(loop_id, mut list)| {
            list.sort();
            (loop_id, list.into_iter().map(|(_, _, id)| id).collect())
        })
        .collect()
}

impl Arrangement {
    /// The loops of a crossing, and whether the second crosses the first from right to left.
    pub(crate) fn crossing_loops(&self, crossing: usize) -> ([LoopID; 2], bool) {
        let crossing = &self.crossings[crossing];
        let face = &self.faces[&crossing.face];
        let [a, b] = crossing.chords.map(|c| &face.chords[c]);
        let da = [a.to[0] - a.from[0], a.to[1] - a.from[1]];
        let db = [b.to[0] - b.from[0], b.to[1] - b.from[1]];
        ([a.loop_id, b.loop_id], da[0] * db[1] - da[1] * db[0] > 0.)
    }

    pub(crate) fn isolated_sides(&self, id: LoopID) -> Option<[usize; 2]> {
        let (&face, j) = self.faces.iter().find_map(|(face, arr)| Some((face, arr.chords.iter().position(|c| c.loop_id == id)?)))?;
        let chord = &self.faces[&face].chords[j];
        self.locate_beside(face, lerp(chord.from, chord.to, 0.5), j)
    }

    /// Euler characteristic after cutting every chord, including nonseparating cuts.
    #[doc(hidden)]
    pub fn region_euler(&self, components: &Components) -> Vec<i64> {
        self.general.euler(components)
    }

    pub fn new(mesh: &Mesh<INPUT>, loops: &SlotMap<LoopID, Loop>) -> Result<Self, PropertyViolationError> {
        let (mut faces, lengths) = segment_chords(mesh, loops)?;
        let crossings = segment_crossings(&faces, &lengths)?;
        let loop_crossings = loop_crossings(loops, &faces, &crossings);
        let general = triangulate(mesh, &mut faces, &crossings, &lengths)?;
        Ok(Self { faces, crossings, loop_crossings, general })
    }

    // The cell containing a point of a face (given in its frame, on no chord).
    pub(crate) fn locate(&self, face: FaceID, p: Point2) -> Option<usize> {
        self.faces[&face].cells.clone().find(|&cell| contains(&self.general.cells[cell].points, p))
    }

    // The two cells on either side of a point on chord `j` of a face (left, right).
    fn locate_beside(&self, face: FaceID, p: Point2, j: usize) -> Option<[usize; 2]> {
        let arr = &self.faces[&face];
        let chord = &arr.chords[j];
        let mut found = [None, None];
        for cell in arr.cells.clone() {
            let polygon = &self.general.cells[cell].points;
            if contains(polygon, p) {
                found[usize::from(!(orient(chord.from, chord.to, centroid(polygon)) > 0.))] = Some(cell);
            }
        }
        Some([found[0]?, found[1]?])
    }

    /// The two (global) cells on either side of the piece of the loop directly after the given crossing.
    pub fn cells_after_crossing(&self, loop_id: LoopID, crossing_id: usize) -> Option<[usize; 2]> {
        let list = &self.loop_crossings[&loop_id];
        let k = list.iter().position(|&c| c == crossing_id)?;
        let next = list[(k + 1) % list.len()];

        let param = |crossing_id: usize| -> Option<(usize, f64)> {
            let crossing = &self.crossings[crossing_id];
            let arrangement = &self.faces[&crossing.face];
            (0..2).find_map(|c| {
                let chord = &arrangement.chords[crossing.chords[c]];
                (chord.loop_id == loop_id).then_some((crossing.chords[c], crossing.params[c]))
            })
        };

        let face = self.crossings[crossing_id].face;
        let (chord, s) = param(crossing_id)?;
        let s_next = if self.crossings[next].face == face {
            match param(next)? {
                (next_chord, s_next) if next_chord == chord && s_next > s => s_next,
                _ => 1.,
            }
        } else {
            1.
        };

        let chord_obj = &self.faces[&face].chords[chord];
        self.locate_beside(face, lerp(chord_obj.from, chord_obj.to, (s + s_next) / 2.), chord)
    }

    pub(crate) fn region_after_in(&self, before: &Self, components: &[usize], id: LoopID, crossing: usize) -> Option<usize> {
        let cell = &self.general.cells[self.cells_after_crossing(id, crossing)?[0]];
        Some(components[before.locate(cell.face, centroid(&cell.points))?])
    }

    /// Partition all cells into connected components (loop regions), by gluing cells across the mesh edges.
    pub fn components(&self) -> Components {
        self.general.components()
    }
}

// The arrangement of the loops: per face, the cells between its curves, from a triangulation of the face with the
// curves as constraints (see `triangulate`). Cells are glued across mesh edges by `Link`s.

const GENERAL_EPS: f64 = 1e-12;

type Faces = HashMap<FaceID, FaceArrangement>;

#[derive(Clone, Debug)]
pub(crate) struct Cell {
    pub face: FaceID,
    pub points: Vec<Point2>,
    pub vertices: Vec<usize>,
}

#[derive(Clone, Debug)]
pub(crate) struct Link {
    pub cells: [usize; 2],
    pub sides: [usize; 2],
    pub wall: Option<LoopID>,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct Cells {
    pub cells: Vec<Cell>,
    pub links: Vec<Link>,
    // The mesh vertex of every point, if it is one.
    pub original: Vec<Option<VertID>>,
}

fn close(a: Point2, b: Point2) -> bool {
    (a[0] - b[0]).abs().max((a[1] - b[1]).abs()) < GENERAL_EPS
}
pub(crate) fn contains(polygon: &[Point2], p: Point2) -> bool {
    (0..polygon.len()).all(|i| {
        let a = polygon[i];
        let b = polygon[(i + 1) % polygon.len()];
        orient(a, b, p) >= -GENERAL_EPS * (b[0] - a[0]).hypot(b[1] - a[1])
    })
}
// The point at `t` along side `s` of the face frame, exactly on that side: on the side from (1, 0) to (0, 1), the
// larger coordinate is rounded and the other is 1 minus it, which is exact (it lies in [0.5, 1]).
fn exactly_on_side(s: usize, t: f64) -> Point2 {
    if s != 1 {
        return point_on_side(s, t);
    }
    if t >= 0.5 {
        [1. - t, t]
    } else {
        let u = 1. - t;
        [u, 1. - u]
    }
}

pub(crate) fn side_at(p: Point2) -> Option<(usize, f64)> {
    if p[1].abs() < GENERAL_EPS {
        Some((0, p[0]))
    } else if (p[0] + p[1] - 1.).abs() < GENERAL_EPS {
        Some((1, p[1]))
    } else if p[0].abs() < GENERAL_EPS {
        Some((2, 1. - p[1]))
    } else {
        None
    }
}

/// Why loops have no valid arrangement.
#[derive(thiserror::Error, Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum SurfaceCurveError {
    #[error("consecutive points in no common face")]
    NoCommonFace,
    #[error("point outside triangle")]
    PointOutsideTriangle,
    #[error("curve through mesh vertex")]
    MeshVertex,
    #[error("zero segment")]
    ZeroSegment,
    #[error("overlapping adjacent segments")]
    OverlappingAdjacentSegments,
    #[error("touching or overlapping curves")]
    TouchingCurves,
    #[error("self intersection")]
    SelfIntersection,
    #[error("nonconforming cell boundary")]
    NonconformingBoundary,
}

fn bad(reason: SurfaceCurveError) -> PropertyViolationError {
    debug!(?reason, "arrangement: invalid loop curve");
    PropertyViolationError::InvalidSurfaceCurve(reason)
}

// The segments of every curve as chords of their faces (after validating them), and the number of segments of every
// curve. Points on a side of their face are put exactly on it (the same point on both sides of an edge, as its
// position along the edge is the same).
fn segment_chords(mesh: &Mesh<INPUT>, loops: &SlotMap<LoopID, Loop>) -> Result<(Faces, HashMap<LoopID, usize>), PropertyViolationError> {
    let mut faces = Faces::default();
    let mut lengths = HashMap::default();
    for (id, l) in loops {
        let segments = l.segments(mesh).ok_or_else(|| bad(SurfaceCurveError::NoCommonFace))?;
        lengths.insert(id, segments.len());
        for (i, segment) in segments.iter().enumerate() {
            let exact = |p: Point2| side_at(p).map_or(p, |(s, t)| exactly_on_side(s, t));
            let (from, to) = (exact(segment.from), exact(segment.to));
            for p in [from, to] {
                if p.iter().any(|x| !x.is_finite()) || p[0] < -GENERAL_EPS || p[1] < -GENERAL_EPS || p[0] + p[1] > 1. + GENERAL_EPS {
                    return Err(bad(SurfaceCurveError::PointOutsideTriangle));
                }
                if CORNERS.iter().any(|&c| close(c, p)) {
                    return Err(bad(SurfaceCurveError::MeshVertex));
                }
            }
            if from == to {
                return Err(bad(SurfaceCurveError::ZeroSegment));
            }
            let face = faces.entry(segment.face).or_default();
            face.chords.push(Chord { loop_id: id, index: i, from, to, from_side: side_at(from).map_or(3, |x| x.0), to_side: side_at(to).map_or(3, |x| x.0) });
        }
    }
    Ok((faces, lengths))
}

/// The point of input face `face` at `p` (in the coordinates of the face): on an edge if it lies on a side.
pub(crate) fn curve_point(mesh: &Mesh<INPUT>, face: FaceID, p: Point2) -> CurvePoint {
    match side_at(p) {
        Some((k, t)) => edge_point(mesh, mesh.edges(face).nth(k).expect("a triangle"), t),
        None => CurvePoint::Face { face, uv: p },
    }
}

// The sign of the orientation of `c` relative to the line from `a` to `b`, exactly.
fn turn(a: Point2, b: Point2, c: Point2) -> f64 {
    let p = |q: Point2| robust::Coord { x: q[0], y: q[1] };
    robust::orient2d(p(a), p(b), p(c))
}

// The crossings of segments of different curves, decided by exact orientation tests. Fails if segments touch or
// overlap, or a curve crosses itself.
fn segment_crossings(faces: &Faces, lengths: &HashMap<LoopID, usize>) -> Result<Vec<Crossing>, PropertyViolationError> {
    let mut crossings = Vec::new();
    // Sorted faces keep crossing IDs reproducible.
    let mut order: Vec<_> = faces.keys().copied().collect();
    order.sort_by_key(|f| f.raw());
    for face in order {
        let arr = &faces[&face];
        for i in 0..arr.chords.len() {
            for j in i + 1..arr.chords.len() {
                let a = &arr.chords[i];
                let b = &arr.chords[j];
                let d = [turn(a.from, a.to, b.from), turn(a.from, a.to, b.to), turn(b.from, b.to, a.from), turn(b.from, b.to, a.to)];
                let adjacent = a.loop_id == b.loop_id && ((a.index + 1) % lengths[&a.loop_id] == b.index || (b.index + 1) % lengths[&a.loop_id] == a.index);
                let shared = [a.from, a.to].iter().any(|p| [b.from, b.to].contains(p));
                if shared {
                    // Consecutive segments of a curve share their joint; they may not fold back onto each other.
                    let collinear = d.iter().filter(|&&x| x == 0.).count() >= 3;
                    if !adjacent {
                        return Err(bad(SurfaceCurveError::TouchingCurves));
                    }
                    if collinear {
                        let back = (a.to[0] - a.from[0]) * (b.to[0] - b.from[0]) + (a.to[1] - a.from[1]) * (b.to[1] - b.from[1]) < 0.;
                        if back {
                            return Err(bad(SurfaceCurveError::OverlappingAdjacentSegments));
                        }
                    }
                    continue;
                }
                // An end of one on the other (exactly): touching.
                let within = |p: Point2, q: Point2, x: Point2| (x[0] - p[0]) * (x[0] - q[0]) + (x[1] - p[1]) * (x[1] - q[1]) <= 0.;
                if (d[0] == 0. && within(a.from, a.to, b.from)) || (d[1] == 0. && within(a.from, a.to, b.to)) || (d[2] == 0. && within(b.from, b.to, a.from)) || (d[3] == 0. && within(b.from, b.to, a.to)) {
                    return Err(bad(SurfaceCurveError::TouchingCurves));
                }
                if d[0] * d[1] < 0. && d[2] * d[3] < 0. {
                    if a.loop_id == b.loop_id {
                        return Err(bad(SurfaceCurveError::SelfIntersection));
                    }
                    let s = d[2] / (d[2] - d[3]);
                    let t = d[0] / (d[0] - d[1]);
                    crossings.push(Crossing { face, chords: [i, j], params: [s, t], point: lerp(a.from, a.to, s) });
                }
            }
        }
    }
    Ok(crossings)
}

// What a point of a face's triangulation is: a face corner, the point where a curve crosses a side (by its curve and
// the segment it ends), a joint of two consecutive segments of a curve inside the face, or a crossing of two curves.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum FacePoint {
    Corner(VertID),
    OnSide(LoopID, usize),
    Joint(LoopID, usize),
    Crossing(usize),
}

// Every face triangulated with its curves as constraints (exact predicates, `spade`): the triangles are the cells, the
// curves run along their sides. The points on a side are shared with the face on the other side, the corners with all
// faces around them; cells are linked across their shared sides, those along a curve are its walls.
fn triangulate(mesh: &Mesh<INPUT>, faces: &mut Faces, crossings: &[Crossing], lengths: &HashMap<LoopID, usize>) -> Result<Cells, PropertyViolationError> {
    use spade::{ConstrainedDelaunayTriangulation, Point2 as Point, Triangulation};
    let mut data = Cells::default();
    let mut ids: HashMap<FacePoint, usize> = HashMap::default();
    // The curve along every side between two points (by their ids).
    let mut walls: HashMap<(usize, usize), LoopID> = HashMap::default();
    let mut by_face: HashMap<FaceID, Vec<usize>> = HashMap::default();
    for (k, crossing) in crossings.iter().enumerate() {
        by_face.entry(crossing.face).or_default().push(k);
    }
    for face in mesh.face_ids() {
        let side = mesh.edges(face).collect_array::<3>().ok_or(PropertyViolationError::UnknownError)?;
        let arr = faces.entry(face).or_default();
        let first_cell = data.cells.len();

        // The points of the face, with what they are.
        let mut points: Vec<(FacePoint, Point2)> = (0..3).map(|i| (FacePoint::Corner(mesh.root(side[i])), CORNERS[i])).collect();
        // The points along every chord, in order.
        let mut along: Vec<Vec<(f64, FacePoint)>> = vec![];
        for chord in &arr.chords {
            let n = lengths[&chord.loop_id];
            let start = if chord.from_side < 3 { FacePoint::OnSide(chord.loop_id, (chord.index + n - 1) % n) } else { FacePoint::Joint(chord.loop_id, (chord.index + n - 1) % n) };
            let end = if chord.to_side < 3 { FacePoint::OnSide(chord.loop_id, chord.index) } else { FacePoint::Joint(chord.loop_id, chord.index) };
            points.push((start, chord.from));
            points.push((end, chord.to));
            along.push(vec![(0., start), (1., end)]);
        }
        for &k in by_face.get(&face).into_iter().flatten() {
            let crossing = &crossings[k];
            points.push((FacePoint::Crossing(k), crossing.point));
            for c in 0..2 {
                along[crossing.chords[c]].push((crossing.params[c], FacePoint::Crossing(k)));
            }
        }
        let mut seen = HashSet::default();
        points.retain(|(point, _)| seen.insert(*point));
        let mut id_of = |point: FacePoint| {
            *ids.entry(point).or_insert_with(|| {
                data.original.push(match point {
                    FacePoint::Corner(v) => Some(v),
                    _ => None,
                });
                data.original.len() - 1
            })
        };

        // (Curves only from side to side, without crossings, e.g., none: the pieces are convex, cut from the face one
        // curve after the other, each triangulated without degenerate triangles.)
        if !by_face.contains_key(&face)
            && let Some(pieces) = convex_pieces(&points, &arr.chords, &along)
        {
            let pieces = pieces?;
            for (chord, list) in arr.chords.iter().zip(&along) {
                let (a, b) = (id_of(list[0].1), id_of(list[1].1));
                walls.insert((a.min(b), a.max(b)), chord.loop_id);
            }
            for piece in pieces {
                let positions = piece.iter().map(|&k| points[k].1).collect_vec();
                let vertices = piece.iter().map(|&k| id_of(points[k].0)).collect_vec();
                // (Every cell must be a proper convex polygon.)
                convex_triangles(&positions).ok_or_else(|| bad(SurfaceCurveError::TouchingCurves))?;
                data.cells.push(Cell { face, points: positions, vertices });
            }
            arr.cells = first_cell..data.cells.len();
            continue;
        }
        // The triangulation, and the id of every point.
        let mut cdt = ConstrainedDelaunayTriangulation::<Point<f64>>::new();
        let mut handle_of = HashMap::default();
        let mut point_of = HashMap::default();
        for &(point, p) in &points {
            let handle = cdt.insert(Point::new(p[0], p[1])).map_err(|_| bad(SurfaceCurveError::PointOutsideTriangle))?;
            if point_of.insert(handle, point).is_some() {
                // Two points at one place: curves touch.
                return Err(bad(SurfaceCurveError::TouchingCurves));
            }
            handle_of.insert(point, handle);
            id_of(point);
        }
        // The curves as constraints, piece by piece between their consecutive points.
        for (chord, list) in arr.chords.iter().zip(&mut along) {
            list.sort_by(|a, b| a.0.total_cmp(&b.0));
            for w in list.windows(2) {
                let (u, v) = (handle_of[&w[0].1], handle_of[&w[1].1]);
                let edges = cdt.try_add_constraint(u, v);
                // (Exactly one edge: no other point on the piece, no crossing of another piece.)
                if edges.len() != 1 {
                    return Err(bad(SurfaceCurveError::TouchingCurves));
                }
                let (a, b) = (ids[&w[0].1], ids[&w[1].1]);
                walls.insert((a.min(b), a.max(b)), chord.loop_id);
            }
        }
        // The cells: the pieces of the face between the curves, each the triangles joined across edges that are no
        // constraints, as one polygon (counter-clockwise). With joints inside the face (bends) the pieces need not be
        // convex: then the triangles are the cells.
        let triangles = cdt.inner_faces().collect_vec();
        let index_of: HashMap<_, usize> = triangles.iter().enumerate().map(|(i, t)| (t.fix(), i)).collect();
        let mut pieces = UnionFind::new(triangles.len());
        let merge = !points.iter().any(|(point, _)| matches!(point, FacePoint::Joint(..)));
        if merge {
            for (i, triangle) in triangles.iter().enumerate() {
                for edge in triangle.adjacent_edges() {
                    if cdt.is_constraint_edge(edge.as_undirected().fix()) {
                        continue;
                    }
                    if let Some(other) = edge.rev().face().as_inner() {
                        pieces.union(i, index_of[&other.fix()]);
                    }
                }
            }
        }
        // The boundary of every piece: its triangles' sides that border another piece or the outside, from vertex to
        // next vertex.
        let mut boundary: HashMap<usize, HashMap<spade::handles::FixedVertexHandle, spade::handles::FixedVertexHandle>> = HashMap::default();
        for (i, triangle) in triangles.iter().enumerate() {
            let piece = pieces.find_mut(i);
            for edge in triangle.adjacent_edges() {
                let inside = edge.rev().face().as_inner().is_some_and(|other| pieces.find_mut(index_of[&other.fix()]) == piece);
                if !inside {
                    boundary.entry(piece).or_default().insert(edge.from().fix(), edge.to().fix());
                }
            }
        }
        let mut order = boundary.keys().copied().collect_vec();
        order.sort_unstable();
        for piece in order {
            let next = &boundary[&piece];
            let start = *next.keys().min().expect("a piece has sides");
            let mut cycle = vec![start];
            let mut at = next[&start];
            while at != start {
                if cycle.len() > next.len() {
                    return Err(bad(SurfaceCurveError::NonconformingBoundary));
                }
                cycle.push(at);
                at = next[&at];
            }
            let points = cycle
                .iter()
                .map(|&v| {
                    let p = cdt.vertex(v).position();
                    [p.x, p.y]
                })
                .collect_vec();
            let cell_ids = cycle.iter().map(|v| ids[&point_of[v]]).collect_vec();
            data.cells.push(Cell { face, points, vertices: cell_ids });
        }
        arr.cells = first_cell..data.cells.len();
    }

    // Link the cells across their shared sides.
    let mut paired = HashMap::<(usize, usize), (usize, usize)>::default();
    for (i, cell) in data.cells.iter().enumerate() {
        for j in 0..cell.vertices.len() {
            let (a, b) = (cell.vertices[j], cell.vertices[(j + 1) % cell.vertices.len()]);
            let key = (a.min(b), a.max(b));
            if let Some((other, side)) = paired.remove(&key) {
                data.links.push(Link { cells: [other, i], sides: [side, j], wall: walls.get(&key).copied() });
            } else {
                paired.insert(key, (i, j));
            }
        }
    }
    if !paired.is_empty() {
        return Err(bad(SurfaceCurveError::NonconformingBoundary));
    }
    Ok(data)
}

// The pieces of a face cut by curves from side to side that do not cross (as indices into `points`, counter-clockwise):
// `None` if a curve does not run from side to side; an error if two points lie at one place (touching curves).
fn convex_pieces(points: &[(FacePoint, Point2)], chords: &[Chord], along: &[Vec<(f64, FacePoint)>]) -> Option<Result<Vec<Vec<usize>>, PropertyViolationError>> {
    if chords.iter().any(|c| c.from_side >= 3 || c.to_side >= 3) {
        return None;
    }
    // The boundary of the face, counter-clockwise: by side, then along it.
    let mut boundary = Vec::with_capacity(points.len());
    for (k, &(point, p)) in points.iter().enumerate() {
        let (side, t) = match point {
            FacePoint::Corner(_) => (k, 0.),
            _ => side_at(p)?,
        };
        boundary.push((side, t, k));
    }
    boundary.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)));
    if boundary.windows(2).any(|w| w[0].0 == w[1].0 && w[0].1 == w[1].1) {
        return Some(Err(bad(SurfaceCurveError::TouchingCurves)));
    }
    let index_of = |point: FacePoint| points.iter().position(|(q, _)| *q == point);
    let mut pieces = vec![boundary.into_iter().map(|(_, _, k)| k).collect_vec()];
    for list in along {
        let (a, b) = (index_of(list[0].1)?, index_of(list[1].1)?);
        let Some(i) = pieces.iter().position(|piece| piece.contains(&a) && piece.contains(&b)) else {
            return Some(Err(bad(SurfaceCurveError::TouchingCurves)));
        };
        let piece = pieces.swap_remove(i);
        let (i, j) = (piece.iter().position(|&k| k == a).expect("in the piece"), piece.iter().position(|&k| k == b).expect("in the piece"));
        let (i, j) = (i.min(j), i.max(j));
        if j - i < 2 && piece.len() - (j - i) < 2 {
            return Some(Err(bad(SurfaceCurveError::TouchingCurves)));
        }
        pieces.push(piece[i..=j].to_vec());
        pieces.push(piece[j..].iter().chain(&piece[..=i]).copied().collect());
    }
    Some(Ok(pieces))
}

// A triangulation of a convex polygon (counter-clockwise, possibly with points on its sides) without degenerate
// triangles, by cutting off strictly convex corners, exactly; `None` if it is degenerate.
fn convex_triangles(polygon: &[Point2]) -> Option<Vec<[usize; 3]>> {
    let mut rest = (0..polygon.len()).collect_vec();
    let mut triangles = Vec::with_capacity(polygon.len().saturating_sub(2));
    let strict = |rest: &[usize], k: usize| {
        let n = rest.len();
        turn(polygon[rest[(k + n - 1) % n]], polygon[rest[k]], polygon[rest[(k + 1) % n]]) > 0.
    };
    while rest.len() > 3 {
        let n = rest.len();
        let k = (0..n).find(|&k| {
            if !strict(&rest, k) {
                return false;
            }
            // (What is left must not be flat.)
            let mut left = rest.clone();
            left.remove(k);
            (0..left.len()).any(|j| strict(&left, j))
        })?;
        triangles.push([rest[(k + n - 1) % n], rest[k], rest[(k + 1) % n]]);
        rest.remove(k);
    }
    strict(&rest, 1).then(|| triangles.push([rest[0], rest[1], rest[2]]))?;
    Some(triangles)
}

impl Cells {
    pub fn components(&self) -> Components {
        let mut glued = UnionFind::new(self.cells.len());
        for link in &self.links {
            if link.wall.is_none() {
                glued.union(link.cells[0], link.cells[1]);
            }
        }
        // (Numbered from 0 in order of first appearance.)
        let mut ids = HashMap::default();
        let cells: Vec<_> = glued
            .into_labeling()
            .into_iter()
            .map(|root| {
                let next = ids.len();
                *ids.entry(root).or_insert(next)
            })
            .collect();
        let count = ids.len();
        let mut vertices = HashMap::default();
        for (i, cell) in self.cells.iter().enumerate() {
            for &v in &cell.vertices {
                if let Some(v) = self.original[v] {
                    vertices.insert(v, cells[i]);
                }
            }
        }
        Components { cells, count, vertices }
    }

    pub fn euler(&self, components: &Components) -> Vec<i64> {
        let mut chi = vec![0; components.count];
        let components = &components.cells;
        let mut base = vec![];
        let mut glued = UnionFind::new(0);
        let mut owners = vec![];
        for (i, cell) in self.cells.iter().enumerate() {
            base.push(glued.len());
            chi[components[i]] += 1 - cell.vertices.len() as i64;
            for _ in &cell.vertices {
                glued.new_set();
                owners.push(components[i]);
            }
        }
        for link in &self.links {
            if link.wall.is_some() {
                continue;
            }
            let [a, b] = link.cells;
            let [u, v] = link.sides;
            glued.union(base[a] + u, base[b] + (v + 1) % self.cells[b].vertices.len());
            glued.union(base[a] + (u + 1) % self.cells[a].vertices.len(), base[b] + v);
            chi[components[a]] += 1;
        }
        for (i, &owner) in owners.iter().enumerate() {
            if glued.find_mut(i) == i {
                chi[owner] += 1;
            }
        }
        chi
    }
}
