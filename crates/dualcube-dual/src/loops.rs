//! Loops on the input mesh: closed curves on the surface, by their points (`CurvePoint`): where they cross the input
//! edges, where they pass exactly through an input vertex, and where they bend inside input faces. Consecutive points lie in a common input face, joined by a straight
//! segment in it. The points on every input edge are kept in order (`EdgeOrder`): new loops pass between them.

use crate::prelude::*;
use serde::{Deserialize, Serialize};
use slotmap::SlotMap;

slotmap::new_key_type! {
    pub struct LoopID;
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Loop {
    /// The points of the loop in order (cyclic).
    pub points: Vec<CurvePoint>,
    /// The axis of the loop.
    pub direction: Direction,
}

/// A point of a loop on the input surface.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum CurvePoint {
    /// Inside an input edge: at fraction `along` (in (0, 1)) of its canonical half-edge (see `Mesh::canonical`), from
    /// its root.
    Edge { edge: EdgeID, along: f64 },
    /// Inside an input face: with weights `(1 - u - v, u, v)` for its vertices (in the order of `Mesh::vertices`).
    Face { face: FaceID, uv: [f64; 2] },
    /// At an input vertex, which the loop passes through (from one face around it to another; it crosses none of the
    /// edges around it).
    Vertex { vert: VertID },
}

impl CurvePoint {
    /// Its position on the surface.
    #[must_use]
    pub fn position(&self, mesh: &Mesh<INPUT>) -> Vector3D {
        match *self {
            Self::Edge { edge, along } => mesh.midpoint_offset(edge, along),
            Self::Face { face, uv } => {
                let weights = geom::triangle_weights(uv);
                mesh.vertices(face).zip(weights).map(|(v, w)| mesh.position(v) * w).sum()
            }
            Self::Vertex { vert } => mesh.position(vert),
        }
    }

    /// Whether it lies in (or on the boundary of) input face `face`.
    #[must_use]
    pub fn lies_in(&self, mesh: &Mesh<INPUT>, face: FaceID) -> bool {
        match *self {
            Self::Edge { edge, .. } => mesh.face(edge) == face || mesh.face(mesh.twin(edge)) == face,
            Self::Face { face: f, .. } => f == face,
            Self::Vertex { vert } => mesh.vertices(face).any(|v| v == vert),
        }
    }

    /// The half-edge of its edge in input face `face` (`None` for a point inside a face).
    #[must_use]
    pub fn half_edge_in(&self, mesh: &Mesh<INPUT>, face: FaceID) -> Option<EdgeID> {
        match *self {
            Self::Edge { edge, .. } => [edge, mesh.twin(edge)].into_iter().find(|&e| mesh.face(e) == face),
            Self::Face { .. } | Self::Vertex { .. } => None,
        }
    }

    /// For a point at an input vertex, its corner in input face `face`: the index of the side (in the order of
    /// `Mesh::edges`) that starts at it. `None` for other points.
    #[must_use]
    pub fn corner_in(&self, mesh: &Mesh<INPUT>, face: FaceID) -> Option<usize> {
        match *self {
            Self::Vertex { vert } => mesh.edges(face).position(|e| mesh.root(e) == vert),
            _ => None,
        }
    }

    /// Whether it ends a piece of a loop (see `Piece`): on an input edge, or at an input vertex.
    #[must_use]
    pub fn on_boundary(&self) -> bool {
        !matches!(self, Self::Face { .. })
    }

    /// Its coordinates in input face `face`, which it lies in (see `Face`).
    #[must_use]
    pub fn uv(&self, mesh: &Mesh<INPUT>, face: FaceID) -> [f64; 2] {
        match *self {
            Self::Edge { edge, along } => {
                let side = self.half_edge_in(mesh, face).expect("a point of the face");
                let k = mesh.edges(face).position(|e| e == side).expect("a side of the face");
                geom::triangle_side_point(k, if side == edge { along } else { 1. - along })
            }
            Self::Face { uv, .. } => uv,
            Self::Vertex { vert } => {
                let k = mesh.vertices(face).position(|v| v == vert).expect("a corner of the face");
                [[0., 0.], [1., 0.], [0., 1.]][k]
            }
        }
    }
}

/// The input face in which the segment between two consecutive points of a loop lies: the one face that both lie in.
/// Two points on the same edge (or at its ends) lie in both faces of the edge, and the segment runs along it: it
/// counts as in the face to its left (as if moved infinitesimally into it). `None` if there is no such face.
#[must_use]
pub fn segment_face(mesh: &Mesh<INPUT>, a: CurvePoint, b: CurvePoint) -> Option<FaceID> {
    let faces = |p: CurvePoint| match p {
        CurvePoint::Edge { edge, .. } => vec![mesh.face(edge), mesh.face(mesh.twin(edge))],
        CurvePoint::Face { face, .. } => vec![face],
        CurvePoint::Vertex { vert } => mesh.faces(vert).collect(),
    };
    let common = faces(a).into_iter().filter(|&f| b.lies_in(mesh, f)).collect_vec();
    match common[..] {
        [face] => Some(face),
        // (Along the edge: the face whose half-edge of it runs from `a` to `b`.)
        [_, _] => common.into_iter().find(|&face| mesh.edges(face).any(|side| matches!((along_side(mesh, a, side), along_side(mesh, b, side)), (Some(x), Some(y)) if x < y))),
        _ => None,
    }
}

// Where a point lies along half-edge `side` (from its root, 0 to 1), if it lies on it.
fn along_side(mesh: &Mesh<INPUT>, p: CurvePoint, side: EdgeID) -> Option<f64> {
    match p {
        CurvePoint::Edge { edge, along } if edge == side => Some(along),
        CurvePoint::Edge { edge, along } if edge == mesh.twin(side) => Some(1. - along),
        CurvePoint::Vertex { vert } if vert == mesh.root(side) => Some(0.),
        CurvePoint::Vertex { vert } if vert == mesh.toor(side) => Some(1.),
        _ => None,
    }
}

/// A straight segment of a loop in an input face, from and to points in the coordinates of the face (see
/// `CurvePoint::Face`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FaceSegment {
    pub face: FaceID,
    pub from: [f64; 2],
    pub to: [f64; 2],
}

/// A part of a loop in one input face between two consecutive points on its boundary, on edges or at vertices (with
/// the points inside the face between them): by its face, and the indices of its first and last point.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Piece {
    pub face: FaceID,
    pub from: usize,
    pub to: usize,
}

/// A point of a loop on an input edge (see `EdgeOrder`): the loop, the index of the point, and its position along the
/// edge.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OnEdge {
    pub loop_id: LoopID,
    pub index: usize,
    pub along: f64,
}

/// The points of the loops on every input edge, ordered along it (by `along`, on its canonical half-edge). A gap of a
/// half-edge is a place between two consecutive points on it (gap `i` lies before its `i`th point, from its root).
#[derive(Clone, Debug, Default)]
pub struct EdgeOrder {
    on_edge: HashMap<EdgeID, Vec<OnEdge>>,
}

impl EdgeOrder {
    /// The order of the points of the given loops.
    #[must_use]
    pub fn build(loops: &SlotMap<LoopID, Loop>) -> Self {
        let mut order = Self::default();
        for (loop_id, l) in loops {
            for (index, point) in l.points.iter().enumerate() {
                if let CurvePoint::Edge { edge, along } = *point {
                    order.on_edge.entry(edge).or_default().push(OnEdge { loop_id, index, along });
                }
            }
        }
        for list in order.on_edge.values_mut() {
            list.sort_by(|a, b| a.along.total_cmp(&b.along));
        }
        order
    }

    /// Add the points of a loop. Returns false (adding nothing) if one of them lies where a point is already.
    pub fn insert(&mut self, loop_id: LoopID, l: &Loop) -> bool {
        for (index, point) in l.points.iter().enumerate() {
            let CurvePoint::Edge { edge, along } = *point else {
                continue;
            };
            let list = self.on_edge.entry(edge).or_default();
            let i = list.partition_point(|p| p.along < along);
            if list.get(i).is_some_and(|p| p.along == along) {
                self.remove(loop_id, l);
                return false;
            }
            list.insert(i, OnEdge { loop_id, index, along });
        }
        true
    }

    /// Remove the points of a loop.
    pub fn remove(&mut self, loop_id: LoopID, l: &Loop) {
        for point in &l.points {
            if let CurvePoint::Edge { edge, .. } = *point
                && let Some(list) = self.on_edge.get_mut(&edge)
            {
                list.retain(|p| p.loop_id != loop_id);
                if list.is_empty() {
                    self.on_edge.remove(&edge);
                }
            }
        }
    }

    // The points on the edge of half-edge `edge` (along its canonical half-edge), and whether `edge` runs the other way.
    fn list(&self, mesh: &Mesh<INPUT>, edge: EdgeID) -> (&[OnEdge], bool) {
        let canonical = mesh.canonical(edge);
        (self.on_edge.get(&canonical).map_or(&[][..], Vec::as_slice), canonical != edge)
    }

    /// The number of points on (the edge of) half-edge `edge`.
    #[must_use]
    pub fn count(&self, mesh: &Mesh<INPUT>, edge: EdgeID) -> usize {
        self.list(mesh, edge).0.len()
    }

    /// The `rank`th point on half-edge `edge`, from its root (with `along` from its root).
    #[must_use]
    pub fn nth(&self, mesh: &Mesh<INPUT>, edge: EdgeID, rank: usize) -> Option<OnEdge> {
        let (list, reversed) = self.list(mesh, edge);
        if !reversed {
            return list.get(rank).copied();
        }
        let p = *list.get(list.len().checked_sub(rank + 1)?)?;
        Some(OnEdge { along: 1. - p.along, ..p })
    }

    /// The points on half-edge `edge`, from its root to its tip (with `along` from its root).
    #[must_use]
    pub fn on(&self, mesh: &Mesh<INPUT>, edge: EdgeID) -> Vec<OnEdge> {
        (0..self.count(mesh, edge)).filter_map(|rank| self.nth(mesh, edge, rank)).collect()
    }

    /// The rank (from the root of half-edge `edge`) of point `index` of loop `loop_id`.
    #[must_use]
    pub fn rank(&self, mesh: &Mesh<INPUT>, edge: EdgeID, loop_id: LoopID, index: usize) -> Option<usize> {
        let (list, reversed) = self.list(mesh, edge);
        let i = list.iter().position(|p| p.loop_id == loop_id && p.index == index)?;
        Some(if reversed { list.len() - 1 - i } else { i })
    }
}

impl Loop {
    #[must_use]
    pub fn new(points: Vec<CurvePoint>, direction: Direction) -> Self {
        Self { points, direction }
    }

    /// The input face of every segment (from every point to the next); `None` if a segment lies in no face.
    #[must_use]
    pub fn segment_faces(&self, mesh: &Mesh<INPUT>) -> Option<Vec<FaceID>> {
        let n = self.points.len();
        (0..n).map(|i| segment_face(mesh, self.points[i], self.points[(i + 1) % n])).collect()
    }

    /// The segments of the loop, in order.
    #[must_use]
    pub fn segments(&self, mesh: &Mesh<INPUT>) -> Option<Vec<FaceSegment>> {
        let n = self.points.len();
        let faces = self.segment_faces(mesh)?;
        Some((0..n).map(|i| FaceSegment { face: faces[i], from: self.points[i].uv(mesh, faces[i]), to: self.points[(i + 1) % n].uv(mesh, faces[i]) }).collect())
    }

    /// The pieces of the loop in the faces it passes, in order (see `Piece`): none if it has fewer than two points on
    /// the boundaries of faces.
    #[must_use]
    pub fn pieces(&self, mesh: &Mesh<INPUT>) -> Vec<Piece> {
        let on_edges = (0..self.points.len()).filter(|&i| self.points[i].on_boundary()).collect_vec();
        let Some(faces) = self.segment_faces(mesh).filter(|_| on_edges.len() > 1) else {
            return vec![];
        };
        (0..on_edges.len()).map(|k| Piece { face: faces[on_edges[k]], from: on_edges[k], to: on_edges[(k + 1) % on_edges.len()] }).collect()
    }

    /// The positions of its points, in order.
    #[must_use]
    pub fn positions(&self, mesh: &Mesh<INPUT>) -> Vec<Vector3D> {
        self.points.iter().map(|p| p.position(mesh)).collect()
    }

    /// At every point on an edge, in order, the half-edge of the face before it: through which the loop leaves that
    /// face. At an input vertex, those of the faces around it from the face before to the face after, counter-clockwise
    /// (as if the loop passed infinitesimally beside the vertex: the same curve for every edge it separates).
    #[must_use]
    pub fn exits(&self, mesh: &Mesh<INPUT>) -> Vec<EdgeID> {
        let n = self.points.len();
        let Some(faces) = self.segment_faces(mesh) else {
            return vec![];
        };
        let mut exits = vec![];
        for i in 0..n {
            let (before, after) = (faces[(i + n - 1) % n], faces[i]);
            match self.points[i] {
                CurvePoint::Vertex { vert } => {
                    // (Out of every face through its side from the vertex, into the next face around it.)
                    let mut face = before;
                    while face != after {
                        let Some(side) = mesh.edges(face).find(|&e| mesh.root(e) == vert) else {
                            return vec![];
                        };
                        exits.push(side);
                        face = mesh.face(mesh.twin(side));
                        if face == before {
                            return vec![];
                        }
                    }
                }
                point => exits.extend(point.half_edge_in(mesh, before)),
            }
        }
        exits
    }

    /// The half-edges through which the loop passes the input edges, in order: every exit (see `exits`), then its twin.
    #[must_use]
    pub fn half_edges(&self, mesh: &Mesh<INPUT>) -> Vec<EdgeID> {
        self.exits(mesh).into_iter().flat_map(|e| [e, mesh.twin(e)]).collect()
    }

    /// The same curve, the other way around.
    pub fn reverse(&mut self) {
        self.points.reverse();
    }
}

/// The point at fraction `t` of half-edge `edge` (from its root).
#[must_use]
pub fn edge_point(mesh: &Mesh<INPUT>, edge: EdgeID, t: f64) -> CurvePoint {
    let canonical = mesh.canonical(edge);
    CurvePoint::Edge { edge: canonical, along: if canonical == edge { t } else { 1. - t } }
}

/// The indices of the half-edges of a path (half-edges alternately leaving a face and entering the next, as found by
/// the searches of `sampler`) through which it leaves a face (each followed by its twin).
pub fn loop_exits(mesh: &Mesh<INPUT>, edges: &[EdgeID]) -> Vec<usize> {
    let len = edges.len();
    (0..len).filter(|&i| mesh.twin(edges[i]) == edges[(i + 1) % len]).collect()
}
