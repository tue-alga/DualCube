//! The loops inserted into an exact intrinsic triangulation of the input mesh as chains of its edges (as curves, see
//! `mehsh::intrinsic::Curves`), and their regions and crossings read off it (`IntrinsicCells`): what the dual structure
//! is built from.

use crate::arrangement::Components;
use crate::prelude::*;
use mehsh::intrinsic::{Curves, InputMesh, Location, canonical_face};
use slotmap::SlotMap;
use std::sync::Arc;

/// The input mesh as the input of intrinsic triangulations, shared by everything on it while it lives (by its address).
pub fn input_mesh(mesh: &Arc<Mesh<INPUT>>) -> Arc<InputMesh<INPUT>> {
    use std::sync::{Mutex, OnceLock, PoisonError, Weak};
    type Inputs = Vec<(Weak<Mesh<INPUT>>, Arc<InputMesh<INPUT>>)>;
    static INPUTS: OnceLock<Mutex<Inputs>> = OnceLock::new();
    let mut inputs = INPUTS.get_or_init(|| Mutex::new(vec![])).lock().unwrap_or_else(PoisonError::into_inner);
    inputs.retain(|(m, _)| m.strong_count() > 0);
    if let Some((_, input)) = inputs.iter().find(|(m, _)| std::ptr::eq(m.as_ptr(), Arc::as_ptr(mesh))) {
        return input.clone();
    }
    let input = Arc::new(InputMesh::new(mesh));
    inputs.push((Arc::downgrade(mesh), input.clone()));
    input
}

// Insert a loop: a vertex at every point, joined by chords in the faces of its segments; `None` if it cannot be
// inserted. A point where another loop has one is a vertex of both: there they cross (as the center loops do at the
// centers of patches).
fn insert(curves: &mut Curves<INPUT>, mesh: &Mesh<INPUT>, l: &Loop) -> Option<usize> {
    let points = &l.points;
    let faces = l.segment_faces(mesh)?;
    let vertex = |curves: &mut Curves<INPUT>, point: CurvePoint| match point {
        CurvePoint::Edge { edge, along } => curves.vertex_on_edge(edge, along),
        CurvePoint::Face { face, uv } => {
            let (face, p) = curves.face_point(mesh, face, geom::triangle_weights(uv))?;
            curves.vertex_at(face, p)
        }
        // (The input vertices are the first vertices of the triangulation.)
        CurvePoint::Vertex { vert } => curves.mesh().vert_index.get(&vert),
    };
    let first = vertex(curves, *points.first()?)?;
    let id = curves.start(first);
    let mut from = first;
    for (i, &face) in faces.iter().enumerate() {
        let to = if i + 1 == points.len() {
            first
        } else {
            let v = vertex(curves, points[i + 1])?;
            curves.through(id, v);
            v
        };
        let face_index = canonical_face(curves.input(), curves.mesh().edge_index.get(&mesh.edges(face).next()?)?);
        if curves.chord(id, face_index, from, to).is_none() {
            return None;
        }
        from = to;
    }
    // (The chain ends where it began.)
    curves.close(id);
    Some(id)
}

/// A crossing of two loops (see `IntrinsicCells`).
#[derive(Clone, Debug)]
pub(crate) struct IntrinsicCrossing {
    pub loops: [LoopID; 2],
    // Whether the second loop crosses the first from its right to its left.
    pub positive: bool,
    pub face: FaceID,
    pub position: Vector3D,
    // The vertex, and its place in the chains of both loops.
    vertex: usize,
    at: [usize; 2],
}

/// The cells of the loops: the faces of the triangulation, by their halfedges (every halfedge is a cell, those of one
/// face are in one region), with their regions, and the crossings of the loops.
#[derive(Clone)]
pub(crate) struct IntrinsicCells {
    curves: Curves<INPUT>,
    // The curve of every loop.
    chain_of: HashMap<LoopID, usize>,
    // The region of every halfedge (numbered from 0), and the number of regions.
    region: Vec<u32>,
    count: usize,
    pub crossings: Vec<IntrinsicCrossing>,
    // The crossings of every loop in order along it.
    pub loop_crossings: HashMap<LoopID, Vec<usize>>,
}

impl IntrinsicCells {
    /// The cells of the loops; `None` if a loop cannot be inserted.
    pub(crate) fn new(mesh: &Arc<Mesh<INPUT>>, loops: &SlotMap<LoopID, Loop>) -> Option<Self> {
        let mut curves = Curves::new(input_mesh(mesh));
        let mut ids = vec![];
        for (loop_id, l) in loops {
            if insert(&mut curves, mesh, l).is_none() {
                debug!("intrinsic cells: loop {loop_id:?} cannot be inserted: {:?}", curves.failure);
                return None;
            }
            ids.push(loop_id);
        }
        let t = &curves.t;
        // Regions: faces connected across edges that are not on loops.
        let (region, count) = curves.regions();

        // Crossings: their loops, orientation, face and position, and their places along both loops.
        let chain_of: HashMap<LoopID, usize> = ids.iter().enumerate().map(|(i, &id)| (id, i)).collect();
        let input = curves.input();
        let mut crossings = vec![];
        for &(a, b, m) in &curves.intersections {
            let places = |chain: &[usize]| chain.iter().enumerate().filter(|&(_, &v)| v == m).map(|(i, _)| i).collect::<Vec<_>>();
            let (chain_a, chain_b) = (curves.chain(a), curves.chain(b));
            let (pa, pb) = (places(chain_a), places(chain_b));
            let second = if a == b { pb.get(1) } else { pb.first() };
            let (Some(&ia), Some(&ib)) = (pa.first(), second) else {
                continue;
            };
            let around = t.around(m);
            let index = |v: usize| around.iter().position(|&h| t.tip(h) == v);
            let neighbors = |chain: &[usize], i: usize| (chain[(i + chain.len() - 1) % chain.len()], chain[(i + 1) % chain.len()]);
            let (a_prev, a_next) = neighbors(chain_a, ia);
            let (_, b_next) = neighbors(chain_b, ib);
            // (Counter-clockwise from the way on of the first loop: its left side, then the way back.)
            let k = around.len();
            let positive = match (index(a_next), index(a_prev), index(b_next)) {
                (Some(an), Some(ap), Some(bn)) => (bn + k - an) % k < (ap + k - an) % k,
                _ => false,
            };
            let input_face = match t.location(m) {
                Location::Face(f, _) => canonical_face(input, f),
                _ => curves.input_face(around[0]),
            };
            crossings.push(IntrinsicCrossing { loops: [ids[a], ids[b]], positive, face: curves.mesh().face(input_face), position: curves.position(m), vertex: m, at: [ia, ib] });
        }
        let mut along: HashMap<LoopID, Vec<(usize, usize)>> = ids.iter().map(|&id| (id, vec![])).collect();
        for (c, crossing) in crossings.iter().enumerate() {
            for k in 0..2 {
                along.get_mut(&crossing.loops[k]).unwrap().push((crossing.at[k], c));
            }
        }
        let loop_crossings = along
            .into_iter()
            .map(|(id, mut list)| {
                list.sort_unstable();
                (id, list.into_iter().map(|(_, c)| c).collect())
            })
            .collect();
        Some(Self { curves, chain_of, region, count, crossings, loop_crossings })
    }

    /// The triangulation.
    pub(crate) fn triangulation(&self) -> &mehsh::intrinsic::Intrinsic {
        &self.curves.t
    }

    /// The input face of the face of every halfedge, and whether every vertex lies on a loop.
    pub(crate) fn faces_and_loops(&self) -> (Vec<FaceID>, Vec<bool>) {
        let t = &self.curves.t;
        let faces = (0..t.halfedges()).map(|h| self.curves.face(h)).collect();
        let on_loop = (0..t.vertices()).map(|v| self.curves.on_curve(v)).collect();
        (faces, on_loop)
    }

    /// The regions (see `arrangement::Components`): of every cell, their number, and of every mesh vertex that is not
    /// on a loop.
    pub(crate) fn components(&self) -> Components {
        let curves = &self.curves;
        let vertices = curves.mesh().verts.iter().enumerate().filter(|&(v, _)| !curves.on_curve(v)).map(|(v, &vert)| (vert, self.region[curves.t.around(v)[0]] as usize)).collect();
        Components { cells: self.region.iter().map(|&r| r as usize).collect(), count: self.count, vertices }
    }

    /// The cells on both sides of `loop_id` just after crossing `crossing` (along the loop).
    pub(crate) fn cells_after_crossing(&self, loop_id: LoopID, crossing: usize) -> Option<[usize; 2]> {
        let c = &self.crossings[crossing];
        let k = c.loops.iter().position(|&l| l == loop_id)?;
        let chain = self.curves.chain(self.chain_of[&loop_id]);
        let next = chain[(c.at[k] + 1) % chain.len()];
        let h = self.curves.t.halfedge(c.vertex, next)?;
        Some([h, self.curves.t.twin(h)])
    }

    /// For every input face cut by loops, a point in each of its regions (the centroid of its part of the face), with
    /// a cell of that region.
    pub(crate) fn cell_centroids(&self) -> Vec<(usize, FaceID, Vector3D)> {
        let curves = &self.curves;
        let t = &curves.t;
        let mut faces: HashMap<usize, Vec<usize>> = HashMap::default();
        for h in 0..t.halfedges() {
            if h < t.next(h) && h < t.prev(h) {
                faces.entry(curves.input_face(h)).or_default().push(h);
            }
        }
        let mut out = vec![];
        for (face, triangles) in faces {
            if triangles.len() < 2 {
                continue;
            }
            let mut parts: HashMap<u32, (usize, f64, Vector3D)> = HashMap::default();
            for h in triangles {
                let [a, b, c] = [h, t.next(h), t.prev(h)].map(|k| curves.position(t.root(k)));
                let area = (b - a).cross(&(c - a)).norm() / 2.;
                let part = parts.entry(self.region[h]).or_insert((h, 0., Vector3D::zeros()));
                part.1 += area;
                part.2 += area * (a + b + c) / 3.;
            }
            let face = curves.mesh().face(face);
            out.extend(parts.into_values().map(|(h, area, sum)| (h, face, if area > 0. { sum / area } else { sum })));
        }
        out
    }

    /// The cell containing the point at `along` (from root to tip) of a mesh halfedge, on the side of its face.
    pub(crate) fn locate_on_edge(&self, edge: EdgeID, along: f64) -> Option<usize> {
        self.curves.piece_of_edge(edge, along)
    }
}
