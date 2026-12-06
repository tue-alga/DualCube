//! An exact intrinsic triangulation of a triangle mesh, made from it by edge splits only (so every face lies in one face
//! of the mesh), seen as a mesh: with keys for its vertices, halfedges and faces, positions on the mesh, and the same
//! queries as a mesh. Faces keep their keys when they are split (see `IntrinsicSurface::split_edge`), and
//! `IntrinsicSurface::to_mesh` gives the ordinary mesh with the same keys.

use super::{InputMesh, Intrinsic};
use crate::prelude::*;
use std::collections::VecDeque;
use std::sync::Arc;

/// See the module docs. Vertex `v` of the triangulation is the vertex key with index `v`, halfedge `h` the edge key with
/// index `h`, face `f` the face key with index `f`.
#[derive(Debug)]
pub struct IntrinsicSurface<M: Tag> {
    input: Arc<InputMesh<M>>,
    t: Intrinsic,
    // The position of every vertex.
    positions: Vec<Vector3D>,
    // The face of every halfedge, a halfedge of every face, and the face of the mesh that every face lies in.
    face_of: Vec<u32>,
    face_edge: Vec<u32>,
    input_face: Vec<FaceKey<M>>,
}

impl<M: Tag> Clone for IntrinsicSurface<M> {
    fn clone(&self) -> Self {
        use ::intrinsic::with_room;
        Self { input: self.input.clone(), t: self.t.clone(), positions: with_room(&self.positions), face_of: with_room(&self.face_of), face_edge: with_room(&self.face_edge), input_face: with_room(&self.input_face) }
    }
}

fn key<K, M>(i: usize) -> ids::Key<K, M> {
    ids::Key::new(i as u32)
}

impl<M: Tag> IntrinsicSurface<M> {
    /// The surface of a triangulation `t` made from `input` by splits, given the face of the mesh of every halfedge's
    /// face.
    #[must_use]
    pub fn new(input: Arc<InputMesh<M>>, t: Intrinsic, face_input: &[FaceKey<M>]) -> Self {
        let mut face_of = vec![u32::MAX; t.halfedges()];
        let (mut face_edge, mut input_face) = (vec![], vec![]);
        for h in 0..t.halfedges() {
            if face_of[h] != u32::MAX {
                continue;
            }
            let f = face_edge.len() as u32;
            for k in [h, t.next(h), t.prev(h)] {
                face_of[k] = f;
            }
            face_edge.push(h as u32);
            input_face.push(face_input[h]);
        }
        let positions = (0..t.vertices())
            .map(|v| {
                let p = t.position(v, &input.triangulation, &input.positions);
                Vector3D::new(p[0], p[1], p[2])
            })
            .collect();
        Self { input, t, positions, face_of, face_edge, input_face }
    }

    /// The mesh it was made from.
    #[must_use]
    pub fn input(&self) -> &Arc<InputMesh<M>> {
        &self.input
    }

    /// The intrinsic triangulation (see the type docs for its numbering).
    #[must_use]
    pub fn triangulation(&self) -> &Intrinsic {
        &self.t
    }

    /// A halfedge of a face.
    #[must_use]
    pub fn face_edge(&self, f: FaceKey<M>) -> usize {
        self.face_edge[f.index()] as usize
    }

    /// The halfedges of a face.
    #[must_use]
    pub fn halfedges_of(&self, f: FaceKey<M>) -> [usize; 3] {
        let h = self.face_edge(f);
        [h, self.t.next(h), self.t.prev(h)]
    }

    /// The face of the mesh that a face lies in.
    #[must_use]
    pub fn input_face(&self, f: FaceKey<M>) -> FaceKey<M> {
        self.input_face[f.index()]
    }

    #[must_use]
    pub fn nr_faces(&self) -> usize {
        self.face_edge.len()
    }

    #[must_use]
    pub fn contains_face(&self, f: FaceKey<M>) -> bool {
        f.index() < self.face_edge.len()
    }

    #[must_use]
    pub fn vert_ids(&self) -> Vec<VertKey<M>> {
        (0..self.t.vertices()).map(key).collect()
    }

    #[must_use]
    pub fn edge_ids(&self) -> Vec<EdgeKey<M>> {
        (0..self.t.halfedges()).map(key).collect()
    }

    #[must_use]
    pub fn face_ids(&self) -> Vec<FaceKey<M>> {
        (0..self.face_edge.len()).map(key).collect()
    }

    #[must_use]
    pub fn root(&self, e: EdgeKey<M>) -> VertKey<M> {
        key(self.t.root(e.index()))
    }

    #[must_use]
    pub fn toor(&self, e: EdgeKey<M>) -> VertKey<M> {
        key(self.t.tip(e.index()))
    }

    #[must_use]
    pub fn next(&self, e: EdgeKey<M>) -> EdgeKey<M> {
        key(self.t.next(e.index()))
    }

    #[must_use]
    pub fn twin(&self, e: EdgeKey<M>) -> EdgeKey<M> {
        key(self.t.twin(e.index()))
    }

    #[must_use]
    pub fn face(&self, e: EdgeKey<M>) -> FaceKey<M> {
        key(self.face_of[e.index()] as usize)
    }

    /// An outgoing edge of a vertex.
    #[must_use]
    pub fn vrep(&self, v: VertKey<M>) -> EdgeKey<M> {
        key(self.t.out(v.index()))
    }

    /// The edge from `a` to `b` and its twin, if they are neighbors.
    #[must_use]
    pub fn edge_between_verts(&self, a: VertKey<M>, b: VertKey<M>) -> Option<(EdgeKey<M>, EdgeKey<M>)> {
        let h = self.t.halfedge(a.index(), b.index())?;
        Some((key(h), key(self.t.twin(h))))
    }

    /// The distance between two vertices: exact (along the surface) for neighbors, else straight.
    #[must_use]
    pub fn distance(&self, a: VertKey<M>, b: VertKey<M>) -> f64 {
        self.t.halfedge(a.index(), b.index()).map_or_else(|| (self.positions[b.index()] - self.positions[a.index()]).norm(), |h| self.t.length(h))
    }

    /// The corner positions of a face.
    #[must_use]
    pub fn triangle(&self, f: FaceKey<M>) -> [Vector3D; 3] {
        self.halfedges_of(f).map(|h| self.positions[self.t.root(h)])
    }

    /// The exact length of an edge.
    #[must_use]
    pub fn length(&self, e: EdgeKey<M>) -> f64 {
        self.t.length(e.index())
    }

    /// The area of a face (from the lengths of its edges, see `triangle_area`).
    #[must_use]
    pub fn area(&self, f: FaceKey<M>) -> f64 {
        let [a, b, c] = self.halfedges_of(f).map(|h| self.t.length(h));
        super::triangle_area(a, b, c)
    }

    /// The outgoing edges of a vertex, in the order of `Mesh::edges` (from one, by `next(twin(h))`).
    pub fn outgoing(&self, v: VertKey<M>) -> impl Iterator<Item = EdgeKey<M>> + use<'_, M> {
        let start = self.t.out(v.index());
        let mut current = Some(start);
        std::iter::from_fn(move || {
            let h = current?;
            let next = self.t.next(self.t.twin(h));
            current = (next != start).then_some(next);
            Some(key(h))
        })
    }

    /// Split an edge at `fraction` of its length from its root (exactly). Like `Mesh::split_edge`: returns the new
    /// vertex and the faces of the edge (kept, now the halves at the root of `e`) and their other halves (new).
    pub fn split_edge(&mut self, e: EdgeKey<M>, fraction: f64) -> (VertKey<M>, [FaceKey<M>; 4]) {
        let h = e.index();
        let g = self.t.twin(h);
        let a = self.t.root(h);
        let c = self.t.tip(self.t.next(h));
        let (fh, fg) = (self.face_of[h], self.face_of[g]);
        let input = self.input.clone();
        let m = self.t.split_edge(&input.triangulation, h, fraction);
        let p = self.t.position(m, &input.triangulation, &input.positions);
        self.positions.push(Vector3D::new(p[0], p[1], p[2]));
        self.face_of.resize(self.t.halfedges(), u32::MAX);
        let (f2, f3) = (self.face_edge.len() as u32, self.face_edge.len() as u32 + 1);
        self.face_edge.extend([u32::MAX, u32::MAX]);
        self.input_face.extend([self.input_face[fh as usize], self.input_face[fg as usize]]);
        // The faces around the new vertex: those with the opposite corner of `h` lie in its face, the others in that of
        // `g`; the halves at `a` keep their numbers.
        for k in self.t.around(m) {
            let (x, y) = (self.t.tip(k), self.t.tip(self.t.next(k)));
            let with = |v: usize| x == v || y == v;
            let f = match (with(c), with(a)) {
                (true, true) => fh,
                (true, false) => f2,
                (false, true) => fg,
                (false, false) => f3,
            };
            let (n, p) = (self.t.next(k), self.t.prev(k));
            for e in [k, n, p] {
                self.face_of[e] = f;
            }
            if self.face_edge[f as usize] == u32::MAX || f == fh || f == fg {
                self.face_edge[f as usize] = k as u32;
            }
        }
        (key(m), [fh, fg, f2, f3].map(|f| key(f as usize)))
    }

    /// Remove the vertices for which `remove` holds that were added inside a face of the mesh or on one of its edges,
    /// keeping the edges that are `kept` (by their smallest halfedge; see `Intrinsic::remove_vertex`; one that cannot be
    /// removed stays), then number the vertices, edges and faces anew. The new key of every old vertex (`None`:
    /// removed).
    pub fn remove_vertices(&mut self, remove: impl Fn(VertKey<M>) -> bool, kept: impl Fn(EdgeKey<M>) -> bool) -> Vec<Option<VertKey<M>>> {
        // The input face of every halfedge's face (the removal keeps every face in one input face).
        let mut face_input = (0..self.t.halfedges()).map(|h| self.input_face[self.face_of[h] as usize]).collect::<Vec<_>>();
        let mut removed = super::Removed::default();
        // (One may only be removable after its neighbors: rounds until none is removed.)
        let mut left = (0..self.t.vertices()).filter(|&v| remove(key(v))).collect::<Vec<_>>();
        loop {
            let before = left.len();
            let kept = |edge: usize| kept(key(edge));
            left.retain(|&v| match self.t.remove_vertex(&self.input.triangulation, v, &kept, &mut removed) {
                Some(changed) => {
                    for (h, of) in changed {
                        face_input[h] = face_input[of];
                    }
                    false
                }
                None => true,
            });
            if left.len() == before {
                break;
            }
        }
        let (t, renumbering) = self.t.compacted(&removed);
        let mut new_face_input = vec![FaceKey::<M>::new(0); t.halfedges()];
        for (old, new) in renumbering.halfedges.iter().enumerate() {
            if let Some(new) = *new {
                new_face_input[new] = face_input[old];
            }
        }
        *self = Self::new(self.input.clone(), t, &new_face_input);
        renumbering.vertices.into_iter().map(|v| v.map(key)).collect()
    }

    /// See `Mesh::face_components`.
    pub fn face_components(&self, starts: impl IntoIterator<Item = FaceKey<M>>, blocked: impl Fn(EdgeKey<M>) -> bool, mut claim: impl FnMut(FaceKey<M>, usize) -> bool, breadth_first: bool) -> Vec<Vec<FaceKey<M>>> {
        let mut components = vec![];
        for start in starts {
            let id = components.len();
            if !claim(start, id) {
                continue;
            }
            let mut component = vec![start];
            let mut frontier = VecDeque::from([start]);
            while let Some(face) = if breadth_first { frontier.pop_front() } else { frontier.pop_back() } {
                for edge in self.halfedges_of(face).map(key) {
                    if blocked(edge) {
                        continue;
                    }
                    let neighbor = self.face(self.twin(edge));
                    if claim(neighbor, id) {
                        component.push(neighbor);
                        frontier.push_back(neighbor);
                    }
                }
            }
            components.push(component);
        }
        components
    }

    /// As an ordinary mesh, with the same keys for the vertices and faces.
    #[must_use]
    pub fn to_mesh(&self) -> Mesh<M> {
        let faces = (0..self.face_edge.len()).map(|f| self.halfedges_of(key(f)).map(|h| self.t.root(h)).to_vec()).collect_vec();
        Mesh::from_in_order(&faces, &self.positions).expect("an intrinsic triangulation is a valid mesh").0
    }
}

// The queries of a mesh (see `Mesh`), so that code for meshes works on the surface.

impl<M: Tag> HasPosition<VERT, M> for IntrinsicSurface<M> {
    fn position(&self, v: VertKey<M>) -> Vector3D {
        self.positions[v.index()]
    }
}

impl<M: Tag> HasPosition<EDGE, M> for IntrinsicSurface<M> {
    fn position(&self, e: EdgeKey<M>) -> Vector3D {
        (self.positions[self.t.root(e.index())] + self.positions[self.t.tip(e.index())]) / 2.
    }
}

impl<M: Tag> HasPosition<FACE, M> for IntrinsicSurface<M> {
    fn position(&self, f: FaceKey<M>) -> Vector3D {
        let [a, b, c] = self.triangle(f);
        (a + b + c) / 3.
    }
}

impl<M: Tag> HasNormal<FACE, M> for IntrinsicSurface<M> {
    /// That of the face of the mesh it lies in.
    fn normal(&self, f: FaceKey<M>) -> Vector3D {
        self.input.normal(self.input_face(f))
    }
}

impl<M: Tag> HasSize<FACE, M> for IntrinsicSurface<M> {
    fn size(&self, f: FaceKey<M>) -> f64 {
        self.area(f)
    }
}

impl<M: Tag> HasSize<EDGE, M> for IntrinsicSurface<M> {
    fn size(&self, e: EdgeKey<M>) -> f64 {
        self.length(e)
    }
}

impl<M: Tag> HasVertices<FACE, M> for IntrinsicSurface<M> {
    fn vertices(&self, f: FaceKey<M>) -> impl Iterator<Item = VertKey<M>> {
        self.halfedges_of(f).map(|h| key(self.t.root(h))).into_iter()
    }
}

impl<M: Tag> HasEdges<FACE, M> for IntrinsicSurface<M> {
    fn edges(&self, f: FaceKey<M>) -> impl Iterator<Item = EdgeKey<M>> {
        self.halfedges_of(f).map(key).into_iter()
    }
}

impl<M: Tag> HasEdges<VERT, M> for IntrinsicSurface<M> {
    fn edges(&self, v: VertKey<M>) -> impl Iterator<Item = EdgeKey<M>> {
        self.outgoing(v)
    }
}

impl<M: Tag> HasNeighbors<VERT, M> for IntrinsicSurface<M> {
    fn neighbors(&self, v: VertKey<M>) -> impl Iterator<Item = VertKey<M>> {
        self.outgoing(v).map(|e| self.toor(e))
    }
}

impl<M: Tag> HasFaces<VERT, M> for IntrinsicSurface<M> {
    fn faces(&self, v: VertKey<M>) -> impl Iterator<Item = FaceKey<M>> {
        self.outgoing(v).map(|e| self.face(e))
    }
}
