//! Face queries: corners, shared edges, area, and normal.

use super::edge::Circulate;
use crate::prelude::*;

impl<M: Tag> Mesh<M> {
    #[must_use]
    pub fn frep(&self, id: FaceKey<M>) -> EdgeKey<M> {
        self.face_repr.get(id).unwrap_or_else(|| panic!("{id:?} has no frep"))
    }

    /// The two edges of the face at the vertex, in face order.
    #[must_use]
    pub fn edges_in_face_with_vert(&self, face_id: FaceKey<M>, vert_id: VertKey<M>) -> Option<[EdgeKey<M>; 2]> {
        self.edges(face_id).filter(|&edge_id| self.root(edge_id) == vert_id || self.toor(edge_id) == vert_id).collect_tuple().map(|(a, b)| if self.next(a) == b { [a, b] } else { [b, a] })
    }

    /// The shared half-edge pair of two faces, if any.
    #[must_use]
    pub fn edge_between_faces(&self, id_a: FaceKey<M>, id_b: FaceKey<M>) -> Option<(EdgeKey<M>, EdgeKey<M>)> {
        self.edges(id_a).map(|edge_id| (edge_id, self.twin(edge_id))).find(|&(_, twin_id)| self.face_of(twin_id) == Some(id_b))
    }

    /// The corner positions of a triangle (`None` if the face is not a triangle).
    #[must_use]
    pub fn triangle(&self, id: FaceKey<M>) -> Option<[Vector3D; 3]> {
        self.vertices(id).map(|v| self.position(v)).collect_array()
    }

    /// Twice the vector area (Newell's method): along the normal, with twice the area as length.
    #[must_use]
    pub fn vector_area(&self, id: FaceKey<M>) -> Vector3D {
        // Relative to the first corner, to avoid cancellation far from the origin.
        let first = self.frep(id);
        let origin = self.position(self.root(first));
        // A triangle: the two terms at the first corner are zero, which leaves one cross product (the same sum).
        let (second, third) = (self.next(first), self.next(self.next(first)));
        if self.next(third) == first {
            let u = self.position(self.root(second)) - origin;
            let v = self.position(self.root(third)) - origin;
            return Vector3D::zeros() + u.cross(&v);
        }
        self.edges(id).fold(Vector3D::zeros(), |sum, edge_id| {
            let u = self.position(self.root(edge_id)) - origin;
            let v = self.position(self.toor(edge_id)) - origin;
            sum + u.cross(&v)
        })
    }
}

impl<M: Tag> HasPosition<FACE, M> for Mesh<M> {
    // The vertex average (may lie outside a concave face).
    fn position(&self, id: FaceKey<M>) -> Vector3D {
        math::mean(self.edges(id).map(|edge_id| self.position(self.root(edge_id))))
    }
}

impl<M: Tag> HasNormal<FACE, M> for Mesh<M> {
    fn normal(&self, id: FaceKey<M>) -> Vector3D {
        // Robust for non-planar faces; zero-area faces get a zero normal instead of NaN.
        self.vector_area(id).try_normalize(1e-300).unwrap_or_else(Vector3D::zeros)
    }
}

impl<M: Tag> HasSize<FACE, M> for Mesh<M> {
    fn size(&self, id: FaceKey<M>) -> f64 {
        self.vector_area(id).magnitude() / 2.0
    }
}

impl<M: Tag> HasVertices<FACE, M> for Mesh<M> {
    fn vertices(&self, id: FaceKey<M>) -> impl Iterator<Item = VertKey<M>> {
        self.edges(id).map(|edge_id| self.root(edge_id))
    }
}

impl<M: Tag> HasEdges<FACE, M> for Mesh<M> {
    fn edges(&self, id: FaceKey<M>) -> impl Iterator<Item = EdgeKey<M>> {
        let start = self.frep(id);
        Circulate { mesh: self, start, current: Some(start), step: |mesh: &Self, edge| mesh.next(edge) }
    }
}

impl<M: Tag> HasNeighbors<FACE, M> for Mesh<M> {
    fn neighbors(&self, id: FaceKey<M>) -> impl Iterator<Item = FaceKey<M>> {
        self.edges(id).filter_map(|edge_id| self.face_of(self.twin(edge_id)))
    }
}
