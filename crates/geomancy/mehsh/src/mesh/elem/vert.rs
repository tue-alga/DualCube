//! Vertex queries: one-ring, angular defect, and normal.

use super::edge::Circulate;
use crate::prelude::*;

impl<M: Tag> Mesh<M> {
    #[must_use]
    pub fn vrep(&self, id: VertKey<M>) -> EdgeKey<M> {
        self.vert_repr.get(id).unwrap_or_else(|| panic!("{id:?} has no vrep"))
    }

    #[must_use]
    pub fn distance(&self, v_a: VertKey<M>, v_b: VertKey<M>) -> f64 {
        self.position(v_a).metric_distance(&self.position(v_b))
    }

    /// The angular defect: 2 pi minus the sum of the angles at the vertex (on a boundary: pi minus that sum, the
    /// geodesic curvature).
    #[must_use]
    pub fn defect(&self, id: VertKey<M>) -> f64 {
        // Between every outgoing edge and the next one around the vertex (in the face of the edge's twin).
        let sum_of_angles = self.edges(id).filter(|&edge_id| !self.is_boundary(self.twin(edge_id))).fold(0., |sum, edge_id| sum + self.angle(edge_id, self.next(self.twin(edge_id))));
        let full = if self.is_boundary_vert(id) { PI } else { 2. * PI };
        full - sum_of_angles
    }

    /// Whether the vertex lies on a boundary of the surface. (Its boundary half-edge represents it.)
    #[must_use]
    pub fn is_boundary_vert(&self, id: VertKey<M>) -> bool {
        self.is_boundary(self.vrep(id))
    }

    /// The half-edges from `id_a` to `id_b` and back, if they are connected.
    #[must_use]
    pub fn edge_between_verts(&self, id_a: VertKey<M>, id_b: VertKey<M>) -> Option<(EdgeKey<M>, EdgeKey<M>)> {
        self.edges(id_a).find(|&edge_id| self.toor(edge_id) == id_b).map(|edge_id| (edge_id, self.twin(edge_id)))
    }
}

impl<M: Tag> SetPosition<VERT, M> for Mesh<M> {
    fn set_position(&mut self, id: VertKey<M>, position: Vector3D) {
        *self.verts.get_mut(id).unwrap_or_else(|| panic!("V:{id:?} not initialized")) = position;
    }
}

impl<M: Tag> HasPosition<VERT, M> for Mesh<M> {
    fn position(&self, id: VertKey<M>) -> Vector3D {
        self.verts.get(id).copied().unwrap_or_else(|| panic!("V:{id:?} not initialized"))
    }
}

impl<M: Tag> HasNormal<VERT, M> for Mesh<M> {
    fn normal(&self, id: VertKey<M>) -> Vector3D {
        self.faces(id).map(|face_id| self.normal(face_id)).sum::<Vector3D>().try_normalize(1e-300).unwrap_or_else(Vector3D::zeros)
    }
}

impl<M: Tag> HasEdges<VERT, M> for Mesh<M> {
    fn edges(&self, id: VertKey<M>) -> impl Iterator<Item = EdgeKey<M>> {
        let start = self.vrep(id);
        Circulate { mesh: self, start, current: Some(start), step: |mesh: &Self, edge| mesh.next(mesh.twin(edge)) }
    }
}

impl<M: Tag> HasFaces<VERT, M> for Mesh<M> {
    fn faces(&self, id: VertKey<M>) -> impl Iterator<Item = FaceKey<M>> {
        self.edges(id).filter_map(|edge_id| self.face_of(edge_id))
    }
}

impl<M: Tag> HasNeighbors<VERT, M> for Mesh<M> {
    fn neighbors(&self, id: VertKey<M>) -> impl Iterator<Item = VertKey<M>> {
        self.edges(id).map(|edge_id| self.root(self.twin(edge_id)))
    }
}
