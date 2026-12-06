//! Half-edge queries: endpoints, twin, next, face, vector, and angles.

use crate::prelude::*;

impl<M: Tag> Mesh<M> {
    #[must_use]
    pub fn root(&self, id: EdgeKey<M>) -> VertKey<M> {
        self.edge_root.get(id).unwrap_or_else(|| panic!("{id:?} has no root"))
    }

    #[must_use]
    pub fn toor(&self, id: EdgeKey<M>) -> VertKey<M> {
        self.root(self.twin(id))
    }

    /// The other half-edge of the edge: the key next to `id` (see [`Mesh`]).
    #[must_use]
    #[inline]
    pub fn twin(&self, id: EdgeKey<M>) -> EdgeKey<M> {
        EdgeKey::new(id.raw() ^ 1)
    }

    /// The one of `id` and its twin with the smaller key (one half-edge per edge): the even one.
    #[must_use]
    #[inline]
    pub fn canonical(&self, id: EdgeKey<M>) -> EdgeKey<M> {
        EdgeKey::new(id.raw() & !1)
    }

    #[must_use]
    pub fn next(&self, id: EdgeKey<M>) -> EdgeKey<M> {
        self.edge_next.get(id).unwrap_or_else(|| panic!("{id:?} has no next"))
    }

    /// The face of the half-edge; panics for a boundary half-edge (see [`Mesh::face_of`]).
    #[must_use]
    pub fn face(&self, id: EdgeKey<M>) -> FaceKey<M> {
        self.edge_face.get(id).unwrap_or_else(|| panic!("{id:?} has no face"))
    }

    /// The face of the half-edge, `None` for a boundary half-edge.
    #[must_use]
    pub fn face_of(&self, id: EdgeKey<M>) -> Option<FaceKey<M>> {
        self.edge_face.get(id)
    }

    /// Whether the half-edge lies on a boundary of the surface, outside it (it has no face; see [`Mesh::from_open`]).
    #[must_use]
    pub fn is_boundary(&self, id: EdgeKey<M>) -> bool {
        !self.edge_face.contains(id)
    }

    /// The point at fraction `offset` along the edge.
    #[must_use]
    pub fn midpoint_offset<T>(&self, edge_id: EdgeKey<M>, offset: T) -> Vector3D
    where
        T: Into<f64>,
    {
        self.position(self.root(edge_id)) + self.vector(edge_id) * offset.into()
    }

    #[must_use]
    pub fn vector(&self, id: EdgeKey<M>) -> Vector3D {
        self.position(self.toor(id)) - self.position(self.root(id))
    }

    /// The angle (radians) between edges `u` and `v`.
    #[must_use]
    pub fn angle(&self, u: EdgeKey<M>, v: EdgeKey<M>) -> f64 {
        self.vector(u).angle(&self.vector(v))
    }
}

impl<M: Tag> HasPosition<EDGE, M> for Mesh<M> {
    fn position(&self, id: EdgeKey<M>) -> Vector3D {
        self.midpoint_offset(id, 0.5)
    }
}

impl<M: Tag> HasNormal<EDGE, M> for Mesh<M> {
    fn normal(&self, id: EdgeKey<M>) -> Vector3D {
        HasFaces::<EDGE, M>::faces(self, id).map(|face| self.normal(face)).sum::<Vector3D>().normalize()
    }
}

impl<M: Tag> HasSize<EDGE, M> for Mesh<M> {
    fn size(&self, id: EdgeKey<M>) -> f64 {
        self.vector(id).magnitude()
    }
}

impl<M: Tag> HasVertices<EDGE, M> for Mesh<M> {
    fn vertices(&self, id: EdgeKey<M>) -> impl Iterator<Item = VertKey<M>> {
        [self.root(id), self.toor(id)].into_iter()
    }
}

impl<M: Tag> HasFaces<EDGE, M> for Mesh<M> {
    fn faces(&self, id: EdgeKey<M>) -> impl Iterator<Item = FaceKey<M>> {
        // (One face on a boundary.)
        [self.face_of(id), self.face_of(self.twin(id))].into_iter().flatten()
    }
}

/// The half-edges reached from `start` by repeating `step` until it returns to `start` (`start` first): the half-edges
/// around a vertex or a face.
pub(crate) struct Circulate<'a, M: Tag, F> {
    pub(crate) mesh: &'a Mesh<M>,
    pub(crate) start: EdgeKey<M>,
    pub(crate) current: Option<EdgeKey<M>>,
    pub(crate) step: F,
}

impl<M: Tag, F: Fn(&Mesh<M>, EdgeKey<M>) -> EdgeKey<M>> Iterator for Circulate<'_, M, F> {
    type Item = EdgeKey<M>;

    #[inline]
    fn next(&mut self) -> Option<EdgeKey<M>> {
        let current = self.current?;
        let next = (self.step)(self.mesh, current);
        self.current = (next != self.start).then_some(next);
        Some(current)
    }
}

// The other edges of the face of the edge, in order.
impl<M: Tag> HasNeighbors<EDGE, M> for Mesh<M> {
    fn neighbors(&self, id: EdgeKey<M>) -> impl Iterator<Item = EdgeKey<M>> {
        let mut cur = id;
        std::iter::from_fn(move || {
            cur = self.next(cur);
            if cur == id { None } else { Some(cur) }
        })
    }
}
