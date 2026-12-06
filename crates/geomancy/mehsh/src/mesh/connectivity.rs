//! The half-edge mesh, its typed keys, its errors, and the traits for element queries.

use crate::prelude::*;
use serde::{Deserialize, Serialize};
use std::fmt::Debug;

#[derive(Default, Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct VERT;
pub type VertKey<M> = ids::Key<VERT, M>;

#[derive(Default, Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct FACE;
pub type FaceKey<M> = ids::Key<FACE, M>;

#[derive(Default, Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct EDGE;
pub type EdgeKey<M> = ids::Key<EDGE, M>;

/// A mesh with the maps from the indices of its input vertices and faces to their keys.
pub type MeshWithMaps<M> = (Mesh<M>, ids::IdMap<VERT, M>, ids::IdMap<FACE, M>);

/// Why a mesh could not be built or an operation failed.
#[derive(Debug, Clone)]
pub enum MeshError<M> {
    NoTwin(VertKey<M>, VertKey<M>),
    DuplicateEdge(VertKey<M>, VertKey<M>),
    NotConnected(usize),
    NotTriangles,
    Invalid(String),
    FaceNotPolygon(FaceKey<M>),
    FaceNotSimple(FaceKey<M>),
}

impl<M> std::fmt::Display for MeshError<M> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoTwin(a, b) => write!(f, "the edge from {a} to {b} has no twin: the surface is not closed"),
            Self::DuplicateEdge(a, b) => write!(f, "the edge from {a} to {b} is used twice: the faces are not consistently oriented, or the surface is not manifold"),
            Self::NotConnected(parts) => write!(f, "the surface consists of {parts} separate parts; it must be a single connected surface"),
            Self::NotTriangles => write!(f, "the mesh is not a triangle mesh"),
            Self::Invalid(reason) => write!(f, "{reason}"),
            Self::FaceNotPolygon(face) => write!(f, "{face} is not a polygon (less than 3 vertices)"),
            Self::FaceNotSimple(face) => write!(f, "{face} is not simple (edges intersect)"),
        }
    }
}

impl<M: Debug> std::error::Error for MeshError<M> {}

/// Bounds on the marker type that distinguishes meshes (and their keys) at compile time.
pub trait Tag: Default + Debug + Clone + Copy + PartialEq + Eq + std::hash::Hash + Send + Sync {}
impl<T> Tag for T where T: Default + Debug + Clone + Copy + PartialEq + Eq + std::hash::Hash + Send + Sync {}

/// An orientable 2-manifold polygon mesh, stored as a doubly connected edge list (half-edges) of
/// [Muller & Preparata 1978](https://doi.org/10.1016/0304-3975(78)90051-8). Closed, except when built by
/// [`Mesh::from_open`]: then every boundary edge has a boundary half-edge without a face, linked to the next one along
/// its boundary. The algorithms (refinement, intrinsic triangulations, ...) need closed meshes.
///
/// The two half-edges of an edge have consecutive keys (as in OpenMesh): the twin of half-edge `2k` is `2k + 1`, and
/// the other way around, so twins need no table (see [`Mesh::add_edge_pair`]).
#[derive(Default, Clone, Debug, Serialize, Deserialize)]
pub struct Mesh<M: Tag> {
    pub verts: ids::IdxMap<VERT, M, Vector3D>,
    pub edges: ids::IdxMap<EDGE, M, u8>,
    pub faces: ids::IdxMap<FACE, M, u8>,
    pub edge_root: ids::AssMap<EDGE, VERT, M>,
    pub edge_face: ids::AssMap<EDGE, FACE, M>,
    pub edge_next: ids::AssMap<EDGE, EDGE, M>,
    pub vert_repr: ids::AssMap<VERT, EDGE, M>,
    pub face_repr: ids::AssMap<FACE, EDGE, M>,
}

impl<M: Tag> Mesh<M> {
    /// The same mesh under another tag.
    pub fn convert<T: Tag>(other: &Mesh<T>) -> Self {
        Self { verts: ids::IdxMap::convert(&other.verts), edges: ids::IdxMap::convert(&other.edges), faces: ids::IdxMap::convert(&other.faces), edge_root: ids::AssMap::convert(&other.edge_root), edge_face: ids::AssMap::convert(&other.edge_face), edge_next: ids::AssMap::convert(&other.edge_next), vert_repr: ids::AssMap::convert(&other.vert_repr), face_repr: ids::AssMap::convert(&other.face_repr) }
    }

    pub fn add_vertex(&mut self, pos: Vector3D) -> VertKey<M> {
        self.verts.insert(pos)
    }

    /// Adds the two half-edges of a new edge: twins, with consecutive keys (the first even).
    pub fn add_edge_pair(&mut self) -> (EdgeKey<M>, EdgeKey<M>) {
        let (a, b) = (self.edges.insert(0), self.edges.insert(0));
        debug_assert!(a.raw() % 2 == 0 && b.raw() == a.raw() + 1, "half-edges come in pairs");
        (a, b)
    }

    pub fn add_face(&mut self) -> FaceKey<M> {
        self.faces.insert(0)
    }

    #[must_use]
    pub fn nr_verts(&self) -> usize {
        self.verts.len()
    }

    /// The number of half-edges.
    #[must_use]
    pub fn nr_edges(&self) -> usize {
        self.edges.len()
    }

    #[must_use]
    pub fn nr_faces(&self) -> usize {
        self.faces.len()
    }

    #[must_use]
    pub fn vert_ids(&self) -> Vec<VertKey<M>> {
        self.verts.ids().collect()
    }

    #[must_use]
    pub fn edge_ids(&self) -> Vec<EdgeKey<M>> {
        self.edges.ids().collect()
    }

    pub fn edge_ids_iter(&self) -> impl Iterator<Item = EdgeKey<M>> {
        self.edges.ids()
    }

    #[must_use]
    pub fn face_ids(&self) -> Vec<FaceKey<M>> {
        self.faces.ids().collect()
    }

    /// Whether the surface has no boundary (see [`Mesh::from_open`]).
    #[must_use]
    pub fn is_closed(&self) -> bool {
        self.edges.ids().all(|edge| !self.is_boundary(edge))
    }

    pub fn neighbor_function_edgegraph(&self) -> impl Fn(EdgeKey<M>) -> Vec<EdgeKey<M>> + '_ {
        |e_id| vec![self.next(e_id), self.next(self.next(e_id)), self.twin(e_id)]
    }

    /// The axis-aligned bounding box, as its minimum and maximum corners.
    #[must_use]
    pub fn aabb(&self) -> (Vector3D, Vector3D) {
        geom::bounds(self.verts.vals().copied())
    }

    /// The length of the diagonal of the axis-aligned bounding box.
    #[must_use]
    pub fn diagonal(&self) -> f64 {
        let (min, max) = self.aabb();
        (max - min).norm()
    }

    /// The scale and translation that map the bounding box into a cube of half size 20 centered at the origin.
    #[must_use]
    pub fn scale_translation(&self) -> (f64, Vector3D) {
        let scale = 20. * (1. / self.max_dim());
        (scale, -scale * self.center())
    }

    /// The center of the axis-aligned bounding box.
    #[must_use]
    pub fn center(&self) -> Vector3D {
        let (min, max) = self.aabb();
        (min + max) / 2.0
    }

    /// Half the largest extent of the axis-aligned bounding box.
    #[must_use]
    pub fn max_dim(&self) -> f64 {
        let (min, max) = self.aabb();
        ((max - min) / 2.0).max()
    }
}

pub trait SetPosition<K, M> {
    fn set_position(&mut self, id: ids::Key<K, M>, pos: Vector3D);
}

pub trait HasPosition<K, M> {
    #[must_use]
    fn position(&self, id: ids::Key<K, M>) -> Vector3D;
}

pub trait HasNormal<K, M> {
    #[must_use]
    fn normal(&self, id: ids::Key<K, M>) -> Vector3D;
}

pub trait HasSize<K, M> {
    #[must_use]
    fn size(&self, id: ids::Key<K, M>) -> f64;
}

pub trait HasVertices<K, M> {
    fn vertices(&self, id: ids::Key<K, M>) -> impl Iterator<Item = VertKey<M>>;
}

pub trait HasEdges<K, M> {
    fn edges(&self, id: ids::Key<K, M>) -> impl Iterator<Item = EdgeKey<M>>;
}

pub trait HasFaces<K, M> {
    fn faces(&self, id: ids::Key<K, M>) -> impl Iterator<Item = FaceKey<M>>;
}

pub trait HasNeighbors<K, M> {
    fn neighbors(&self, id: ids::Key<K, M>) -> impl Iterator<Item = ids::Key<K, M>>;
}
