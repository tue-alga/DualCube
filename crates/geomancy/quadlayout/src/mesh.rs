//! The target surface: a triangle mesh of mehsh (closed, or with boundaries), with the triangle queries used here.

use crate::V3;
use mehsh::prelude::{EdgeKey, FACE, FaceKey, HasEdges, HasPosition, HasVertices, VertKey};

/// The tag of target meshes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct TARGET;

pub type Mesh = mehsh::prelude::Mesh<TARGET>;
pub type Vert = VertKey<TARGET>;
pub type Face = FaceKey<TARGET>;
/// An edge, by the one of its half-edges with the smaller key (see [`Triangles::edge`]).
pub type Edge = EdgeKey<TARGET>;

/// A triangle mesh from vertex positions and triangles (counterclockwise): vertex `i` gets the key with index `i`, and
/// so does triangle `i`.
pub fn new(positions: &[V3], triangles: &[[usize; 3]]) -> Result<Mesh, String> {
    let faces: Vec<Vec<usize>> = triangles.iter().map(|t| t.to_vec()).collect();
    Mesh::from_open(&faces, positions).map(|(mesh, ..)| mesh).map_err(|e| e.to_string())
}

/// A triangle mesh from an OBJ file (polygons are fanned).
pub fn from_obj(path: &std::path::Path) -> Result<Mesh, String> {
    let (positions, polygons) = mehsh::integrations::obj::read_polygons(path)?;
    let triangles: Vec<[usize; 3]> = polygons.iter().flat_map(|p| (1..p.len().saturating_sub(1)).map(move |k| [p[0], p[k], p[k + 1]])).collect();
    new(&positions, &triangles)
}

/// Queries of the triangles of a mesh.
pub trait Triangles {
    /// The corners of face `f`, counterclockwise (in the order of `Mesh::triangle`).
    fn corners(&self, f: Face) -> [Vert; 3];
    fn corner_positions(&self, f: Face) -> [V3; 3];
    /// The edges of the sides of face `f`: side `i` runs from corner `i` to corner `i + 1`.
    fn sides(&self, f: Face) -> [Edge; 3];
    /// The side of face `f` that is edge `e`.
    fn side(&self, f: Face, e: Edge) -> Option<usize>;
    /// The face across side `i` of face `f`.
    fn neighbor(&self, f: Face, i: usize) -> Option<Face>;
    /// The edge of a half-edge: the one of the two with the smaller key.
    fn edge(&self, h: Edge) -> Edge;
    /// The vertices of edge `e`, from its root.
    fn ends(&self, e: Edge) -> [Vert; 2];
    /// Every edge once.
    fn edge_list(&self) -> Vec<Edge>;
    /// A dense index of edge `e`: below [`Triangles::nr_edge_slots`].
    fn edge_index(&self, e: Edge) -> usize;
    fn nr_edge_slots(&self) -> usize;
    fn face_area(&self, f: Face) -> f64;
    fn area(&self) -> f64;
    fn mean_edge_length(&self) -> f64;
}

impl Triangles for Mesh {
    fn corners(&self, f: Face) -> [Vert; 3] {
        let mut corners = self.vertices(f);
        std::array::from_fn(|_| corners.next().expect("a triangle"))
    }

    fn corner_positions(&self, f: Face) -> [V3; 3] {
        self.corners(f).map(|v| self.position(v))
    }

    fn sides(&self, f: Face) -> [Edge; 3] {
        let mut sides = HasEdges::<FACE, TARGET>::edges(self, f);
        std::array::from_fn(|_| self.canonical(sides.next().expect("a triangle")))
    }

    fn side(&self, f: Face, e: Edge) -> Option<usize> {
        self.sides(f).iter().position(|&x| x == e)
    }

    fn neighbor(&self, f: Face, i: usize) -> Option<Face> {
        let h = HasEdges::<FACE, TARGET>::edges(self, f).nth(i)?;
        self.face_of(self.twin(h))
    }

    fn edge(&self, h: Edge) -> Edge {
        self.canonical(h)
    }

    fn ends(&self, e: Edge) -> [Vert; 2] {
        [self.root(e), self.toor(e)]
    }

    fn edge_list(&self) -> Vec<Edge> {
        self.edge_ids_iter().filter(|&h| self.canonical(h) == h).collect()
    }

    fn edge_index(&self, e: Edge) -> usize {
        e.index() / 2
    }

    fn nr_edge_slots(&self) -> usize {
        self.edges.slots().div_ceil(2)
    }

    fn face_area(&self, f: Face) -> f64 {
        let [a, b, c] = self.corner_positions(f);
        (b - a).cross(&(c - a)).norm() / 2.
    }

    fn area(&self) -> f64 {
        self.face_ids().into_iter().map(|f| self.face_area(f)).sum()
    }

    fn mean_edge_length(&self) -> f64 {
        let edges = self.edge_list();
        edges.iter().map(|&e| self.vector(e).norm()).sum::<f64>() / edges.len().max(1) as f64
    }
}
