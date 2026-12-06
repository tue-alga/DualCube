//! A triangle mesh as the input of intrinsic triangulations: the mesh itself as an `Intrinsic`, with its vertices and
//! halfedges numbered densely, so that triangulations made from it (by splits and flips) can be related back to the
//! keys, positions and faces of the mesh.

use super::{Intrinsic, Location};
use crate::prelude::*;

/// A triangle mesh as an intrinsic triangulation: vertex `i` is `verts[i]` and halfedge `h` is `edges[h]` (in the order
/// of `Mesh::vert_ids` and `Mesh::edge_ids`), with the positions of the vertices and the normals of the faces.
#[derive(Clone, Debug)]
pub struct InputMesh<M: Tag> {
    pub triangulation: Intrinsic,
    pub verts: Vec<VertKey<M>>,
    pub vert_index: ids::DenseIndex<VERT, M>,
    pub edges: Vec<EdgeKey<M>>,
    pub edge_index: ids::DenseIndex<EDGE, M>,
    /// The position of every vertex (by index).
    pub positions: Vec<[f64; 3]>,
    // The face of every halfedge, and the normal of every face (by the slot of its key).
    faces: Vec<FaceKey<M>>,
    normals: Vec<Vector3D>,
}

impl<M: Tag> InputMesh<M> {
    /// The mesh (closed, triangular) as an intrinsic triangulation, with the lengths of its edges.
    #[must_use]
    pub fn new(mesh: &Mesh<M>) -> Self {
        let verts = mesh.vert_ids();
        let vert_index = ids::DenseIndex::of(&verts);
        let edges = mesh.edge_ids();
        let edge_index = ids::DenseIndex::of(&edges);
        let next = edges.iter().map(|&e| edge_index[&mesh.next(e)]).collect();
        let twin = edges.iter().map(|&e| edge_index[&mesh.twin(e)]).collect();
        let root = edges.iter().map(|&e| vert_index[&mesh.root(e)]).collect();
        let length = edges.iter().map(|&e| (mesh.position(mesh.toor(e)) - mesh.position(mesh.root(e))).norm()).collect();
        let positions = verts
            .iter()
            .map(|&v| {
                let p = mesh.position(v);
                [p.x, p.y, p.z]
            })
            .collect();
        let faces = edges.iter().map(|&e| mesh.face(e)).collect();
        let mut normals = vec![Vector3D::zeros(); mesh.faces.slots()];
        for f in mesh.face_ids() {
            normals[f.index()] = mesh.normal(f);
        }
        Self { triangulation: Intrinsic::new(next, twin, root, length), verts, vert_index, edges, edge_index, positions, faces, normals }
    }

    /// The face of the mesh of halfedge `h`.
    #[must_use]
    pub fn face(&self, h: usize) -> FaceKey<M> {
        self.faces[h]
    }

    /// The normal of a face of the mesh (as `Mesh::normal`).
    #[must_use]
    pub fn normal(&self, f: FaceKey<M>) -> Vector3D {
        self.normals[f.index()]
    }

    /// The edge of the mesh that the edge of `h` (of a triangulation `t` made from this one) lies along, or along a
    /// part of, as its vertices in the direction of `h`.
    #[must_use]
    pub fn edge_along(&self, t: &Intrinsic, h: usize) -> Option<(VertKey<M>, VertKey<M>)> {
        let input = &self.triangulation;
        let e = t.over_input(h).ok()?;
        // The position of a vertex of the triangulation along the input edge.
        let along = |v: usize| match t.location(v) {
            Location::Vertex(x) if x == input.root(e) => Some(0.),
            Location::Vertex(x) if x == input.tip(e) => Some(1.),
            Location::Edge(x, s) if x == e => Some(s),
            _ => None,
        };
        let (a, b) = (self.verts[input.root(e)], self.verts[input.tip(e)]);
        if along(t.root(h))? < along(t.tip(h))? { Some((a, b)) } else { Some((b, a)) }
    }
}
