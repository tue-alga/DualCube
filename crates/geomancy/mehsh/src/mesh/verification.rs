//! Consistency checks of the half-edge structure.

use crate::prelude::*;

impl<M: Tag> Mesh<M> {
    /// Asserts that every element has all its attributes set.
    pub fn assert_properties(&self) {
        for edge_id in self.edge_ids() {
            assert!(self.edge_root.contains(edge_id), "{edge_id:?} has no root");
            // (A boundary half-edge has no face, but its twin has.)
            assert!(self.edge_face.contains(edge_id) || self.edge_face.contains(self.twin(edge_id)), "{edge_id:?} and its twin have no face");
            assert!(self.edge_next.contains(edge_id), "{edge_id:?} has no next");
        }
        for vert_id in self.vert_ids() {
            assert!(self.vert_repr.contains(vert_id), "{vert_id:?} has no vrep");
        }
        for face_id in self.face_ids() {
            assert!(self.face_repr.contains(face_id), "{face_id:?} has no frep");
        }
    }

    /// Asserts that all references between elements point to existing elements.
    pub fn assert_references(&self) {
        for edge_id in self.edge_ids() {
            let root_id = self.root(edge_id);
            assert!(self.verts.contains(root_id), "{edge_id:?} has non-existing root ({root_id:?})");
            if let Some(face_id) = self.face_of(edge_id) {
                assert!(self.faces.contains(face_id), "{edge_id:?} has non-existing face ({face_id:?})");
            }
            let next_id = self.next(edge_id);
            assert!(self.edges.contains(next_id), "{edge_id:?} has non-existing next ({next_id:?})");
            let twin_id = self.twin(edge_id);
            assert!(self.edges.contains(twin_id), "{edge_id:?} has non-existing twin ({twin_id:?})");
        }
        for vert_id in self.vert_ids() {
            let repr_id = self.vrep(vert_id);
            assert!(self.edges.contains(repr_id), "{vert_id:?} has non-existing vrep ({repr_id:?})");
        }
        for face_id in self.face_ids() {
            let repr_id = self.frep(face_id);
            assert!(self.edges.contains(repr_id), "{face_id:?} has non-existing frep ({repr_id:?})");
        }
    }

    /// Asserts the half-edge invariants.
    pub fn assert_invariants(&self) {
        for edge_id in self.edge_ids() {
            assert!(self.twin(self.twin(edge_id)) == edge_id, "{edge_id:?}: [this->twin->twin == this] violated");
            assert!(self.root(self.next(self.twin(edge_id))) == self.root(edge_id), "{edge_id:?}: [this->twin->next->root == this->root] violated");
            assert!(self.face_of(self.next(edge_id)) == self.face_of(edge_id), "{edge_id:?}: [this->next->face == this->face] violated");
            // A face has at most all edges, which bounds the walk.
            assert!(std::iter::successors(Some(edge_id), |&e| Some(self.next(e))).skip(1).take(self.nr_edges()).any(|e| e == edge_id), "{edge_id:?}: [this->next->...->next == this] violated");
        }
    }

    /// Checks that every face has at least 3 edges and no self-intersections.
    pub fn is_polygonal(&self) -> Result<(), MeshError<M>> {
        let mut face_edges = Vec::with_capacity(8);
        for face_id in self.faces.ids() {
            face_edges.clear();
            face_edges.extend(self.edges(face_id));
            if face_edges.len() < 3 {
                return Err(MeshError::FaceNotPolygon(face_id));
            }
            // (In a triangle every two edges share a vertex, so none can cross.)
            if face_edges.len() == 3 {
                continue;
            }

            for (i, &edge_a) in face_edges.iter().enumerate() {
                let a_u = self.position(self.root(edge_a));
                let a_v = self.position(self.toor(edge_a));
                for &edge_b in &face_edges[i + 1..] {
                    let b_u = self.position(self.root(edge_b));
                    let b_v = self.position(self.toor(edge_b));
                    if a_u != b_u && a_u != b_v && a_v != b_u && a_v != b_v && geom::segment_intersection_3d(a_u, a_v, b_u, b_v).is_some() {
                        return Err(MeshError::FaceNotSimple(face_id));
                    }
                }
            }
        }
        Ok(())
    }
}
