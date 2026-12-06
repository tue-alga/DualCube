//! Local changes of the connectivity: splitting edges and faces, and replacing a set of faces.

use crate::prelude::*;

impl<M: Tag> Mesh<M> {
    /// Makes `cycle` (half-edges with their roots, in order) the boundary of `face`, with the first as its
    /// representative.
    fn set_face(&mut self, face: FaceKey<M>, cycle: &[(EdgeKey<M>, VertKey<M>)]) {
        self.face_repr.insert(face, cycle[0].0);
        for (i, &(edge, root)) in cycle.iter().enumerate() {
            self.edge_root.insert(edge, root);
            self.edge_face.insert(edge, face);
            self.edge_next.insert(edge, cycle[(i + 1) % cycle.len()].0);
        }
    }

    /// Splits the edge between two triangles at a new vertex (at the origin; the caller places it).
    pub fn split_edge(&mut self, edge_id: EdgeKey<M>) -> (VertKey<M>, [FaceKey<M>; 4]) {
        for face in self.faces(edge_id).collect_vec() {
            assert_eq!(self.vertices(face).count(), 3, "split_edge only supports triangular faces");
        }
        // Triangles a-b-0 and b-a-1 become a-x-0, x-a-1, x-b-0 (`f_2`), and b-x-1 (`f_3`).
        let (e_ab, e_ba) = (edge_id, self.twin(edge_id));
        let (e_b0, e_a1) = (self.next(e_ab), self.next(e_ba));
        let (e_0a, e_1b) = (self.next(e_b0), self.next(e_a1));
        let (v_a, v_b, v_0, v_1) = (self.root(e_ab), self.root(e_b0), self.root(e_0a), self.root(e_1b));
        let (f_0, f_1) = (self.face(e_ab), self.face(e_ba));
        let f_2 = self.add_face();
        let f_3 = self.add_face();
        let (e_bx, e_xb) = self.add_edge_pair();
        let (e_0x, e_x0) = self.add_edge_pair();
        let (e_1x, e_x1) = self.add_edge_pair();
        let v_x = self.add_vertex(Vector3D::zeros());

        self.set_face(f_0, &[(e_0a, v_0), (e_ab, v_a), (e_x0, v_x)]);
        self.set_face(f_1, &[(e_a1, v_a), (e_1x, v_1), (e_ba, v_x)]);
        self.set_face(f_2, &[(e_b0, v_b), (e_0x, v_0), (e_xb, v_x)]);
        self.set_face(f_3, &[(e_1b, v_1), (e_bx, v_b), (e_x1, v_x)]);
        for (v, e) in [(v_x, e_ba), (v_b, e_b0), (v_a, e_a1), (v_0, e_0x), (v_1, e_1x)] {
            self.vert_repr.insert(v, e);
        }
        (v_x, [f_0, f_1, f_2, f_3])
    }

    /// Splits the triangle into three at a new vertex (at the origin; the caller places it).
    pub fn split_face(&mut self, face_id: FaceKey<M>) -> (VertKey<M>, [FaceKey<M>; 3]) {
        let edges = self.edges(face_id).collect_vec();
        assert_eq!(edges.len(), 3, "split_face only supports triangular faces");
        let [e_01, e_12, e_20] = [edges[0], edges[1], edges[2]];
        let [v_0, v_1, v_2] = [e_01, e_12, e_20].map(|e| self.root(e));
        // `f_0` keeps the original key.
        let f_0 = face_id;
        let f_1 = self.add_face();
        let f_2 = self.add_face();
        let (e_x0, e_0x) = self.add_edge_pair();
        let (e_x1, e_1x) = self.add_edge_pair();
        let (e_x2, e_2x) = self.add_edge_pair();
        let v_x = self.add_vertex(Vector3D::zeros());

        self.set_face(f_0, &[(e_01, v_0), (e_1x, v_1), (e_x0, v_x)]);
        self.set_face(f_1, &[(e_12, v_1), (e_2x, v_2), (e_x1, v_x)]);
        self.set_face(f_2, &[(e_20, v_2), (e_0x, v_0), (e_x2, v_x)]);
        for (v, e) in [(v_x, e_x0), (v_0, e_0x), (v_1, e_1x), (v_2, e_2x)] {
            self.vert_repr.insert(v, e);
        }
        (v_x, [f_0, f_1, f_2])
    }
}
