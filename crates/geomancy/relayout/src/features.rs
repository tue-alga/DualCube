//! Sharp features: the edges of the target mesh whose dihedral angle is at least a threshold (creases). A layout follows
//! them when every crease runs along its arcs; crease length inside a patch (the patch folds over it) is not seen by
//! the distortion, which measures every triangle in its own plane, so it is measured here: `energy::Setup::features`
//! makes a patch pay for the crease length inside it, and `relocate` also tries moving arcs and corners onto creases.

use crate::mesh::{Edge, Face, Mesh, Triangles, Vert};
use crate::{Set, cut::Cut, surface::Point};
use mehsh::prelude::{HasFaces, HasPosition};

#[derive(Clone, Debug)]
pub struct Features {
    /// Per edge of the mesh (by `Triangles::edge_index`): whether it is sharp.
    sharp: Vec<bool>,
    /// Per vertex (by its index), its sharp edges.
    vertex_sharp: Vec<Vec<Edge>>,
    /// The total length of the sharp edges.
    pub length: f64,
    /// The vertices where creases meet or end, or turn by more than 30 degrees (where corners of the layout belong).
    pub corners: Set<Vert>,
    /// Per face, edge and vertex (by index): whether it touches a vertex on a crease (see `near`).
    near_face: Vec<bool>,
    near_edge: Vec<bool>,
    near_vertex: Vec<bool>,
    mesh: Mesh,
}

impl Features {
    /// The edges whose normals differ by at least `angle` degrees, on crease curves (chains of them, split where
    /// creases meet or end) at least `min_length` times the root of the area of the surface long (shorter ones are
    /// noise of a coarse mesh). Boundary edges are sharp.
    pub fn new(mesh: &Mesh, angle: f64, min_length: f64) -> Self {
        let normal = |f: Face| {
            let [a, b, c] = mesh.corner_positions(f);
            (b - a).cross(&(c - a)).normalize()
        };
        let threshold = angle.to_radians().cos();
        let edges = mesh.edge_list();
        let mut sharp = vec![false; mesh.nr_edge_slots()];
        for &e in &edges {
            let faces: Vec<Face> = mesh.faces(e).collect();
            sharp[mesh.edge_index(e)] = match faces.as_slice() {
                [f, g] => normal(*f).dot(&normal(*g)) <= threshold,
                _ => true,
            };
        }
        let other = |e: Edge, v: Vert| {
            let [a, b] = mesh.ends(e);
            if a == v { b } else { a }
        };
        let length_of = |e: Edge| mesh.vector(e).norm();
        // The crease curves: chains of sharp edges through vertices with two of them.
        let mut at: Vec<Vec<Edge>> = vec![vec![]; mesh.verts.slots()];
        for &e in &edges {
            if sharp[mesh.edge_index(e)] {
                for v in mesh.ends(e) {
                    at[v.index()].push(e);
                }
            }
        }
        let floor = min_length * mesh.area().sqrt();
        let mut seen = vec![false; mesh.nr_edge_slots()];
        for &start in &edges {
            if !sharp[mesh.edge_index(start)] || seen[mesh.edge_index(start)] {
                continue;
            }
            // (Grow the chain both ways while the vertex has two sharp edges.)
            let mut chain = vec![start];
            seen[mesh.edge_index(start)] = true;
            for end in mesh.ends(start) {
                let (mut v, mut e) = (end, start);
                while at[v.index()].len() == 2 {
                    let Some(&next) = at[v.index()].iter().find(|&&f| f != e) else { break };
                    if seen[mesh.edge_index(next)] {
                        break;
                    }
                    seen[mesh.edge_index(next)] = true;
                    chain.push(next);
                    v = other(next, v);
                    e = next;
                }
            }
            let length: f64 = chain.iter().map(|&e| length_of(e)).sum();
            if length < floor {
                for e in chain {
                    sharp[mesh.edge_index(e)] = false;
                }
            }
        }
        let mut vertex_sharp = vec![vec![]; mesh.verts.slots()];
        let mut length = 0.;
        for &e in &edges {
            if sharp[mesh.edge_index(e)] {
                for v in mesh.ends(e) {
                    vertex_sharp[v.index()].push(e);
                }
                length += length_of(e);
            }
        }
        let corners = mesh
            .vert_ids()
            .into_iter()
            .filter(|&v| match vertex_sharp[v.index()].as_slice() {
                [] => false,
                [e, f] => {
                    let (p, q) = (mesh.position(other(*e, v)) - mesh.position(v), mesh.position(other(*f, v)) - mesh.position(v));
                    // (Straight on: the edges point opposite ways.)
                    p.normalize().dot(&q.normalize()) > -(30f64.to_radians().cos())
                }
                _ => true,
            })
            .collect();
        let mut near_face = vec![false; mesh.faces.slots()];
        for f in mesh.face_ids() {
            near_face[f.index()] = mesh.corners(f).iter().any(|v| !vertex_sharp[v.index()].is_empty());
        }
        let mut near_edge = vec![false; mesh.nr_edge_slots()];
        for &e in &edges {
            near_edge[mesh.edge_index(e)] = mesh.faces(e).any(|f| near_face[f.index()]);
        }
        let mut near_vertex = vec![false; mesh.verts.slots()];
        for v in mesh.vert_ids() {
            near_vertex[v.index()] = mesh.faces(v).any(|f| near_face[f.index()]);
        }
        Self { sharp, vertex_sharp, length, corners, near_face, near_edge, near_vertex, mesh: mesh.clone() }
    }

    fn is_sharp(&self, e: Edge) -> bool {
        self.sharp[self.mesh.edge_index(e)]
    }

    /// Whether a vertex lies on a crease.
    pub fn on(&self, v: Vert) -> bool {
        !self.vertex_sharp[v.index()].is_empty()
    }

    /// The shortest path along creases from vertex `from` to vertex `to` (both included) through the vertices that are
    /// `allowed` (between them).
    pub fn path(&self, from: Vert, to: Vert, allowed: impl Fn(Vert) -> bool) -> Option<Vec<Vert>> {
        let successors = |&v: &Vert, _: Option<&()>, out: &mut Vec<(Vert, f64, ())>| {
            for &e in &self.vertex_sharp[v.index()] {
                let [a, b] = self.mesh.ends(e);
                let w = if a == v { b } else { a };
                if w == to || allowed(w) {
                    out.push((w, self.mesh.vector(e).norm(), ()));
                }
            }
        };
        fastar::Search::new().run([(from, 0.)], successors, |_| 0., |&v| v == to).ok().map(|path| path.nodes)
    }

    /// Whether a point is at most a triangle away from a crease (in a face, or on an edge of a face, with a vertex on
    /// it): a corner there is shaped by the crease.
    pub fn near(&self, point: Point) -> bool {
        match point {
            Point::Vertex(v) => self.near_vertex[v.index()],
            Point::Edge(e, _) => self.near_edge[self.mesh.edge_index(e)],
            Point::Face(f, _) => self.near_face[f.index()],
        }
    }

    /// Whether the straight piece between two points lies on a sharp edge.
    pub fn on_sharp(&self, a: Point, b: Point) -> bool {
        match (a, b) {
            (Point::Vertex(u), Point::Vertex(v)) => self.mesh.edge_between_verts(u, v).is_some_and(|(e, _)| self.is_sharp(self.mesh.edge(e))),
            (Point::Vertex(u), Point::Edge(e, _)) | (Point::Edge(e, _), Point::Vertex(u)) => self.is_sharp(e) && self.mesh.ends(e).contains(&u),
            (Point::Edge(e, _), Point::Edge(f, _)) => e == f && self.is_sharp(e),
            _ => false,
        }
    }

    /// The crease length inside patch `p` (on edges of the cut between two of its triangles).
    pub fn inside(&self, cut: &Cut, p: usize) -> f64 {
        let mut length = 0.;
        for &t in &cut.patch_triangles[p] {
            let tri = cut.triangles[t];
            for k in 0..3 {
                let (u, v) = (tri[k], tri[(k + 1) % 3]);
                if cut.constrained.contains(&(u.min(v), u.max(v))) {
                    continue;
                }
                if self.on_sharp(cut.origins[u], cut.origins[v]) {
                    // (Each inner edge is seen from both of its triangles.)
                    length += (cut.positions[u] - cut.positions[v]).norm() / 2.;
                }
            }
        }
        length
    }

    /// The fraction of the crease length that runs along the arcs of the layout (1 if there are no creases).
    pub fn followed(&self, cut: &Cut) -> f64 {
        if self.length <= 0. {
            return 1.;
        }
        let inside: f64 = (0..cut.patch_triangles.len()).map(|p| self.inside(cut, p)).sum();
        (1. - inside / self.length).max(0.)
    }
}
