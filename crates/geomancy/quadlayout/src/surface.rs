//! Points on the surface: at a vertex, on an edge, or inside a face.

use crate::V3;
use crate::mesh::{Edge, Face, Mesh, Triangles, Vert};
use mehsh::prelude::{HasFaces, HasPosition};

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Point {
    Vertex(Vert),
    /// On edge `e` at `t` from its root (`mesh.root(e)`) to its other end, strictly between them.
    Edge(Edge, f64),
    /// Inside face `f`, with barycentric coordinates (all positive) for its corners (`Triangles::corners`).
    Face(Face, [f64; 3]),
}

/// An exact key for a point (equal points have equal keys).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Key {
    Vertex(Vert),
    Edge(Edge, u64),
    Face(Face, u64, u64),
}

impl Point {
    pub fn key(&self) -> Key {
        match *self {
            Point::Vertex(v) => Key::Vertex(v),
            Point::Edge(e, t) => Key::Edge(e, t.to_bits()),
            Point::Face(f, b) => Key::Face(f, b[0].to_bits(), b[1].to_bits()),
        }
    }

    pub fn position(&self, mesh: &Mesh) -> V3 {
        match *self {
            Point::Vertex(v) => mesh.position(v),
            Point::Edge(e, t) => {
                let [a, b] = mesh.ends(e);
                mesh.position(a) * (1. - t) + mesh.position(b) * t
            }
            Point::Face(f, b) => {
                let [p, q, r] = mesh.corner_positions(f);
                p * b[0] + q * b[1] + r * b[2]
            }
        }
    }

    /// The faces that contain this point.
    pub fn faces(&self, mesh: &Mesh) -> Vec<Face> {
        match *self {
            Point::Vertex(v) => mesh.faces(v).collect(),
            Point::Edge(e, _) => mesh.faces(e).collect(),
            Point::Face(f, _) => vec![f],
        }
    }

    /// Barycentric coordinates in face `f` (`None` if it is not in `f`).
    pub fn bary_in(&self, mesh: &Mesh, f: Face) -> Option<[f64; 3]> {
        let face = mesh.corners(f);
        match *self {
            Point::Vertex(v) => {
                let i = face.iter().position(|&x| x == v)?;
                let mut b = [0.; 3];
                b[i] = 1.;
                Some(b)
            }
            Point::Edge(e, t) => {
                mesh.side(f, e)?;
                let [a, c] = mesh.ends(e);
                let mut b = [0.; 3];
                b[face.iter().position(|&x| x == a)?] = 1. - t;
                b[face.iter().position(|&x| x == c)?] = t;
                Some(b)
            }
            Point::Face(g, b) => (g == f).then_some(b),
        }
    }

    /// Whether the point lies on (the closure of) edge `e`.
    pub fn on_edge(&self, mesh: &Mesh, e: Edge) -> bool {
        match *self {
            Point::Vertex(v) => mesh.ends(e).contains(&v),
            Point::Edge(g, _) => g == e,
            Point::Face(..) => false,
        }
    }

    /// The point with barycentric coordinates `b` in face `f`; coordinates below `eps` become zero (the point then lies
    /// on an edge or at a vertex).
    pub fn from_bary(mesh: &Mesh, f: Face, b: [f64; 3], eps: f64) -> Point {
        let mut b = b.map(|x| if x < eps { 0. } else { x });
        let sum: f64 = b.iter().sum();
        if sum <= 0. {
            return Point::Face(f, [1. / 3.; 3]);
        }
        b = b.map(|x| x / sum);
        let nonzero: Vec<usize> = (0..3).filter(|&i| b[i] > 0.).collect();
        let face = mesh.corners(f);
        match nonzero.len() {
            1 => Point::Vertex(face[nonzero[0]]),
            2 => {
                let (i, j) = (nonzero[0], nonzero[1]);
                // (The side between corners i and j.)
                let side = if (i + 1) % 3 == j { i } else { j };
                let e = mesh.sides(f)[side];
                let [a, _] = mesh.ends(e);
                let t = if face[i] == a { b[j] } else { b[i] };
                Point::Edge(e, t)
            }
            _ => Point::Face(f, b),
        }
    }
}
