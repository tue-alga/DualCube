//! Fixtures shared by the tests of this crate: closed triangle meshes and their intrinsic triangulations.

pub(crate) mod common {
    //! Closed triangle meshes for the tests: their intrinsic triangulations, edge paths over them, and the tracing of
    //! straightened paths back onto them.

    // (Each test uses a part of it.)
    #![allow(dead_code)]

    use crate::intrinsic::{Intrinsic, Network, trace_over_input};
    use nalgebra::Vector3;
    use ordered_float::OrderedFloat;
    use rustc_hash::FxHashMap as HashMap;

    pub type Vector3D = Vector3<f64>;

    /// A closed, consistently oriented triangle mesh. Halfedge `3 * f + k` goes from corner `k` to corner `k + 1` of
    /// triangle `f` (the same indices as in its intrinsic triangulation).
    pub struct Mesh {
        pub positions: Vec<Vector3D>,
        pub triangles: Vec<[usize; 3]>,
        halfedges: HashMap<(usize, usize), usize>,
    }

    impl Mesh {
        /// Panics if the mesh is not a closed, consistently oriented manifold.
        pub fn new(positions: Vec<Vector3D>, triangles: Vec<[usize; 3]>) -> Self {
            let mut halfedges = HashMap::default();
            for (f, triangle) in triangles.iter().enumerate() {
                for k in 0..3 {
                    let duplicate = halfedges.insert((triangle[k], triangle[(k + 1) % 3]), 3 * f + k);
                    assert!(duplicate.is_none(), "non-manifold or inconsistently oriented mesh");
                }
            }
            assert!(halfedges.keys().all(|&(a, b)| halfedges.contains_key(&(b, a))), "mesh with boundary");
            Self { positions, triangles, halfedges }
        }

        pub fn root(&self, h: usize) -> usize {
            self.triangles[h / 3][h % 3]
        }

        pub fn tip(&self, h: usize) -> usize {
            self.triangles[h / 3][(h % 3 + 1) % 3]
        }

        /// The halfedge from `a` to `b`.
        pub fn halfedge(&self, a: usize, b: usize) -> usize {
            self.halfedges[&(a, b)]
        }

        /// The vertex closest to `p`.
        pub fn vertex(&self, p: [f64; 3]) -> usize {
            let p = Vector3D::from(p);
            (0..self.positions.len()).min_by_key(|&v| OrderedFloat((self.positions[v] - p).norm_squared())).unwrap()
        }

        /// The edge path through the given vertices.
        pub fn path(&self, verts: &[usize]) -> Vec<usize> {
            verts.windows(2).map(|w| self.halfedge(w[0], w[1])).collect()
        }

        pub fn intrinsic(&self) -> Intrinsic {
            let n = 3 * self.triangles.len();
            Intrinsic::new((0..n).map(|h| 3 * (h / 3) + (h + 1) % 3).collect(), (0..n).map(|h| self.halfedge(self.tip(h), self.root(h))).collect(), (0..n).map(|h| self.root(h)).collect(), (0..n).map(|h| (self.positions[self.tip(h)] - self.positions[self.root(h)]).norm()).collect())
        }

        /// The shortest edge path from `from` to `to` (see `shortest_paths`).
        pub fn shortest_edge_path(&self, from: usize, to: usize) -> Vec<usize> {
            let mut out = vec![vec![]; self.positions.len()];
            for h in 0..3 * self.triangles.len() {
                out[self.root(h)].push(self.tip(h));
            }
            let paths = crate::prelude::shortest_paths(self.positions.len(), [from], |v| out[v].iter().map(move |&w| (w, (self.positions[w] - self.positions[v]).norm())), |v| v == to);
            self.path(&paths.path_to(to))
        }

        /// The points (vertices and edge crossings) of the intrinsic edge `h` of `network`, traced over `input` (the
        /// intrinsic triangulation of this mesh). `None` if it cannot be traced or ends at another vertex than its tip.
        pub fn traced_edge(&self, input: &Intrinsic, network: &Network, h: usize) -> Option<Vec<Vector3D>> {
            let t = network.triangulation();
            let traced = trace_over_input(input, t, h)?;
            let (end, crossings) = (traced.end, traced.crossings);
            if end != t.tip(h) {
                return None;
            }
            let mut points = vec![self.positions[t.root(h)]];
            for (e, along) in crossings {
                points.push(self.positions[self.root(e)].lerp(&self.positions[self.tip(e)], along));
            }
            points.push(self.positions[end]);
            Some(points)
        }

        /// The points of path `p` of `network`, traced over `input` (see `traced_edge`).
        pub fn traced_path(&self, input: &Intrinsic, network: &Network, p: usize) -> Option<Vec<Vector3D>> {
            let mut points = vec![];
            for &h in &network.paths()[p] {
                let edge = self.traced_edge(input, network, h)?;
                let skip = usize::from(!points.is_empty());
                points.extend(edge.into_iter().skip(skip));
            }
            Some(points)
        }
    }

    pub fn polyline_length(points: &[Vector3D]) -> f64 {
        points.windows(2).map(|w| (w[1] - w[0]).norm()).sum()
    }

    /// The cube `[0, n]^3` with every face an `n` by `n` grid of unit squares, each split into two triangles along the
    /// diagonal of increasing grid coordinates. The faces are flat, so geodesics within a face are straight lines.
    pub fn cube(n: usize) -> Mesh {
        let n = n as i64;
        // Every face: its origin and two grid directions (with the outward normal as their cross product).
        let faces = [([0, 0, 0], [0, 1, 0], [1, 0, 0]), ([0, 0, n], [1, 0, 0], [0, 1, 0]), ([0, 0, 0], [0, 0, 1], [0, 1, 0]), ([n, 0, 0], [0, 1, 0], [0, 0, 1]), ([0, 0, 0], [1, 0, 0], [0, 0, 1]), ([0, n, 0], [0, 0, 1], [1, 0, 0])];
        let mut index = HashMap::default();
        let mut positions = vec![];
        let mut vertex = |p: [i64; 3]| {
            *index.entry(p).or_insert_with(|| {
                positions.push(Vector3D::new(p[0] as f64, p[1] as f64, p[2] as f64));
                positions.len() - 1
            })
        };
        let mut triangles = vec![];
        for (origin, u, v) in faces {
            let point = |i: i64, j: i64| [0, 1, 2].map(|k| origin[k] + i * u[k] + j * v[k]);
            for i in 0..n {
                for j in 0..n {
                    let p00 = vertex(point(i, j));
                    let p10 = vertex(point(i + 1, j));
                    let p11 = vertex(point(i + 1, j + 1));
                    let p01 = vertex(point(i, j + 1));
                    triangles.push([p00, p10, p11]);
                    triangles.push([p00, p11, p01]);
                }
            }
        }
        Mesh::new(positions, triangles)
    }

    /// The octahedron, `levels` times subdivided (every triangle into four) and projected onto the unit sphere.
    pub fn sphere(levels: usize) -> Mesh {
        let mut positions = vec![Vector3D::x(), -Vector3D::x(), Vector3D::y(), -Vector3D::y(), Vector3D::z(), -Vector3D::z()];
        let mut triangles = vec![];
        for (x, sx) in [(0, 1), (1, -1)] {
            for (y, sy) in [(2, 1), (3, -1)] {
                for (z, sz) in [(4, 1), (5, -1)] {
                    triangles.push(if sx * sy * sz > 0 { [x, y, z] } else { [x, z, y] });
                }
            }
        }
        for _ in 0..levels {
            let mut midpoints = HashMap::default();
            let mut midpoint = |a: usize, b: usize| {
                *midpoints.entry((a.min(b), a.max(b))).or_insert_with(|| {
                    positions.push((positions[a] + positions[b]) / 2.);
                    positions.len() - 1
                })
            };
            triangles = triangles
                .into_iter()
                .flat_map(|[a, b, c]| {
                    let (ab, bc, ca) = (midpoint(a, b), midpoint(b, c), midpoint(c, a));
                    [[a, ab, ca], [ab, b, bc], [ca, bc, c], [ab, bc, ca]]
                })
                .collect();
        }
        for p in &mut positions {
            *p = p.normalize();
        }
        Mesh::new(positions, triangles)
    }
}
