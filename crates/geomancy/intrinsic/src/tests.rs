//! The tests of intrinsic triangulations and path networks.

pub(crate) mod common {
    //! Closed triangle meshes for the tests: their intrinsic triangulations, edge paths over them, and the tracing of
    //! straightened paths back onto them.

    // (Each test uses a part of it.)
    #![allow(dead_code)]

    use crate::{Intrinsic, Network, trace_over_input};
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
            // (Dijkstra over the edges.)
            let mut best = vec![f64::INFINITY; self.positions.len()];
            let mut previous = vec![usize::MAX; self.positions.len()];
            let mut queue = std::collections::BinaryHeap::new();
            best[from] = 0.;
            queue.push((std::cmp::Reverse(OrderedFloat(0.)), from));
            while let Some((std::cmp::Reverse(OrderedFloat(d)), v)) = queue.pop() {
                if v == to {
                    break;
                }
                if d > best[v] {
                    continue;
                }
                for &w in &out[v] {
                    let e = d + (self.positions[w] - self.positions[v]).norm();
                    if e < best[w] {
                        best[w] = e;
                        previous[w] = v;
                        queue.push((std::cmp::Reverse(OrderedFloat(e)), w));
                    }
                }
            }
            let mut verts = vec![to];
            while *verts.last().unwrap() != from {
                verts.push(previous[*verts.last().unwrap()]);
            }
            verts.reverse();
            self.path(&verts)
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

mod straighten {
    use super::common::{Mesh, cube, polyline_length, sphere};
    use crate::{Network, trace_over_input};
    use nalgebra::Vector2;
    use rustc_hash::FxHashSet as HashSet;

    type Vector2D = Vector2<f64>;

    const N: usize = 8;

    // A zig-zag path over the top face (z = N) of `cube(N)`, alternating steps in x and y (starting with x).
    fn staircase(mesh: &Mesh, from: (i64, i64), to: (i64, i64)) -> Vec<usize> {
        zigzag(mesh, from, to, true)
    }

    fn zigzag(mesh: &Mesh, from: (i64, i64), to: (i64, i64), mut step_x: bool) -> Vec<usize> {
        let (mut x, mut y) = from;
        let mut verts = vec![top(mesh, x, y)];
        while (x, y) != to {
            if x != to.0 && (step_x || y == to.1) {
                x += (to.0 - x).signum();
            } else {
                y += (to.1 - y).signum();
            }
            step_x = !step_x;
            verts.push(top(mesh, x, y));
        }
        mesh.path(&verts)
    }

    fn top(mesh: &Mesh, x: i64, y: i64) -> usize {
        mesh.vertex([x as f64, y as f64, N as f64])
    }

    // Every path is connected, from its first to its last vertex.
    fn assert_connected(network: &Network, ends: &[(usize, usize)]) {
        let t = network.triangulation();
        for (path, &(first, last)) in network.paths().iter().zip(ends) {
            assert_eq!(t.root(path[0]), first);
            assert_eq!(t.tip(path[path.len() - 1]), last);
            assert!(path.windows(2).all(|w| t.tip(w[0]) == t.root(w[1])));
        }
    }

    #[test]
    fn flat_zigzag_straightens_to_segment() {
        let mesh = cube(N);
        let input = mesh.intrinsic();
        let (from, to) = ((1, 2), (7, 5));
        let path = staircase(&mesh, from, to);
        let ends = (top(&mesh, from.0, from.1), top(&mesh, to.0, to.1));
        let mut network = Network::new(input.clone(), vec![path], HashSet::default());
        assert!((network.length() - 9.).abs() < 1e-12);

        // One sweep at a time: the length never increases.
        let mut length = network.length();
        for _ in 0..100 {
            network.straighten(1, usize::MAX);
            assert!(network.length() <= length + 1e-12);
            if network.length() == length {
                break;
            }
            length = network.length();
        }
        assert_connected(&network, &[ends]);

        let euclidean = 45_f64.sqrt();
        assert!((network.length() - euclidean).abs() < 1e-6 * euclidean, "length {} instead of {euclidean}", network.length());

        // The traced path is the segment between the endpoints.
        let points = mesh.traced_path(&input, &network, 0).unwrap();
        let (a, b) = (mesh.positions[ends.0], mesh.positions[ends.1]);
        for p in &points {
            assert!((p - a).cross(&(b - a)).norm() / (b - a).norm() < 1e-9);
        }
        assert!((polyline_length(&points) - euclidean).abs() < 1e-9);
    }

    #[test]
    fn pinned_edges_stay() {
        let mesh = cube(N);
        let pinned_path = staircase(&mesh, (1, 1), (7, 3));
        let free_path = staircase(&mesh, (1, 5), (7, 7));
        let pinned = pinned_path.iter().map(|&h| h.min(mesh.halfedge(mesh.tip(h), mesh.root(h))));
        let mut network = Network::new(mesh.intrinsic(), vec![pinned_path.clone(), free_path.clone()], pinned.collect());
        let pinned_length = polyline_length(&[mesh.root(pinned_path[0])].into_iter().chain(pinned_path.iter().map(|&h| mesh.tip(h))).map(|v| mesh.positions[v]).collect::<Vec<_>>());
        network.straighten(100, usize::MAX);

        assert_eq!(network.paths()[0], pinned_path);
        let t = network.triangulation();
        let length = network.paths()[0].iter().map(|&h| t.length(h)).sum::<f64>();
        assert_eq!(length, pinned_length);
        // (The other path is straightened.)
        assert_ne!(network.paths()[1], free_path);

        // With only the first and last edges pinned, those stay at the ends.
        let path = staircase(&mesh, (1, 1), (7, 3));
        let ends = [path[0], path[path.len() - 1]];
        let pinned = ends.iter().map(|&h| h.min(mesh.halfedge(mesh.tip(h), mesh.root(h))));
        let mut network = Network::new(mesh.intrinsic(), vec![path], pinned.collect());
        network.straighten(100, usize::MAX);
        let path = &network.paths()[0];
        assert_eq!([path[0], path[path.len() - 1]], ends);
        assert!(network.length() < 9. - 1.);
    }

    // Distance between the segments `ab` and `cd`.
    fn segment_distance(a: Vector2D, b: Vector2D, c: Vector2D, d: Vector2D) -> f64 {
        let side = |o: Vector2D, p: Vector2D, q: Vector2D| (p - o).perp(&(q - o));
        if side(a, b, c) * side(a, b, d) < 0. && side(c, d, a) * side(c, d, b) < 0. {
            return 0.;
        }
        let to_segment = |p: Vector2D, s: Vector2D, e: Vector2D| {
            let t = ((p - s).dot(&(e - s)) / (e - s).norm_squared()).clamp(0., 1.);
            (s + t * (e - s) - p).norm()
        };
        to_segment(a, c, d).min(to_segment(b, c, d)).min(to_segment(c, a, b)).min(to_segment(d, a, b))
    }

    #[test]
    fn paths_never_cross_or_touch() {
        let mesh = cube(N);
        let input = mesh.intrinsic();
        // A U-shaped path around a short zig-zag path (which blocks it), and two paths from the same vertex. (The paths
        // may not share edges.)
        let u = [(1, 1), (1, 5), (5, 5), (5, 1)];
        let mut verts_u = u
            .windows(2)
            .flat_map(|w| {
                let path = staircase(&mesh, w[0], w[1]);
                let mut verts = vec![mesh.root(path[0])];
                verts.extend(path.iter().map(|&h| mesh.tip(h)));
                verts
            })
            .collect::<Vec<_>>();
        verts_u.dedup();
        let paths = vec![mesh.path(&verts_u), staircase(&mesh, (2, 2), (4, 3)), zigzag(&mesh, (7, 7), (1, 6), true), zigzag(&mesh, (7, 7), (6, 1), false)];
        let ends = paths.iter().map(|path| (mesh.root(path[0]), mesh.tip(path[path.len() - 1]))).collect::<Vec<_>>();
        let mut network = Network::new(input.clone(), paths, HashSet::default());
        let before = network.length();
        network.straighten(100, usize::MAX);
        assert!(network.length() < before);
        assert_connected(&network, &ends);

        // The U-shaped path goes around the blocking path (its straight shortcut has length 4).
        let t = network.triangulation();
        assert!(network.paths()[0].iter().map(|&h| t.length(h)).sum::<f64>() > 6.);
        let path_verts = network
            .paths()
            .iter()
            .map(|path| {
                let mut verts = HashSet::from_iter([t.root(path[0])]);
                verts.extend(path.iter().map(|&h| t.tip(h)));
                verts
            })
            .collect::<Vec<_>>();
        let traced = (0..network.paths().len())
            .map(|p| {
                let points = mesh.traced_path(&input, &network, p).unwrap();
                assert!(points.iter().all(|p| p.z == N as f64));
                points.iter().map(|p| p.xy()).collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        for p in 0..ends.len() {
            for q in p + 1..ends.len() {
                // Only shared endpoints are shared.
                let shared = HashSet::from_iter([ends[p].0, ends[p].1]).intersection(&HashSet::from_iter([ends[q].0, ends[q].1])).copied().collect::<HashSet<_>>();
                let common = path_verts[p].intersection(&path_verts[q]).copied().collect::<HashSet<_>>();
                assert_eq!(common, shared, "paths {p} and {q} share vertices");

                // The traced paths do not meet, except at shared endpoints.
                let at_shared = |x: Vector2D| shared.iter().any(|&v| (mesh.positions[v].xy() - x).norm() < 1e-12);
                for s in traced[p].windows(2) {
                    for r in traced[q].windows(2) {
                        let meets_at_shared = [s[0], s[1]].into_iter().any(|x| at_shared(x) && (x == r[0] || x == r[1]));
                        if !meets_at_shared {
                            assert!(segment_distance(s[0], s[1], r[0], r[1]) > 1e-6, "paths {p} and {q} meet");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn input_edges_trace_to_themselves() {
        for mesh in [cube(4), sphere(2)] {
            let input = mesh.intrinsic();
            for h in 0..3 * mesh.triangles.len() {
                let traced = trace_over_input(&input, &input, h).expect("traced");
                assert_eq!((traced.end, traced.crossings.len()), (input.tip(h), 0), "halfedge {h}");
            }
        }
    }

    #[test]
    fn straightened_edges_trace_to_their_tips() {
        let cases = [(cube(6), [1., 2., 6.], [6., 4., 1.]), (cube(6), [0., 1., 1.], [5., 6., 5.]), (sphere(3), [1., 0.3, 0.2], [-0.3, -1., 0.5]), (sphere(3), [0.2, 0.1, 1.], [0.1, 0.3, -1.])];
        for (mesh, from, to) in cases {
            let input = mesh.intrinsic();
            let path = mesh.shortest_edge_path(mesh.vertex(from), mesh.vertex(to));
            let mut network = Network::new(input.clone(), vec![path], HashSet::default());
            let before = network.length();
            network.straighten(100, usize::MAX);
            assert!(network.length() < before);

            let t = network.triangulation();
            let mut crossings = 0;
            for &h in &network.paths()[0] {
                // (`traced_edge` checks that the edge ends at its tip.)
                let points = mesh.traced_edge(&input, &network, h).unwrap();
                assert!((polyline_length(&points) - t.length(h)).abs() < 1e-9 * t.length(h).max(1.));
                crossings += points.len() - 2;
            }
            assert!(crossings > 0);
        }
    }

    #[test]
    fn budgets_are_respected() {
        let mesh = cube(N);
        let paths = || vec![staircase(&mesh, (1, 2), (7, 5)), staircase(&mesh, (0, 7), (8, 8))];
        let unchanged = |network: &Network| network.paths() == paths() && network.flips() == 0;

        // No sweeps: nothing changes.
        let mut network = Network::new(mesh.intrinsic(), paths(), HashSet::default());
        network.straighten(0, usize::MAX);
        assert!(unchanged(&network));

        // Without a budget.
        let mut free = Network::new(mesh.intrinsic(), paths(), HashSet::default());
        free.straighten(100, usize::MAX);

        // The budget is checked before every joint (so even a budget of 0 lets the first joint use flips): the flips stop
        // once they exceed it, and nothing changes after that.
        for budget in [0, 1, 5, 20] {
            let mut network = Network::new(mesh.intrinsic(), paths(), HashSet::default());
            network.straighten(100, budget);
            assert!(network.flips() < free.flips());
            assert!(network.length() > free.length());
            let (flips, length, paths) = (network.flips(), network.length(), network.paths().to_vec());
            assert!(flips > budget);
            network.straighten(100, budget);
            assert_eq!((network.flips(), network.length()), (flips, length));
            assert_eq!(network.paths(), paths);
        }
    }

    #[test]
    fn straightening_is_deterministic() {
        let mesh = sphere(3);
        let run = || {
            let path = mesh.shortest_edge_path(mesh.vertex([1., 0.3, 0.2]), mesh.vertex([-0.3, -1., 0.5]));
            let mut network = Network::new(mesh.intrinsic(), vec![path], HashSet::default());
            network.straighten(100, usize::MAX);
            (network.paths().to_vec(), network.length(), network.flips())
        };
        assert_eq!(run(), run());
    }
}

mod exact {
    use super::common::{Mesh, Vector3D, cube, polyline_length, sphere};
    use crate::{Intrinsic, Location, OnInput, trace_over_input};
    use rustc_hash::{FxHashMap as HashMap, FxHashSet as HashSet};
    use std::f64::consts::PI;

    // A simple deterministic generator (no dependency).
    struct Random(u64);

    impl Random {
        fn below(&mut self, n: usize) -> usize {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (self.0 >> 33) as usize % n
        }

        fn unit(&mut self) -> f64 {
            self.below(1 << 20) as f64 / f64::from(1 << 20)
        }
    }

    // Flip a random edge whose diamond is convex; whether one was flipped.
    fn random_flip(t: &mut Intrinsic, random: &mut Random) -> bool {
        let h = random.below(t.next.len());
        let g = t.twin(h);
        let convex = t.corner(h) + t.corner(t.next[g]) < PI - 1e-3 && t.corner(g) + t.corner(t.next[h]) < PI - 1e-3;
        let (k, l) = (t.root(t.prev(h)), t.root(t.prev(g)));
        if convex && k != l && t.halfedge(k, l).is_none() && !t.flip_is_degenerate(h) {
            t.flip(h);
            return true;
        }
        false
    }

    // `flips` random flips, and a random split after every `split_every` of them.
    fn shuffle(t: &mut Intrinsic, input: &Intrinsic, flips: usize, split_every: usize, seed: u64) {
        let mut random = Random(seed);
        let mut done = 0;
        for _ in 0..100 * flips {
            if random_flip(t, &mut random) {
                done += 1;
                if done % split_every == 0 {
                    let h = random.below(t.next.len());
                    t.split_edge(input, h, 0.1 + 0.8 * random.unit());
                }
                if done == flips {
                    return;
                }
            }
        }
        panic!("only {done} of {flips} flips");
    }

    // Splits only (inside faces and along edges), then every added vertex removed: the triangulation is exact all
    // along, and in the end the input again (every edge along an input edge, as many halfedges).
    #[test]
    fn removing_added_vertices() {
        for seed in 1..=8 {
            removing_added_vertices_of(seed);
        }
    }

    fn removing_added_vertices_of(seed: u64) {
        let mesh = if seed.is_multiple_of(2) { cube(3) } else { sphere(2) };
        let input = mesh.intrinsic();
        let mut t = input.clone();
        let mut random = Random(seed);
        for _ in 0..400 {
            let h = random.below(t.next.len());
            t.split_edge(&input, h, 0.05 + 0.9 * random.unit());
        }
        assert_exact(&mesh, &input, &t);
        let mut removed = crate::Removed::default();
        let mut left = (input.vertices()..t.vertices()).collect::<Vec<_>>();
        loop {
            let before = left.len();
            left.retain(|&v| t.remove_vertex(&input, v, &|_| false, &mut removed).is_none());
            if left.len() == before {
                break;
            }
        }
        let kept = left.len();
        let (t, renumbering) = t.compacted(&removed);
        assert_eq!(kept, 0, "every added vertex is removed");
        assert_eq!(t.vertices(), input.vertices());
        assert_eq!(t.halfedges(), input.halfedges());
        assert!((0..input.vertices()).all(|v| renumbering.vertices[v] == Some(v)));
        assert!((0..t.halfedges()).all(|h| t.over_input(h).is_ok()), "every edge along an input edge");
        assert_exact(&mesh, &input, &t);
    }

    // A vertex inside an input face, on a kept edge that crosses an input edge (after a flip), is removed: the new edge
    // crosses what both halves crossed.
    #[test]
    fn removing_a_vertex_on_a_kept_edge_keeps_its_crossings() {
        let mesh = sphere(0);
        let input = mesh.intrinsic();
        for along in [0.3, 0.7] {
            let mut t = input.clone();
            // The edge from +z to -z, across the input edge from +x to +y.
            t.flip(t.halfedge(0, 2).unwrap());
            let m = t.split_edge(&input, t.halfedge(4, 5).unwrap(), along);
            let kept = [t.halfedge(m, 4).unwrap(), t.halfedge(m, 5).unwrap()].map(|h| t.edge(h));
            let mut removed = crate::Removed::default();
            assert!(t.remove_vertex(&input, m, &|e| kept.contains(&e), &mut removed).is_some());
            let (t, _) = t.compacted(&removed);
            assert_eq!(t.over_input(t.halfedge(4, 5).unwrap()).err().map(|edges| edges.len()), Some(1));
            assert_exact(&mesh, &input, &t);
        }
    }

    fn position(mesh: &Mesh, input: &Intrinsic, t: &Intrinsic, v: usize) -> Vector3D {
        let positions = mesh.positions.iter().map(|p| [p.x, p.y, p.z]).collect::<Vec<_>>();
        Vector3D::from(t.position(v, input, &positions))
    }

    // The points of the edge of `h` traced exactly over `mesh`.
    fn traced(mesh: &Mesh, input: &Intrinsic, t: &Intrinsic, h: usize) -> Vec<Vector3D> {
        let traced = trace_over_input(input, t, h).expect("exact tracing never fails");
        assert_eq!(traced.end, t.tip(h));
        let mut points = vec![position(mesh, input, t, t.root(h))];
        for (e, along) in traced.crossings {
            assert!((0. ..=1.).contains(&along));
            points.push(mesh.positions[mesh.root(e)].lerp(&mesh.positions[mesh.tip(e)], along));
        }
        points.push(position(mesh, input, t, traced.end));
        points
    }

    // Every edge traces to a polyline as long as it, and every input edge is walked consistently: each crossing of it
    // and each vertex on it exactly once, and nothing else.
    fn assert_exact(mesh: &Mesh, input: &Intrinsic, t: &Intrinsic) {
        let mut on_input: HashMap<usize, HashSet<OnInput>> = HashMap::default();
        for h in 0..t.next.len() {
            let points = traced(mesh, input, t, h);
            let length = polyline_length(&points);
            assert!((length - t.length(h)).abs() < 1e-9 * t.length(h).max(1.), "halfedge {h}: traced {length}, length {}", t.length(h));
            if t.edge(h) == h
                && let Err(edges) = t.over_input(h)
            {
                for (q, e) in edges.into_iter().enumerate() {
                    assert!(on_input.entry(e).or_default().insert(OnInput::Crossing(h, q)));
                }
            }
        }
        for v in 0..t.vertices() {
            if let Location::Edge(e, _) = t.location(v) {
                on_input.entry(e).or_default().insert(OnInput::Vertex(v));
            }
        }
        for e in 0..input.next.len() {
            if input.edge(e) != e {
                continue;
            }
            let walked = t.try_walk_input_edge(e, input).unwrap();
            let set: HashSet<_> = walked.iter().copied().collect();
            assert_eq!(set.len(), walked.len(), "input edge {e} walks a point twice");
            assert_eq!(set, on_input.remove(&e).unwrap_or_default(), "input edge {e}");
        }
    }

    #[test]
    fn flipped_edges_trace_exactly() {
        for (mesh, flips) in [(sphere(3), 3000), (cube(4), 1000)] {
            let input = mesh.intrinsic();
            let mut t = input.clone();
            shuffle(&mut t, &input, flips, usize::MAX, 7);
            assert_exact(&mesh, &input, &t);
        }
    }

    #[test]
    fn split_and_flipped_edges_trace_exactly() {
        for (mesh, flips, seed) in [(sphere(3), 3000, 3), (cube(4), 1500, 5), (sphere(2), 2000, 11)] {
            let input = mesh.intrinsic();
            let mut t = input.clone();
            // Splits of input edges (along them) first, then mixed with flips (across them).
            let mut random = Random(seed);
            for _ in 0..20 {
                let h = random.below(t.next.len());
                t.split_edge(&input, h, 0.2 + 0.6 * random.unit());
            }
            shuffle(&mut t, &input, flips, 25, seed);
            assert!(t.vertices() > mesh.positions.len() + 20);
            assert!((0..t.vertices()).any(|v| matches!(t.location(v), Location::Face(..))));
            assert!((0..t.vertices()).any(|v| matches!(t.location(v), Location::Edge(..))));
            assert_exact(&mesh, &input, &t);
        }
    }

    #[test]
    fn near_end_splits_and_flips_keep_tracing() {
        // Splits close to the ends of edges, between flips, make nearly flat triangles: every edge still traces.
        for seed in 0..400u64 {
            for mesh in [sphere(2), cube(3)] {
                let input = mesh.intrinsic();
                let mut t = input.clone();
                let mut random = Random(seed * 7919 + 1);
                for _ in 0..600 {
                    if random.below(4) == 0 {
                        random_flip(&mut t, &mut random);
                        continue;
                    }
                    let h = random.below(t.next.len());
                    let fraction = [1e-3, 1. - 1e-3][random.below(2)];
                    t.split_edge(&input, h, fraction);
                }
                for h in 0..t.next.len() {
                    let end = trace_over_input(&input, &t, h).map(|traced| traced.end);
                    assert_eq!(end, Some(t.tip(h)), "seed {seed}, halfedge {h}");
                }
            }
        }
    }

    #[test]
    fn points_of_triangles_locate_on_the_input() {
        // The corners of every triangle locate at its vertices, and points of its sides on their traced polylines, by
        // arc length.
        for (mesh, flips, seed) in [(sphere(3), 2000, 3), (cube(4), 1000, 5)] {
            let input = mesh.intrinsic();
            let mut t = input.clone();
            shuffle(&mut t, &input, flips, 20, seed);
            let positions = mesh.positions.iter().map(|p| [p.x, p.y, p.z]).collect::<Vec<_>>();
            let mut points = vec![];
            let mut expected = vec![];
            for h in 0..t.next.len() {
                points.push((h, [1., 0., 0.]));
                expected.push(position(&mesh, &input, &t, t.root(h)));
                let polyline = traced(&mesh, &input, &t, h);
                for s in [0.25, 0.5, 0.9] {
                    points.push((h, [1. - s, s, 0.]));
                    let mut left = s * polyline_length(&polyline);
                    let mut at = *polyline.last().unwrap();
                    for w in polyline.windows(2) {
                        let step = (w[1] - w[0]).norm();
                        if left <= step {
                            at = w[0].lerp(&w[1], left / step.max(1e-300));
                            break;
                        }
                        left -= step;
                    }
                    expected.push(at);
                }
            }
            let located = t.locate_on_input(&input, &points).expect("exact");
            for (location, expected) in located.into_iter().zip(expected) {
                let got = Vector3D::from(input.position_at(location, &positions));
                assert!((got - expected).norm() < 1e-9, "{got:?} against {expected:?}");
            }
        }
    }
}

mod geodesic {
    use super::common::cube;
    use crate::{Intrinsic, trace_over_input};
    use std::f64::consts::PI;

    // Geodesics from the middle of the flat top of a cube, after flips, also those along the grid lines (through
    // vertices): they end in the faces returned for them, where the straight lines end.
    #[test]
    fn geodesics_through_vertices_end_in_their_face() {
        let mesh = cube(8);
        let input = mesh.intrinsic();
        let positions = mesh.positions.iter().map(|p| [p.x, p.y, p.z]).collect::<Vec<_>>();
        let v = mesh.vertex([4., 4., 8.]);
        let mut state = 1u64;
        let mut random = |n: usize| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 33) as usize % n
        };
        for _ in 0..50 {
            let mut t = input.clone();
            for _ in 0..300 {
                let h = random(t.halfedges());
                let g = t.twin(h);
                let convex = t.corner(h) + t.corner(t.next(g)) < PI - 1e-3 && t.corner(g) + t.corner(t.next(h)) < PI - 1e-3;
                let (p, q) = (t.root(t.prev(h)), t.root(t.prev(g)));
                if convex && p != q && t.halfedge(p, q).is_none() && !t.flip_is_degenerate(h) {
                    t.flip(h);
                }
            }
            // The direction of the first outgoing halfedge.
            let first = t.out(v);
            let toward = match trace_over_input(&input, &t, first).unwrap().crossings.first() {
                Some(&(e, along)) => mesh.positions[mesh.root(e)].lerp(&mesh.positions[mesh.tip(e)], along),
                None => mesh.positions[t.tip(first)],
            };
            let base = (toward.y - 4.).atan2(toward.x - 4.);
            for k in 1..=40 {
                let angle = f64::from(k) / 40. * t.angle_sum(v);
                let length = 0.3 + 3.2 * random(1000) as f64 / 1000.;
                let (h, weights) = t.trace_geodesic(v, angle, length, |_| false).unwrap();
                assert!(weights.iter().all(|&w| w > -1e-9), "{weights:?}");
                let location = t.locate_on_input(&input, &[(h, weights)]).unwrap()[0];
                let p = input.position_at(location, &positions);
                let expected = [4. + length * (base + angle).cos(), 4. + length * (base + angle).sin(), 8.];
                assert!((0..3).all(|d| (p[d] - expected[d]).abs() < 1e-9), "{p:?} against {expected:?}");
            }
        }
    }

    // A sphere of two triangles glued along a loop edge at `u`, each with a vertex of degree one (`v` and `w`) joined
    // to `u` by one edge: a geodesic from `w` crosses the loop, whose ends are both `u`.
    #[test]
    fn geodesics_cross_loops() {
        let (u, v, w) = (0, 1, 2);
        // Halfedges: u->v, v->u, u->u (one triangle), u->w, w->u, u->u (the other).
        let t = Intrinsic::new(vec![1, 2, 0, 4, 5, 3], vec![1, 0, 5, 4, 3, 2], vec![u, v, u, u, w, u], vec![1.; 6]);
        // Along the bisector at `w`, over the middle of the loop, toward `v`.
        let (h, weights) = t.trace_geodesic(w, PI / 6., 1.5, |_| false).unwrap();
        let corners = [t.root(h), t.tip(h), t.root(t.prev(h))];
        let height = 3f64.sqrt() / 2.;
        let at_v = (1.5 - height) / height;
        for k in 0..3 {
            let expected = if corners[k] == v { at_v } else { (1. - at_v) / 2. };
            assert!((weights[k] - expected).abs() < 1e-9, "{corners:?}: {weights:?}");
        }
    }
}
