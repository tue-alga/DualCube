//! The unit tests of this crate. File tests need the feature `obj`; they write their
//! meshes to a temporary folder first.

use crate::prelude::*;

#[derive(Default, Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct TestMesh;

/// A tetrahedron with one corner at the origin and the others on the axes.
fn tetrahedron() -> Mesh<TestMesh> {
    let faces = vec![vec![0, 2, 1], vec![0, 1, 3], vec![1, 2, 3], vec![0, 3, 2]];
    let positions = [Vector3D::new(0., 0., 0.), Vector3D::new(1., 0., 0.), Vector3D::new(0., 1., 0.), Vector3D::new(0., 0., 1.)];
    Mesh::<TestMesh>::from(&faces, &positions).unwrap().0
}

/// A closed prism whose two caps are `n`-gons.
fn prism(n: usize) -> (Vec<Vec<usize>>, Vec<Vector3D>) {
    let mut positions = vec![];
    for z in [0., 1.] {
        for i in 0..n {
            let a = std::f64::consts::TAU * i as f64 / n as f64;
            positions.push(Vector3D::new(a.cos(), a.sin(), z));
        }
    }
    let mut faces = vec![(0..n).rev().collect::<Vec<_>>(), (n..2 * n).collect()];
    for i in 0..n {
        let j = (i + 1) % n;
        faces.push(vec![i, j, n + j, n + i]);
    }
    (faces, positions)
}

/// Asserts the numbers of vertices, half-edges, and faces, and that every face has `corners` corners.
fn assert_counts(mesh: &Mesh<TestMesh>, verts: usize, edges: usize, faces: usize, corners: usize) {
    assert_eq!(mesh.nr_verts(), verts);
    assert_eq!(mesh.nr_edges(), edges);
    assert_eq!(mesh.nr_faces(), faces);
    for face_id in mesh.faces.ids() {
        assert_eq!(mesh.vertices(face_id).count(), corners);
    }
}

mod builder {
    use super::*;

    #[test]
    fn from_manual() {
        let faces = vec![vec![0, 2, 1], vec![0, 1, 3], vec![1, 2, 3], vec![0, 3, 2]];
        let mesh = Mesh::<TestMesh>::from(&faces, &[Vector3D::new(0., 0., 0.); 4]);
        assert!(mesh.is_ok(), "{mesh:?}");
        assert_counts(&mesh.unwrap().0, 4, 6 * 2, 4, 3);
    }

    #[test]
    fn from_accepts_large_polygons() {
        let (faces, positions) = prism(16);
        let mesh = Mesh::<TestMesh>::from(&faces, &positions);
        assert!(mesh.is_ok(), "{mesh:?}");
    }

    #[test]
    fn from_open_links_the_boundary() {
        // A 2x2 grid of quads, split into triangles: 9 vertices, 8 boundary edges, 16 edges.
        let positions: Vec<Vector3D> = (0..9).map(|i| Vector3D::new((i % 3) as f64, (i / 3) as f64, 0.)).collect();
        let faces: Vec<Vec<usize>> = [0, 1, 3, 4].into_iter().flat_map(|a| [vec![a, a + 1, a + 4], vec![a, a + 4, a + 3]]).collect();
        assert!(Mesh::<TestMesh>::from(&faces, &positions).is_err(), "a closed mesh is required");
        let (mesh, _, _) = Mesh::<TestMesh>::from_open(&faces, &positions).unwrap();
        mesh.assert_properties();
        mesh.assert_references();
        mesh.assert_invariants();
        assert!(!mesh.is_closed());
        assert_counts(&mesh, 9, 16 * 2, 8, 3);
        let boundary = mesh.edge_ids().into_iter().filter(|&e| mesh.is_boundary(e)).collect_vec();
        assert_eq!(boundary.len(), 8);
        // One loop around the grid.
        let start = boundary[0];
        let walk = std::iter::successors(Some(start), |&e| Some(mesh.next(e)).filter(|&e| e != start)).collect_vec();
        assert_eq!(walk.len(), 8);
        assert!(walk.iter().all(|&e| mesh.is_boundary(e)));
        // The middle vertex is inside, the others on the boundary; the corners have flat geodesic curvature pi / 2.
        let vert = |i: usize| mesh.vert_ids()[i];
        assert!(!mesh.is_boundary_vert(vert(4)));
        assert!((0..9).filter(|&i| i != 4).all(|i| mesh.is_boundary_vert(vert(i))));
        assert!(mesh.defect(vert(4)).abs() < 1e-12);
        assert!((mesh.defect(vert(0)) - std::f64::consts::FRAC_PI_2).abs() < 1e-12);
        assert!(mesh.defect(vert(1)).abs() < 1e-12);
        assert_eq!(mesh.faces(vert(0)).count(), 2);
        assert_eq!(mesh.faces(vert(2)).count(), 1);
        assert_eq!(mesh.neighbors(vert(2)).count(), 2);
        assert!((mesh.defect(vert(2)) - std::f64::consts::FRAC_PI_2).abs() < 1e-12);
        assert_eq!(mesh.edges(vert(0)).count(), 3);
        let face = mesh.face_ids()[0];
        // (Triangle 0, 1, 4: across 1-4 and 4-0, not across the boundary edge 0-1.)
        assert_eq!(HasNeighbors::<FACE, TestMesh>::neighbors(&mesh, face).count(), 2);
        // Two boundaries through one vertex (two triangles touching at a corner) are not manifold.
        let bowtie = vec![vec![0, 1, 2], vec![0, 3, 4]];
        assert!(Mesh::<TestMesh>::from_open(&bowtie, &[Vector3D::zeros(); 5]).is_err());
    }

    #[test]
    fn from_rejects_out_of_range_indices() {
        let faces = vec![vec![0, 1, 7]];
        let positions = vec![Vector3D::new(0., 0., 0.); 3];
        assert!(Mesh::<TestMesh>::from(&faces, &positions).is_err());
    }

    #[test]
    fn face_components_respects_blocked_edges() {
        let mesh = tetrahedron();
        let mut claimed = HashSet::default();
        let all = mesh.face_components(mesh.face_ids(), |_| false, |f, _| claimed.insert(f), true);
        assert_eq!(all.iter().map(Vec::len).collect_vec(), vec![4]);
        let mut claimed = HashSet::default();
        let none = mesh.face_components(mesh.face_ids(), |_| true, |f, _| claimed.insert(f), false);
        assert_eq!(none.len(), 4);
    }
}

mod elem {
    use super::*;

    #[test]
    fn face_area_and_normal() {
        let (faces, positions) = prism(4);
        let (mesh, _, _) = Mesh::<TestMesh>::from(&faces, &positions).unwrap();
        // The cap of a unit-circle square has area 2; every side quad has area sqrt(2).
        let mut areas = mesh.face_ids().iter().map(|&f| mesh.size(f)).collect::<Vec<_>>();
        areas.sort_by(f64::total_cmp);
        for a in &areas[..4] {
            assert!((a - 2f64.sqrt()).abs() < 1e-9, "{areas:?}");
        }
        for a in &areas[4..] {
            assert!((a - 2.).abs() < 1e-9, "{areas:?}");
        }
        // Normals point outwards and agree with the vector area.
        for &f in &mesh.face_ids() {
            let n = mesh.normal(f);
            assert!((n.norm() - 1.).abs() < 1e-9);
            assert!(n.dot(&(mesh.position(f) - Vector3D::new(0., 0., 0.5))) > 0.);
            assert!(n.dot(&mesh.vector_area(f)) > 0.);
        }
    }

    #[test]
    fn degenerate_face_has_finite_normal() {
        let faces = vec![vec![0, 2, 1], vec![0, 1, 3], vec![1, 2, 3], vec![0, 3, 2]];
        let (mesh, _, _) = Mesh::<TestMesh>::from(&faces, &[Vector3D::new(0., 0., 0.); 4]).unwrap();
        for &f in &mesh.face_ids() {
            assert!(mesh.normal(f).iter().all(|c| c.is_finite()));
        }
        for &v in &mesh.vert_ids() {
            assert!(mesh.normal(v).iter().all(|c| c.is_finite()));
        }
    }
}

mod refinement {
    use super::*;

    #[test]
    fn splits_keep_a_valid_mesh() {
        let mut mesh = tetrahedron();
        mesh.split_edge(mesh.edge_ids()[0]);
        mesh.split_face(mesh.face_ids()[0]);
        assert_counts(&mesh, 6, 3 * 8, 8, 3);
        mesh.assert_properties();
        mesh.assert_references();
        mesh.assert_invariants();
    }
}

mod geom {
    use super::*;
    use crate::utils::geom;

    #[test]
    fn point_on_triangle_matches_brute_force() {
        let t = (Vector3D::new(20.3, 19.1, 21.7), Vector3D::new(23.9, 18.2, 20.1), Vector3D::new(21.1, 22.6, 19.4));
        // Deterministic pseudo-random query points around the triangle.
        let mut state = 0x2545_f491_4f6c_dd1d_u64;
        let mut rnd = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        for _ in 0..500 {
            let p = Vector3D::new(17. + 10. * rnd(), 15. + 10. * rnd(), 16. + 10. * rnd());
            let q = geom::point_on_triangle(p, t);
            // Brute force over a fine barycentric grid.
            let steps = 200;
            let mut best = f64::MAX;
            for i in 0..=steps {
                for j in 0..=steps - i {
                    let (u, v) = (i as f64 / steps as f64, j as f64 / steps as f64);
                    let r = t.0 + (t.1 - t.0) * u + (t.2 - t.0) * v;
                    best = best.min((p - r).norm());
                }
            }
            let d = (p - q).norm();
            assert!(d <= best + 1e-9, "closest point not optimal: {d} > {best}");
            assert!(d >= best - 0.05, "closest point too close?! {d} < {best}");
        }
    }

    #[test]
    fn barycentric_coordinates_are_scale_invariant() {
        for scale in [1e3, 1., 1e-3, 1e-6] {
            let t = (Vector3D::new(0., 0., 0.) * scale, Vector3D::new(1., 0., 0.) * scale, Vector3D::new(0., 1., 0.) * scale);
            let p = Vector3D::new(0.2, 0.3, 0.) * scale;
            let (u, v, w) = geom::barycentric(p, t);
            assert!((u - 0.5).abs() < 1e-9 && (v - 0.2).abs() < 1e-9 && (w - 0.3).abs() < 1e-9, "scale {scale}: {u} {v} {w}");
        }
    }

    #[test]
    fn barycentric_coordinates_degenerate_uses_longest_edge() {
        // Collinear triangle whose longest edge is CA.
        let t = (Vector3D::new(0., 0., 0.), Vector3D::new(0.1, 0., 0.), Vector3D::new(1., 0., 0.));
        let (u, v, w) = geom::barycentric(Vector3D::new(0.5, 0., 0.), t);
        let q = t.0 * u + t.1 * v + t.2 * w;
        assert!((q - Vector3D::new(0.5, 0., 0.)).norm() < 1e-12, "{u} {v} {w}");
    }

    #[test]
    fn clip_polygon_halves_square() {
        let square = [[0., 0.], [1., 0.], [1., 1.], [0., 1.]];
        let half = geom::clip_polygon(&square, |p| 0.5 - p[0], 0., |&p, _| p, |&p, &q, t, _| geom::lerp2(p, q, t));
        assert_eq!(half, vec![[0., 0.], [0.5, 0.], [0.5, 1.], [0., 1.]]);
        assert_eq!(geom::polygon_area(&half), 0.5);
        assert_eq!(geom::polygon_centroid(&half, 1e-14), [0.25, 0.5]);
    }

    #[test]
    fn segment_crossing_2d_skips_ends_and_parallels() {
        let crossing = geom::segment_crossing_2d([0., 0.], [2., 2.], [0., 2.], [2., 0.], 1e-12);
        assert_eq!(crossing, Some((0.5, 0.5)));
        assert_eq!(geom::segment_crossing_2d([0., 0.], [1., 0.], [1., 0.], [1., 1.], 1e-12), None);
        assert_eq!(geom::segment_crossing_2d([0., 0.], [1., 0.], [0., 1.], [1., 1.], 1e-12), None);
    }

    #[test]
    fn triangle_sides_round_trip() {
        for side in 0..3 {
            let p = geom::triangle_side_point(side, 0.25);
            assert_eq!(geom::triangle_side(p, 1e-9), Some(side));
            assert!((geom::triangle_side_parameter(p, side) - 0.25).abs() < 1e-12);
            let [a, b] = [side, (side + 1) % 3].map(|k| geom::TRIANGLE_CORNERS[k]);
            assert_eq!(p, geom::lerp2(a, b, 0.25));
        }
        assert_eq!(geom::triangle_weights([0.25, 0.5]), [0.25, 0.25, 0.5]);
        assert_eq!(geom::triangle_side([0.25, 0.25], 1e-9), None);
    }
}

mod location {
    use super::*;
    use crate::intrinsic::tests::common;

    fn from(mesh: &common::Mesh) -> Mesh<TestMesh> {
        Mesh::from(&mesh.triangles.iter().map(|t| t.to_vec()).collect_vec(), &mesh.positions).unwrap().0
    }

    // The closest point on the surface: points on it stay, points off a sphere go (about) to it.
    #[test]
    fn closest_point_on_the_surface() {
        let mesh = from(&common::sphere(4));
        let faces = mesh.bvh();
        for v in mesh.vert_ids() {
            let p = mesh.position(v);
            assert!((faces.closest_point(p) - p).norm() < 1e-12);
            assert!((faces.closest_point(p * 2.).norm() - 1.).abs() < 1e-2);
        }
    }

    // The nearest vertex of the k-d tree is the nearest of all (by brute force), for points near and far, and on
    // vertices (distance 0).
    #[test]
    fn nearest_vertex() {
        let sphere = common::sphere(3);
        let mesh = Mesh::<TestMesh>::from(&sphere.triangles.iter().map(|t| t.to_vec()).collect_vec(), &sphere.positions).unwrap().0;
        let tree = mesh.kdtree();
        let mut points = (0..200)
            .map(|i| {
                let x = i as f64;
                [(x * 0.618).fract() * 4. - 2., (x * 0.414).fract() * 4. - 2., (x * 0.732).fract() * 4. - 2.]
            })
            .collect_vec();
        points.extend(mesh.vert_ids().into_iter().take(20).map(|v| <[f64; 3]>::from(mesh.position(v))));
        for p in points {
            let (distance, nearest) = tree.nearest(&p);
            let squared = |v: VertKey<TestMesh>| (mesh.position(v) - Vector3D::from(p)).norm_squared();
            let best = mesh.vert_ids().into_iter().map(squared).fold(f64::INFINITY, f64::min);
            assert_eq!(distance, best, "{p:?}");
            assert_eq!(squared(nearest), best);
        }
    }
}

mod geodesic_distances {
    use super::*;
    use crate::intrinsic::tests::common;

    fn from(mesh: &common::Mesh) -> Mesh<TestMesh> {
        Mesh::from(&mesh.triangles.iter().map(|t| t.to_vec()).collect_vec(), &mesh.positions).unwrap().0
    }

    // On a sphere, close to the great-circle distance, and much closer than edge paths. (Fast marching is first order:
    // the error halves with every subdivision, and is largest towards the antipode, where all geodesics meet.)
    #[test]
    fn sphere_great_circles() {
        let mesh = from(&common::sphere(5));
        let source = mesh.vert_ids()[0];
        let s = mesh.position(source);
        let distance = geodesic::distances(&mesh, [source]).unwrap();
        let mesh = &mesh;
        let edges = shortest_paths(mesh.verts.slots(), [source.index()], |v| mesh.neighbors(VertKey::new(v as u32)).map(move |w| (w.index(), (mesh.position(w) - mesh.position(VertKey::new(v as u32))).norm())), |_| false).distance;
        let (mut worst, mut worst_near, mut worst_edges) = (0f64, 0f64, 0f64);
        for v in mesh.vert_ids() {
            let exact = s.dot(&mesh.position(v)).clamp(-1., 1.).acos();
            let error = (distance[v.index()] - exact).abs();
            worst = worst.max(error);
            if exact <= std::f64::consts::FRAC_PI_2 {
                worst_near = worst_near.max(error);
            }
            worst_edges = worst_edges.max((edges[v.index()] - exact).abs());
        }
        assert!(worst < 0.05 && worst_near < 0.01, "error {worst}, up to a quarter circle {worst_near}");
        assert!(worst_near < worst_edges / 10., "error {worst_near}, along edges {worst_edges}");
    }

    // On the flat faces of a cube next to a corner, exactly the straight-line distance from that corner.
    #[test]
    fn cube_faces_are_flat() {
        let mesh = from(&common::cube(8));
        let corner = mesh.vert_ids().into_iter().find(|&v| mesh.position(v).norm() == 0.).unwrap();
        let distance = geodesic::distances(&mesh, [corner]).unwrap();
        for v in mesh.vert_ids() {
            let p = mesh.position(v);
            if p.min() == 0. {
                assert!((distance[v.index()] - p.norm()).abs() < 1e-9, "{p:?}: {} instead of {}", distance[v.index()], p.norm());
            }
        }
    }

    // Faces that are not triangles are refused.
    #[test]
    fn polygons_are_refused() {
        let (faces, positions) = prism(5);
        let mesh = Mesh::<TestMesh>::from(&faces, &positions).unwrap().0;
        assert!(geodesic::distances(&mesh, [mesh.vert_ids()[0]]).is_none());
    }
}

#[cfg(feature = "obj")]
mod integrations {
    use super::*;
    use std::path::{Path, PathBuf};

    /// Reads the mesh at `path` and asserts its counts (see `assert_counts`).
    fn read(path: &Path, verts: usize, faces: usize, corners: usize) {
        let mesh = Mesh::<TestMesh>::from_file(path);
        assert!(mesh.is_ok(), "{path:?}: {mesh:?}");
        assert_counts(&mesh.unwrap().0, verts, faces * corners, faces, corners);
    }

    // A tetrahedron with triangular faces, and a hexahedron with quadrilateral faces.
    const TETRAHEDRON_OBJ: &str = "v 0 0 0
v 1 0 0
v 0 0 1
v 0 1 0
f 1 2 3
f 1 4 2
f 1 3 4
f 2 4 3
";
    const HEXAHEDRON_OBJ: &str = "v 0 0 0
v 1 0 0
v 1 0 1
v 0 0 1
v 0 1 0
v 1 1 0
v 1 1 1
v 0 1 1
                                  f 1 2 3 4
f 8 7 6 5
f 1 5 6 2
f 2 6 7 3
f 3 7 8 4
f 4 8 5 1
";

    // The path of a file with `text`, named `name`, in a temporary folder.
    fn written(name: &str, text: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("mehsh-tests-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join(name);
        std::fs::write(&path, text).unwrap();
        path
    }

    #[cfg(feature = "obj")]
    #[test]
    fn from_obj() {
        read(&written("tetrahedron.obj", TETRAHEDRON_OBJ), 4, 4, 3);
        read(&written("hexahedron.obj", HEXAHEDRON_OBJ), 8, 6, 4);
    }

    // Writing and reading back gives the same coordinates, bit for bit (on a sphere: coordinates with all digits). The
    // vertices may come back in another order.
    #[cfg(feature = "obj")]
    #[test]
    fn obj_round_trip_is_exact() {
        let sphere = crate::intrinsic::tests::common::sphere(2);
        let mesh = Mesh::<TestMesh>::from(&sphere.triangles.iter().map(|t| t.to_vec()).collect_vec(), &sphere.positions).unwrap().0;
        let path = std::env::temp_dir().join(format!("mehsh-exact-round-trip-{}.obj", std::process::id()));
        mesh.to_obj(&path).unwrap();
        let read = Mesh::<TestMesh>::from_obj(&path).unwrap().0;
        std::fs::remove_file(&path).ok();
        let bits = |mesh: &Mesh<TestMesh>| mesh.vert_ids().into_iter().map(|v| mesh.position(v).map(f64::to_bits)).map(|p| [p.x, p.y, p.z]).sorted().collect_vec();
        assert_eq!(bits(&mesh), bits(&read));
    }
}

mod curves {
    use super::*;
    use crate::intrinsic::{Curves, InputMesh, Location};
    use std::sync::Arc;

    fn curves() -> Curves<TestMesh> {
        let sphere = crate::intrinsic::tests::common::sphere(1);
        let mesh = Mesh::<TestMesh>::from(&sphere.triangles.iter().map(|t| t.to_vec()).collect_vec(), &sphere.positions).unwrap().0;
        Curves::new(Arc::new(InputMesh::new(&mesh)))
    }

    // A point of a face with a weight 0 lies on the opposite side, also if the other weights sum to more than 1 exactly
    // (0.1 + 0.9 as floats).
    #[test]
    fn face_points_with_a_zero_weight_lie_on_a_side() {
        let mut curves = curves();
        let v = curves.vertex_of(Location::Face(0, [0., 0.1, 0.9])).unwrap();
        assert!(matches!(curves.t.location(v), Location::Edge(..)));
    }

    // Curves may not overlap: neither another curve, nor themselves.
    #[test]
    fn overlapping_curves_fail() {
        let mut curves = curves();
        let (u, v) = (curves.input().root(0), curves.input().tip(0));
        assert!(curves.insert_polylines(&[vec![Location::Vertex(u), Location::Vertex(v)]]).is_some());
        assert!(curves.insert_polylines(&[vec![Location::Vertex(v), Location::Vertex(u)]]).is_none());
        let mut curves = self::curves();
        assert!(curves.insert_polylines(&[vec![Location::Face(0, [0.2, 0.3, 0.5]), Location::Vertex(u), Location::Face(0, [0.2, 0.3, 0.5])]]).is_none());
        assert!(curves.failure.is_some());
    }
}
