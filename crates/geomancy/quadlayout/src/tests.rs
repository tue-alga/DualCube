use crate::{Cut, Layout, Mesh, Point, V3, mesh};

// A flat grid of n x n squares (two triangles each) on [0, n]^2, counterclockwise.
fn grid(n: usize) -> Mesh {
    let id = |i: usize, j: usize| j * (n + 1) + i;
    let positions: Vec<V3> = (0..=n).flat_map(|j| (0..=n).map(move |i| V3::new(i as f64, j as f64, 0.))).collect();
    let faces: Vec<[usize; 3]> = (0..n).flat_map(|j| (0..n).flat_map(move |i| [[id(i, j), id(i + 1, j), id(i + 1, j + 1)], [id(i, j), id(i + 1, j + 1), id(i, j + 1)]])).collect();
    mesh::new(&positions, &faces).unwrap()
}

// An open cylinder with one patch: its bottom ring (an arc from a corner back to itself), a seam up, its top ring and
// the seam down (both rings with the patch to their left). The rings are arcs of 9 points.
#[test]
fn loop_arcs_keep_their_points() {
    let (n, m) = (8, 4);
    let id = |i: usize, j: usize| j * n + i % n;
    let positions: Vec<V3> = (0..=m)
        .flat_map(|j| {
            (0..n).map(move |i| {
                let a = std::f64::consts::TAU * i as f64 / n as f64;
                V3::new(a.cos(), a.sin(), j as f64 / 2.)
            })
        })
        .collect();
    let faces: Vec<[usize; 3]> = (0..m).flat_map(|j| (0..n).flat_map(move |i| [[id(i, j), id(i + 1, j), id(i + 1, j + 1)], [id(i, j), id(i + 1, j + 1), id(i, j + 1)]])).collect();
    let mesh = mesh::new(&positions, &faces).unwrap();
    let mut polygon: Vec<usize> = (0..=n).map(|i| id(i, 0)).collect();
    polygon.extend((1..m).map(|j| id(0, j)));
    polygon.extend((0..=n).rev().map(|i| id(i, m)));
    polygon.extend((1..m).rev().map(|j| id(0, j)));
    let layout = Layout::from_polygons(&mesh, &positions, &[polygon], 1e-9).unwrap();
    let loops: Vec<usize> = layout.arcs.iter().filter(|a| a.ends[0] == a.ends[1]).map(|a| a.points.len()).collect();
    // (The spike removal does not take the end of a ring for a return to its start: every ring keeps all its points.)
    assert_eq!(loops, [n + 1, n + 1]);
    let (_, polygons) = layout.polygons(&mesh);
    assert_eq!(polygons[0].len(), 2 * n + 2 * (m - 1) + 2);
    Cut::build(&mesh, &layout).unwrap();
}

// Points far apart on a mesh of more than 200,000 faces are joined.
#[test]
fn joins_points_across_a_large_mesh() {
    let n = 320;
    let mesh = grid(n);
    assert!(mesh.nr_faces() > 200_000);
    let verts = mesh.vert_ids();
    let (p, q) = (Point::Vertex(verts[0]), Point::Vertex(verts[verts.len() - 1]));
    let path = crate::geodesic::connect(&mesh, p, q).expect("a path");
    assert_eq!((path[0], path[path.len() - 1]), (p, q));
    let length: f64 = path.windows(2).map(|w| (w[1].position(&mesh) - w[0].position(&mesh)).norm()).sum();
    let diagonal = n as f64 * 2f64.sqrt();
    assert!(length > diagonal - 1e-6 && length < 1.5 * diagonal, "{length} vs {diagonal}");
}
