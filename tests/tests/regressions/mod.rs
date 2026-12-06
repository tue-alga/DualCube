//! Cases that once failed, kept from coming back. The quick ones run with every `cargo test`; the ones over models of
//! the dataset (`meshes/dataset`) are ignored by default:
//! `cargo test --release -p dualcube-tests regressions -- --ignored --nocapture` (`SECONDS` per model, default 60).

use crate::common::{bunny, torus};
use dualcube::prelude::*;
use mehsh::intrinsic::{Curves, InputMesh, canonical_face};
use std::sync::Arc;
use std::time::{Duration, Instant};

// Every edge of a triangulation has a positive, finite length, and every corner angle is a number.
fn assert_lengths_and_angles(t: &mehsh::intrinsic::Intrinsic, context: &str) {
    for h in 0..t.halfedges() {
        let length = t.length(h);
        assert!(length > 0. && length.is_finite(), "{context}: halfedge {h} has length {length}");
        assert!(!t.corner(h).is_nan(), "{context}: halfedge {h} has a NaN corner angle");
    }
}

/// A curve passing very close to a vertex splits no edge into an edge of length 0: the lengths come from the exact
/// places, not from the rounded split fraction (else corner angles and then the polycube map become NaN).
#[test]
fn curves_close_to_a_vertex_keep_positive_lengths() {
    let mesh = bunny();
    let mut curves = Curves::new(Arc::new(InputMesh::new(&mesh)));
    let input = curves.input().clone();
    let faces = (0..input.halfedges()).filter(|&h| canonical_face(&input, h) == h).take(120).collect::<Vec<_>>();
    for (i, &face) in faces.iter().enumerate() {
        // A segment across the face, a vertex just off it (closer than the lengths of the triangulation can tell
        // apart), and a chord crossing the segment right at that vertex.
        let offset = [1e-15, 1e-17, 1e-19][i % 3];
        let x = 0.3 + 0.1 * (i % 4) as f64 / 4.;
        let (a, b) = (curves.vertex_at(face, [0.1, 0.1]).expect("inside"), curves.vertex_at(face, [0.7, 0.1]).expect("inside"));
        let id = curves.start(a);
        curves.chord(id, face, a, b).expect("the segment is inserted");
        let near = curves.vertex_at(face, [x, 0.1 + offset]).expect("a vertex just off the segment");
        let (c, d) = (curves.vertex_at(face, [x, 0.]).expect("on a side"), curves.vertex_at(face, [x, 0.5]).expect("inside"));
        assert!(near != c && near != d);
        let id = curves.start(c);
        curves.chord(id, face, c, d).expect("the crossing chord is inserted");
    }
    assert_lengths_and_angles(&curves.t, "curves");
}

/// A surface of genus > 0 starts from the loops of its skeleton: three cube loops cannot cut it into a polycube.
#[test]
fn a_torus_starts_from_its_skeleton() {
    let (mesh, _) = torus(32, 16, 3., 1.);
    let mut solution = Solution::new(Arc::new(mesh));
    solution.initialize();
    assert!(solution.layout.is_some(), "the torus has no layout");
    assert!(solution.score().is_some());
}

/// The optimization keeps to its time: a dual cycle that ends after the time is not post-processed (centering the
/// loops may take long), and a result that is already post-processed is not post-processed again.
#[test]
fn the_optimization_keeps_to_its_time() {
    let mut solution = crate::common::initialized();
    // (Without the final relocation by relayout: it runs once, after the time.)
    solution.method.relocate = false;
    let params = CoupledParams { max_seconds: 3., dual_patience: 0, primal_patience: 0, ..CoupledParams::default() };
    let timer = Instant::now();
    let optimized = solution.optimize(&params, &OptimizationMonitor::default()).expect("optimized");
    let seconds = timer.elapsed().as_secs_f64();
    assert!(optimized.score().is_some());
    // (One cycle and one post-processing of the bunny take far less than this.)
    assert!(seconds < 30., "the optimization took {seconds:.1} s for a limit of 3 s");
}

// Models that once failed: a NaN map and a panic, maps with vertices outside the polycube, and surfaces of genus > 0
// that did not start.
const STRESS_MODELS: [&str; 12] = ["hand_gao.obj", "aries70_gao.obj", "slottedplate_esb.obj", "spider_skel.obj", "spring2_quadwild.obj", "container_esb.obj", "machinedblock_esb.obj", "torus_stein.obj", "mug_gso.obj", "b10_mambo.obj", "torusstep_snoep.obj", "feline_quadwild.obj"];

/// Every stress model is initialized and optimized for `SECONDS`, without a panic; its layout's polycube map
/// is finite everywhere, on a triangulation with positive lengths.
#[test]
#[ignore = "slow: dataset models, run with --release --ignored"]
fn stress_models() {
    let seconds = std::env::var("SECONDS").map_or(60., |s| s.parse().expect("SECONDS is a number"));
    let mut failures = vec![];
    for name in STRESS_MODELS {
        let path = dualcube_tests::mesh(name);
        let mesh = Arc::new(Mesh::<INPUT>::from_file(&path).expect("the model is read").0);
        let mut solution = Solution::new(mesh);
        solution.initialize();
        if solution.layout.is_none() {
            failures.push(format!("{name}: the initialization failed"));
            continue;
        }
        let params = CoupledParams { max_seconds: seconds, dual_patience: 0, primal_patience: 0, ..CoupledParams::default() };
        let monitor = OptimizationMonitor::default();
        let (start, m) = (solution.clone(), monitor.clone());
        let handle = std::thread::spawn(move || start.optimize(&params, &m));
        let timer = Instant::now();
        while !handle.is_finished() && timer.elapsed().as_secs_f64() < seconds {
            std::thread::sleep(Duration::from_millis(100));
        }
        monitor.stop();
        let optimized = match handle.join() {
            Ok(Ok(optimized)) => optimized,
            Ok(Err(err)) => {
                failures.push(format!("{name}: the optimization failed: {err}"));
                continue;
            }
            Err(_) => {
                failures.push(format!("{name}: the optimization panicked"));
                continue;
            }
        };
        let Some(layout) = optimized.layout.as_ref() else {
            failures.push(format!("{name}: no layout"));
            continue;
        };
        let Some(map) = layout.intrinsic_polycube_map(&layout.resized_polycube()) else {
            failures.push(format!("{name}: no polycube map"));
            continue;
        };
        let nonfinite = map.image.iter().filter(|p| !p.iter().all(|x| x.is_finite())).count();
        let zero = map.lengths.iter().flatten().filter(|&&l| !(l > 0.)).count();
        if nonfinite > 0 || zero > 0 {
            failures.push(format!("{name}: {nonfinite} vertices mapped to no point, {zero} sides of length 0"));
        }
        println!("{name}: quality {:?}, {} loops", optimized.score(), optimized.loops.len());
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

// A loop that passes through vertex `v` twice: from a point in one face around it, through it, to a point in another,
// and through it back (the curve around the vertex, pinched at it).
fn pinched_loop(mesh: &Mesh<INPUT>, v: VertID) -> Loop {
    let faces = mesh.faces(v).collect::<Vec<_>>();
    let (f1, f2) = (faces[0], faces[faces.len() / 2]);
    let inside = [1. / 3., 1. / 3.];
    Loop::new(vec![CurvePoint::Face { face: f1, uv: inside }, CurvePoint::Vertex { vert: v }, CurvePoint::Face { face: f2, uv: inside }, CurvePoint::Vertex { vert: v }], Direction::X)
}

/// A loop can hold a point at a mesh vertex (e.g., where a center line passes through the middle of a path that falls
/// on a vertex). For everything by edges, a loop passes infinitesimally beside the vertex: a loop that goes through a
/// vertex and back crosses every edge around it once.
#[test]
fn loop_through_a_vertex() {
    let mesh = bunny();
    let v = mesh.vert_ids()[0];
    let l = pinched_loop(&mesh, v);
    let exits = l.exits(&mesh);
    let around = mesh.faces(v).count();
    assert_eq!(exits.len(), around, "{exits:?}");
    assert!(exits.iter().all(|&e| mesh.root(e) == v));
    assert_eq!(exits.iter().map(|&e| mesh.toor(e)).collect::<HashSet<_>>().len(), around);
    // Two pieces, each ending at the corner of its face.
    let pieces = l.pieces(&mesh);
    assert_eq!(pieces.len(), 2);
    assert!(pieces.iter().all(|p| l.points[p.from].corner_in(&mesh, p.face).is_some() && l.points[p.to].corner_in(&mesh, p.face).is_some()));
}

/// Points at vertices are saved and read back (`.dc`).
#[test]
fn loops_through_vertices_are_saved() {
    use dualcube_io::{Dc, Export, Import};
    let mesh = bunny();
    let v = mesh.vert_ids()[0];
    let mut loops = slotmap::SlotMap::with_key();
    loops.insert(pinched_loop(&mesh, v));
    let mut solution = Solution::new(mesh);
    solution.replace_loops(loops);
    let path = crate::common::scratch("dualcube-vertex-points.dc");
    Dc::export(&solution, &path).unwrap();
    let loaded = Dc::import(&path).unwrap();
    std::fs::remove_file(path).unwrap();
    let points = |s: &Solution| s.loops.values().next().unwrap().points.iter().map(|p| p.position(&s.mesh_ref)).collect::<Vec<_>>();
    let (a, b) = (points(&solution), points(&loaded));
    assert_eq!(a.len(), b.len());
    assert!(a.iter().zip(&b).all(|(p, q)| (p - q).norm() < 1e-12));
    assert!(matches!(loaded.loops.values().next().unwrap().points[1], CurvePoint::Vertex { .. }));
}

/// A segment exactly along a mesh edge (e.g., of a center line) lies in both faces of the edge. It counts as in the
/// face to its left.
#[test]
fn a_segment_along_an_edge_lies_in_the_face_to_its_left() {
    let mesh = bunny();
    let e = mesh.edge_ids()[0];
    let (a, b) = (edge_point(&mesh, e, 0.2), edge_point(&mesh, e, 0.6));
    assert_eq!(segment_face(&mesh, a, b), Some(mesh.face(e)));
    assert_eq!(segment_face(&mesh, b, a), Some(mesh.face(mesh.twin(e))));
    let (root, tip) = (CurvePoint::Vertex { vert: mesh.root(e) }, CurvePoint::Vertex { vert: mesh.toor(e) });
    assert_eq!(segment_face(&mesh, root, a), Some(mesh.face(e)));
    assert_eq!(segment_face(&mesh, tip, root), Some(mesh.face(mesh.twin(e))));
}
