//! The tests of `dualcube_dual`.

use dualcube_dual::prelude::Loop;
use dualcube_dual::prelude::*;

fn tetrahedron() -> Mesh<INPUT> {
    Mesh::from(&[vec![0, 2, 1], vec![0, 1, 3], vec![0, 3, 2], vec![1, 2, 3]], &[Vector3D::zeros(), Vector3D::x(), Vector3D::y(), Vector3D::z()]).unwrap().0
}

// A loop around the root of `first`, crossing each edge at `offset` from that root.
fn around_vertex(mesh: &Mesh<INPUT>, first: EdgeID, offset: f64) -> Loop {
    let mut edge = first;
    let mut points = vec![];
    loop {
        let exit = mesh.next(mesh.next(edge));
        points.push(edge_point(mesh, exit, 1. - offset));
        edge = mesh.twin(exit);
        if edge == first {
            break;
        }
    }
    Loop::new(points, Direction::X)
}

// A closed curve through the given points (on its sides or inside it) of the first face.
fn interior_curve(mesh: &Mesh<INPUT>, axis: Direction, points: &[[f64; 2]]) -> Loop {
    let face = mesh.face_ids()[0];
    let point = |p: [f64; 2]| match geom::triangle_side(p, 0.) {
        Some(k) => edge_point(mesh, mesh.edges(face).nth(k).unwrap(), geom::triangle_side_parameter(p, k)),
        None => CurvePoint::Face { face, uv: p },
    };
    Loop::new(points.iter().map(|&p| point(p)).collect(), axis)
}

mod partial {
    use super::{interior_curve, tetrahedron};
    use dualcube_dual::partial::PartialTopology;
    use dualcube_dual::prelude::*;
    use slotmap::SlotMap;

    #[test]
    fn reversing_topology_matches_geometric_rebuild() {
        let mesh = tetrahedron();
        let mut loops = SlotMap::with_key();
        for (axis, points) in [(Direction::X, vec![[0.15, 0.15], [0.65, 0.15], [0.15, 0.65]]), (Direction::Y, vec![[0.10, 0.30], [0.48, 0.30], [0.30, 0.10]]), (Direction::Z, vec![[0.25, 0.35], [0.27, 0.35], [0.25, 0.37]])] {
            loops.insert(interior_curve(&mesh, axis, &points));
            let original = PartialTopology::new(&mesh, &loops).unwrap();
            for id in loops.keys() {
                let mut reversed = original.clone();
                reversed.reverse_loop(id);
                let mut curves = loops.clone();
                curves[id].reverse();
                let rebuilt = PartialTopology::new(&mesh, &curves).unwrap();
                assert!(reversed.equivalent(&rebuilt));
                reversed.reverse_loop(id);
                assert_eq!(reversed.along, original.along);
                assert_eq!(reversed.sides, original.sides);
                assert_eq!(reversed.positive, original.positive);
            }
        }
    }
}

mod arrangement {
    use super::{interior_curve, tetrahedron};
    use dualcube_dual::arrangement::Arrangement;
    use dualcube_dual::partial::PartialTopology;
    use dualcube_dual::prelude::*;
    use slotmap::SlotMap;

    #[test]
    fn loop_inside_a_face() {
        let mesh = tetrahedron();
        let mut loops = SlotMap::with_key();
        loops.insert(interior_curve(&mesh, Direction::X, &[[0.2, 0.2], [0.5, 0.2], [0.2, 0.5]]));
        let arrangement = Arrangement::new(&mesh, &loops).unwrap();
        let components = arrangement.components();
        assert_eq!(components.count, 2);
        let mut chi = arrangement.region_euler(&components);
        chi.sort();
        assert_eq!(chi, vec![1, 1]);
    }

    #[test]
    fn self_intersections_are_rejected() {
        let mesh = tetrahedron();
        let mut loops = SlotMap::with_key();
        loops.insert(interior_curve(&mesh, Direction::X, &[[0.1, 0.1], [0.5, 0.4], [0.1, 0.4], [0.5, 0.1]]));
        assert!(PartialTopology::new(&mesh, &loops).is_err());
    }
}

mod loops {
    use super::{around_vertex, interior_curve, tetrahedron};
    use dualcube_dual::prelude::*;

    #[test]
    fn segments_join_at_the_points() {
        let mesh = tetrahedron();
        let curve = around_vertex(&mesh, mesh.edge_ids()[0], 0.2);
        // (A curve that leaves a face through the side it entered by, and visits it again.)
        let returning = interior_curve(&mesh, Direction::X, &[[0.2, 0.], [0.2, 0.2], [0.6, 0.], [0.4, 0.1]]);
        for curve in [curve, returning] {
            let segments = curve.segments(&mesh).unwrap();
            assert_eq!(segments.len(), curve.points.len());
            for (i, segment) in segments.iter().enumerate() {
                let next = &segments[(i + 1) % segments.len()];
                let at = |face: FaceID, uv: [f64; 2]| CurvePoint::Face { face, uv }.position(&mesh);
                assert!((at(segment.face, segment.from) - curve.points[i].position(&mesh)).norm() < 1e-14);
                assert!((at(segment.face, segment.to) - at(next.face, next.from)).norm() < 1e-14);
            }
        }
    }

    #[test]
    fn reversing_a_curve_reverses_every_segment() {
        let mesh = tetrahedron();
        let mut curve = interior_curve(&mesh, Direction::Y, &[[0.2, 0.2], [0.5, 0.2], [0.2, 0.5]]);
        let segments = curve.segments(&mesh).unwrap();
        curve.reverse();
        let reversed = curve.segments(&mesh).unwrap();
        assert_eq!(reversed[0].from, segments[1].to);
        assert_eq!(reversed[0].to, segments[1].from);
    }

    #[test]
    fn barycentric_positions_follow_the_face_vertex_order() {
        let mesh = tetrahedron();
        let face = mesh.face_ids()[0];
        let corners: Vec<_> = mesh.vertices(face).collect();
        let expected = mesh.position(corners[0]) * 0.5 + mesh.position(corners[1]) * 0.2 + mesh.position(corners[2]) * 0.3;
        assert!((CurvePoint::Face { face, uv: [0.2, 0.3] }.position(&mesh) - expected).norm() < 1e-14);
    }

    #[test]
    fn points_on_one_edge_lie_in_the_face_to_their_left() {
        let mesh = tetrahedron();
        let edge = mesh.canonical(mesh.edge_ids()[0]);
        assert_eq!(segment_face(&mesh, CurvePoint::Edge { edge, along: 0.2 }, CurvePoint::Edge { edge, along: 0.4 }), Some(mesh.face(edge)));
        assert_eq!(segment_face(&mesh, CurvePoint::Edge { edge, along: 0.4 }, CurvePoint::Edge { edge, along: 0.2 }), Some(mesh.face(mesh.twin(edge))));
    }
}

mod loop_map {
    use super::tetrahedron;
    use dualcube_dual::loop_map::LoopMap;
    use dualcube_dual::prelude::Loop;
    use dualcube_dual::prelude::*;
    use slotmap::SlotMap;

    // Two loops around a vertex that both cross the edge opposite to it in one of its faces and cross it right back,
    // one turn inside the other: drawn, the turns are undone, so no point of either loop lies on that edge, and each
    // crosses the edges around the vertex once.
    #[test]
    fn nested_turns_are_undone_when_drawn() {
        let mesh = tetrahedron();
        let v = mesh.vert_ids()[0];
        let first = mesh.edge_ids().into_iter().find(|&e| mesh.root(e) == v).unwrap();
        // The faces around the vertex, each by its edge leaving the vertex, the opposite edge and its edge into it.
        let mut around = vec![];
        let mut e = first;
        loop {
            let (o, x) = (mesh.next(e), mesh.next(mesh.next(e)));
            around.push((o, x));
            e = mesh.twin(x);
            if e == first {
                break;
            }
        }
        let mut ids = SlotMap::<LoopID, ()>::with_key();
        let (inner, outer) = (ids.insert(()), ids.insert(()));
        let opposite = around[0].0;
        let mut exits = vec![];
        let mut occurrences = [vec![], vec![]];
        // (The occurrences of the outer loop's turn, then the inner one's: out, then back.)
        let mut turns = [[0; 2]; 2];
        for (k, &(o, x)) in around.iter().enumerate() {
            for l in 0..2 {
                if k == 0 {
                    for (t, exit) in [o, mesh.twin(o)].into_iter().enumerate() {
                        turns[l][t] = exits.len();
                        occurrences[l].push(exits.len());
                        exits.push(exit);
                    }
                }
                occurrences[l].push(exits.len());
                exits.push(x);
            }
        }
        // Along the edges into the vertex, the outer loop first; along the opposite edge, the outer turn around the
        // inner one.
        let mut order = HashMap::default();
        for (k, &(_, x)) in around.iter().enumerate() {
            let at = |l: usize| occurrences[l][if k == 0 { 2 } else { k + 2 }];
            order.insert(x, vec![at(1), at(0)]);
        }
        order.insert(opposite, vec![turns[1][0], turns[0][0], turns[0][1], turns[1][1]]);
        let mut map = LoopMap::new(&mesh);
        let [a, b] = occurrences;
        map.add_disjoint(&mesh, &[(inner, a), (outer, b)], &exits, &order).unwrap();
        let curves = map.realize(&mesh).unwrap();
        assert_eq!(curves.len(), 2);
        for arcs in curves.values() {
            let curve = Loop::from_surface(&mesh, Direction::X, arcs);
            let edges: Vec<EdgeID> = curve.points.iter().filter_map(|p| match *p {
                CurvePoint::Edge { edge, .. } => Some(edge),
                _ => None,
            }).collect();
            assert!(edges.iter().all(|&e| e != opposite && e != mesh.twin(opposite)), "a loop still crosses the opposite edge: {edges:?}");
            assert_eq!(edges.len(), 3);
        }
    }
}
