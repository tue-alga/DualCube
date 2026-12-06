//! All tests of the workspace that use the public interfaces of its crates.

mod common {
    //! Shared helpers of the integration tests.

    use dualcube::prelude::*;
    use std::f64::consts::TAU;
    use std::sync::Arc;

    /// The (coarse) test mesh.
    pub fn bunny() -> Arc<Mesh<INPUT>> {
        Arc::new(Mesh::<INPUT>::from_file(&dualcube_tests::mesh("bunny_quadwild.obj")).unwrap().0)
    }

    /// A solution of the bunny initialized with three loops, with a quality.
    pub fn initialized() -> Solution {
        // Initialization is randomized (and the bunny is a coarse mesh), retry a few times.
        for _ in 0..20 {
            let mut solution = Solution::new(bunny());
            // (The cube, not the loops of the skeleton.)
            solution.method.init = Init::Crossing;
            solution.initialize();
            if solution.loops.len() == 3 && solution.score().is_some() {
                return solution;
            }
        }
        panic!("could not initialize a solution");
    }

    /// A triangulated torus (genus 1) with radii `big` and `small`, of n x m cells in parameter space (each split into
    /// two triangles), with a function that gives the face containing a point (s, t) in parameter space.
    pub fn torus(n: usize, m: usize, big: f64, small: f64) -> (Mesh<INPUT>, impl Fn(f64, f64) -> FaceID) {
        let mut positions = vec![];
        for i in 0..n {
            let u = TAU * i as f64 / n as f64;
            for j in 0..m {
                let v = TAU * j as f64 / m as f64;
                let r = big + small * v.cos();
                positions.push(Vector3D::new(r * u.cos(), r * u.sin(), small * v.sin()));
            }
        }
        let id = move |i: usize, j: usize| (i % n) * m + (j % m);
        let mut faces = vec![];
        for i in 0..n {
            for j in 0..m {
                faces.push(vec![id(i, j), id(i + 1, j), id(i + 1, j + 1)]);
                faces.push(vec![id(i, j), id(i + 1, j + 1), id(i, j + 1)]);
            }
        }
        let (mesh, _, face_map) = Mesh::<INPUT>::from(&faces, &positions).unwrap();
        let locate = move |s: f64, t: f64| {
            let (i, j) = (s.floor() as usize, t.floor() as usize);
            let (a, b) = (s - s.floor(), t - t.floor());
            *face_map.key(2 * id(i, j) + usize::from(a < b)).unwrap()
        };
        (mesh, locate)
    }

    /// A tetrahedron.
    pub fn tetrahedron() -> Mesh<INPUT> {
        Mesh::from(&[vec![0, 2, 1], vec![0, 1, 3], vec![0, 3, 2], vec![1, 2, 3]], &[Vector3D::zeros(), Vector3D::x(), Vector3D::y(), Vector3D::z()]).unwrap().0
    }

    /// The Euler characteristic V - E + F of a closed mesh (half-edges counted once per edge).
    pub fn euler<M: Tag>(mesh: &Mesh<M>) -> i64 {
        mesh.nr_verts() as i64 - mesh.nr_edges() as i64 / 2 + mesh.nr_faces() as i64
    }

    /// A file path in the scratch folder of the tests (never in the repository).
    pub fn scratch(name: &str) -> std::path::PathBuf {
        std::path::PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(name)
    }
}

mod cli_e2e {
    //! The commands of the CLI, run in-process on a test mesh.

    use std::fs;
    use std::path::PathBuf;

    fn test_output_dir(name: &str) -> PathBuf {
        let dir = crate::common::scratch("cli-e2e-tests").join(name);
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn cli(args: &[&str]) -> Result<(), String> {
        let argv = std::iter::once("cli").chain(args.iter().copied()).map(str::to_owned).collect();
        cli::cli_main(argv).map_err(|err| format!("{err:#}"))
    }

    fn run_cli(args: &[&str]) {
        cli(args).unwrap();
    }

    #[test]
    fn help_and_import() {
        run_cli(&[]);
        run_cli(&["help"]);
        run_cli(&["import", &dualcube_tests::mesh("bunny_quadwild.obj").display().to_string()]);
        assert!(cli(&["initialize", "--input", "x.obj", "--unknown", "1"]).is_err());
        assert!(cli(&["initialize", "--input"]).is_err());
        assert!(cli(&["frobnicate"]).is_err());
    }

    #[test]
    fn cli_pipeline() {
        let input = dualcube_tests::mesh("bunny_quadwild.obj").display().to_string();
        let out_dir = test_output_dir("cli_pipeline");
        let path = |name: &str| out_dir.join(name).display().to_string();

        // Without an extension, the output is a .dc file.
        run_cli(&["initialize", "-i", &input, "-o", &path("initialized")]);
        assert!(out_dir.join("initialized.dc").exists());

        run_cli(&["reconstruct", "--input", &path("initialized.dc"), "--output", &path("reconstructed"), "--unit"]);
        assert!(out_dir.join("reconstructed.dc").exists());

        run_cli(&["score", "--input", &path("reconstructed.dc"), "--beta", "0.02", "--csv", &path("scores.csv")]);
        assert_eq!(fs::read_to_string(out_dir.join("scores.csv")).unwrap().lines().count(), 2);

        run_cli(&["export", "--input", &path("reconstructed.dc"), "--format", "nlr", "--output", &path("out.nlr")]);
        assert!(["topol", "geom", "cdim", "bcdat"].iter().all(|ext| out_dir.join(format!("out.{ext}")).exists()));
    }
}

mod dualcube_layout_smoothing {
    //! Layout embedding and smoothing (path straightening by intrinsic edge flips).

    use crate::common::bunny;
    use dualcube::prelude::*;

    fn reconstructed() -> Solution {
        // Initialization is randomized (and the bunny is a coarse mesh), retry a few times.
        for _ in 0..20 {
            let mut solution = Solution::new(bunny());
            // (The cube, not the loops of the skeleton.)
            solution.method.init = Init::Crossing;
            solution.initialize();
            if solution.loops.len() == 3 && solution.reconstruct_near(false, FAST_LAYOUT_CANDIDATES, None).is_ok() && solution.layout.is_some() {
                return solution;
            }
        }
        panic!("could not initialize a solution");
    }

    #[test]
    fn straightening_shortens_paths_and_keeps_patches() {
        let mut successes = 0;
        for _ in 0..3 {
            let solution = reconstructed();
            let mut layout = solution.layout.clone().unwrap();
            let length_before = layout.total_path_length();
            let Ok(stats) = layout.straighten_paths() else {
                continue;
            };
            successes += 1;

            // Never longer, and (on this coarse mesh) always noticeably shorter.
            assert!(stats.length_after <= stats.length_before + 1e-9);
            assert!(layout.total_path_length() < length_before);

            // Every polycube face still has a patch, and every path connects its corners.
            let polycube = &layout.polycube_ref.structure;
            assert_eq!(layout.face_to_patch.len(), polycube.face_ids().len());
            for edge in polycube.edge_ids() {
                let path = &layout.edge_to_path[&edge];
                let [u, v] = polycube.vertices(edge).collect_array::<2>().unwrap();
                assert_eq!(path[0], *layout.vert_to_corner.get_by_left(&u).unwrap());
                assert_eq!(*path.last().unwrap(), *layout.vert_to_corner.get_by_left(&v).unwrap());
                assert!(path.windows(2).all(|w| { layout.granulated_mesh.edge_between_verts(w[0], w[1]).is_some() }));
            }
        }
        assert!(successes >= 2, "straightening failed too often");
    }

    #[test]
    fn best_of_several_embeddings_is_valid() {
        let solution = reconstructed();
        let dual = solution.dual.as_ref().unwrap();
        let polycube = Polycube::from_dual(dual);
        let layout = Layout::embed_near(dual, &polycube, LayoutRules::default(), 6, None).unwrap();
        assert_eq!(layout.face_to_patch.len(), layout.polycube_ref.structure.face_ids().len());
        assert!(layout.total_path_length() > 0.);
    }

    // The patches of a layout as assigned from scratch (see `Layout::assign_all_patches`), by polycube face.
    fn patches_from_scratch(layout: &Layout) -> HashMap<FaceKey<POLYCUBE>, HashSet<FaceID>> {
        let mut fresh = layout.clone();
        fresh.face_to_patch.clear();
        fresh.assign_all_patches().expect("patches from scratch");
        fresh.face_to_patch.into_iter().map(|(patch, p)| (patch, p.faces)).collect()
    }

    #[test]
    fn squaring_keeps_the_mesh_consistent() {
        let mut checked = 0;
        for _ in 0..3 {
            let solution = reconstructed();
            let mut layout = solution.layout.clone().unwrap();
            if layout.straighten_paths().is_err() {
                continue;
            }
            // (Only the faces of the changed patches are replaced, see `Mesh::replace_faces`.)
            // (Squared by the quality of the solution, see `Solution::finish_layout`.)
            let mut finished = solution.clone();
            finished.layout = Some(layout.clone());
            finished.finish_layout().expect("post-processing");
            for layout in [layout, finished.layout.unwrap()] {
                let mesh = layout.granulated_mesh.to_mesh();
                mesh.assert_properties();
                mesh.assert_references();
                mesh.assert_invariants();
                let patches: HashMap<_, _> = layout.face_to_patch.iter().map(|(&patch, p)| (patch, p.faces.clone())).collect();
                assert_eq!(patches, patches_from_scratch(&layout));
                let covered = patches.values().map(HashSet::len).sum::<usize>();
                assert_eq!(covered, layout.granulated_mesh.nr_faces());
            }
            checked += 1;
        }
        assert!(checked >= 2, "straightening failed too often");
    }
}

mod dualcube_loop_sides {
    //! The sides of the loops (see `Solution::loop_frames`): the negative side of a loop lies toward the negative end of
    //! its axis.

    use dualcube::prelude::*;

    #[test]
    fn the_negative_side_of_a_loop_points_down_its_axis() {
        let solution = crate::common::initialized();
        for (loop_id, lewp) in &solution.loops {
            let axis = Vector3D::from(lewp.direction);
            let frames = solution.loop_frames(loop_id);
            // Along the loop, weighted by the length of its segments.
            let along: f64 = frames.iter().zip(frames.iter().cycle().skip(1)).map(|(a, b)| (b.position - a.position).norm() * a.negative.try_normalize(1e-12).map_or(0., |v| v.dot(&axis))).sum();
            assert!(along < 0., "loop {loop_id:?} ({:?}): {along}", lewp.direction);
        }
    }
}

mod dualcube_multi_loop {
    //! Multiple loops may pass through the same triangles (and cross the same edges).

    use crate::common::initialized;
    use dualcube::prelude::*;

    // The points of the loops on every edge lie strictly inside it, in strictly increasing order, and in reverse order
    // along its twin; the kept order (see `EdgeOrder`) is that of the points.
    fn assert_ordered(solution: &Solution) {
        let mesh = &solution.mesh_ref;
        let rebuilt = EdgeOrder::build(&solution.loops);
        for edge in mesh.edge_ids() {
            let on = rebuilt.on(mesh, edge);
            assert!(on.windows(2).all(|w| w[0].along < w[1].along));
            assert!(on.iter().all(|p| p.along > 0. && p.along < 1.));
            let loops = solution.loops_on_edge(edge);
            assert_eq!(on.iter().map(|p| p.loop_id).collect::<Vec<_>>(), loops);
            assert_eq!(solution.loops_on_edge(mesh.twin(edge)), loops.into_iter().rev().collect::<Vec<_>>());
        }
    }

    #[test]
    fn parallel_copies_of_loops_share_triangles() {
        let mut solution = initialized();
        assert_ordered(&solution);

        // Insert copies of every loop, right beside it: the copies pass through exactly the same triangles as the
        // originals.
        for _ in 0..2 {
            for original in solution.loops.keys().collect::<Vec<_>>() {
                let lewp = solution.loops[original].clone();
                let path = lewp.half_edges(&solution.mesh_ref);
                // (Beside the original towards the tip of every half-edge through which it leaves a face: on its left.)
                let gaps = (0..path.len()).step_by(2).map(|i| (i, solution.loops_on_edge(path[i]).iter().position(|&l| l == original).unwrap() + 1)).collect();
                solution.add_path(&path, lewp.direction, Some(gaps)).expect("a copy beside the loop");
            }
        }
        assert_eq!(solution.loops.len(), 12);
        assert_ordered(&solution);

        let max_on_edge = solution.mesh_ref.edge_ids().into_iter().map(|e| solution.loops_on_edge(e).len()).max();
        assert!(max_on_edge >= Some(4));

        // Copies run in parallel to their originals: loops of the same direction do not intersect.
        let dual = Dual::from(solution.mesh_ref.clone(), &solution.loops).expect("valid dual");
        for intersection in dual.loop_structure.vert_ids() {
            let [a, b] = dual.intersection(intersection).loops;
            assert_ne!(solution.loops[a].direction, solution.loops[b].direction);
        }
        // Every loop region between two copies contains no mesh vertices, but does contain points inside faces.
        let regions = dual.loop_structure.face_ids();
        assert!(regions.iter().any(|&r| dual.region_to_verts(r).is_empty()));
        assert!(regions.iter().all(|&r| !dual.region_to_verts(r).is_empty() || !dual.region_to_points(r).is_empty()));

        let polycube = Polycube::from_dual(&dual);
        assert!(!polycube.is_degenerate());

        // Removing loops keeps the remaining loops ordered.
        for loop_id in solution.loops.keys().take(4).collect::<Vec<_>>() {
            solution.del_loop(loop_id);
        }
        assert_ordered(&solution);
    }

    #[test]
    fn sampled_loops_are_never_blocked() {
        let mut solution = initialized();

        // Sample many loops of the same direction; all of them can be inserted without crossing each other.
        for _ in 0..6 {
            let mut sampled = solution.sample_loops(1, Direction::X, |(_, s): (&[EdgeID], f64)| s);
            let edges = sampled.pop().expect("a loop can always be sampled");
            solution.add_path(&edges, Direction::X, None).expect("a loop beside the others");
        }
        assert_ordered(&solution);
        assert_eq!(same_direction_crossings(&solution), 0);
    }

    #[test]
    fn anchored_loops_pass_all_their_anchors_in_order() {
        let solution = initialized();
        let original = solution.loops.keys().next().unwrap();
        let direction = solution.loops[original].direction;
        let path = solution.loops[original].half_edges(&solution.mesh_ref);
        // Three moves of the loop (the half-edges through which it enters and leaves a face), spread along it.
        let mesh = &solution.mesh_ref;
        let moves = (0..path.len()).map(|i| [path[i], path[(i + 1) % path.len()]]).filter(|[a, b]| mesh.face(*a) == mesh.face(*b)).collect::<Vec<_>>();
        let anchors = (0..3).map(|k| moves[k * moves.len() / 3]).collect::<Vec<_>>();
        let (edges, _) = solution.find_anchored_loop(&anchors, direction).expect("a loop through the anchors");
        // (Every anchor as a move of the loop, in either orientation, in the order of the anchors.)
        let n = edges.len();
        let at = |[a, b]: [EdgeID; 2]| (0..n).find(|&i| (edges[i], edges[(i + 1) % n]) == (a, b) || (edges[i], edges[(i + 1) % n]) == (b, a)).expect("the loop passes the anchor");
        let positions = anchors.iter().map(|&anchor| at(anchor)).collect::<Vec<_>>();
        let turns = (0..3).filter(|&k| positions[(k + 1) % 3] < positions[k]).count();
        assert!(turns <= 1, "the anchors are passed in order: {positions:?}");
        let mut with_loop = solution.clone();
        with_loop.add_path(&edges, direction, None).expect("a loop beside the others");
    }

    // Number of pairs of loops of the same direction that cross inside a face (their positions on the boundary interleave).
    fn same_direction_crossings(solution: &Solution) -> usize {
        let mut count = 0;
        for face in solution.mesh_ref.face_ids() {
            let mut ends: HashMap<LoopID, Vec<(usize, usize)>> = HashMap::default();
            for (side, edge) in solution.mesh_ref.edges(face).enumerate() {
                for (rank, loop_id) in solution.loops_on_edge(edge).into_iter().enumerate() {
                    ends.entry(loop_id).or_default().push((side, rank));
                }
            }
            let chords = ends.into_iter().collect::<Vec<_>>();
            for (i, (a, ends_a)) in chords.iter().enumerate() {
                for (b, ends_b) in &chords[i + 1..] {
                    if solution.loops[*a].direction != solution.loops[*b].direction {
                        continue;
                    }
                    let (p, q) = (ends_a[0].min(ends_a[1]), ends_a[0].max(ends_a[1]));
                    let inside = |x: (usize, usize)| p < x && x < q;
                    if inside(ends_b[0]) != inside(ends_b[1]) {
                        count += 1;
                    }
                }
            }
        }
        count
    }
}

mod mesher_quad {
    //! The quad mesh (and polycube map) of an initialized solution: well-formed, with a scale-invariant density.

    use crate::common::initialized;
    use dualcube::prelude::*;
    use std::sync::Arc;

    fn quad(solution: &Solution, omega: usize) -> Quad {
        let solution = solution.clone();
        solution.build_quad(QuadDensity::Fixed(omega)).expect("quad construction failed")
    }

    #[test]
    fn quad_mesh_is_well_formed() {
        let quad = quad(&initialized(), 3);
        let mesh = &quad.quad_mesh;
        // A closed quad mesh of a genus-0 surface.
        assert!(mesh.nr_faces() > 0);
        assert_eq!(crate::common::euler(mesh), 2);
        for face in mesh.face_ids() {
            assert_eq!(mesh.vertices(face).count(), 4);
        }
        for vert in mesh.vert_ids() {
            let position = mesh.position(vert);
            assert!(position.iter().all(|c| c.is_finite()), "{position:?}");
        }
        let polycube = &quad.triangle_mesh_polycube;
        assert!(polycube.vert_ids().into_iter().all(|v| polycube.position(v).iter().all(|c| c.is_finite())));
    }

    #[test]
    fn quad_density_does_not_depend_on_the_scale() {
        // The same loops on the scaled mesh (with the same element ids).
        let solution = initialized();
        let mut scaled_mesh = (*solution.mesh_ref).clone();
        for vert in scaled_mesh.vert_ids() {
            let position = scaled_mesh.position(vert);
            scaled_mesh.set_position(vert, position * 100.);
        }
        let mut scaled = Solution::new(Arc::new(scaled_mesh));
        scaled.replace_loops(solution.loops.clone());
        scaled.reconstruct_solution(true).unwrap();
        let small = quad(&solution, 4).quad_mesh.nr_faces();
        let large = quad(&scaled, 4).quad_mesh.nr_faces();
        // (The paths of the two may differ slightly where the shortest paths tie, and with them the number of quads along
        // an edge, as it follows the lengths of the paths.)
        let ratio = small as f64 / large as f64;
        assert!((0.9..=1.1).contains(&ratio), "{small} against {large} quads");
    }
}

mod dualcube_refined_mesh {
    //! The input mesh refined along the loops (see `Dual::refined_mesh`).

    use crate::common::{euler, initialized};
    use dualcube::prelude::*;

    // A loop crossing an edge very close to one of its vertices.
    #[test]
    fn loop_very_close_to_a_vertex() {
        let solution = initialized();
        let mesh = &solution.mesh_ref;
        let dual = Dual::from(mesh.clone(), &solution.loops).expect("valid dual");
        // The structure: the numbers of loop regions and intersections.
        let structure = |dual: &Dual| (dual.loop_structure.nr_faces(), dual.loop_structure.nr_verts());
        let expected = structure(&dual);

        let mut tested = 0;
        for (loop_id, lewp) in &solution.loops {
            // The points on edges that no other loop crosses.
            let alone = (0..lewp.points.len()).filter(|&i| matches!(lewp.points[i], CurvePoint::Edge { edge, .. } if solution.loops_on_edge(edge).len() == 1)).take(10).collect::<Vec<_>>();
            for i in alone {
                for t in [1e-8, 1. - 1e-8] {
                    let mut loops = solution.loops.clone();
                    if let CurvePoint::Edge { along, .. } = &mut loops[loop_id].points[i] {
                        *along = t;
                    }
                    let Ok(dual) = Dual::from(mesh.clone(), &loops) else {
                        continue;
                    };
                    let refined = dual.intrinsic_refinement();
                    // The same structure, and a refinement of the same surface.
                    assert_eq!(structure(&dual), expected);
                    assert_eq!(intrinsic_euler(&refined.triangulation), euler(mesh));
                    tested += 1;
                }
            }
        }
        assert!(tested > 0);
    }

    // The Euler characteristic of an intrinsic triangulation.
    fn intrinsic_euler(t: &mehsh::intrinsic::Intrinsic) -> i64 {
        let h = t.halfedges() as i64;
        t.vertices() as i64 - h / 2 + h / 3
    }

    // The refinement (the intrinsic triangulation the loops were inserted into) covers the same surface, keeps the
    // input vertices first, and has every face in a loop region and an input face.
    #[test]
    fn intrinsic_refinement_is_valid() {
        let solution = initialized();
        let mesh = &solution.mesh_ref;
        let dual = Dual::from(mesh.clone(), &solution.loops).expect("valid dual");
        let refined = dual.intrinsic_refinement();
        let t = &refined.triangulation;
        assert!(t.halfedges() / 3 > mesh.nr_faces());
        assert!(t.vertices() >= mesh.nr_verts());
        assert_eq!(refined.face_region.len(), t.halfedges());
        assert!(refined.face_region.iter().all(Option::is_some));
        assert_eq!(refined.face_input.len(), t.halfedges());
        assert_eq!(intrinsic_euler(t), euler(mesh));
    }
}

mod dualcube_surface_curves {
    //! Loops given as curves on the surface (here from the skeleton pipeline).

    use dualcube::prelude::*;
    use std::sync::Arc;

    #[test]
    fn skeleton_curves_have_positive_lengths() {
        let mesh = Arc::new(crate::common::tetrahedron());
        let mut run = skeleton::pipeline::Progress::from_skeleton(skeleton::skeletonize::run(&mesh).unwrap());
        run.run_through(&mesh, skeleton::pipeline::Stage::LoopDrawing).unwrap();
        let mut solution = Solution::new(mesh);
        solution.replace_loops(run.loops.unwrap());
        solution.build_dual_and_polycube().unwrap();
        solution.place_corners().unwrap();
        let layout = solution.layout.as_ref().unwrap();
        let mesh = &layout.granulated_mesh;
        assert!(layout.vert_to_corner.right_values().all(|&corner| mesh.edges(corner).all(|e| mesh.size(e) > 0.)));
        solution.place_paths().unwrap();
        assert!(solution.layout.as_ref().unwrap().is_complete());
    }
}

mod dualcube_validity_and_quality {
    //! The validity checks of loop structures (the conditions of Snoep, Speckmann, Verbeek 2025, "Polycubes via dual
    //! loops": condition 4, local loop removal), the quality criterion, the initialization, the annealing, and the
    //! coupled optimization.

    use crate::common::{bunny, initialized, torus};
    use dualcube::prelude::*;
    use std::f64::consts::PI;
    use std::sync::Arc;

    // The loop (sequence of crossed half-edges) along a circle in the parameter space of the torus.
    fn circle_loop(mesh: &Mesh<INPUT>, locate: &impl Fn(f64, f64) -> FaceID, center: (f64, f64), radius: f64) -> Vec<EdgeID> {
        let samples = 2000;
        let at = |angle: f64| locate(center.0 + radius * angle.cos(), center.1 + radius * angle.sin());
        let adjacent = |f: FaceID, g: FaceID| f == g || mesh.edge_between_faces(f, g).is_some();
        let mut faces: Vec<FaceID> = vec![];
        for k in 0..samples {
            let angle = |k: usize| 2. * PI * k as f64 / samples as f64;
            // Refine the step until consecutive faces share an edge (the circle passes close to a vertex).
            let mut stack = vec![(angle(k), angle(k + 1))];
            while let Some((lo, hi)) = stack.pop() {
                let (f, g) = (at(lo), at(hi));
                if adjacent(f, g) || hi - lo < 1e-12 {
                    if faces.last() != Some(&f) {
                        faces.push(f);
                    }
                    if faces.last() != Some(&g) {
                        faces.push(g);
                    }
                } else {
                    let mid = (lo + hi) / 2.;
                    stack.push((mid, hi));
                    stack.push((lo, mid));
                }
            }
        }
        if faces.first() == faces.last() {
            faces.pop();
        }
        let mut edges = vec![];
        for k in 0..faces.len() {
            let (f, g) = (faces[k], faces[(k + 1) % faces.len()]);
            let (exit, entry) = mesh.edge_between_faces(f, g).expect("circle passes through a vertex");
            edges.extend([exit, entry]);
        }
        edges
    }

    // A valid solution with more than three loops (loops are added while the structure stays valid).
    fn refined() -> Solution {
        let mut solution = initialized();
        let mut attempts = 0;
        while solution.loops.len() < 7 && attempts < 200 {
            attempts += 1;
            let axis = DIRECTIONS[attempts % 3];
            let Some(edges) = solution.sample_loops(1, axis, |(_, cost): (&[EdgeID], f64)| cost).pop() else {
                continue;
            };
            let mut candidate = solution.clone();
            if candidate.add_path(&edges, axis, None).is_some() && candidate.dual_is_ok() {
                solution = candidate;
            }
        }
        assert!(solution.loops.len() > 3, "could not refine the solution");
        solution
    }

    #[test]
    fn local_removal_check_agrees_with_rebuild() {
        let mut checked = 0;
        for _ in 0..3 {
            let solution = refined();
            let dual = Dual::from(solution.mesh_ref.clone(), &solution.loops).unwrap();
            for loop_id in solution.loops.keys() {
                let local = dual.check_removal(loop_id);
                let mut loops = solution.loops.clone();
                loops.remove(loop_id);
                let rebuilt = Dual::from(solution.mesh_ref.clone(), &loops);
                assert_eq!(local.is_ok(), rebuilt.is_ok(), "loop {loop_id:?}: local={local:?} rebuilt={:?}", rebuilt.err());
                checked += 1;
            }
        }
        assert!(checked > 0);
    }

    #[test]
    fn region_with_a_handle_is_rejected() {
        // Three small circles in a Venn arrangement (each pair crosses twice, no triple points) form a valid cube loop
        // structure combinatorially (conditions 1, 2, 3, and 5 hold). On a torus, the outer region contains the handle,
        // so it is not a disk (condition 4).
        let (mesh, locate) = torus(48, 16, 2., 0.7);
        let mesh = Arc::new(mesh);
        let mut solution = Solution::new(mesh.clone());
        let (d, r) = (3.6, 3.1);
        let centers = [(20.13, 6.17), (20.13 + d, 6.17), (20.13 + d / 2., 6.17 + d * 3f64.sqrt() / 2.)];
        for (center, axis) in centers.into_iter().zip(DIRECTIONS) {
            let edges = circle_loop(&mesh, &locate, center, r);
            solution.check_loop(&edges).unwrap();
            solution.add_path(&edges, axis, None).unwrap();
        }
        match Dual::from(mesh, &solution.loops) {
            Err(PropertyViolationError::RegionNotDisk) => {}
            other => panic!("expected RegionNotDisk, got {:?}", other.map(|_| ())),
        }
    }

    #[test]
    fn loops_on_a_torus_do_not_form_a_cube() {
        // A polycube loop structure with one loop per axis is a cube, which has genus 0. On a torus, every combination of
        // three loops must therefore be rejected (some regions are not disks).
        let mut solution = Solution::new(Arc::new(torus(48, 16, 2., 0.7).0));
        solution.prepare_flow();
        let s = |(_, cost): (&[EdgeID], f64)| cost;
        let loops = DIRECTIONS.map(|axis| solution.sample_loops(3, axis, s));
        let mut combinations = 0;
        let mut not_disk = 0;
        for x in &loops[0] {
            for y in &loops[1] {
                for z in &loops[2] {
                    let mut candidate = solution.clone();
                    for (edges, axis) in [(x, Direction::X), (y, Direction::Y), (z, Direction::Z)] {
                        candidate.add_path(edges, axis, None).unwrap();
                    }
                    combinations += 1;
                    match Dual::from(candidate.mesh_ref.clone(), &candidate.loops) {
                        Ok(_) => panic!("three loops on a torus formed a valid loop structure"),
                        Err(PropertyViolationError::RegionNotDisk) => not_disk += 1,
                        Err(_) => {}
                    }
                }
            }
        }
        assert!(combinations > 0, "no loops sampled on the torus");
        println!("torus: combinations={combinations} rejected as non-disk={not_disk}");
    }

    #[test]
    fn constructed_valid_loops_are_valid() {
        let mut solution = initialized();
        let (mut added, mut attempts) = (0, 0);
        while added < 8 && attempts < 60 {
            attempts += 1;
            let axis = DIRECTIONS[attempts % 3];
            let Some((edges, _, gaps)) = solution.sample_valid_loop(axis, None, 2) else {
                continue;
            };
            let mut candidate = solution.clone();
            candidate.add_path(&edges, axis, Some(gaps)).unwrap();
            let dual = Dual::from(candidate.mesh_ref.clone(), &candidate.loops);
            assert!(dual.is_ok(), "constructed loop {added} ({axis:?}) is invalid: {:?}", dual.err());
            candidate.dual = dual;
            solution = candidate;
            added += 1;
        }
        println!("valid loops: added={added} attempts={attempts}");
        assert!(added >= 4, "only {added} valid loops in {attempts} attempts");
    }

    #[test]
    fn quality_matches_the_formula() {
        let solution = initialized();
        let report = solution.quality_report().unwrap();
        let w = solution.quality.weights;
        let penalty = w.fidelity * report.fidelity.unwrap() + w.distortion * report.distortion.unwrap() + w.complexity * solution.loops.len() as f64 + w.features * report.features.unwrap_or(0.);
        let expected = 1. / (1. + penalty);
        assert!(expected > 0. && expected <= 1.);
        assert!((solution.score().unwrap() - expected).abs() < 1e-12);
        assert!((report.score(&w).unwrap() - expected).abs() < 1e-12);
    }

    #[test]
    fn quality_report_is_sane() {
        let solution = initialized();
        let report = solution.quality_report().unwrap();
        let fidelity = report.alignment.unwrap();
        assert!((-1. ..=1.).contains(&fidelity));
        assert!(report.fidelity.unwrap() >= 0.);
        // A cube: 8 corners of degree 3.
        assert_eq!(report.corners, Some(8));
        let score = solution.score();
        assert!(score.is_some_and(f64::is_finite), "{score:?}");
    }

    // The initialization is guaranteed to succeed on a genus-0 surface (no retries).
    #[test]
    fn initialization_gives_a_cube() {
        let mut solution = Solution::new(bunny());
        solution.method.init = Init::Crossing;
        solution.initialize();
        assert!(solution.loops.len() == 3 && solution.score().is_some(), "initialization failed");
        assert!(solution.dual_is_ok());
        for axis in DIRECTIONS {
            assert_eq!(solution.loops.values().filter(|l| l.direction == axis).count(), 1);
        }
    }

    #[test]
    fn annealing_produces_a_valid_solution() {
        let solution = initialized();
        let initial = solution.score().unwrap();
        let params = AnnealParams { offspring: 6, steps: 4 };
        let annealed = solution.anneal(&params, &OptimizationMonitor::default()).unwrap();
        assert!(annealed.dual_is_ok());
        // Never worse than the input.
        assert!(annealed.score().unwrap() >= initial);
    }

    #[test]
    fn coupled_optimization_produces_a_valid_solution() {
        let solution = initialized();
        let initial = solution.score().unwrap();
        let params = CoupledParams { loops: AnnealParams { offspring: 4, steps: 3 }, primal_steps: 2, dual_patience: 1, primal_patience: 1, ..CoupledParams::default() };
        let optimized = solution.optimize(&params, &OptimizationMonitor::default()).unwrap();
        assert!(optimized.dual_is_ok());
        assert!(optimized.score().unwrap() >= initial);
    }
}

mod io_loops {
    //! Reading and writing loops (with points inside faces), and older `.dc` files.

    use dualcube::prelude::*;
    use dualcube_io::{Dc, Export, Import};
    use std::sync::Arc;

    // A loop inside the first face of a tetrahedron.
    fn solution() -> Solution {
        let mesh = crate::common::tetrahedron();
        let face = mesh.face_ids()[0];
        let points = [[0.2, 0.2], [0.5, 0.2], [0.2, 0.5]].map(|uv| CurvePoint::Face { face, uv });
        let mut solution = Solution::new(Arc::new(mesh));
        solution.add_loop(Loop::new(points.to_vec(), Direction::X)).unwrap();
        solution
    }

    // A loop around the root of the first edge of a tetrahedron, crossing every edge at 0.2 from that root.
    fn around_vertex(mesh: &Mesh<INPUT>) -> Vec<(EdgeID, EdgeID)> {
        let first = mesh.edge_ids()[0];
        let mut edge = first;
        let mut pairs = vec![];
        loop {
            let exit = mesh.next(mesh.next(edge));
            pairs.push((edge, exit));
            edge = mesh.twin(exit);
            if edge == first {
                return pairs;
            }
        }
    }

    fn positions(s: &Solution) -> Vec<Vector3D> {
        s.loops.keys().flat_map(|id| s.loop_positions(id)).collect()
    }

    fn roundtrip<T: Export + Import>(source: &Solution, extension: &str) {
        let path = crate::common::scratch(&format!("dualcube-curves.{extension}"));
        T::export(source, &path).unwrap();
        let loaded = T::import(&path).unwrap();
        std::fs::remove_file(path).unwrap();
        assert_eq!(loaded.loops.len(), source.loops.len());
        let (before, after) = (positions(source), positions(&loaded));
        assert_eq!(before.len(), after.len());
        for (a, b) in before.iter().zip(after) {
            assert!((a - b).norm() < 1e-12);
        }
        let a = dualcube_dual::partial::PartialTopology::new(&source.mesh_ref, &source.loops).unwrap();
        let b = dualcube_dual::partial::PartialTopology::new(&loaded.mesh_ref, &loaded.loops).unwrap();
        assert!(a.equivalent(&b));
    }

    // Paths saved by another version need not fit (paths may be stored differently from version to version): the
    // loops load all the same, and only the layout is dropped.
    #[test]
    fn dc_keeps_the_loops() {
        let solution = crate::common::initialized();
        let mut data = solution.to_persistence();
        let stored = data.layout.as_mut().expect("a stored layout");
        // (Every path moved to the segment of the next one: no longer a layout of these loops.)
        let points: Vec<_> = stored.paths.iter().map(|(_, points)| points.clone()).collect();
        for (i, (_, path)) in stored.paths.iter_mut().enumerate() {
            *path = points[(i + 1) % points.len()].clone();
        }
        let loaded = Solution::from_persistence(data);
        assert!(loaded.loops.iter().eq(solution.loops.iter()));
        assert!(loaded.layout.is_none());
    }

    // A layout is stored as its paths on the input mesh: loaded, it has the same corners, path lengths and score, also
    // once its paths are straightened.
    #[test]
    fn dc_keeps_the_layout() {
        let mut solution = crate::common::initialized();
        for straighten in [false, true] {
            if straighten {
                solution.layout.as_mut().unwrap().straighten_paths().unwrap();
            }
            let path = crate::common::scratch(&format!("dualcube-layout-{straighten}.dc"));
            Dc::export(&solution, &path).unwrap();
            let loaded = Dc::import(&path).unwrap();
            std::fs::remove_file(path).unwrap();
            let (a, b) = (solution.layout.as_ref().unwrap(), loaded.layout.as_ref().expect("the layout is kept"));
            assert_eq!(a.vert_to_corner.len(), b.vert_to_corner.len());
            for edge in a.polycube_edges() {
                let (x, y) = (a.path_length(edge).unwrap(), b.path_length(edge).unwrap());
                assert!((x - y).abs() <= 1e-9 * x.max(1.), "path {edge:?}: {x} vs {y}");
            }
            // (The distortion is that of a map on the intrinsic triangulation, which is built again on loading: it is
            // compared separately, the other terms exactly.)
            let stored = QualityWeights { distortion: 0., ..solution.quality.weights };
            let (x, y) = (solution.quality_report().unwrap().score(&stored).unwrap(), loaded.quality_report().unwrap().score(&stored).unwrap());
            assert!((x - y).abs() < 1e-9, "score {x} vs {y}");
            let (x, y) = (solution.quality_report().unwrap().distortion.unwrap(), loaded.quality_report().unwrap().distortion.unwrap());
            assert!((x - y).abs() <= 1e-2 * x.max(1e-2), "distortion {x} vs {y}");
        }
    }

    #[test]
    fn dc_keeps_the_points() {
        roundtrip::<Dc>(&solution(), "dc");
    }

    #[test]
    fn dc_keeps_points_on_edges() {
        let mut source = solution();
        let points = around_vertex(&source.mesh_ref).into_iter().map(|(_, exit)| edge_point(&source.mesh_ref, exit, 0.8)).collect();
        let mut loops = slotmap::SlotMap::with_key();
        loops.insert(Loop::new(points, Direction::X));
        source.replace_loops(loops);
        roundtrip::<Dc>(&source, "dc");
    }

    #[test]
    fn loops_inside_a_face_have_finite_frames() {
        let solution = solution();
        let id = solution.loops.keys().next().unwrap();
        let frames = solution.loop_frames(id);
        assert_eq!(frames.len(), 3);
        assert!(frames.iter().all(|f| { f.position.iter().chain(&f.normal).chain(&f.negative).all(|v| v.is_finite()) }));
    }

    // A version 4 `.dc` file (loops as half-edges with offsets) reads as the points of their crossings.
    #[test]
    fn reads_dc_version_4() {
        #[derive(serde::Serialize)]
        struct Loop4 {
            edges: Vec<EdgeID>,
            direction: Direction,
            offsets: Vec<f64>,
        }
        #[derive(serde::Serialize)]
        struct Solution4 {
            mesh_ref: Arc<Mesh<INPUT>>,
            loops: slotmap::SlotMap<LoopID, Loop4>,
        }
        #[derive(serde::Serialize)]
        struct File4 {
            format: String,
            version: u32,
            solution: Solution4,
        }
        let mesh = Arc::new(crate::common::tetrahedron());
        let (edges, offsets) = around_vertex(&mesh).into_iter().flat_map(|(entry, exit)| [(entry, 0.2), (exit, 0.8)]).unzip();
        let mut loops = slotmap::SlotMap::with_key();
        loops.insert(Loop4 { edges, direction: Direction::X, offsets });
        let file = File4 { format: "dualcube.dc".to_owned(), version: 4, solution: Solution4 { mesh_ref: mesh.clone(), loops } };
        let mut serialized = vec![];
        serde::Serialize::serialize(&file, &mut rmp_serde::Serializer::new(&mut serialized).with_struct_map()).unwrap();
        let mut bytes = b"DC01".to_vec();
        bytes.extend(zstd::stream::encode_all(serialized.as_slice(), 3).unwrap());
        let path = crate::common::scratch("dualcube-v4.dc");
        std::fs::write(&path, bytes).unwrap();
        let loaded = Dc::import(&path).unwrap();
        std::fs::remove_file(path).unwrap();
        let points = &loaded.loops.values().next().unwrap().points;
        let expected = around_vertex(&mesh).into_iter().map(|(_, exit)| mesh.midpoint_offset(exit, 0.8)).collect::<Vec<_>>();
        assert_eq!(points.len(), expected.len());
        for (p, expected) in points.iter().zip(expected) {
            assert!((p.position(&loaded.mesh_ref) - expected).norm() < 1e-12);
        }
        assert!(dualcube_dual::partial::PartialTopology::new(&loaded.mesh_ref, &loaded.loops).is_ok());
    }
}

mod skeleton_extraction {
    //! Curve skeletons of meshes (see `skeleton::skeletonize`).

    use crate::common::tetrahedron;
    use dualcube_dual::prelude::*;
    use skeleton::{
        Skeleton,
        skeletonize::{self, Options, deflate, refinement},
    };

    #[test]
    fn sphere_extraction() {
        let mesh = tetrahedron();
        let positions = |mesh: &Mesh<INPUT>| mesh.vert_ids().iter().map(|&v| mesh.position(v)).collect::<Vec<_>>();
        let original = positions(&mesh);
        let result = skeletonize::extract(&mesh, Options::default()).unwrap();
        assert_eq!(result.genus, 0);
        assert!(!result.skeleton.nodes.is_empty());
        assert_eq!(result.skeleton.edges.len() + 1, result.skeleton.nodes.len());
        assert_boundary_loops(&mesh, &result.raw);
        assert_boundary_loops(&mesh, &result.skeleton);
        assert_eq!(original, positions(&mesh));
        let contracted = &result.contracted_mesh;
        assert_eq!(contracted.nr_faces(), mesh.nr_faces());
        assert!(contracted.vert_ids().iter().any(|&v| contracted.position(v) != mesh.position(VertKey::new(v.raw()))));
    }

    #[test]
    fn refinement_is_opt_in() {
        let mesh = tetrahedron();
        let options = Options { max_iterations: 3, refine_embedding: false, ..Options::default() };
        let result = skeletonize::extract(&mesh, options).unwrap();
        for (id, node) in &result.raw.nodes {
            assert_eq!(node.position, result.skeleton.nodes[id].position);
        }
        let mut refined = result.raw.clone();
        let expected = skeleton::geometry::SurfaceGeometry::build(&mesh, &refined).unwrap().centroids().unwrap();
        refinement::run(&mesh, &mut refined).unwrap();
        for (id, node) in &refined.nodes {
            assert_eq!(node.position, expected[id]);
        }
        refined.validate(&mesh).unwrap();
        let options = Options { refine_embedding: true, ..Options::default() };
        let enabled = skeletonize::extract_from_contracted(&mesh, result.contracted_mesh, options).unwrap();
        for (id, node) in &enabled.skeleton.nodes {
            assert_eq!(node.position, refined.nodes[id].position);
        }
    }

    #[test]
    fn rejects_invalid_input() {
        assert!(skeletonize::run(&Mesh::default()).is_err());
        let mut mesh = tetrahedron();
        let v = mesh.vert_ids()[0];
        mesh.set_position(v, Vector3D::new(f64::NAN, 0., 0.));
        assert!(deflate::run(&mesh, 1, deflate::DEFAULT_STEP).is_err());
    }

    #[test]
    fn torus_extraction() {
        let mesh = crate::common::torus(16, 8, 3., 1.).0;
        let result = skeletonize::extract(&mesh, Options::default()).unwrap();
        assert_eq!(result.genus, 1);
        assert_eq!(result.skeleton.edges.len(), result.skeleton.nodes.len());
        assert_boundary_loops(&mesh, &result.skeleton);
    }

    #[test]
    fn contraction_keeps_vertex_ids() {
        let mesh = tetrahedron();
        let mut contracted = deflate::run(&mesh, 2, deflate::DEFAULT_STEP).unwrap();
        assert_eq!(mesh.vert_ids(), contracted.vert_ids().iter().map(|v| VertKey::new(v.raw())).collect::<Vec<_>>());
        let e = contracted.edge_ids()[0];
        contracted.edge_root.insert(e, contracted.toor(e));
        assert!(skeletonize::surgery::run(&contracted, &mesh, Default::default()).unwrap_err().to_string().contains("topology"));
    }

    #[test]
    fn two_handle_extraction() {
        // A voxel slab with two through-holes; all exposed quads are triangulated.
        let cells: HashSet<[i32; 3]> = (0..7).flat_map(|x| (0..5).filter_map(move |y| (!(y == 2 && (x == 2 || x == 4))).then_some([x, y, 0]))).collect();
        let sides = [([1, 0, 0], [[1, 0, 0], [1, 1, 0], [1, 1, 1], [1, 0, 1]]), ([-1, 0, 0], [[0, 0, 0], [0, 0, 1], [0, 1, 1], [0, 1, 0]]), ([0, 1, 0], [[0, 1, 0], [0, 1, 1], [1, 1, 1], [1, 1, 0]]), ([0, -1, 0], [[0, 0, 0], [1, 0, 0], [1, 0, 1], [0, 0, 1]]), ([0, 0, 1], [[0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]]), ([0, 0, -1], [[0, 0, 0], [0, 1, 0], [1, 1, 0], [1, 0, 0]])];
        let mut ids = HashMap::default();
        let mut positions = Vec::new();
        let mut faces = Vec::new();
        let mut ordered: Vec<_> = cells.iter().copied().collect();
        ordered.sort();
        for c in ordered {
            for (normal, offsets) in sides {
                if cells.contains(&[c[0] + normal[0], c[1] + normal[1], c[2] + normal[2]]) {
                    continue;
                }
                let quad = offsets.map(|d| {
                    let p = [c[0] + d[0], c[1] + d[1], c[2] + d[2]];
                    *ids.entry(p).or_insert_with(|| {
                        let i = positions.len();
                        positions.push(Vector3D::new(p[0] as f64, p[1] as f64, p[2] as f64));
                        i
                    })
                });
                faces.push(vec![quad[0], quad[1], quad[2]]);
                faces.push(vec![quad[0], quad[2], quad[3]]);
            }
        }
        let mesh = Mesh::from(&faces, &positions).unwrap().0;
        let result = skeletonize::extract(&mesh, Options::default()).unwrap();
        assert_eq!(result.genus, 2);
        assert_eq!(result.skeleton.edges.len() + 1, result.skeleton.nodes.len() + 2);
        assert_boundary_loops(&mesh, &result.skeleton);
    }

    #[test]
    fn rejects_invalid_surgery_weights() {
        for weight in [-1., f64::NAN, f64::INFINITY] {
            let mut options = Options::default();
            options.surgery.shape_weight = weight;
            let error = skeletonize::extract(&tetrahedron(), options).unwrap_err();
            assert!(error.to_string().contains("weights"));
        }
    }

    #[test]
    fn resume_from_contracted_mesh() {
        let mesh = tetrahedron();
        let options = Options { max_iterations: 3, ..Options::default() };
        let contracted = deflate::run(&mesh, options.max_iterations, deflate::DEFAULT_STEP).unwrap();
        let resumed = skeletonize::extract_from_contracted(&mesh, contracted.clone(), options).unwrap();
        let fresh = skeletonize::extract(&mesh, options).unwrap();
        assert_eq!(resumed.skeleton.nodes.len(), fresh.skeleton.nodes.len());
        assert_eq!(resumed.skeleton.edges.len(), fresh.skeleton.edges.len());
        for (id, node) in &fresh.skeleton.nodes {
            assert_eq!(node.position, resumed.skeleton.nodes[id].position);
        }
        for (id, edge) in &fresh.skeleton.edges {
            let other = &resumed.skeleton.edges[id];
            assert_eq!(edge.nodes, other.nodes);
            assert_eq!(edge.boundary.crossings, other.boundary.crossings);
        }
        for (id, crossing) in &fresh.skeleton.surface.crossings {
            assert_eq!(*crossing, resumed.skeleton.surface.crossings[id]);
        }
        assert_eq!(fresh.skeleton.surface.edge_order, resumed.skeleton.surface.edge_order);
        let mut invalid = contracted;
        let e = invalid.edge_ids()[0];
        invalid.edge_root.insert(e, invalid.toor(e));
        assert!(skeletonize::extract_from_contracted(&mesh, invalid, options).is_err());
    }

    #[test]
    fn boundary_regions_are_valid() {
        let mesh = tetrahedron();
        let skeleton = skeletonize::run(&mesh).unwrap();
        skeleton.validate(&mesh).unwrap();
    }

    // Check occurrence bookkeeping in addition to full surface validation.
    fn assert_boundary_loops(mesh: &Mesh<INPUT>, skeleton: &Skeleton) {
        skeleton.validate(mesh).unwrap();
        let mut seen = HashSet::default();
        for edge in skeleton.edges.values() {
            assert_ne!(edge.nodes[0], edge.nodes[1]);
            let loop_ = &edge.boundary.crossings;
            assert!(loop_.len() >= 3);
            for (i, &id) in loop_.iter().enumerate() {
                assert!(seen.insert(id));
                let exit = skeleton.surface.crossings[id].exit;
                let next = skeleton.surface.crossings[loop_[(i + 1) % loop_.len()]].exit;
                assert_eq!(mesh.face(mesh.twin(exit)), mesh.face(next));
                let canonical = exit.min(mesh.twin(exit));
                // (A boundary may cross a mesh edge more than once.)
                assert!(skeleton.surface.edge_order[&canonical].contains(&id));
            }
        }
        assert_eq!(seen.len(), skeleton.surface.crossings.len());
        assert_eq!(seen.len(), skeleton.surface.edge_order.values().map(Vec::len).sum::<usize>());
    }
}

mod skeleton_pipeline {
    //! The stages from a skeleton to loops (see `skeleton::pipeline`), and their invalidation.

    use crate::common::tetrahedron;
    use dualcube_dual::prelude::*;
    use skeleton::pipeline::{Progress, Stage};

    #[test]
    fn full_run() {
        let mesh = std::sync::Arc::new(tetrahedron());
        let mut run = Progress::from_skeleton(skeleton::skeletonize::run(&mesh).unwrap());
        run.run_through(&mesh, Stage::LoopDrawing).unwrap();
        assert!(!run.skeleton.unwrap().nodes.is_empty());
        run.labeled.unwrap().validate(&mesh).unwrap();
        let (realized, optimized) = (run.realized.unwrap(), run.optimized.unwrap());
        realized.validate(&mesh).unwrap();
        optimized.validate(&mesh).unwrap();
        assert!(optimized.labeled.skeleton.nodes.len() <= realized.labeled.skeleton.nodes.len());
        Dual::from(mesh, &run.loops.unwrap()).unwrap();
    }

    #[test]
    fn stop_after_labeling() {
        let mesh = std::sync::Arc::new(tetrahedron());
        let skeleton = skeleton::skeletonize::run(&mesh).unwrap();
        let before = skeleton.surface.edge_order.clone();
        let mut progress = Progress::from_skeleton(skeleton);
        progress.run_through(&mesh, Stage::Labeling).unwrap();
        progress.run_through(&mesh, Stage::LoopDrawing).unwrap();
        assert!(progress.loops.is_some());
        assert_eq!(progress.skeleton.as_ref().unwrap().surface.edge_order, before);
        assert!(progress.labeling.is_some());
        progress.labeled.as_ref().unwrap().validate(&mesh).unwrap();
    }
}

// The tests of single crates (some use their `#[doc(hidden)]` internals).
mod regressions;

mod crates {
    mod dualcube;
    mod dualcube_dual;
    mod dualcube_io;
    mod skeleton_numerics;
}
