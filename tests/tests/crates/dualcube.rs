//! The tests of `dualcube`.

// The test mesh: `DUALCUBE_TEST_MESH`, by default bunny.
fn test_mesh() -> std::sync::Arc<dualcube::prelude::Mesh<dualcube::prelude::INPUT>> {
    let path = std::env::var("DUALCUBE_TEST_MESH").map_or_else(|_| dualcube_tests::mesh("bunny_quadwild.obj"), std::path::PathBuf::from);
    std::sync::Arc::new(dualcube::prelude::Mesh::from_obj(&path).unwrap().0)
}

mod polycube {
    use dualcube::prelude::*;

    // Sized by the paths of a layout, every polycube edge runs along one axis with a positive length, and the polycube
    // is no larger than all its paths together (no level blown up).
    #[test]
    fn sizes_follow_the_paths() {
        let mut solution = Solution::new(super::test_mesh());
        solution.initialize();
        let params = AnnealParams { steps: 10, ..AnnealParams::default() };
        let solution = solution.anneal(&params, &OptimizationMonitor::default()).unwrap();
        let (Ok(dual), Some(layout)) = (&solution.dual, &solution.layout) else {
            panic!("an annealed solution has a layout");
        };
        let mut polycube = solution.polycube.clone().unwrap();
        polycube.resize(dual, Some(layout));
        let structure = &polycube.structure;
        let total = layout.polycube_edges().into_iter().filter_map(|edge| layout.path_length(edge)).sum::<f64>();
        for edge in structure.edge_ids() {
            let d = structure.position(structure.toor(edge)) - structure.position(structure.root(edge));
            assert_eq!((0..3).filter(|&k| d[k] != 0.).count(), 1, "edge {edge:?} along one axis: {d:?}");
            assert!(d.norm() > 0. && d.norm() <= total, "edge {edge:?} of length {} (all paths: {total})", d.norm());
        }
    }
}

mod annealing {
    use dualcube::prelude::*;

    // A merge replaces two loops by one and keeps the structure valid.
    #[test]
    fn merge_replaces_two_loops_by_one() {
        let mut solution = Solution::new(super::test_mesh());
        solution.initialize();
        let params = AnnealParams { steps: 15, ..AnnealParams::default() };
        let annealed = solution.anneal(&params, &OptimizationMonitor::default()).unwrap();
        let (mut tried, mut succeeded, mut merged) = (0, 0, 0);
        let timer = std::time::Instant::now();
        for _ in 0..30 {
            let mut child = annealed.clone_loop_state();
            child.dual = annealed.dual.clone();
            tried += 1;
            if child.merge_weighted().is_some() {
                succeeded += 1;
                let n = annealed.loops.len();
                assert_eq!(child.loops.len(), n - 1);
                assert!(Dual::from(child.mesh_ref.clone(), &child.loops).is_ok());
                merged += 1;
            }
        }
        println!("merge: {succeeded}/{tried} valid, {merged} with one loop less ({} loops) in {:?}", annealed.loops.len(), timer.elapsed());
    }

    // A replace keeps the number of loops and the structure valid.
}

mod center {
    use dualcube::prelude::*;

    // Center loops keep the loop structure and the layout, so the quality (without features, which depend on the loops).
    #[test]
    fn center_loops_keep_the_structure() {
        let mesh = super::test_mesh();
        // On a coarse mesh a center loop may not fit, so a few solutions are tried.
        let (annealed, center) = (0..3)
            .find_map(|_| {
                let mut solution = Solution::new(mesh.clone());
                solution.quality.weights.features = 0.;
                solution.initialize();
                let anneal = AnnealParams { steps: 10, ..AnnealParams::default() };
                let annealed = solution.anneal(&anneal, &OptimizationMonitor::default()).ok()?.optimize_layout(20, &OptimizationMonitor::default()).ok()?;
                let center = annealed.center_loops()?;
                Some((annealed, center))
            })
            .expect("center loops");
        let timer = std::time::Instant::now();
        let _ = annealed.center_loops();
        println!("center: {} loops, quality {:?} -> {:?} in {:?}", annealed.loops.len(), annealed.score(), center.score(), timer.elapsed());
        assert_eq!(center.loops.len(), annealed.loops.len());
        // Equal up to the order of summation.
        let same = |a: Option<f64>, b: Option<f64>| (a.unwrap() - b.unwrap()).abs() < 1e-12;
        assert!(same(center.score(), annealed.score()));
        let again = center.center_loops().expect("center loops again");
        assert!(same(again.score(), annealed.score()));
        // Saved and loaded, the center loops keep their layout exactly.
        let path = std::env::temp_dir().join(format!("dualcube-center-{}.dc", std::process::id()));
        <dualcube_io::Dc as dualcube_io::Export>::export(&center, &path).unwrap();
        let loaded = <dualcube_io::Dc as dualcube_io::Import>::import(&path).unwrap();
        std::fs::remove_file(path).unwrap();
        assert!(loaded.loops.iter().eq(center.loops.iter()));
        let (a, b) = (center.layout.as_ref().unwrap(), loaded.layout.as_ref().expect("the layout is kept"));
        // (The polycube is built again, its keys may differ from those of the polycube kept by centering.)
        let lengths = |l: &Layout| l.polycube_edges().into_iter().map(|e| l.path_length(e).unwrap()).sorted_by(f64::total_cmp).collect::<Vec<_>>();
        // (Up to where the stored paths are inserted again: mehsh keeps new vertices strictly inside their pieces of
        // edges, `KEEP`.)
        assert_eq!(a.vert_to_corner.len(), b.vert_to_corner.len());
        assert!(lengths(a).iter().zip(lengths(b)).all(|(x, y)| (x - y).abs() <= 1e-6 * x.max(1.)));
        let mut loaded = loaded;
        // (The quality parameters are not saved.)
        loaded.quality = center.quality;
        // (The distortion is that of a map on the intrinsic triangulation, which is built again on loading.)
        let stored = QualityWeights { distortion: 0., ..center.quality.weights };
        assert!((loaded.quality_report().unwrap().score(&stored).unwrap() - center.quality_report().unwrap().score(&stored).unwrap()).abs() < 1e-6);
        // The center loops are searched like any other loops: valid loops are found among them and added.
        let mut searched = center.clone();
        searched.prepare_flow();
        let added = (0..12).filter(|k| {
            let axis = DIRECTIONS[k % 3];
            searched.sample_valid_loop(axis, None, 4).is_some_and(|(edges, _, gaps)| {
                let mut candidate = searched.clone();
                candidate.add_path(&edges, axis, Some(gaps)).is_some() && candidate.dual_is_ok()
            })
        });
        assert!(added.count() > 0, "no valid loop added to the center loops");
        // The same layout, so the same quad mesh.
        let quad = |solution: &Solution| {
            let solution = solution.clone();
            let mesh = solution.build_quad(QuadDensity::Fixed(3)).unwrap().quad_mesh;
            (mesh.nr_faces(), mesh.vert_ids().iter().map(|&v| mesh.position(v)).sum::<Vector3D>())
        };
        let ((faces, sum), (center_faces, center_sum)) = (quad(&annealed), quad(&center));
        assert_eq!(faces, center_faces);
        assert!((sum - center_sum).norm() < 1e-6 * sum.norm().max(1.));
    }
}

mod selection {
    use dualcube::optimization::framework::selection::{MIN_CHANCE, MutationSelection, TryCount};
    use dualcube::prelude::HashMap;

    #[test]
    fn chances_follow_success_rates_with_a_floor() {
        let prior = [("a", 0.5), ("b", 0.3), ("c", 0.2), ("off", 0.)];
        let mut selection = MutationSelection::default();
        // Without improvements: the prior.
        let chances = selection.chances(&prior);
        assert_eq!(chances.len(), 3);
        assert!(chances[0].1 > chances[1].1 && chances[1].1 > chances[2].1);
        // `a` tried often with few successes, `b` rarely but with a high rate, `c` never succeeds.
        let count = |tries, successes| TryCount { tries, successes };
        for _ in 0..30 {
            selection.record(HashMap::from_iter([("a", count(20, 1)), ("b", count(2, 1)), ("c", count(5, 0))]));
        }
        let chances: HashMap<_, _> = selection.chances(&prior).into_iter().collect();
        assert!(chances["b"] > chances["a"], "{chances:?}");
        assert!(chances["c"] >= MIN_CHANCE - 1e-12, "{chances:?}");
        assert!((chances.values().sum::<f64>() - 1.).abs() < 1e-9);
        assert!(!chances.contains_key("off"));
    }
}

mod method {
    use dualcube::prelude::*;

    fn with_method(method: Method) -> Solution {
        let mut solution = Solution::new(super::test_mesh());
        solution.quality = method.quality();
        solution.set_method(method);
        solution
    }

    #[test]
    fn presets_have_the_settings_of_their_methods() {
        assert_eq!(Method::default(), Method::new());
        assert_eq!(Method::from(Preset::Paper), Method::paper());
        let paper = Method::paper();
        assert!((paper.search, paper.mutations, paper.loop_cost, paper.score) == (Search::Evolution, Mutations::Random, LoopCost::Angle, Score::Alignment));
        assert!(!paper.primal_cycles && !paper.straighten && !paper.refit_loops && !paper.relocate);
        assert_eq!(parse_choice::<Search>("evolution"), Ok(Search::Evolution));
        // (The starts of earlier versions read as the nearest one.)
        assert_eq!(parse_choice::<Init>("graph-cut"), Ok(Init::Crossing));
        assert_eq!(parse_choice::<Init>("cut-system"), Ok(Init::Skeleton));
        assert!(parse_choice::<Search>("nothing").is_err());
    }

    // The score of the paper: the alignment minus beta per loop.
    #[test]
    fn alignment_score() {
        let report = QualityReport { alignment: Some(0.9), loops: 10, ..QualityReport::default() };
        let weights = Method::paper().quality().weights;
        assert!((report.score(&weights).unwrap() - (0.9 - 0.001 * 10.)).abs() < 1e-12);
    }

    #[test]
    fn smallest_interval_holds_every_group() {
        let groups = [vec![0., 10.], vec![9., 20.], vec![11., -5.]];
        assert_eq!(smallest_interval(&groups), Some((9., 11.)));
        assert_eq!(smallest_interval(&[vec![1.], vec![]]), None);
    }

    // The moves of the angle graphs: crossing an edge is free, and a move costs at most pi^10.
    #[test]
    fn angle_graphs_have_bounded_costs() {
        let mesh = super::test_mesh();
        for graph in build_loop_graphs(&mesh, LoopCost::Angle) {
            assert_eq!(graph.cost, LoopCost::Angle);
            for edge in mesh.edge_ids() {
                assert_eq!(graph.moves.edge_weight(edge, mesh.twin(edge)), Some(&0.));
            }
            assert!(graph.moves.all_edges().all(|(_, _, &cost)| (0. ..=std::f64::consts::PI.powi(10) + 1e-6).contains(&cost)));
        }
    }

    // The paper's method from start to end: a valid solution, by its own mutations, never worse than its start.
    #[test]
    fn paper_method_runs() {
        let mut solution = with_method(Method::paper());
        solution.initialize();
        assert_eq!(solution.loops.len(), 3);
        assert!(solution.layout.as_ref().is_some_and(|layout| layout.rules == Method::paper().layout_rules()));
        let start = solution.score().unwrap();
        let monitor = OptimizationMonitor::default();
        let params = CoupledParams { max_seconds: 20., ..CoupledParams::default() };
        let optimized = solution.optimize(&params, &monitor).unwrap();
        assert!(optimized.dual_is_ok());
        assert!(optimized.score().unwrap() >= start);
        for (mutation, [generated, ..]) in monitor.mutation_stats() {
            assert!(generated == 0 || mutation.ends_with("random"), "{mutation}");
        }
    }

    // Every switch of the paper's method works alone in the full method.
    #[test]
    fn single_switches_run() {
        let paper = Method::paper();
        let crossing = Method { init: Init::Crossing, ..Method::new() };
        for method in [Method { search: paper.search, primal_cycles: false, ..crossing }, Method { mutations: paper.mutations, ..crossing }, Method { loop_cost: paper.loop_cost, ..crossing }, Method { score: paper.score, ..crossing }, Method { corners: paper.corners, ..crossing }, Method { path_cost: paper.path_cost, ..crossing }, Method { init: paper.init, ..crossing }, Method { primal_cycles: false, straighten: false, refit_loops: false, relocate: false, ..crossing }] {
            let mut solution = with_method(method);
            solution.initialize();
            let start = solution.score().unwrap_or_else(|| panic!("{method:?}"));
            let params = CoupledParams { loops: AnnealParams { offspring: 4, steps: 3 }, primal_steps: 2, dual_patience: 1, primal_patience: 1, max_seconds: 5., ..CoupledParams::default() };
            let optimized = solution.optimize(&params, &OptimizationMonitor::default()).unwrap();
            assert!(optimized.dual_is_ok() && optimized.score().unwrap() >= start, "{method:?}");
        }
    }
}
