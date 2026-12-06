//! All tests of this crate.

// The test model (a sphere).
fn tetrahedron() -> dualcube::prelude::Solution {
    dualcube_io::import_solution(&dualcube_tests::mesh("tetrahedron.obj")).unwrap()
}

mod cli {
    use crate::cli::*;
    use crate::jobs::SkeletonStage;
    use crate::ui::{ModelView, ModelViewKind};
    use bevy::prelude::*;
    use std::ffi::OsString;
    use std::path::PathBuf;

    fn parse(args: &[&str]) -> Result<Launch, String> {
        Launch::parse(args.iter().map(OsString::from)).map(Option::unwrap)
    }

    #[test]
    fn startup_defaults_and_options() {
        assert!(parse(&[]).unwrap().path.is_none());
        assert!(!parse(&[]).unwrap().configuration().skeleton_options.refine_embedding);
        let launch = parse(&["--load", "models/a model.obj", "--auto-start=skeleton", "--view=combined"]).unwrap();
        assert_eq!(launch.path.unwrap(), PathBuf::from("models/a model.obj"));
        assert_eq!(launch.stop, Some(SkeletonStage::Complete));
        assert!(!launch.options.refine_embedding);
        assert_eq!(launch.view, Some(ModelViewKind::Combined));
        assert!(!launch.quit);
        let launch = parse(&["--load=a.obj", "--auto-start", "skeleton", "--no-refinement", "--shape-weight=2", "--sampling-weight=0", "--handle-bonus=12", "--iterations=7"]).unwrap();
        assert_eq!(launch.stop, Some(SkeletonStage::Complete));
        assert_eq!(launch.options.max_iterations, 7);
        assert_eq!(launch.options.surgery.shape_weight, 2.);
        assert_eq!(launch.options.surgery.sampling_weight, 0.);
        assert_eq!(launch.options.surgery.handle_bonus, 12.);
    }

    #[test]
    fn stage_controls() {
        for (name, stage) in [("input", None), ("deflation", Some(SkeletonStage::Deflation)), ("surgery", Some(SkeletonStage::Surgery)), ("refinement", Some(SkeletonStage::Refinement)), ("certification", Some(SkeletonStage::Certification)), ("labeling", Some(SkeletonStage::Labeling)), ("placement", Some(SkeletonStage::Placement)), ("optimization", Some(SkeletonStage::Optimization)), ("drawing", Some(SkeletonStage::Complete))] {
            let launch = parse(&["--load=a.obj", "--stop-after", name]).unwrap();
            assert_eq!(launch.stop, stage);
            assert!(!launch.quit);
            let launch = parse(&["--load=a.obj", "--quit-after", name]).unwrap();
            assert_eq!(launch.stop, stage);
            assert!(launch.quit);
        }
        for args in [
            vec!["--auto-start=skeleton"],
            vec!["--load"],
            vec!["--load", "--auto-start=skeleton"],
            vec!["--load=a.obj", "--stop-after=unknown"],
            vec!["--load=a.obj", "--stop-after=surgery", "--view=labeled"],
            vec!["--load=a.obj", "--stop-after=deflation", "--view=combined"],
            vec!["--load=a.obj", "--stop-after=placement", "--view=optimized"],
            vec!["--load=a.obj", "--stop-after=surgery", "--quit-after=refinement"],
            vec!["--load=a.obj", "--stop-after=refinement", "--no-refinement"],
            vec!["--shape-weight=NaN"],
            vec!["--sampling-weight=-1"],
            vec!["--handle-bonus=inf"],
            vec!["--iterations=-1"],
            vec!["--unknown"],
        ] {
            assert!(parse(&args).is_err(), "{args:?}");
        }
        assert!(Launch::parse([OsString::from("--help")]).unwrap().is_none());
        // The automatic initialization runs the whole pipeline, optionally with the refinement.
        for action in ["--auto-start=skeleton", "--quit-after=skeleton"] {
            let launch = parse(&["--load=a.obj", action]).unwrap();
            assert_eq!(launch.stop, Some(SkeletonStage::Complete));
            let launch = parse(&["--load=a.obj", action, "--refinement"]).unwrap();
            assert_eq!(launch.stop, Some(SkeletonStage::Complete));
            assert!(launch.options.refine_embedding);
        }
        let launch = parse(&["--load=a.obj", "--auto-start=skeleton", "--view=optimized"]).unwrap();
        assert_eq!(launch.view, Some(ModelViewKind::Optimized));
    }

    fn run_startup(launch: Launch) -> (App, AppExit) {
        use crate::render::store::{RenderObjectSettingStore, RenderObjectStore};
        use crate::resources::{InputResource, SkeletonResource, SolutionResource};
        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .insert_resource(launch.configuration())
            .insert_resource(launch)
            .init_resource::<InputResource>()
            .init_resource::<SolutionResource>()
            .init_resource::<SkeletonResource>()
            .init_resource::<RenderObjectStore>()
            .init_resource::<RenderObjectSettingStore>()
            .init_resource::<ModelView>()
            .init_resource::<crate::render::objects::skeleton::SkeletonLayers>()
            .add_plugins(crate::jobs::JobPlugin)
            .add_systems(Startup, start)
            .add_systems(Update, (crate::render::objects::skeleton::sync, crate::render::store::update_render_settings, crate::ui::apply_pending_view).chain().after(crate::jobs::poll_jobs));
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        loop {
            app.update();
            if let Some(exit) = app.should_exit() {
                // (The skeleton layers are built in the background: the view shows once they are.)
                while app.world().resource::<crate::render::objects::skeleton::SkeletonLayers>().pending() {
                    assert!(std::time::Instant::now() < deadline, "Layers not built");
                    std::thread::sleep(std::time::Duration::from_millis(5));
                    app.update();
                }
                app.update();
                return (app, exit);
            }
            assert!(std::time::Instant::now() < deadline, "Startup did not finish");
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
    }

    #[test]
    fn startup_jobs() {
        use crate::render::Objects;
        use crate::render::store::RenderObjectSettingStore;
        use crate::resources::{SkeletonResource, SolutionResource};
        let path = dualcube_tests::mesh("tetrahedron.obj");
        for stage in [SkeletonStage::Deflation, SkeletonStage::Surgery, SkeletonStage::Refinement, SkeletonStage::Labeling, SkeletonStage::Placement] {
            let (app, exit) = run_startup(Launch { path: Some(path.clone()), stop: Some(stage), view: (stage != SkeletonStage::Deflation).then_some(ModelViewKind::Combined), quit: true, ..default() });
            assert_eq!(exit, AppExit::Success);
            let state = app.world().resource::<SkeletonResource>();
            assert!(state.contracted_mesh().is_some());
            assert_eq!(state.progress.labeled.is_some(), matches!(stage, SkeletonStage::Labeling | SkeletonStage::Placement));
            assert!(state.initialization_failure.is_none());
            assert_eq!(state.extraction().is_some(), stage != SkeletonStage::Deflation);
            assert!(app.world().resource::<SolutionResource>().current_solution.flow_graphs.is_none());
            let settings = &app.world().resource::<RenderObjectSettingStore>().objects[&Objects::InputMesh];
            let layer = if stage == SkeletonStage::Deflation {
                "deflated"
            } else if matches!(stage, SkeletonStage::Labeling | SkeletonStage::Placement) {
                "labeled skeleton"
            } else {
                "skeleton"
            };
            assert!(settings.visible[layer]);
            assert!(!settings.visible["lambert"]);
            if stage != SkeletonStage::Deflation {
                assert!(settings.visible["translucent patches"]);
                assert!(!settings.visible["patch boundaries"]);
            }
        }
        let (app, exit) = run_startup(Launch { path: Some(path.with_file_name("missing-startup-model.obj")), quit: true, ..default() });
        assert_eq!(exit, AppExit::error());
        assert!(app.world().resource::<SkeletonResource>().state.is_none());
    }

    #[test]
    fn auto_start_and_stops() {
        use crate::render::Objects;
        use crate::render::store::RenderObjectSettingStore;
        use crate::resources::SkeletonResource;
        let path = dualcube_tests::mesh("tetrahedron.obj");
        for stop in [None, Some("surgery"), Some("labeling")] {
            let mut args = vec![OsString::from("--load"), path.as_os_str().to_owned(), OsString::from("--auto-start=skeleton"), OsString::from("--view=combined")];
            if let Some(stop) = stop {
                args.extend([OsString::from("--stop-after"), OsString::from(stop)]);
            }
            let mut launch = Launch::parse(args).unwrap().unwrap();
            launch.quit = true;
            let (app, exit) = run_startup(launch);
            assert_eq!(exit, AppExit::Success);
            let state = app.world().resource::<SkeletonResource>();
            assert!(state.initialization_failure.is_none());
            if stop.is_none() {
                assert!(state.progress.loops.is_some());
                let solution = &app.world().resource::<crate::resources::SolutionResource>().current_solution;
                assert_eq!(solution.loops.len(), state.progress.loops.as_ref().unwrap().len());
                assert!(solution.dual.is_ok());
                assert!(state.extraction().is_some());
                assert!(state.progress.labeling.is_some());
                state.progress.realized.as_ref().unwrap().validate(&app.world().resource::<crate::resources::InputResource>().mesh).unwrap();
            }
            assert_eq!(state.progress.labeled.is_some(), stop != Some("surgery"));
            let settings = &app.world().resource::<RenderObjectSettingStore>().objects[&Objects::InputMesh].visible;
            assert_eq!(settings["skeleton"], stop == Some("surgery"));
            if stop != Some("surgery") {
                assert!(settings["labeled skeleton"]);
            }
        }
    }

    #[test]
    fn cube_view_without_optimization() {
        let path = dualcube_tests::mesh("tetrahedron.obj");
        let launch = Launch::parse([OsString::from("--load"), path.into_os_string(), OsString::from("--quit-after=placement"), OsString::from("--view=cubes")]).unwrap().unwrap();
        let (app, exit) = run_startup(launch);
        assert_eq!(exit, AppExit::Success);
        let state = app.world().resource::<crate::resources::SkeletonResource>();
        assert!(state.progress.realized.is_some());
        assert!(state.initialization_failure.is_none());
        let settings = &app.world().resource::<crate::render::store::RenderObjectSettingStore>().objects[&crate::render::Objects::InputMesh].visible;
        assert!(settings["placed cubes"]);
        assert!(settings["cube edges"]);
        assert!(!settings["lambert"]);
        assert!(parse(&["--load=a.obj", "--stop-after=labeling", "--view=cubes"]).is_err());
    }
}

mod resources {
    use crate::resources::*;
    use bevy::prelude::*;
    use dualcube::prelude::*;

    #[test]
    fn genus_of_sphere_and_torus() {
        assert_eq!(genus(&mehsh::prelude::Mesh::default()), None);
        assert_eq!(genus(&super::tetrahedron().mesh_ref), Some(0));

        let (n, m) = (8, 6);
        let mut positions = Vec::new();
        let mut faces = Vec::new();
        for i in 0..n {
            for j in 0..m {
                let u = std::f64::consts::TAU * i as f64 / n as f64;
                let v = std::f64::consts::TAU * j as f64 / m as f64;
                positions.push(Vector3D::new((3. + v.cos()) * u.cos(), (3. + v.cos()) * u.sin(), v.sin()));
                let (a, b, c, d) = (i * m + j, ((i + 1) % n) * m + j, ((i + 1) % n) * m + (j + 1) % m, i * m + (j + 1) % m);
                faces.extend([vec![a, b, c], vec![a, c, d]]);
            }
        }
        let torus = mehsh::prelude::Mesh::from(&faces, &positions).unwrap().0;
        assert_eq!(genus(&torus), Some(1));
    }
}

mod jobs_skeleton {
    use crate::jobs::skeleton::Update;
    use crate::jobs::skeleton::*;
    use crate::jobs::{Job, JobResult};
    use crate::resources::{SkeletonResource, SkeletonState};
    use bevy::prelude::*;
    use dualcube::prelude::*;
    use dualcube::skeleton::skeletonize::{self, Options};
    use std::sync::Arc;

    #[test]
    fn stop_stages() {
        let solution = super::tetrahedron();
        let mesh = &solution.mesh_ref;
        assert!(matches!(extract_until(mesh, Options::default(), SkeletonStage::Deflation).unwrap(), SkeletonState::Deflated(_)));
        let SkeletonState::Extracted(raw) = extract_until(mesh, Options::default(), SkeletonStage::Surgery).unwrap() else {
            panic!("Missing surgery result");
        };
        for (id, node) in &raw.raw.nodes {
            assert_eq!(node.position, raw.skeleton.nodes[id].position);
        }
        let SkeletonState::Extracted(refined) = extract_until(mesh, Options::default(), SkeletonStage::Refinement).unwrap() else {
            panic!("Missing refinement result");
        };
        let centers = dualcube::skeleton::geometry::SurfaceGeometry::build(mesh, &raw.raw).unwrap().centroids().unwrap();
        for (id, node) in &refined.skeleton.nodes {
            assert_eq!(node.position, centers[id]);
            assert_eq!(refined.raw.nodes[id].position, raw.raw.nodes[id].position);
        }
    }

    mod live {
        use super::*;
        use crate::jobs::{self, JobState};
        use crate::render::{
            Objects,
            store::{RenderObject, RenderObjectSettingStore, RenderObjectStore},
        };
        use crate::resources::{Configuration, InputResource, SolutionResource};
        use crate::ui::ModelView;
        use bevy::prelude::Update as UiUpdate;
        use dualcube::prelude::Mesh;
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::{Mutex, mpsc};
        use std::time::{Duration, Instant};

        fn mesh() -> Arc<Mesh<INPUT>> {
            crate::tests::tetrahedron().mesh_ref
        }

        fn until(app: &mut App, ready: impl Fn(&App) -> bool) {
            let deadline = Instant::now() + Duration::from_secs(5);
            loop {
                app.update();
                if ready(app) {
                    return;
                }
                assert!(Instant::now() < deadline, "Timed out waiting for intermediate UI state");
                std::thread::sleep(Duration::from_millis(2));
            }
        }

        #[test]
        fn snapshots_while_running() {
            let mesh = mesh();
            let extraction = skeletonize::extract(&mesh, Options::default()).unwrap();
            let contracted = extraction.contracted_mesh.clone();
            let mut app = App::new();
            app.add_plugins(MinimalPlugins)
                .insert_resource(InputResource::new(mesh))
                .init_resource::<Configuration>()
                .init_resource::<SolutionResource>()
                .init_resource::<SkeletonResource>()
                .init_resource::<RenderObjectStore>()
                .init_resource::<RenderObjectSettingStore>()
                .init_resource::<ModelView>()
                .init_resource::<crate::cli::Launch>()
                .init_resource::<crate::render::objects::skeleton::SkeletonLayers>()
                .init_resource::<JobState>()
                .init_resource::<jobs::OptimizationLive>()
                .add_message::<Job>()
                .add_systems(UiUpdate, (jobs::submit_jobs, jobs::poll_jobs, crate::render::objects::skeleton::sync).chain());
            app.world_mut().resource_mut::<RenderObjectStore>().objects.insert(Objects::InputMesh, RenderObject::default());
            let (release, gate) = mpsc::channel();
            let gate = Mutex::new(gate);
            let done = Arc::new(AtomicBool::new(false));
            let finished = done.clone();
            let first = contracted.clone();
            let job = Job::with_updates("test extraction", move |updates| {
                updates.send(Update::State(SkeletonState::Deflated(first.clone()))).unwrap();
                gate.lock().unwrap().recv_timeout(Duration::from_secs(5)).unwrap();
                updates.send(Update::State(SkeletonState::Extracted(extraction.clone()))).unwrap();
                gate.lock().unwrap().recv_timeout(Duration::from_secs(5)).unwrap();
                // An obsolete worker may still finish after another job has replaced it.
                let _ = updates.send(Update::State(SkeletonState::Extracted(extraction.clone())));
                finished.store(true, Ordering::SeqCst);
                None
            });
            app.world_mut().write_message(job);
            until(&mut app, |app| app.world().resource::<SkeletonResource>().contracted_mesh().is_some());
            assert_eq!(app.world().resource::<JobState>().request, Some("test extraction"));
            assert!(app.world().resource::<SkeletonResource>().extraction().is_none());
            until(&mut app, |app| app.world().resource::<RenderObjectStore>().objects[&Objects::InputMesh].features.contains_key("deflated"));
            release.send(()).unwrap();
            until(&mut app, |app| app.world().resource::<SkeletonResource>().extraction().is_some());
            assert_eq!(app.world().resource::<JobState>().request, Some("test extraction"));
            until(&mut app, |app| app.world().resource::<RenderObjectStore>().objects[&Objects::InputMesh].features.contains_key("skeleton"));
            assert!(app.should_exit().is_none());

            app.world_mut().write_message(
                Job::with_updates("replacement", move |updates| {
                    updates.send(Update::State(SkeletonState::Deflated(contracted.clone()))).unwrap();
                    None
                })
                .preempting(),
            );
            until(&mut app, |app| app.world().resource::<JobState>().request.is_none());
            release.send(()).unwrap();
            until(&mut app, |_| done.load(Ordering::SeqCst));
            assert!(app.world().resource::<SkeletonResource>().extraction().is_none());
            until(&mut app, |app| !app.world().resource::<RenderObjectStore>().objects[&Objects::InputMesh].features.contains_key("skeleton"));
        }

        #[test]
        fn initialization_publishes_stages() {
            use dualcube::skeleton::pipeline::Stage;
            let job = Job::extract_skeleton_until(mesh(), Options::default(), SkeletonStage::Complete);
            let (sender, receiver) = mpsc::channel();
            let Some(JobResult::SkeletonReady { failure, progress, .. }) = (job.run)(&sender) else {
                panic!("Missing final initialization result");
            };
            assert!(failure.is_none(), "{failure:?}");
            assert!(progress.loops.is_some());
            let mut updates = receiver.try_iter();
            assert!(matches!(updates.next(), Some(Update::Deflated(SkeletonState::Deflated(_), _))));
            assert!(matches!(updates.next(), Some(Update::State(SkeletonState::Extracted(_)))));
            let stages = [Stage::Certification, Stage::Labeling, Stage::CubePlacement, Stage::Optimization, Stage::LoopDrawing];
            for (i, &stage) in stages.iter().enumerate() {
                let Some(Update::Progress(progress)) = updates.next() else {
                    panic!("Missing stage snapshot");
                };
                assert!(progress.done(stage));
                assert_eq!(progress.next(), stages.get(i + 1).copied());
            }
            assert!(updates.next().is_none());
        }
    }
}

mod render_objects_skeleton {
    use crate::render::Objects;
    use crate::render::objects::skeleton::cubes;
    use crate::render::objects::skeleton::*;
    use crate::render::store::{RenderAsset, RenderObject, RenderObjectStore};
    use crate::resources::{InputResource, SkeletonResource};
    use bevy::mesh::{Mesh as BevyMesh, VertexAttributeValues};
    use bevy::prelude::*;
    use dualcube::prelude::*;
    use dualcube::skeleton::{LabeledSkeleton, Skeleton};

    // Updates the app until the skeleton layers (built in the background) are shown.
    fn settle(app: &mut App) {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        app.update();
        while app.world().resource::<SkeletonLayers>().pending() {
            assert!(std::time::Instant::now() < deadline, "Layers not built");
            std::thread::sleep(std::time::Duration::from_millis(2));
            app.update();
        }
    }

    #[test]
    fn extraction_layers() {
        let solution = super::tetrahedron();
        let extraction = dualcube::skeleton::skeletonize::extract(&solution.mesh_ref, Default::default()).unwrap();
        let mut store = RenderObjectStore::default();
        store.objects.insert(Objects::InputMesh, RenderObject::default());
        let mut app = App::new();
        app.add_plugins(TaskPoolPlugin::default()).insert_resource(InputResource::new(solution.mesh_ref)).insert_resource(SkeletonResource { state: Some(crate::resources::SkeletonState::Extracted(extraction)), ..default() }).insert_resource(store).init_resource::<SkeletonLayers>().add_systems(Update, sync);
        settle(&mut app);
        let object = &app.world().resource::<RenderObjectStore>().objects[&Objects::InputMesh];
        assert!(object.features.contains_key("patches"));
        assert!(object.features.contains_key("translucent patches"));
        assert!(object.features.contains_key("patch boundaries"));
        assert!(object.features.contains_key("skeleton"));
        assert!(!object.features.contains_key("labeled skeleton"));
        for asset in object.features.values() {
            if let RenderAsset::Mesh(mesh) | RenderAsset::TranslucentMesh(mesh) = asset {
                let positions = mesh.attribute(BevyMesh::ATTRIBUTE_POSITION).unwrap().as_float3().unwrap();
                assert!(positions.iter().flatten().all(|x| x.is_finite()));
                let normals = mesh.attribute(BevyMesh::ATTRIBUTE_NORMAL).unwrap().as_float3().unwrap();
                assert!(normals.iter().flatten().all(|x| x.is_finite()));
            }
        }
        for (label, expected_alpha) in [("patches", 1.), ("translucent patches", 0.3)] {
            let (RenderAsset::Mesh(mesh) | RenderAsset::TranslucentMesh(mesh)) = &object.features[label] else {
                panic!("Missing patch mesh");
            };
            let Some(VertexAttributeValues::Float32x4(colors)) = mesh.attribute(BevyMesh::ATTRIBUTE_COLOR) else {
                panic!("Missing patch colors");
            };
            assert!(!colors.is_empty());
            assert!(colors.iter().all(|c| c[3] == expected_alpha));
        }
        app.world_mut().resource_mut::<RenderObjectStore>().objects.insert(Objects::InputMesh, RenderObject::default());
        settle(&mut app);
        assert!(app.world().resource::<RenderObjectStore>().objects[&Objects::InputMesh].features.contains_key("skeleton"));
        *app.world_mut().resource_mut::<SkeletonResource>() = Default::default();
        *app.world_mut().resource_mut::<InputResource>() = Default::default();
        settle(&mut app);
        assert!(app.world().resource::<RenderObjectStore>().objects[&Objects::InputMesh].features.is_empty());
    }

    #[test]
    fn labeled_graph() {
        use dualcube::skeleton::{EdgeLabel, PatchBoundary, SkeletonEdge, SkeletonNode};
        let mut skeleton = Skeleton::default();
        let a = skeleton.nodes.insert(SkeletonNode { position: Vector3D::zeros() });
        let b = skeleton.nodes.insert(SkeletonNode { position: Vector3D::x() });
        let edge = skeleton.edges.insert(SkeletonEdge { nodes: [a, b], boundary: PatchBoundary { crossings: vec![] } });
        let mut labeled = LabeledSkeleton { skeleton, labels: Default::default() };
        labeled.labels.insert(edge, EdgeLabel { direction: Direction::X, sign: Sign::Positive });
        let gray = graph(&labeled.skeleton, None, &HashMap::default(), 1., Vector3D::zeros());
        let colored = graph(&labeled.skeleton, Some(&labeled), &HashMap::default(), 1., Vector3D::zeros());
        let Some(VertexAttributeValues::Float32x4(gray_colors)) = gray.attribute(BevyMesh::ATTRIBUTE_COLOR) else {
            panic!("Missing colors");
        };
        let Some(VertexAttributeValues::Float32x4(axis_colors)) = colored.attribute(BevyMesh::ATTRIBUTE_COLOR) else {
            panic!("Missing colors");
        };
        assert_ne!(gray_colors[0], axis_colors[0]);
        labeled.skeleton.nodes[b].position = Vector3D::zeros();
        let coincident = graph(&labeled.skeleton, Some(&labeled), &HashMap::default(), 1., Vector3D::zeros());
        assert!(coincident.count_vertices() > 0);
    }

    #[test]
    fn region_colors_differ() {
        let solution = super::tetrahedron();
        let raw = dualcube::skeleton::skeletonize::run(&solution.mesh_ref).unwrap();
        let labeled = dualcube::skeleton::label::attempt(&solution.mesh_ref, &raw).unwrap().labeled();
        let stages = [&labeled.skeleton, &raw];
        let colors = region_colors(&stages);
        for stage in stages {
            assert!(stage.nodes.keys().all(|id| colors.contains_key(&id)));
            for edge in stage.edges.values() {
                let [a, b] = edge.nodes;
                assert!(a == b || colors[&a] != colors[&b]);
            }
        }
        assert!(colors.values().all(|color| PASTEL.contains(color)));
    }

    #[test]
    fn cube_view_geometry() {
        let solution = super::tetrahedron();
        let raw = dualcube::skeleton::skeletonize::run(&solution.mesh_ref).unwrap();
        let labeled = dualcube::skeleton::label::attempt(&solution.mesh_ref, &raw).unwrap().labeled();
        let mut realized = dualcube::skeleton::place_cubes::run(&solution.mesh_ref, &labeled).unwrap();
        for (_, position) in &mut realized.node_positions {
            *position *= 3.;
        }
        realized.validate(&solution.mesh_ref).unwrap();
        let mut object = RenderObject::default();
        cubes::add(&mut object, &realized, &region_colors(&[&realized.labeled.skeleton]));
        let RenderAsset::Mesh(mesh) = &object.features[SkeletonLayer::Cubes.label()] else {
            panic!("Missing cube mesh");
        };
        assert!(mesh.count_vertices() > 0);
        let normals = mesh.attribute(BevyMesh::ATTRIBUTE_NORMAL).unwrap().as_float3().unwrap();
        assert!(normals.iter().any(|n| n.iter().filter(|&&x| x.abs() > 0.1).count() > 1));
        assert!(normals.iter().all(|n| n.iter().filter(|&&x| x.abs() > 0.1).count() <= 2));
        let positions = mesh.attribute(BevyMesh::ATTRIBUTE_POSITION).unwrap().as_float3().unwrap();
        for (points, normals) in positions.as_chunks::<3>().0.iter().zip(normals.as_chunks::<3>().0) {
            let [a, b, c] = [Vec3::from(points[0]), Vec3::from(points[1]), Vec3::from(points[2])];
            assert!((b - a).cross(c - a).dot(Vec3::from(normals[0])) > 0.);
        }
        for attribute in [BevyMesh::ATTRIBUTE_POSITION, BevyMesh::ATTRIBUTE_NORMAL] {
            assert!(mesh.attribute(attribute).unwrap().as_float3().unwrap().iter().flatten().all(|x| x.is_finite()));
        }
        assert!(!SkeletonLayer::Cubes.is_surface());
        for layer in [SkeletonLayer::CubesPrimal, SkeletonLayer::CubesDual] {
            let RenderAsset::Mesh(other) = &object.features[layer.label()] else {
                panic!("Missing {} mesh", layer.label());
            };
            assert_eq!(other.count_vertices(), mesh.count_vertices());
            assert!(!layer.is_surface());
        }
        // The node cubes alone: six faces of two triangles each.
        let RenderAsset::Mesh(nodes) = &object.features[SkeletonLayer::NodeCubes.label()] else {
            panic!("Missing node cube mesh");
        };
        assert_eq!(nodes.count_vertices(), 36 * realized.node_positions.len());
        let RenderAsset::Mesh(placed) = &object.features[SkeletonLayer::PlacedSkeleton.label()] else {
            panic!("Missing placed skeleton mesh");
        };
        assert!(placed.count_vertices() > 0);
        assert!(object.features.contains_key(SkeletonLayer::NodeCubeEdges.label()));
        assert!(object.features.contains_key(SkeletonLayer::CubeEdges.label()));
    }

    #[test]
    fn patch_colors_are_kept() {
        let solution = super::tetrahedron();
        let mesh = &solution.mesh_ref;
        let extraction = dualcube::skeleton::skeletonize::extract(mesh, Default::default()).unwrap();
        let mut progress = dualcube::skeleton::pipeline::Progress::from_skeleton(extraction.skeleton.clone());
        progress.run_through(mesh, dualcube::skeleton::pipeline::Stage::Optimization).unwrap();
        let state = SkeletonResource { state: Some(crate::resources::SkeletonState::Extracted(extraction)), progress, ..default() };
        let object = build(mesh, &state, crate::resources::Configuration::default().loop_width);
        let colors = |label: &str| {
            let RenderAsset::Mesh(mesh) = &object.features[label] else {
                panic!("Missing {label}");
            };
            let Some(VertexAttributeValues::Float32x4(colors)) = mesh.attribute(BevyMesh::ATTRIBUTE_COLOR) else {
                panic!("Missing colors of {label}");
            };
            colors.iter().map(|c| c.map(f32::to_bits)).collect::<HashSet<_>>()
        };
        let original = colors(SkeletonLayer::Patches.label());
        let optimized = colors(SkeletonLayer::OptimizedPatches.label());
        assert!(!optimized.is_empty() && optimized.is_subset(&original));
        assert!(object.features.contains_key(SkeletonLayer::OptimizedBoundaries.label()));
        assert!(SkeletonLayer::OptimizedPatches.is_surface());
    }
}

mod ui_popup {
    use crate::ui::popup::*;
    use bevy::prelude::*;
    use bevy_egui::egui;
    use egui::{Context, Event, Id, Popup, RawInput, Rect};
    use egui::{PointerButton, Pos2, pos2, vec2};

    struct Harness {
        ctx: Context,
        button: Rect,
        item: Rect,
        other: Rect,
        item_clicks: usize,
        other_clicks: usize,
        combo: bool,
    }

    impl Harness {
        fn new() -> Self {
            Self::with_combo(false)
        }

        fn with_combo(combo: bool) -> Self {
            let mut harness = Self { ctx: Context::default(), button: Rect::NOTHING, item: Rect::NOTHING, other: Rect::NOTHING, item_clicks: 0, other_clicks: 0, combo };
            harness.frame(Vec::new());
            harness.frame(Vec::new());
            harness.click(harness.button.center());
            harness.frame(Vec::new());
            assert!(Popup::is_any_open(&harness.ctx));
            harness
        }

        fn frame(&mut self, events: Vec<Event>) -> bool {
            let input = RawInput { screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(800., 600.))), focused: true, events, ..Default::default() };
            let pass_through = dismiss_on_input(&self.ctx, &input);
            let mut output = self.ctx.run_ui(input, |ui| {
                egui::Panel::top(crate::ui::TOP_BAR).show(ui, |ui| {
                    if self.combo {
                        let response = egui::ComboBox::from_id_salt("method")
                            .selected_text("Method")
                            .show_ui(ui, |ui| {
                                ui.label("Choice");
                            })
                            .response;
                        self.button = response.rect;
                        track(&response);
                        return;
                    }
                    let response = ui.button("Menu");
                    self.button = response.rect;
                    popup(&response).show(|ui| {
                        let item = ui.button("Inside action");
                        self.item = item.rect;
                        self.item_clicks += usize::from(item.clicked());
                    });
                });
                egui::Area::new(Id::new("other control")).fixed_pos(pos2(400., 150.)).show(ui.ctx(), |ui| {
                    let button = ui.button("Outside action");
                    self.other = button.rect;
                    self.other_clicks += usize::from(button.clicked());
                });
            });
            output.textures_delta.clear();
            pass_through
        }

        fn pointer(&mut self, pos: Pos2, button: PointerButton, pressed: bool) -> bool {
            self.frame(vec![Event::PointerMoved(pos), Event::PointerButton { pos, button, pressed, modifiers: Default::default() }])
        }

        fn click(&mut self, pos: Pos2) {
            self.pointer(pos, PointerButton::Primary, true);
            self.pointer(pos, PointerButton::Primary, false);
        }
    }

    #[test]
    fn outside_press_closes_menu() {
        for button in [PointerButton::Primary, PointerButton::Secondary, PointerButton::Middle] {
            let mut harness = Harness::new();
            assert!(harness.pointer(pos2(700., 500.), button, true));
            assert!(!Popup::is_any_open(&harness.ctx));
            assert!(harness.ctx.input(|i| i.pointer.button_pressed(button)));
        }
    }

    #[test]
    fn inside_action_keeps_menu_open() {
        let mut harness = Harness::new();
        harness.click(harness.item.center());
        assert_eq!(harness.item_clicks, 1);
        assert!(Popup::is_any_open(&harness.ctx));
    }

    #[test]
    fn outside_click_reaches_control() {
        let mut harness = Harness::new();
        harness.click(harness.other.center());
        assert_eq!(harness.other_clicks, 1);
        assert!(!Popup::is_any_open(&harness.ctx));
    }

    #[test]
    fn menu_toggle_and_focus_loss() {
        let mut harness = Harness::new();
        harness.click(harness.button.center());
        assert!(!Popup::is_any_open(&harness.ctx));
        harness.click(harness.button.center());
        assert!(Popup::is_any_open(&harness.ctx));
        dismiss_on_input(&harness.ctx, &RawInput { focused: false, ..Default::default() });
        assert!(!Popup::is_any_open(&harness.ctx));
    }

    #[test]
    fn dropdown_closes_on_press() {
        let mut harness = Harness::with_combo(true);
        assert!(harness.pointer(pos2(700., 500.), PointerButton::Secondary, true));
        assert!(!Popup::is_any_open(&harness.ctx));
    }
}
