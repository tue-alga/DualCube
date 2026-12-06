//! The command line: load a model, run the skeleton initialization up to a stage, show a view, and save a screenshot
//! (for visual iteration without clicking). The computations run as the usual background jobs.

use crate::jobs::{Job, SkeletonStage};
use crate::resources::Configuration;
use crate::ui::{ModelView, ModelViewKind};
use bevy::prelude::*;
use clap::{CommandFactory, Parser};
use dualcube::skeleton::skeletonize::Options;
use std::ffi::OsString;
use std::path::PathBuf;

/// The startup commands.
#[derive(Parser, Debug)]
#[command(
    name = "gui",
    about = "DualCube GUI",
    after_help = "\
Run from the repository root:
  cargo run -p gui -- --load <model> --auto-start skeleton
  cargo run -p gui -- --load <model> --stop-after surgery --view combined

The GUI stays open unless --quit-after is given. --stop-after implies auto-start.
Both --flag value and --flag=value are accepted."
)]
struct Args {
    /// Import a mesh or saved solution.
    #[arg(long, value_name = "PATH", value_parser = path)]
    load: Option<PathBuf>,
    /// Run skeleton initialization after loading.
    #[arg(long, value_parser = ["skeleton"])]
    auto_start: Option<String>,
    /// Run through input, deflation, surgery, refinement, certification, labeling, placement, optimization, or
    /// drawing.
    #[arg(long, value_name = "STAGE", value_parser = stage)]
    stop_after: Option<Stage>,
    /// input, deflated, raw, skeleton, skeleton-gray, tree, labeled, patches, skeleton-loops, optimized,
    /// combined, optimized-combined, optimized-skeleton, optimized-skeleton-gray, optimized-skeleton-loops,
    /// placed-skeleton, node-cubes, cubes, cubes-primal, cubes-dual, lifted, dual, primal.
    #[arg(long, value_parser = view)]
    view: Option<ModelViewKind>,
    /// Enable embedding refinement (default off).
    #[arg(long, overrides_with = "no_refinement")]
    refinement: bool,
    /// Skip embedding refinement.
    #[arg(long, overrides_with = "refinement")]
    no_refinement: bool,
    /// Smooth the patch boundaries after surgery (default off).
    #[arg(long)]
    smooth_boundaries: bool,
    /// Deflation iteration limit [default: 50].
    #[arg(long, value_name = "COUNT")]
    iterations: Option<usize>,
    /// Growth of the contraction weight per iteration, above 1 [default: 4].
    #[arg(long, value_name = "NUMBER", value_parser = contraction_step)]
    contraction_step: Option<f64>,
    /// Surgery shape weight [default: 1].
    #[arg(long, value_name = "NUMBER", value_parser = weight)]
    shape_weight: Option<f64>,
    /// Surgery sampling weight [default: 0.1].
    #[arg(long, value_name = "NUMBER", value_parser = weight)]
    sampling_weight: Option<f64>,
    /// Surgery handle-cycle bonus [default: 1000000].
    #[arg(long, value_name = "NUMBER", value_parser = weight)]
    handle_bonus: Option<f64>,
    /// Run through a stage (as --stop-after, or skeleton for the initialization pipeline) and exit (nonzero on
    /// failure).
    #[arg(long, value_name = "STAGE", value_parser = quit_stage)]
    quit_after: Option<Stage>,
    /// Show exactly these layers once the startup view shows (e.g. lambert,y-loops).
    #[arg(long, value_name = "A,B,...", value_delimiter = ',')]
    layers: Option<Vec<String>>,
    /// Color scheme: nord, maxim, algo, grayscale, okabe-ito, usgc-earth.
    #[arg(long, value_name = "NAME", value_parser = palette)]
    palette: Option<usize>,
    /// The gray of the charcoal surfaces under the loops (0 to 1) [default: 0.145].
    #[arg(long, value_name = "GRAY", value_parser = weight)]
    charcoal: Option<f64>,
    /// How much thicker the loops are drawn [default: 1].
    #[arg(long, value_name = "FACTOR", value_parser = weight)]
    loop_thickness: Option<f64>,
    /// Camera position (the model fits in about [-25, 25]^3).
    #[arg(long, value_name = "X,Y,Z", value_parser = eye)]
    eye: Vec<Vec3>,
    /// Save a screenshot once the startup view shows (then exit with --quit-after, or right away if no stage is
    /// given).
    #[arg(long, value_name = "PATH.png", value_parser = path)]
    screenshot: Option<PathBuf>,
    /// The axis the model stands up along (x, y or z): up on the screen, and in the color of Y (and Y in
    /// its color), so that models standing up along different axes look alike [default: y].
    #[arg(long, value_name = "AXIS", value_parser = up_axis)]
    up: Option<usize>,
}

// A stage to stop after: none (the input) or a stage of the skeleton pipeline; and whether it is the whole pipeline
// (`skeleton`).
#[derive(Clone, Copy, Debug)]
struct Stage(Option<SkeletonStage>, bool);

#[derive(Resource, Default)]
pub struct Launch {
    pub(crate) path: Option<PathBuf>,
    pub stop: Option<SkeletonStage>,
    pub(crate) view: Option<ModelViewKind>,
    pub(crate) options: Options,
    pub(crate) quit: bool,
    pub screenshot: Option<PathBuf>,
    pub eye: Option<Vec3>,
    pub layers: Option<Vec<String>>,
}

impl Launch {
    pub fn from_env_or_exit() -> Self {
        match Self::parse(std::env::args_os().skip(1)) {
            Ok(Some(launch)) => launch,
            Ok(None) => {
                let _ = Args::command().print_help();
                std::process::exit(0);
            }
            Err(error) => {
                eprintln!("{error}");
                std::process::exit(2);
            }
        }
    }

    /// The startup commands of `args` (without the program name); `None` for `--help`.
    pub(crate) fn parse(args: impl IntoIterator<Item = OsString>) -> Result<Option<Self>, String> {
        let args = match Args::try_parse_from(std::iter::once(OsString::from("gui")).chain(args)) {
            Ok(args) => args,
            Err(error) if !error.use_stderr() => return Ok(None),
            Err(error) => return Err(error.to_string()),
        };
        let mut launch = Self { path: args.load, view: args.view, quit: args.quit_after.is_some(), screenshot: args.screenshot, eye: args.eye.first().copied(), layers: args.layers, ..Self::default() };
        if let Some(iterations) = args.iterations {
            launch.options.max_iterations = iterations;
        }
        if let Some(step) = args.contraction_step {
            launch.options.contraction_step = step;
        }
        let surgery = &mut launch.options.surgery;
        for (value, weight) in [(args.shape_weight, &mut surgery.shape_weight), (args.sampling_weight, &mut surgery.sampling_weight), (args.handle_bonus, &mut surgery.handle_bonus)] {
            if let Some(value) = value {
                *weight = value;
            }
        }
        if let Some(axis) = args.up {
            crate::colors::set_up_axis(axis);
        }
        if let Some(gray) = args.charcoal {
            crate::colors::set_charcoal(gray as f32);
        }
        if let Some(factor) = args.loop_thickness {
            crate::render::objects::input_mesh::set_loop_thickness(factor as f32);
        }
        if let Some(index) = args.palette {
            crate::colors::set_palette(index);
        }
        let refinement = (args.refinement || args.no_refinement).then_some(args.refinement);
        let quit_skeleton = args.quit_after.is_some_and(|stage| stage.1);
        let auto_start = args.auto_start.is_some() || quit_skeleton;
        let stop = args.stop_after.map(|stage| stage.0);
        let mut quit_after = args.quit_after.filter(|stage| !stage.1).map(|stage| stage.0);
        let requests_refinement = stop == Some(Some(SkeletonStage::Refinement)) || quit_after == Some(Some(SkeletonStage::Refinement));
        if requests_refinement && refinement == Some(false) {
            return Err("--no-refinement conflicts with stopping after refinement".into());
        }
        launch.options.refine_embedding = refinement.unwrap_or(requests_refinement);
        launch.options.smooth_boundaries = args.smooth_boundaries;
        if quit_skeleton {
            quit_after = Some(Some(SkeletonStage::Complete));
        }
        if let (Some(stop), Some(quit)) = (stop, quit_after)
            && stop != quit
        {
            return Err("--stop-after and --quit-after must name the same stage".into());
        }
        launch.stop = stop.or(quit_after).unwrap_or_else(|| auto_start.then_some(SkeletonStage::Complete));
        if launch.stop == Some(SkeletonStage::Surgery) {
            launch.options.refine_embedding = false;
        }
        if (auto_start || stop.is_some() || quit_after.is_some() || launch.quit || launch.view.is_some()) && launch.path.is_none() {
            return Err("Startup actions require --load <path>".into());
        }
        if let Some(view) = launch.view {
            let available = match view {
                ModelViewKind::Input | ModelViewKind::Dual | ModelViewKind::Primal => true,
                ModelViewKind::Deflated => launch.stop.is_some(),
                ModelViewKind::Lifted => launch.stop == Some(SkeletonStage::Complete),
                ModelViewKind::Optimized | ModelViewKind::OptimizedCombined | ModelViewKind::OptimizedSkeleton | ModelViewKind::OptimizedGraySkeleton | ModelViewKind::OptimizedSkeletonLoops => launch.stop >= Some(SkeletonStage::Optimization),
                ModelViewKind::PlacedSkeleton | ModelViewKind::NodeCubes | ModelViewKind::Cubes | ModelViewKind::CubesPrimal | ModelViewKind::CubesDual => launch.stop >= Some(SkeletonStage::Placement),
                ModelViewKind::Tree | ModelViewKind::Labeled => launch.stop >= Some(SkeletonStage::Labeling),
                _ => launch.stop >= Some(SkeletonStage::Surgery),
            };
            if !available {
                return Err("The requested view is not available at the chosen stop stage".into());
            }
        }
        Ok(Some(launch))
    }

    pub fn configuration(&self) -> Configuration {
        Configuration { skeleton_options: self.options, ..default() }
    }

    pub fn finish(&self, success: bool, view: &mut ModelView, exit: &mut MessageWriter<'_, AppExit>) {
        if let Some(selected) = self.view {
            view.show_when_ready(selected);
        }
        if success {
            info!("GUI startup complete");
        } else {
            error!("GUI startup failed; see the preceding error");
        }
        // (With a screenshot, the app exits once it is saved, see `screenshot`.)
        if self.quit && self.screenshot.is_none() {
            exit.write(if success { AppExit::Success } else { AppExit::error() });
        }
    }
}

fn path(value: &str) -> Result<PathBuf, String> {
    if value.is_empty() {
        return Err("a path is required".into());
    }
    Ok(PathBuf::from(value))
}

fn stage(value: &str) -> Result<Stage, String> {
    let stage = match value {
        "input" => None,
        "deflation" => Some(SkeletonStage::Deflation),
        "surgery" => Some(SkeletonStage::Surgery),
        "refinement" => Some(SkeletonStage::Refinement),
        "certification" => Some(SkeletonStage::Certification),
        "labeling" => Some(SkeletonStage::Labeling),
        "placement" | "cubes" => Some(SkeletonStage::Placement),
        "optimization" => Some(SkeletonStage::Optimization),
        "drawing" => Some(SkeletonStage::Complete),
        _ => return Err(format!("unknown stage: {value}")),
    };
    Ok(Stage(stage, false))
}

fn quit_stage(value: &str) -> Result<Stage, String> {
    if value == "skeleton" {
        return Ok(Stage(Some(SkeletonStage::Complete), true));
    }
    stage(value)
}

fn view(value: &str) -> Result<ModelViewKind, String> {
    Ok(match value {
        "input" => ModelViewKind::Input,
        "deflated" => ModelViewKind::Deflated,
        "raw" => ModelViewKind::Raw,
        "skeleton" => ModelViewKind::Skeleton,
        "skeleton-gray" => ModelViewKind::GraySkeleton,
        "tree" => ModelViewKind::Tree,
        "labeled" => ModelViewKind::Labeled,
        "patches" => ModelViewKind::Patches,
        "skeleton-loops" => ModelViewKind::SkeletonLoops,
        "optimized" => ModelViewKind::Optimized,
        "combined" => ModelViewKind::Combined,
        "optimized-combined" => ModelViewKind::OptimizedCombined,
        "optimized-skeleton" => ModelViewKind::OptimizedSkeleton,
        "optimized-skeleton-gray" => ModelViewKind::OptimizedGraySkeleton,
        "optimized-skeleton-loops" => ModelViewKind::OptimizedSkeletonLoops,
        "placed-skeleton" => ModelViewKind::PlacedSkeleton,
        "node-cubes" => ModelViewKind::NodeCubes,
        "cubes" => ModelViewKind::Cubes,
        "cubes-primal" => ModelViewKind::CubesPrimal,
        "cubes-dual" => ModelViewKind::CubesDual,
        "lifted" => ModelViewKind::Lifted,
        "dual" => ModelViewKind::Dual,
        "primal" => ModelViewKind::Primal,
        _ => return Err(format!("unknown view: {value}")),
    })
}

fn contraction_step(value: &str) -> Result<f64, String> {
    value.parse().ok().filter(|step: &f64| step.is_finite() && *step > 1.).ok_or_else(|| "requires a number above 1".to_owned())
}

fn up_axis(value: &str) -> Result<usize, String> {
    ["x", "y", "z"].iter().position(|axis| value.eq_ignore_ascii_case(axis)).ok_or_else(|| format!("unknown axis: {value} (x, y or z)"))
}

fn weight(value: &str) -> Result<f64, String> {
    let weight: f64 = value.parse().map_err(|_| "not a number")?;
    if !weight.is_finite() || weight < 0. {
        return Err("requires a finite, nonnegative number".into());
    }
    Ok(weight)
}

fn palette(value: &str) -> Result<usize, String> {
    crate::colors::PALETTES.iter().position(|p| p.name.eq_ignore_ascii_case(value)).ok_or_else(|| format!("unknown palette: {value}"))
}

fn eye(value: &str) -> Result<Vec3, String> {
    let v: Vec<f32> = value.split(',').map(str::parse).collect::<Result<_, _>>().map_err(|_| "requires x,y,z")?;
    let [x, y, z] = v[..] else {
        return Err("requires x,y,z".into());
    };
    Ok(Vec3::new(x, y, z))
}

pub fn start(launch: Res<'_, Launch>, configuration: Res<'_, Configuration>, mut jobs: MessageWriter<'_, Job>) {
    if let Some(path) = &launch.path {
        jobs.write(Job::import(path.clone(), configuration.clone()).for_startup());
    }
}

/// Places the camera at `--eye` once.
pub fn place_camera(launch: Res<'_, Launch>, mut done: Local<'_, bool>, mut cameras: Query<'_, '_, &mut bevy_orbit_camera::LookTransform, With<bevy_orbit_camera::Controller>>) {
    if *done {
        return;
    }
    if let (Some(eye), Ok(mut look)) = (launch.eye, cameras.single_mut()) {
        let offset = Vec3::from(crate::render::Objects::InputMesh);
        look.eye = eye + offset;
        look.target = offset;
        *done = true;
    }
}

/// Saves `--screenshot` once the startup view is shown and no job runs (e.g., the rest of the pipeline after the
/// initialization) nor are the skeleton layers being built, and its meshes had a few frames to load, then exits.
pub fn screenshot(mut commands: Commands<'_, '_>, launch: Res<'_, Launch>, view: Res<'_, ModelView>, mut settings: ResMut<'_, crate::render::store::RenderObjectSettingStore>, mut frames: Local<'_, Option<u32>>, mut exit: MessageWriter<'_, AppExit>, job_state: Res<'_, crate::jobs::JobState>, skeleton_layers: Res<'_, crate::render::objects::skeleton::SkeletonLayers>) {
    let Some(path) = &launch.screenshot else {
        return;
    };
    let shown = match launch.view {
        Some(selected) => view.active == Some(selected) && view.pending.is_none(),
        None => view.active.is_some(),
    };
    match frames.as_mut() {
        None if shown => {
            if let Some(layers) = &launch.layers {
                let layers: Vec<&str> = layers.iter().map(String::as_str).collect();
                crate::ui::views::apply_render_preset(&mut settings, &layers);
            }
            *frames = Some(0);
        }
        None => {}
        // (Counted again while a job runs: the view is complete once they all finished.)
        Some(n) if *n < 30 && (job_state.request.is_some() || skeleton_layers.pending()) => *n = 0,
        Some(n) => {
            *n += 1;
            if *n == 30 {
                info!("saving a screenshot to {}", path.display());
                commands.spawn(bevy::render::view::screenshot::Screenshot::primary_window()).observe(bevy::render::view::screenshot::save_to_disk(path.clone()));
            }
            // (Saving happens a few frames after the capture.)
            if *n == 90 && (launch.quit || launch.stop.is_none()) {
                exit.write(AppExit::Success);
            }
        }
    }
}
