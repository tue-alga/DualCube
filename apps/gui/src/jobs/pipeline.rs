//! The solution pipeline: loops → dual → corners → layout → polycube. Each stage clones the solution, applies
//! one operation, and reports a [`JobResult::StageCompleted`]; [`Stage::next_job`] runs the next stage, and the last
//! one refreshes the renders.

use super::{Job, JobResult};
use crate::render;
use crate::resources::Configuration;
use bevy::prelude::*;
use dualcube::prelude::*;
use mehsh::prelude::VertKey;

/// A completed stage of the pipeline.
#[derive(Clone, Copy)]
pub(crate) enum Stage {
    Graph,
    Loops,
    Dual,
    Corners,
    Layout,
    Polycube,
}

impl Stage {
    /// The job that follows this stage (the pipeline runs to the end, then refreshes the renders).
    pub(super) fn next_job(self, solution: Solution, configuration: Configuration) -> Job {
        match self {
            Self::Graph | Self::Polycube => Job::refresh(solution, configuration),
            Self::Loops => Job::compute_dual(solution, configuration),
            Self::Dual => Job::place_corners(solution),
            Self::Corners => Job::place_paths(solution),
            Self::Layout => Job::compute_polycube(solution),
        }
    }
}

/// Clones the solution and applies `operation` to it; logs a warning and returns `None` if the operation fails.
fn try_step<E: std::fmt::Debug>(solution: &Solution, operation: &str, f: impl FnOnce(&mut Solution) -> Result<(), E>) -> Option<Solution> {
    let mut modified = solution.clone();
    f(&mut modified).map_err(|err| warn!("Failed to {operation}: {err:?}")).ok()?;
    Some(modified)
}

/// A job that applies one operation (see `try_step`) and completes `stage`.
fn step<E: std::fmt::Debug>(description: &'static str, solution: Solution, stage: Stage, operation: &'static str, f: impl Fn(&mut Solution) -> Result<(), E> + Send + Sync + 'static) -> Job {
    Job::new(description, move || completed(stage, try_step(&solution, operation, &f)?))
}

// A new solution on the mesh of the given one, without loops: only its flow fields and graphs are kept (they only depend
// on the mesh), with the quality criterion of the configuration.
pub(super) fn fresh(solution: &Solution, configuration: &Configuration) -> Solution {
    let mut fresh = Solution::new(solution.mesh_ref.clone());
    fresh.flow_graphs = solution.flow_graphs.clone();
    fresh.method = solution.method;
    fresh.quality = configuration.quality;
    fresh.set_method(configuration.method);
    fresh
}

// A new solution from scratch (see `Solution::initialize`); only the flow fields and graphs are kept (see `fresh`).
fn initialized(solution: &Solution, configuration: &Configuration) -> Option<Solution> {
    if configuration.initialization == crate::resources::Initialization::Skeleton {
        warn!("Initialize the skeleton before starting the optimization");
        return None;
    }
    if configuration.method.init.genus_0_only() && crate::resources::genus(&solution.mesh_ref) != Some(0) {
        warn!("The {} initialization needs genus 0; choose one for any genus (skeleton, cut system, planes, tunnels or deformation)", configuration.method.init.name());
        return None;
    }
    let mut initialized = fresh(solution, configuration);
    initialized.initialize();
    Some(initialized)
}

fn completed(stage: Stage, solution: Solution) -> Option<JobResult> {
    Some(JobResult::StageCompleted { stage, solution })
}

impl Job {
    pub fn initialize_loops(solution: Solution, configuration: Configuration) -> Self {
        if configuration.initialization == crate::resources::Initialization::Skeleton {
            let stop = super::SkeletonStage::Complete;
            return Self::extract_skeleton_until(solution.mesh_ref, configuration.skeleton_options, stop);
        }
        Self::new("initializing loops", move || {
            completed(Stage::Loops, initialized(&solution, &configuration)?)
        })
        // A new start: replaces a running optimization.
        .preempting()
    }

    /// Optimize the loops and the layout (see `Solution::optimize`), reporting to the monitor (see `OptimizationLive`);
    /// supervised: it runs until stopped. A solution without a layout gets the layout of its loops, or is initialized
    /// first if that fails or it has none.
    pub fn optimize(solution: Solution, configuration: Configuration, monitor: OptimizationMonitor) -> Self {
        Self::new("optimizing", move || {
            let params = CoupledParams { loops: configuration.anneal, primal_steps: configuration.primal_steps, primal_weights: configuration.primal_weights, dual_patience: configuration.dual_patience, primal_patience: configuration.primal_patience, max_seconds: configuration.max_seconds() };
            let mut solution = solution.clone();
            solution.quality = configuration.quality;
            solution.set_method(configuration.method);
            // (Loops without a layout, e.g. imported: their layout first.)
            if solution.layout.is_none() && solution.loops.len() >= 3 && let Err(err) = solution.reconstruct_solution(false) {
                warn!("The loops have no layout ({err}); initializing instead");
            }
            if solution.layout.is_none() || solution.loops.len() < 3 {
                let Some(initialized) = initialized(&solution, &configuration) else {
                    monitor.finish();
                    return None;
                };
                solution = initialized;
            }
            if solution.layout.is_none() {
                warn!("Failed to optimize the solution: the initialization failed");
                monitor.finish();
                return completed(Stage::Loops, solution);
            }
            match solution.optimize(&params, &monitor) {
                // The result is embedded (dual, layout, polycube): only the polycube follows.
                Ok(optimized) => completed(Stage::Layout, optimized),
                Err(e) => {
                    warn!("Failed to optimize the solution. {e}");
                    None
                }
            }
        })
    }

    /// Straighten the paths of the layout (see `Solution::straighten_layout`), as the first step of the post-processing
    /// of the optimization, on request; also after relayout. The loops stay.
    pub fn straighten_paths(solution: Solution) -> Self {
        step("straightening paths", solution, Stage::Layout, "straighten the paths", Solution::straighten_layout)
    }

    /// Refit the loops: every loop through the middle of its patches of the layout (see `Solution::center_loops`), as
    /// the second step of the post-processing, on request. The layout stays.
    pub fn refit_loops(solution: Solution) -> Self {
        Self::new("refitting loops", move || match solution.center_loops() {
            Some(fitted) => completed(Stage::Polycube, fitted),
            None => {
                warn!("Failed to refit the loops: they would not keep the loop structure");
                None
            }
        })
    }

    /// Relocate the layout by relayout (see `Solution::relocate_layout`), as the last step of the post-processing, on
    /// request: kept only if it scores higher. The loops stay.
    pub fn relocate_layout(solution: Solution) -> Self {
        Self::new("relocating layout", move || match solution.relocate_layout(&OptimizationMonitor::default()) {
            Ok(relocated) => completed(Stage::Layout, relocated),
            Err(e) => {
                warn!("Failed to relocate the layout: {e}");
                None
            }
        })
    }

    /// A solution without loops (and so without layout and polycube): only the input mesh, with its flow
    /// fields and graphs (they only depend on the mesh).
    pub fn clear(solution: Solution, configuration: Configuration) -> Self {
        Self::new("clearing the solution", move || completed(Stage::Graph, fresh(&solution, &configuration)))
    }

    /// The flow fields and graphs of the solution; with a configuration, then its layout (the pipeline from the dual on,
    /// with the method and quality of the configuration): for an imported solution with loops but without a layout.
    pub fn prepare_flow(solution: Solution, layout: Option<Configuration>) -> Self {
        Self::new("computing flow fields and graphs", move || {
            let mut solution = solution.clone();
            solution.prepare_flow();
            let Some(configuration) = &layout else {
                return completed(Stage::Graph, solution);
            };
            solution.quality = configuration.quality;
            solution.set_method(configuration.method);
            completed(Stage::Loops, solution)
        })
    }

    pub fn compute_dual(solution: Solution, configuration: Configuration) -> Self {
        Self::new("computing dual", move || {
            match try_step(&solution, "construct dual and polycube", Solution::build_dual_and_polycube) {
                Some(modified) => completed(Stage::Dual, modified),
                // On failure still refresh, so the user sees the (unchanged) solution.
                None => Some(JobResult::Refreshed(render::refresh(&solution, &configuration))),
            }
        })
    }

    pub fn place_corners(solution: Solution) -> Self {
        step("placing corners", solution, Stage::Corners, "place corners and paths", Solution::place_corners)
    }

    pub fn move_corner(solution: Solution, corner: VertKey<POLYCUBE>, new_vertex: VertID) -> Self {
        step("moving corner", solution, Stage::Layout, "move corner", move |s| s.move_corner_to(corner, new_vertex))
    }

    pub fn place_paths(solution: Solution) -> Self {
        step("placing paths", solution, Stage::Layout, "place paths", Solution::place_paths)
    }

    pub fn compute_polycube(solution: Solution) -> Self {
        step("computing polycube", solution, Stage::Polycube, "resize polycube", |s| s.resize_polycube(false))
    }

    pub fn refresh(solution: Solution, configuration: Configuration) -> Self {
        Self::new("refreshing", move || Some(JobResult::Refreshed(render::refresh(&solution, &configuration))))
    }
}
