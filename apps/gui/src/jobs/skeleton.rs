//! The skeleton initialization as a job: the stages of `dualcube::skeleton` up to a chosen one, reporting each result
//! to the views as it comes.

use super::{Job, JobResult};
use crate::resources::{ContractionStages, SkeletonResource, SkeletonState};
use crate::ui::ModelViewKind;
use bevy::prelude::*;
use dualcube::prelude::*;
use dualcube::skeleton::pipeline::{Failure, Progress, Stage};
use dualcube::skeleton::skeletonize::{self, Options};
use dualcube::skeleton::SkeletonResult;
use std::sync::Arc;

/// A result of the skeleton initialization while it runs.
pub(crate) enum Update {
    /// A new contraction, with its stages: starts a new extraction.
    Deflated(SkeletonState, ContractionStages),
    State(SkeletonState),
    Progress(Progress),
}

impl Update {
    pub(super) fn apply(self, resource: &mut SkeletonResource) {
        match self {
            // A new extraction invalidates the previous initialization's downstream results.
            Self::Deflated(state, stages) => {
                *resource = SkeletonResource { contraction_stages: Some(stages), state: Some(state), ..Default::default() };
            }
            Self::State(state) => {
                *resource = SkeletonResource { contraction_stages: resource.contraction_stages.take(), state: Some(state), ..Default::default() };
            }
            Self::Progress(progress) => resource.progress = progress,
        }
    }
}

/// The stages of the skeleton initialization, in order (a stage includes the ones before).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum SkeletonStage {
    Deflation,
    Surgery,
    Refinement,
    Certification,
    Labeling,
    Placement,
    Optimization,
    Complete,
}

impl SkeletonStage {
    pub fn view(self) -> ModelViewKind {
        match self {
            Self::Deflation => ModelViewKind::Deflated,
            Self::Surgery => ModelViewKind::Raw,
            Self::Refinement | Self::Certification => ModelViewKind::Skeleton,
            Self::Labeling => ModelViewKind::Labeled,
            Self::Placement | Self::Optimization | Self::Complete => ModelViewKind::Cubes,
        }
    }

    /// The last stage of the pipeline after extraction that runs (none up to refinement).
    fn last(self) -> Option<Stage> {
        match self {
            Self::Deflation | Self::Surgery | Self::Refinement => None,
            Self::Certification => Some(Stage::Certification),
            Self::Labeling => Some(Stage::Labeling),
            Self::Placement => Some(Stage::CubePlacement),
            Self::Optimization => Some(Stage::Optimization),
            Self::Complete => Some(Stage::LoopDrawing),
        }
    }
}

impl Job {
    pub fn extract_skeleton_until(mesh: Arc<mehsh::prelude::Mesh<INPUT>>, options: Options, stop: SkeletonStage) -> Self {
        Self::with_updates("extracting skeleton", move |updates| {
            let publish = |update| {
                let _ = updates.send(update);
            };
            match extract_until_with_updates(&mesh, options, stop, &publish) {
                Ok(state) => {
                    let mut progress = Progress::default();
                    let mut failure = None;
                    if let Some(last) = stop.last()
                        && let SkeletonState::Extracted(extraction) = &state
                    {
                        progress = Progress::from_skeleton(extraction.skeleton.clone());
                        failure = advance_until(&mesh, &mut progress, last, &publish);
                        // Report whether the loops embed.
                        if failure.is_none() && stop == SkeletonStage::Complete && !Solution::new(mesh.clone()).adopt_skeleton_loops(&mut progress) {
                            warn!("The skeleton loops do not embed as a layout");
                        }
                    }
                    if let Some(error) = &failure {
                        warn!("Initialization stopped at {error}");
                    }
                    let view = if stop >= SkeletonStage::Labeling && progress.labeling.is_none() {
                        ModelViewKind::Skeleton
                    } else if stop >= SkeletonStage::Placement && progress.realized.is_none() {
                        ModelViewKind::Labeled
                    } else {
                        stop.view()
                    };
                    Some(JobResult::SkeletonReady { state, view: Some(view), progress, failure })
                }
                Err(error) => {
                    warn!("Failed to extract skeleton: {error}");
                    None
                }
            }
        })
        .preempting()
    }
}

/// Run the stages after extraction through `stop`, publishing each; the failure that stopped them.
fn advance_until(mesh: &Arc<mehsh::prelude::Mesh<INPUT>>, progress: &mut Progress, stop: Stage, publish: &impl Fn(Update)) -> Option<Failure> {
    while progress.next().is_some_and(|s| s <= stop) {
        if let Err(failure) = progress.advance(mesh) {
            return Some(failure);
        }
        publish(Update::Progress(progress.clone()));
    }
    None
}

#[cfg(test)]
pub(crate) fn extract_until(mesh: &Arc<mehsh::prelude::Mesh<INPUT>>, options: Options, stop: SkeletonStage) -> SkeletonResult<SkeletonState> {
    extract_until_with_updates(mesh, options, stop, &|_| {})
}

fn extract_until_with_updates(mesh: &Arc<mehsh::prelude::Mesh<INPUT>>, mut options: Options, stop: SkeletonStage, publish: &impl Fn(Update)) -> SkeletonResult<SkeletonState> {
    options.surgery.validate()?;
    let (contracted, stages) = skeletonize::deflate::run_with_stages(mesh, options.max_iterations, options.contraction_step)?;
    publish(Update::Deflated(SkeletonState::Deflated(contracted.clone()), Arc::new(stages)));
    if stop == SkeletonStage::Deflation {
        return Ok(SkeletonState::Deflated(contracted));
    }
    let refine_embedding = stop == SkeletonStage::Refinement || (stop >= SkeletonStage::Certification && options.refine_embedding);
    options.refine_embedding = false;
    let mut extraction = skeletonize::extract_from_contracted(mesh, contracted, options)?;
    publish(Update::State(SkeletonState::Extracted(extraction.clone())));
    if refine_embedding {
        skeletonize::refinement::run(mesh, &mut extraction.skeleton)?;
        extraction.skeleton.validate(mesh)?;
        publish(Update::State(SkeletonState::Extracted(extraction.clone())));
    }
    info!("Skeleton: {} nodes, {} edges", extraction.skeleton.nodes.len(), extraction.skeleton.edges.len());
    Ok(SkeletonState::Extracted(extraction))
}
