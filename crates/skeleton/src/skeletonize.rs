//! Skeleton extraction: contraction, connectivity surgery, and optional boundary smoothing and
//! embedding refinement. `extract` also keeps the contracted mesh and the raw skeleton.

pub mod deflate;
pub mod refinement;
pub mod smoothing;
pub mod surgery;

use crate::{Skeleton, SkeletonResult};
use dualcube_dual::types::prelude::*;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug)]
pub struct Options {
    pub max_iterations: usize,
    /// Growth factor of the contraction weight per iteration (see [`deflate::DEFAULT_STEP`]).
    pub contraction_step: f64,
    pub refine_embedding: bool,
    /// Smooth the boundaries geometrically after surgery (see [`smoothing`]), for display.
    pub smooth_boundaries: bool,
    pub surgery: surgery::Options,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            max_iterations: 50,
            contraction_step: deflate::DEFAULT_STEP,
            refine_embedding: false,
            smooth_boundaries: false,
            surgery: surgery::Options::default(),
        }
    }
}

/// Extraction states, retained for inspection without running later stages.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Extraction {
    pub contracted_mesh: Mesh<deflate::CONTRACTION>,
    pub raw: Skeleton,
    pub skeleton: Skeleton,
    pub genus: usize,
}

/// Extract a skeleton with the default contraction and refinement settings.
pub fn run(mesh: &Mesh<INPUT>) -> SkeletonResult<Skeleton> {
    Ok(extract(mesh, Options::default())?.skeleton)
}

pub fn extract(mesh: &Mesh<INPUT>, options: Options) -> SkeletonResult<Extraction> {
    options.surgery.validate()?;
    let contracted_mesh = deflate::run(mesh, options.max_iterations, options.contraction_step)?;
    extract_from_contracted(mesh, contracted_mesh, options)
}

/// Continue from a contracted mesh with matching topology. Only surgery, smoothing, and refinement
/// options apply.
pub fn extract_from_contracted(
    mesh: &Mesh<INPUT>,
    contracted_mesh: Mesh<deflate::CONTRACTION>,
    options: Options,
) -> SkeletonResult<Extraction> {
    // Surgery checks the input and its result, whose cycle rank is the genus.
    let raw = surgery::run(&contracted_mesh, mesh, options.surgery)?;
    let genus = raw.edges.len() + 1 - raw.nodes.len();
    let mut skeleton = raw.clone();
    if options.smooth_boundaries {
        smoothing::run(mesh, &mut skeleton);
    }
    if options.refine_embedding {
        refinement::run(mesh, &mut skeleton)?;
        skeleton.validate(mesh)?;
    }
    Ok(Extraction {
        contracted_mesh,
        raw,
        skeleton,
        genus,
    })
}
