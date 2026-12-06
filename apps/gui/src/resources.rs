//! Application-wide state: the configuration, the input mesh, the current solution, and the skeleton stages.

use crate::controls::InteractiveMode;
use crate::render::store::MeshProperties;
use bevy::prelude::*;
use dualcube::prelude::*;
use dualcube::skeleton::skeletonize::{Extraction, deflate::CONTRACTION};
use std::collections::BTreeSet;
use std::sync::Arc;

#[derive(Resource, Debug, Clone)]
pub struct Configuration {
    pub direction: Direction,
    pub initialization: Initialization,
    pub skeleton_options: dualcube::skeleton::skeletonize::Options,

    /// The width of the loops (drawn as bands on the model), as a fraction of the diagonal of its bounding box.
    pub loop_width: f64,

    /// The format of the exported figures, and whether they are labelled (see `Job::export_figures`).
    pub figure_format: FigureFormat,
    pub figure_label: bool,


    /// The criterion used to compare solutions (initialization, and the dual phase of the optimization).
    pub quality: QualityParams,
    /// How the optimization runs (see `optimization::method`); used from the next start.
    pub method: Method,
    /// The optimization (see `Solution::optimize`): alternating dual cycles (the annealing of the loops, its steps per
    /// cycle) and primal cycles (`primal_steps` generations of the layout, scored with `primal_weights`); the dual
    /// cycles stop after `dual_patience` cycles without a higher dual score, then the optimization after
    /// `primal_patience` primal cycles without a higher primal score, or after `max_minutes` if `time_limit`; the mutations of both
    /// that are switched off, by name (see `LiveSettings`: they can be changed while it runs).
    pub anneal: AnnealParams,
    pub anneal_disabled: BTreeSet<String>,
    pub dual_patience: usize,
    pub layout_disabled: BTreeSet<String>,
    pub primal_steps: usize,
    pub primal_patience: usize,
    pub primal_weights: QualityWeights,
    pub time_limit: bool,
    pub max_minutes: f64,

    /// The anchors of the loop being added by hand (see `controls`).
    pub loop_anchors: Vec<[EdgeID; 2]>,
    pub interactive_mode: InteractiveMode,

    pub mouse_sensitivity: MouseSensitivity,
    pub camera_up: Vec3,
    /// Freezes the camera (mouse, automatic rotation, up axis), e.g. between exported figures.
    pub camera_locked: bool,
}

impl Configuration {
    /// The time limit of the optimization in seconds (0: none).
    #[must_use]
    pub fn max_seconds(&self) -> f64 {
        if self.time_limit { 60. * self.max_minutes } else { 0. }
    }
}

impl Default for Configuration {
    fn default() -> Self {
        Self {
            direction: Direction::X,
            initialization: Initialization::default(),
            skeleton_options: Default::default(),
            loop_width: 0.006,
            figure_format: FigureFormat::Pdf,
            figure_label: false,
            quality: QualityParams::default(),
            method: Method::default(),
            // All mutations on (the adaptive selection chooses among them).
            anneal: AnnealParams::default(),
            anneal_disabled: BTreeSet::new(),
            dual_patience: CoupledParams::default().dual_patience,
            layout_disabled: BTreeSet::new(),
            primal_steps: CoupledParams::default().primal_steps,
            primal_patience: CoupledParams::default().primal_patience,
            primal_weights: CoupledParams::default().primal_weights,
            time_limit: false,
            max_minutes: 10.,
            loop_anchors: vec![],
            interactive_mode: InteractiveMode::None,
            mouse_sensitivity: MouseSensitivity::default(),
            camera_up: Vec3::Y,
            camera_locked: false,
        }
    }
}

/// The sensitivity of the main camera to the mouse: rotating, translating, and zooming.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MouseSensitivity {
    pub rotate: f32,
    pub translate: f32,
    pub zoom: f32,
}

impl MouseSensitivity {
    /// For small, careful movements.
    pub const PRECISE: Self = Self { rotate: 0.01, translate: 0.01, zoom: 0.01 };

    /// Sets the sensitivity of the camera `controller`, scaled by `factor`.
    pub fn apply(self, controller: &mut bevy_orbit_camera::Controller, factor: f32) {
        controller.mouse_rotate_sensitivity = Vec2::splat(factor * self.rotate);
        controller.mouse_translate_sensitivity = Vec2::splat(factor * self.translate);
        controller.mouse_wheel_zoom_sensitivity = factor * self.zoom;
    }
}

impl Default for MouseSensitivity {
    fn default() -> Self {
        Self { rotate: 0.2, translate: 2., zoom: 0.2 }
    }
}

/// The format of the exported figures.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FigureFormat {
    Pdf,
    Svg,
    Png,
}

impl FigureFormat {
    pub const ALL: [Self; 3] = [Self::Pdf, Self::Svg, Self::Png];

    pub const fn extension(self) -> &'static str {
        match self {
            Self::Pdf => "pdf",
            Self::Svg => "svg",
            Self::Png => "png",
        }
    }
}

/// The input mesh, its placement in the view, and its triangle lookup.
#[derive(Default, Debug, Clone, Resource)]
pub struct InputResource {
    /// The name of the model (its file name, without the extension).
    pub name: String,
    pub mesh: Arc<mehsh::prelude::Mesh<INPUT>>,
    pub properties: MeshProperties,
    pub triangle_lookup: FaceLocation<INPUT>,
}

impl InputResource {
    pub fn new(mesh: Arc<mehsh::prelude::Mesh<INPUT>>) -> Self {
        if mesh.nr_verts() == 0 {
            return InputResource::default();
        }
        let (scale, translation) = mesh.scale_translation();
        Self { name: String::new(), triangle_lookup: mesh.bvh(), mesh, properties: MeshProperties { scale, translation } }
    }
}

/// The current solution, and the corner selected to move (see `controls`).
#[derive(Debug, Clone, Resource)]
pub struct SolutionResource {
    pub current_solution: Solution,
    pub selected_corner: Option<VertKey<POLYCUBE>>,
}

impl Default for SolutionResource {
    fn default() -> Self {
        Self { current_solution: Solution::new(Arc::default()), selected_corner: None }
    }
}


/// How new loops are made: the minimal loop structure (simple; genus 0 only, the default), or from the skeleton.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Initialization {
    #[default]
    Minimal,
    Skeleton,
}

/// Genus from the Euler characteristic, assuming the mesh's closed, connected, orientable surface contract.
pub fn genus(mesh: &mehsh::prelude::Mesh<INPUT>) -> Option<usize> {
    if mesh.nr_verts() == 0 || mesh.nr_faces() == 0 || !mesh.nr_edges().is_multiple_of(2) {
        return None;
    }
    let chi = mesh.nr_verts() as i64 - (mesh.nr_edges() / 2) as i64 + mesh.nr_faces() as i64;
    let twice_genus = 2 - chi;
    (twice_genus >= 0 && twice_genus % 2 == 0).then_some((twice_genus / 2) as usize)
}

/// Positions before the first and after every contraction iteration, in `vert_ids` order.
pub type ContractionStages = Arc<Vec<Vec<Vector3D>>>;

/// The results of the stages of the skeleton initialization (see `jobs::skeleton`), for their views.
#[derive(Resource, Default)]
pub struct SkeletonResource {
    /// The stages of the contraction of the current extraction.
    pub contraction_stages: Option<ContractionStages>,
    /// Contraction stage shown in the deflated layer; `None` shows the result.
    pub contraction_stage: Option<usize>,
    pub state: Option<SkeletonState>,
    /// The stages after extraction.
    pub progress: dualcube::skeleton::pipeline::Progress,
    pub initialization_failure: Option<dualcube::skeleton::pipeline::Failure>,
}

/// The skeleton so far: the contracted mesh, then the extracted skeleton.
#[derive(Clone)]
pub enum SkeletonState {
    Deflated(mehsh::prelude::Mesh<CONTRACTION>),
    Extracted(Extraction),
}

impl SkeletonResource {
    /// A copy of the results that the views show (see `render::objects::skeleton::build`).
    pub fn snapshot(&self) -> Self {
        Self { state: self.state.clone(), progress: self.progress.clone(), ..Self::default() }
    }

    /// The skeleton the patch views show: the labeling's (with its junction splits and cycle repairs), else the
    /// extracted one.
    pub fn current_skeleton(&self) -> Option<&dualcube::skeleton::Skeleton> {
        let extracted = &self.extraction()?.skeleton;
        let labeling = self.progress.labeling.as_ref().map(|a| &a.skeleton);
        let labeled = self.progress.labeled.as_ref().map(|l| &l.skeleton);
        Some(labeling.or(labeled).unwrap_or(extracted))
    }

    pub fn extraction(&self) -> Option<&Extraction> {
        match &self.state {
            Some(SkeletonState::Extracted(extraction)) => Some(extraction),
            _ => None,
        }
    }

    pub fn contracted_mesh(&self) -> Option<&mehsh::prelude::Mesh<CONTRACTION>> {
        match &self.state {
            Some(SkeletonState::Deflated(mesh)) => Some(mesh),
            Some(SkeletonState::Extracted(extraction)) => Some(&extraction.contracted_mesh),
            None => None,
        }
    }
}
