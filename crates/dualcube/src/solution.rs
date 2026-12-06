//! The [`Solution`]: the editable state of the pipeline, from loops to quad mesh.
//!
//! From the input mesh, a solution derives flow graphs ([`dualcube_dual::flow`]), dual loops and their dual structure
//! ([`dualcube_dual`]), the polycube and its layout ([`dualcube_primal`]), and a quad mesh ([`Quad`]).

use crate::prelude::*;

use serde::{Deserialize, Serialize};
use slotmap::SlotMap;
use std::sync::Arc;
use std::time::Instant;
use thiserror::Error;

/// Why a step of the pipeline failed.
#[derive(Error, Debug, Clone)]
pub enum SolutionError {
    #[error("the dual structure is invalid: {0}")]
    Dual(#[from] PropertyViolationError),
    #[error("the layout is invalid: {0}")]
    Layout(#[from] LayoutError),
    #[error("no dual structure")]
    NoDual,
    #[error("no layout")]
    NoPrimal,
    #[error("no valid polycube")]
    NoPolycube,
    #[error("the quad mesh could not be built")]
    QuadFailed,
}

/// Number of path insertion orders that are tried (in parallel) when embedding the layout; the shortest embedding is
/// kept.
pub const LAYOUT_CANDIDATES: usize = 4;
/// As `LAYOUT_CANDIDATES`, cheap, for scoring many candidates.
pub const FAST_LAYOUT_CANDIDATES: usize = 1;

/// The stored part of a [`Solution`] (in saved files).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SolutionPersistence {
    pub mesh_ref: Arc<Mesh<INPUT>>,
    pub loops: SlotMap<LoopID, Loop>,
    // The paths and corners of the layout on the input mesh (see `StoredLayout`); without one, the loops are embedded
    // again on load. (The dual structure and the polycube are built again from the loops.)
    #[serde(default)]
    pub layout: Option<StoredLayout>,
}

/// A layout as stored (see `PathsOnInput`), its corners and paths keyed by segments of the loop structure (see
/// `SegmentKey`): a corner by a segment of its loop region (on its left), a path by the segment it crosses (from the
/// region on its left to the one on its right). So it fits the dual structure and the polycube built again from the
/// same loops, exactly.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct StoredLayout {
    pub corners: Vec<(SegmentKey, Location)>,
    pub paths: Vec<(SegmentKey, Vec<Location>)>,
}

impl StoredLayout {
    // The layout's paths and corners, keyed by segments.
    fn of(layout: &Layout, dual: &Dual, polycube: &Polycube) -> Option<Self> {
        let PathsOnInput { corners, paths } = layout.paths_on_input();
        let structure = &dual.loop_structure;
        let region = |corner: VertKey<POLYCUBE>| polycube.region_to_vertex.get_by_right(&corner).copied();
        let corners = corners.into_iter().map(|(corner, at)| Some((dual.segment_key(structure.edges(region(corner)?).next()?), at))).collect::<Option<_>>()?;
        let paths = paths
            .into_iter()
            .map(|(edge, points)| {
                let (left, right) = (region(polycube.structure.root(edge))?, region(polycube.structure.toor(edge))?);
                let segment = structure.edges(left).find(|&s| structure.face(structure.twin(s)) == right)?;
                Some((dual.segment_key(segment), points))
            })
            .collect::<Option<_>>()?;
        Some(Self { corners, paths })
    }

    // The paths and corners on the given dual structure and polycube (built from the same loops).
    fn on(&self, dual: &Dual, polycube: &Polycube) -> Option<PathsOnInput> {
        let structure = &dual.loop_structure;
        let vertex = |region| polycube.region_to_vertex.get_by_left(&region).copied();
        let corners = self.corners.iter().map(|&(key, at)| Some((vertex(structure.face(dual.segment_with_key(key)?))?, at))).collect::<Option<_>>()?;
        let paths = self
            .paths
            .iter()
            .map(|(key, points)| {
                let segment = dual.segment_with_key(*key)?;
                let (u, v) = (vertex(structure.face(segment))?, vertex(structure.face(structure.twin(segment)))?);
                Some((polycube.structure.edge_between_verts(u, v)?.0, points.clone()))
            })
            .collect::<Option<_>>()?;
        Some(PathsOnInput { corners, paths })
    }
}

/// The loops on an input mesh and everything derived from them.
#[derive(Debug, Clone)]
pub struct Solution {
    pub mesh_ref: Arc<Mesh<INPUT>>,
    pub loops: SlotMap<LoopID, Loop>,
    /// The points of the loops on every edge, in order.
    pub(crate) order: EdgeOrder,

    pub dual: Result<Dual, PropertyViolationError>,
    pub polycube: Option<Polycube>,
    pub layout: Option<Layout>,

    /// Per axis, the graph that loops are sampled from (computed lazily, see `prepare_flow`).
    pub flow_graphs: Option<Arc<[FlowGraph; 3]>>,

    /// How the optimization runs (see `optimization::method`).
    pub method: Method,

    /// The criterion that scores this solution (see `score`).
    pub quality: QualityParams,

    /// Annealing: misalignment per input face of the layout, kept when the layout is dropped, to target bad regions.
    pub(crate) targets: Option<Arc<Vec<(FaceID, f64)>>>,

    /// Annealing: the corners of this (or the parent's) layout, kept when the layout is dropped (see `CornerHint`).
    pub(crate) corner_hint: Option<Arc<CornerHint>>,

    /// Annealing: the penalty per loop (see `Solution::compute_loop_penalties`), kept when the layout is dropped.
    pub(crate) loop_penalties: Option<Arc<HashMap<LoopID, f64>>>,
}

/// The corners of a layout per loop region, to place the corners of a similar solution (e.g., a mutation) at the same
/// positions: regions that share most of their vertices (`HINT_OVERLAP`) get the old corner as target.
#[derive(Debug)]
pub struct CornerHint {
    region_of: HashMap<VertID, usize>,
    sizes: Vec<usize>,
    positions: Vec<Vector3D>,
}

// The fraction of vertices two regions must share (both ways) to count as the same region.
const HINT_OVERLAP: f64 = 0.7;

impl CornerHint {
    /// The corners of the layout of a solution (`None` without a layout).
    pub(crate) fn of(solution: &Solution) -> Option<Self> {
        let dual = solution.dual.as_ref().ok()?;
        let layout = solution.layout.as_ref()?;
        let mut hint = Self { region_of: HashMap::default(), sizes: vec![], positions: vec![] };
        for region in dual.loop_structure.face_ids() {
            let Some(&vert) = layout.polycube_ref.region_to_vertex.get_by_left(&region).and_then(|corner| layout.vert_to_corner.get_by_left(corner)) else {
                continue;
            };
            let verts = dual.region_to_verts(region);
            if verts.is_empty() {
                continue;
            }
            let index = hint.positions.len();
            hint.sizes.push(verts.len());
            hint.positions.push(layout.granulated_mesh.position(vert));
            for v in verts {
                hint.region_of.insert(v, index);
            }
        }
        Some(hint)
    }

    /// The corner targets for the regions of a similar dual structure.
    fn targets(&self, dual: &Dual, polycube: &Polycube) -> HashMap<LoopRegionID, Vector3D> {
        let mut targets = HashMap::default();
        for region in dual.loop_structure.face_ids() {
            if polycube.region_to_vertex.get_by_left(&region).is_none() {
                continue;
            }
            let verts = dual.region_to_verts(region);
            let mut counts: HashMap<usize, usize> = HashMap::default();
            for v in &verts {
                if let Some(&index) = self.region_of.get(v) {
                    *counts.entry(index).or_default() += 1;
                }
            }
            if let Some((index, count)) = counts.into_iter().max_by_key(|&(_, count)| count)
                && count as f64 >= HINT_OVERLAP * verts.len() as f64
                && count as f64 >= HINT_OVERLAP * self.sizes[index] as f64
            {
                targets.insert(region, self.positions[index]);
            }
        }
        targets
    }
}

impl Solution {
    #[must_use]
    pub fn to_persistence(&self) -> SolutionPersistence {
        let layout = match (&self.layout, &self.dual, &self.polycube) {
            (Some(layout), Ok(dual), Some(polycube)) => StoredLayout::of(layout, dual, polycube),
            _ => None,
        };
        SolutionPersistence { mesh_ref: self.mesh_ref.clone(), loops: self.loops.clone(), layout }
    }

    pub fn from_persistence(data: SolutionPersistence) -> Self {
        let mut solution = Self::new(data.mesh_ref);
        solution.replace_loops(data.loops);
        // The dual structure and the polycube of the loops, and the layout on its stored paths; dropped if they no
        // longer fit (the loops are embedded again).
        if solution.build_dual_and_polycube().is_ok()
            && let (Ok(dual), Some(polycube), Some(stored)) = (&solution.dual, &solution.polycube, &data.layout)
        {
            let mut layout = Layout::new(dual, polycube);
            let paths = stored.on(dual, polycube).ok_or(LayoutError::InvalidPath);
            solution.layout = paths.and_then(|paths| layout.set_paths_on_input(&paths)).inspect_err(|err| warn!("from_persistence: the stored layout does not fit ({err}); it is dropped")).ok().map(|()| layout);
        }
        solution
    }

    /// Drop everything derived from the loops.
    pub fn clear(&mut self) {
        self.dual = Err(PropertyViolationError::default());
        self.polycube = None;
        self.layout = None;
    }

    /// Create a new (empty) solution from an input mesh.
    pub fn new(mesh_ref: Arc<Mesh<INPUT>>) -> Self {
        Self { mesh_ref, loops: SlotMap::with_key(), order: EdgeOrder::default(), dual: Err(PropertyViolationError::default()), polycube: None, layout: None, flow_graphs: None, method: Method::default(), quality: QualityParams::default(), targets: None, corner_hint: None, loop_penalties: None }
    }

    /// Ensure the per-axis graphs of `Method::loop_cost` exist; loops are sampled from them.
    pub fn prepare_flow(&mut self) {
        if self.flow_graphs.as_ref().is_some_and(|graphs| graphs[0].cost == self.method.loop_cost) {
            return;
        }
        self.flow_graphs = Some(Arc::new(build_loop_graphs(&self.mesh_ref, self.method.loop_cost)));
    }

    /// Construct the dual structure and the polycube from the current loops.
    pub fn build_dual_and_polycube(&mut self) -> Result<(), SolutionError> {
        self.layout = None;
        self.polycube = None;

        // Reuse the dual structure if it is up to date.
        let dual = match self.dual.as_ref().ok().filter(|_| self.dual_is_current()) {
            Some(dual) => dual.clone(),
            None => Dual::from(self.mesh_ref.clone(), &self.loops)?,
        };
        let polycube = Polycube::from_dual(&dual);

        if polycube.is_degenerate() {
            warn!("build_dual_and_polycube: invalid polycube");
            return Err(SolutionError::NoPolycube);
        }
        self.dual = Ok(dual);
        self.polycube = Some(polycube);
        Ok(())
    }

    /// Place all polycube corners on the input mesh.
    pub fn place_corners(&mut self) -> Result<(), SolutionError> {
        let dual = self.dual.as_ref().map_err(|_| SolutionError::NoDual)?;
        let polycube = self.polycube.as_ref().ok_or(SolutionError::NoPolycube)?;
        let mut layout = Layout::new(dual, polycube);
        layout.rules = self.method.layout_rules();
        layout.place_all_corners().map_err(SolutionError::from)?;
        self.layout = Some(layout);
        Ok(())
    }

    /// Move a single corner to a new mesh vertex.
    pub fn move_corner_to(&mut self, corner: VertKey<POLYCUBE>, new_vertex: VertID) -> Result<(), SolutionError> {
        let mut layout = self.layout.clone().ok_or(SolutionError::NoPrimal)?;
        layout.move_corner(corner, new_vertex)?;
        self.layout = Some(layout);
        Ok(())
    }

    /// Place all polycube edge paths and assign the resulting patches.
    pub fn place_paths(&mut self) -> Result<(), SolutionError> {
        let layout = self.layout.as_mut().ok_or(SolutionError::NoPrimal)?;
        layout.place_paths_best(self.method.layout_candidates())?;
        Ok(())
    }

    /// Whether the current loops induce a valid dual structure.
    pub fn dual_is_ok(&self) -> bool {
        Dual::from(self.mesh_ref.clone(), &self.loops).is_ok()
    }

    /// Rebuild the full chain (dual, polycube, layout, quad) from the loops.
    pub fn reconstruct_solution(&mut self, unit: bool) -> Result<(), SolutionError> {
        self.reconstruct_near(unit, self.method.layout_candidates(), None)
    }

    /// As `reconstruct_solution`, trying `candidates` path insertion orders (see `LAYOUT_CANDIDATES`), with the corners
    /// near those of the hint, if any.
    pub fn reconstruct_near(&mut self, unit: bool, candidates: usize, hint: Option<&CornerHint>) -> Result<(), SolutionError> {
        let started_at = Instant::now();
        // Reuse the dual structure if it is up to date.
        let is_current = self.dual_is_current();
        let current = std::mem::replace(&mut self.dual, Err(PropertyViolationError::default())).ok().filter(|_| is_current);
        self.clear();

        if self.loops.len() < 3 {
            return Ok(());
        }

        let dual = match current {
            Some(dual) => dual,
            None => Dual::from(self.mesh_ref.clone(), &self.loops)?,
        };

        // The polycube and its layout; with a hint, near the corners of a similar solution.
        let mut polycube = Polycube::from_dual(&dual);
        if polycube.is_degenerate() {
            return Err(SolutionError::NoPolycube);
        }
        // (`CornerRule::Labels` places every corner by its rule alone.)
        let targets = hint.filter(|_| self.method.corners == CornerRule::Normals).map(|hint| hint.targets(&dual, &polycube));
        let layout = Layout::embed_near(&dual, &polycube, self.method.layout_rules(), candidates, targets.as_ref()).map_err(|_| SolutionError::NoPrimal)?;
        polycube.resize(&dual, (!unit).then_some(&layout));

        self.dual = Ok(dual);
        self.polycube = Some(polycube);
        self.layout = Some(layout);

        debug!("reconstruct_solution: {} loops in {:.2?}", self.loops.len(), started_at.elapsed());

        Ok(())
    }

    /// Size the polycube like its layout (or with unit edges).
    pub fn resize_polycube(&mut self, unit: bool) -> Result<(), SolutionError> {
        let dual = self.dual.as_ref().map_err(|_| SolutionError::NoDual)?;
        let polycube = self.polycube.as_mut().ok_or(SolutionError::NoPolycube)?;
        let layout = if unit { None } else { Some(self.layout.as_ref().ok_or(SolutionError::NoPrimal)?) };
        polycube.resize(dual, layout);
        Ok(())
    }

    /// The quad mesh of the layout (by the intrinsic polycube map, see `mesher_quad`), as the NLR export needs it.
    pub fn build_quad(&self, density: QuadDensity) -> Result<Quad, SolutionError> {
        let layout = self.layout.as_ref().ok_or(SolutionError::NoPrimal)?;
        build_quad_from_layout(layout, density).ok_or(SolutionError::QuadFailed)
    }

    /// The quality of the solution by `self.quality`; `None` without a layout. Computes only the needed terms.
    pub fn score(&self) -> Option<f64> {
        self.score_with(&self.quality.weights)
    }

    /// The score with other quality weights (see `score`).
    pub fn score_with(&self, weights: &QualityWeights) -> Option<f64> {
        self.report(QualityTerms::needed(weights))?.score(weights)
    }

    /// All quality terms of the solution (requires a complete layout).
    pub fn quality_report(&self) -> Option<QualityReport> {
        self.report(QualityTerms::all())
    }

    fn report(&self, terms: QualityTerms) -> Option<QualityReport> {
        let layout = self.layout.as_ref()?;
        let features = if terms.features { self.unseparated_features() } else { 0. };
        Some(QualityReport::compute(self.loops.len(), features, layout, terms))
    }
}
