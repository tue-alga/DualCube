//! Dual helpers: `Solution` methods that wrap the loop state and the loop samplers of `dualcube-dual`.

use crate::prelude::*;
use std::borrow::Cow;

// Edges, cost, and segments (with their costs) of a loop drawn through anchors.

impl Solution {
    /// Replace all loops.
    pub fn replace_loops(&mut self, loops: slotmap::SlotMap<LoopID, Loop>) {
        self.clear();
        self.order = EdgeOrder::build(&loops);
        self.loops = loops;
    }

    pub(crate) fn loop_sampler(&self) -> LoopSampler<'_> {
        LoopSampler::new(self.mesh_ref.as_ref(), &self.loops, &self.order, self.flow_graphs.as_deref())
    }

    pub fn del_loop(&mut self, loop_id: LoopID) {
        if let Some(l) = self.loops.remove(loop_id) {
            self.order.remove(loop_id, &l);
        }
    }

    /// Add a loop; `None` (adding nothing) if one of its points lies where a point of another loop is.
    pub fn add_loop(&mut self, l: Loop) -> Option<LoopID> {
        let loop_id = self.loops.insert(l);
        if self.order.insert(loop_id, &self.loops[loop_id]) {
            return Some(loop_id);
        }
        self.loops.remove(loop_id);
        None
    }

    /// Add a loop along a path (as found by the searches), through the given gaps, or else through the gaps that avoid
    /// loops of the same direction and cross the fewest others (see `LoopSampler::placed`).
    pub fn add_path(&mut self, edges: &[EdgeID], direction: Direction, gaps: Option<Vec<(usize, usize)>>) -> Option<LoopID> {
        let l = self.loop_sampler().placed(edges, direction, gaps);
        self.add_loop(l)
    }

    /// The dual of the current loops: the stored one if up to date, else a new one. `None` if the loops are invalid.
    pub(crate) fn current_dual(&self) -> Option<Cow<'_, Dual>> {
        if self.dual_is_current()
            && let Ok(dual) = &self.dual
        {
            return Some(Cow::Borrowed(dual));
        }
        Dual::from(self.mesh_ref.clone(), &self.loops).ok().map(Cow::Owned)
    }

    /// Whether the stored dual (with its region locator) matches the current loops.
    pub(crate) fn dual_is_current(&self) -> bool {
        self.dual.as_ref().is_ok_and(|dual| dual.loops_ref.len() == self.loops.len() && self.loops.iter().all(|(id, l)| dual.loops_ref.get(id) == Some(l)))
    }

    /// The cheapest of up to `tries` new loops that are valid by construction, from a random gap of `start` (a random
    /// start if `None`; see `LoopSampler::sample_new_loops`). Returns the edges, cost, and gaps for `add_path`.
    pub fn sample_valid_loop(&self, axis: Direction, start: Option<EdgeID>, tries: usize) -> Option<LoopCandidate> {
        let sampler = self.loop_sampler();
        let start = start.map(|edge| (edge, rand::random_range(0..=sampler.crossing_count(edge))));
        sampler.sample_new_loops(&*self.current_dual()?, &[], axis, start, tries, &HashSet::default()).into_iter().next().map(|(candidate, _)| candidate)
    }

    /// Up to `tries` loops that are valid by construction through the middle gap of `edge`, not crossing the half-edges
    /// `outside` (see `LoopSampler::sample_new_loops`), cheapest first, each with its cycle.
    pub fn valid_loops_through(&self, axis: Direction, edge: EdgeID, tries: usize, outside: &HashSet<EdgeID>) -> Vec<(LoopCandidate, Tabu)> {
        let Some(dual) = self.current_dual() else {
            return vec![];
        };
        let sampler = self.loop_sampler();
        let gap = sampler.crossing_count(edge) / 2;
        sampler.sample_new_loops(&dual, &[], axis, Some((edge, gap)), tries, outside)
    }

    /// The positions of the points of a loop (in order).
    pub fn loop_positions(&self, loop_id: LoopID) -> Vec<Vector3D> {
        self.loop_sampler().loop_positions(loop_id)
    }

    /// Fast approximate positions of a not yet inserted loop, for previews.
    pub fn loop_positions_preview(&self, edges: &[EdgeID], direction: Direction) -> Vec<Vector3D> {
        self.loop_sampler().loop_positions_preview(edges, direction)
    }

    /// The half-edges through which a loop enters and leaves every face it passes.
    pub fn loop_pairs(&self, loop_id: LoopID) -> Vec<[EdgeID; 2]> {
        self.loop_sampler().loop_pairs(loop_id)
    }

    pub fn loops_on_edge(&self, edge: EdgeID) -> Vec<LoopID> {
        self.loop_sampler().loops_on_edge(edge)
    }

    pub fn check_loop(&self, loop_edges: &[EdgeID]) -> Result<(), PropertyViolationError> {
        self.loop_sampler().check_loop(loop_edges)
    }

    /// A loop through the anchors that keeps the locked segments; returns its edges, cost, and segments.
    pub fn find_anchored_loop(&self, anchors: &[[EdgeID; 2]], direction: Direction) -> Option<(Vec<EdgeID>, f64)> {
        self.loop_sampler().find_anchored_loop(anchors, direction)
    }

    pub fn sample_loops(&self, n: usize, axis: Direction, score: impl Fn((&[EdgeID], f64)) -> f64 + Sync + Send) -> Vec<Vec<EdgeID>> {
        self.loop_sampler().sample_loops(n, axis, score)
    }
}
