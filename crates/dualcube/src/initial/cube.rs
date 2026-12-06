//! Initialization of the loop structure: three loops, one per axis, forming a cube.
//!
//! Every candidate starts from a random long loop: for every order of the axes, loops of the first axis are sampled
//! through random anchors (see `LoopSampler::sample_loops`), and the long ones are kept, those that cut off at least
//! `LONG` times the area of the longest (a loop around a limb cuts off little). A second loop crosses the first at two
//! opposite places (through the points beside it at opposite quarters, one on each side), and a third crosses the first
//! two alternately, through the quarters between (see `LoopSampler::find_crossing_loop_through`): guaranteed crossings,
//! and long loops, like the great circles of a cube. The quarters start at a random place along the first loop. On a
//! genus-0 surface, such loops always form a valid cube. The best candidate (scored with a fast layout) is kept. A
//! surface of higher genus starts from the loops of its skeleton instead (`Solution::initialize_from_skeleton`).

use crate::prelude::*;
use orx_parallel::{IntoParIter, ParIter};

// Number of first loops sampled per order of the axes (every long one gives a candidate).
const SAMPLES: usize = 4;
// A first loop is long if it cuts off at least this share of the area cut off by the longest one sampled.
const LONG: f64 = 0.5;

impl Solution {
    /// Initialize the loop structure (see the module docs).
    pub fn initialize(&mut self) {
        self.prepare_flow();
        let mesh = &self.mesh_ref;
        let euler = mesh.nr_verts() as i64 - (mesh.nr_edges() / 2) as i64 + mesh.nr_faces() as i64;
        // The skeleton start for any genus, and for every surface of higher genus.
        if self.method.init == Init::Skeleton || euler != 2 {
            if !self.initialize_from_skeleton() {
                warn!("initialize: the skeleton loops do not embed");
            }
            return;
        }
        // (More samples if the first ones have no candidate.)
        if !self.try_initialize_crossing(SAMPLES) && !self.try_initialize_crossing(2 * SAMPLES) {
            warn!("initialize: no candidate");
        }
    }

    // Keep the best candidate (scored with a fast layout) and embed it properly; false if there is none.
    fn try_initialize_crossing(&mut self, samples: usize) -> bool {
        let Some((best, _)) = self.ranked_candidates(samples).into_iter().next() else {
            return false;
        };
        // Embedded properly; kept as it is if that fails.
        *self = best.clone();
        if self.reconstruct_solution(false).is_err() {
            *self = best;
        }
        true
    }

    /// The best `count` random initial loop structures with their quality (with a fast layout), best first.
    /// Ignores the loops of this solution.
    pub(crate) fn initial_candidates(&self, count: usize) -> Vec<(Self, f64)> {
        let mut base = self.clone();
        base.replace_loops(slotmap::SlotMap::with_key());
        base.prepare_flow();
        // Every sample gives up to 3 candidates: one per order of the axes.
        let mut ranked = base.ranked_candidates(SAMPLES.max(count.div_ceil(3)));
        ranked.truncate(count);
        ranked
    }

    // The candidates (see `crossing_candidates`) that embed with a fast layout, with their quality, best first.
    fn ranked_candidates(&self, samples: usize) -> Vec<(Self, f64)> {
        Self::ranked(self.crossing_candidates(samples))
    }

    // The given candidates that embed with a fast layout, with their quality, best first.
    fn ranked(candidates: Vec<Self>) -> Vec<(Self, f64)> {
        let mut ranked = candidates
            .into_par()
            .with_pool(pool())
            .filter_map(|mut solution| {
                solution.reconstruct_near(false, FAST_LAYOUT_CANDIDATES, None).ok()?;
                let quality = solution.score()?;
                Some((solution, quality))
            })
            .collect::<Vec<_>>();
        ranked.sort_by_key(|&(_, quality)| std::cmp::Reverse(OrderedFloat(quality)));
        ranked
    }

    // Candidates for every order of the axes: per random long first loop (up to `samples`), its crossing loops from a
    // random place along it.
    fn crossing_candidates(&self, samples: usize) -> Vec<Self> {
        let orders = [[Direction::X, Direction::Y, Direction::Z], [Direction::Y, Direction::Z, Direction::X], [Direction::Z, Direction::X, Direction::Y]];
        let sampler = self.loop_sampler();
        let firsts = orders
            .iter()
            .flat_map(|&order| {
                let sampled = sampler.sample_loops(samples, order[0], |(p, _)| -sampler.separated_area(p)).into_iter().map(|first| (sampler.separated_area(&first), first)).collect_vec();
                let longest = sampled.iter().map(|&(area, _)| area).fold(0., f64::max);
                sampled.into_iter().filter(move |&(area, _)| area >= LONG * longest).map(move |(_, first)| (order, first))
            })
            .collect_vec();
        let long = firsts.len();
        let candidates = firsts
            .into_par()
            .with_pool(pool())
            .filter_map(|(order, first)| {
                let start = rand::random_range(0.0..1.0);
                self.complete_crossing(&first, order, |exits| [0, 1, 2, 3].map(|quarter| ((start + quarter as f64 / 4.) * exits as f64) as usize % exits))
            })
            .collect::<Vec<_>>();
        info!("initialize: crossing candidates={} of {} long first loops", candidates.len(), long);
        candidates
    }

    // Add a second loop that crosses `first` at two places (from beside it at the first of the `places`, given the number
    // of its exits, in cyclic order, to the other side at the third, and back), and a third that crosses both
    // alternately, the same way through the second and the fourth. With places at its quarters: long loops that cut the
    // surface like the great circles of a cube.
    fn complete_crossing(&self, first: &[EdgeID], [first_axis, second_axis, third_axis]: [Direction; 3], places: impl FnOnce(usize) -> [usize; 4]) -> Option<Self> {
        let mut solution = self.clone();
        let l1 = solution.add_path(first, first_axis, None)?;
        let exits = solution.loops[l1].exits(&solution.mesh_ref);
        let m = exits.len();
        if m < 4 {
            return None;
        }
        let places = places(m);
        // Beside `first` at a place: on its right, or on its left.
        let beside = |solution: &Self, place: usize, left: bool| solution.loop_sampler().beside(l1, exits[places[place]], left);

        let (a, b) = (beside(&solution, 0, false)?, beside(&solution, 2, true)?);
        let (edges, _, gaps) = solution.loop_sampler().find_crossing_loop_through(second_axis, a, b, [&[l1], &[l1]])?;
        let l2 = solution.add_path(&edges, second_axis, Some(gaps))?;

        let (a, b) = (beside(&solution, 1, false)?, beside(&solution, 3, true)?);
        let (edges, _, gaps) = [[l1, l2], [l2, l1]].iter().find_map(|order| solution.loop_sampler().find_crossing_loop_through(third_axis, a, b, [order, order]))?;
        solution.add_path(&edges, third_axis, Some(gaps))?;
        solution.dual_is_ok().then_some(solution)
    }
}
