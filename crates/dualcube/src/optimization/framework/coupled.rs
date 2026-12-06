//! The optimization of the loops and the layout (`Solution::optimize`): alternating cycles.
//!
//! - A dual cycle searches the loops (by `Method::search`: `Solution::anneal_phase` with `CoupledParams::loops`, or
//!   `Solution::evolve_phase`) and post-processes the result (`Method::straighten`: the layout straightened;
//!   `Method::refit_loops`: the loops moved to its center), each step only if it raises the score. It is kept if its
//!   dual score (with the solution's own quality weights) is higher.
//! - A primal cycle hill-climbs the layout of the best solution for `CoupledParams::primal_steps` steps (corner moves,
//!   `Solution::optimize_layout`), scored with the primal weights (`CoupledParams::primal_weights`).
//!
//! Once `CoupledParams::dual_patience` dual cycles in a row bring no higher dual score, only primal cycles follow; once
//! also `CoupledParams::primal_patience` primal cycles in a row bring no higher primal score, it stops. It also stops
//! after `CoupledParams::max_seconds`; a dual cycle that ends after it is not post-processed. It starts from the best
//! of new initial loop structures. The result, the solution with the highest primal score, is post-processed unless it
//! already is (it comes from a dual cycle). Post-processing keeps each of its steps only if it raises the score. Last,
//! with `Method::relocate`, relayout optimizes the embedding of its layout (`Solution::relocate_layout`), kept only if
//! it raises the score.
//!
//! Without `Method::primal_cycles` there are dual cycles only; an evolution then runs once, as in the paper.

use crate::prelude::*;
use serde::{Deserialize, Serialize};
use std::time::Instant;

// New initial loop structures tried at the start.
const INITIAL_CANDIDATES: usize = 20;
// A cycle counts as an improvement if it raises the score by more than this fraction (rounding-level gains of hill
// climbing do not keep a stalled optimization going).
const MIN_GAIN: f64 = 1e-6;

/// Parameters of the optimization.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct CoupledParams {
    /// Annealing of the loops (`steps` per dual cycle).
    pub loops: AnnealParams,
    /// Hill-climbing steps of the layout per primal cycle.
    pub primal_steps: usize,
    /// The weights of the quality of the primal cycles (the dual cycles use those of the solution).
    pub primal_weights: QualityWeights,
    /// The dual cycles stop after this many in a row without a higher dual score (0: never).
    pub dual_patience: usize,
    /// Then the optimization stops after this many primal cycles in a row without a higher primal score (0: never).
    pub primal_patience: usize,
    /// The optimization stops after this many seconds (0: no limit).
    pub max_seconds: f64,
}

impl Default for CoupledParams {
    fn default() -> Self {
        Self { loops: AnnealParams::default(), primal_steps: 100, primal_weights: QualityWeights::default(), dual_patience: 3, primal_patience: 30, max_seconds: 600. }
    }
}

impl Solution {
    /// Optimize the loops and the layout (see the module docs). Never worse than the input.
    pub fn optimize(&self, params: &CoupledParams, monitor: &OptimizationMonitor) -> Result<Self, SolutionError> {
        let result = self.optimize_inner(params, monitor).map(|(solution, finished)| if finished { solution } else { solution.post_processed() }).map(|solution| if solution.method.relocate { solution.relocate_layout(monitor).unwrap_or(solution) } else { solution });
        monitor.set_deadline(None);
        monitor.finish();
        result
    }

    // The highest-scoring of this solution, its straightened layout and that with the loops fitted (as far as
    // `Method::straighten` and `Method::refit_loops` ask for them): post-processing does not always
    // raise the score (ties go to the most post-processed).
    pub(crate) fn post_processed(self) -> Self {
        let Method { straighten, refit_loops, .. } = self.method;
        if !straighten && !refit_loops {
            return self;
        }
        let mut finished = self.clone();
        if straighten && let Err(e) = finished.finish_layout() {
            warn!("optimize: the post-processing failed ({e}); the solution is not post-processed");
            return self;
        }
        let fitted = if refit_loops { finished.center_loops() } else { None };
        let finished = straighten.then_some(finished);
        let scores = [self.score(), finished.as_ref().and_then(Self::score), fitted.as_ref().and_then(Self::score)];
        let options = [Some(self), finished, fitted];
        let (kept, best) = options.into_iter().enumerate().filter_map(|(i, s)| s.map(|s| (i, s))).max_by(|a, b| scores[a.0].unwrap_or(f64::NEG_INFINITY).total_cmp(&scores[b.0].unwrap_or(f64::NEG_INFINITY))).expect("the solution itself");
        info!("optimize: post-processing: quality {:?}, straightened {:?}, fitted {:?}; kept the {}", scores[0], scores[1], scores[2], ["unprocessed", "straightened", "fitted"][kept]);
        best
    }

    // The best solution, and whether it is post-processed.
    fn optimize_inner(&self, params: &CoupledParams, monitor: &OptimizationMonitor) -> Result<(Self, bool), SolutionError> {
        let started = Instant::now();
        let dual_weights = self.quality.weights;
        let quality = self.score().ok_or(SolutionError::NoPrimal)?;
        monitor.note_best(quality);
        let method = self.method;
        // (An evolution starts from new initial loop structures itself.)
        let mut best = if method.search == Search::Annealing { self.initial_best(quality, monitor) } else { self.clone() };
        // (The score of the paper is the same for the loops and the layout.)
        let primal_weights = if dual_weights.score == Score::Alignment { dual_weights } else { params.primal_weights };
        let scored = |solution: &Self, weights| solution.score_with(weights).unwrap_or(f64::NEG_INFINITY);
        let time_up = |max_seconds: f64| max_seconds > 0. && started.elapsed().as_secs_f64() >= max_seconds;
        let (mut dual_best, mut primal_best) = (scored(&best, &dual_weights), scored(&best, &primal_weights));
        // The result: the solution with the highest primal score so far (a dual cycle may replace a primal-optimized
        // solution by new loops with a lower primal score), and whether it is post-processed.
        let (mut finished, mut result) = (false, (best.clone(), primal_best, false));
        let (mut dual_stale, mut primal_stale, mut dual_done) = (0, 0, false);
        for cycle in 1.. {
            // May be changed while running (GUI).
            let defaults = LiveSettings { steps: params.loops.steps, offspring: params.loops.offspring, primal_steps: params.primal_steps, dual_patience: params.dual_patience, primal_patience: params.primal_patience, max_seconds: params.max_seconds, ..LiveSettings::default() };
            let LiveSettings { steps, offspring, primal_steps, dual_patience, primal_patience, max_seconds, .. } = monitor.settings().unwrap_or(defaults);
            // (The steps of a cycle stop when the time is up, too.)
            monitor.set_deadline((max_seconds > 0.).then(|| started + std::time::Duration::from_secs_f64(max_seconds)));
            if monitor.stopping() || time_up(max_seconds) {
                info!("optimize: stopped after {:.0} s", started.elapsed().as_secs_f64());
                break;
            }
            dual_done = dual_done || (dual_patience > 0 && dual_stale >= dual_patience);
            if dual_done && (!method.primal_cycles || (primal_patience > 0 && primal_stale >= primal_patience)) {
                info!("optimize: done: {dual_stale} dual and {primal_stale} primal cycles without a higher score");
                break;
            }
            let improved = if !dual_done && (!method.primal_cycles || cycle % 2 == 1) {
                let changed = match method.search {
                    Search::Annealing => best.anneal_phase(&AnnealParams { steps, offspring }, monitor),
                    Search::Evolution => best.evolve_phase(monitor),
                };
                let candidate = match changed {
                    Ok(changed) if changed.loop_signature() != best.loop_signature() => changed,
                    _ => best.clone(),
                };
                // (Not post-processed once the time is up: the result is post-processed at the end.)
                let in_time = !time_up(max_seconds);
                let candidate = if in_time { candidate.post_processed() } else { candidate };
                let score = scored(&candidate, &dual_weights);
                let improved = score > dual_best + MIN_GAIN * dual_best.abs();
                info!("optimize: cycle {cycle} (dual): {} loops, dual score {score} (best {dual_best})", candidate.loops.len());
                if improved {
                    monitor.show_result(score, || candidate.clone());
                    best = candidate;
                    finished = in_time;
                    dual_best = score;
                    primal_best = scored(&best, &primal_weights);
                }
                dual_stale = if improved { 0 } else { dual_stale + 1 };
                improved
            } else {
                let mut primal = best.clone();
                primal.quality.weights = primal_weights;
                monitor.set_layout_active(true);
                let mut candidate = primal.optimize_layout(primal_steps, monitor).unwrap_or(primal);
                monitor.set_layout_active(false);
                candidate.quality.weights = dual_weights;
                let score = scored(&candidate, &primal_weights);
                let improved = score > primal_best + MIN_GAIN * primal_best.abs();
                info!("optimize: cycle {cycle} (primal): primal score {score} (best {primal_best})");
                // (The dual score to beat stays that of the last dual cycle: dual cycles compare loops, each with a layout
                // that is only embedded and straightened, not optimized by primal cycles.)
                if improved {
                    best = candidate;
                    finished = false;
                    primal_best = score;
                }
                // (Primal stalls count once the dual cycles are done.)
                primal_stale = if improved || !dual_done { 0 } else { primal_stale + 1 };
                improved
            };
            if primal_best > result.1 {
                result = (best.clone(), primal_best, finished);
            }
            monitor.end_cycle(improved, [dual_stale, primal_stale], dual_done);
            if method.search == Search::Evolution && !method.primal_cycles {
                break;
            }
        }
        Ok((result.0, result.2))
    }

    // The best of new initial loop structures, fully embedded, if it is better than this solution (of `quality`), else
    // this solution.
    fn initial_best(&self, quality: f64, monitor: &OptimizationMonitor) -> Self {
        let initial = self.initial_candidates(INITIAL_CANDIDATES);
        info!("optimize: {} initial loop structures", initial.len());
        if let Some((mut full, candidate_quality)) = initial.into_iter().max_by(|a, b| a.1.total_cmp(&b.1))
            && candidate_quality > quality
            && full.reconstruct_solution(false).is_ok()
            && let Some(full_quality) = full.score()
            && full_quality > quality
        {
            monitor.show_result(full_quality, || full.clone());
            return full;
        }
        self.clone()
    }
}
