//! [Simulated annealing](https://doi.org/10.1126/science.220.4598.671) (Kirkpatrick et al. 1983) of the loop
//! structure (`Solution::anneal`).
//!
//! Every step makes children of the current solution by the loop mutations (`crate::optimization::loop_mutations`), screened by a
//! cheap estimate, then embedded; the best child replaces the current one if at least as good, else with probability
//! exp(difference / temperature). The temperature falls linearly to 0 from a start set by the first step's worsenings
//! (`ACCEPTANCE`). The mutation mix shifts from additions (hot) to moving, merging and removing loops (cold), adapted
//! by `MutationSelection`. The result is the best solution seen, never worse than the input.

use crate::optimization::framework::search::breed;
use crate::prelude::*;
use serde::{Deserialize, Serialize};
use std::time::Instant;

/// Parameters of the simulated annealing of the loops.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct AnnealParams {
    /// Children per step.
    pub offspring: usize,
    pub steps: usize,
}

impl Default for AnnealParams {
    fn default() -> Self {
        Self { offspring: 8, steps: 100 }
    }
}

// The initial chance of accepting the median worsening of the first step; sets the starting temperature.
const ACCEPTANCE: f64 = 0.5;

impl Solution {
    /// Simulated annealing of the loop structure (see the module docs).
    pub fn anneal(&self, params: &AnnealParams, monitor: &OptimizationMonitor) -> Result<Self, SolutionError> {
        let result = self.anneal_phase(params, monitor).map(|result| self.better_of(result));
        monitor.finish();
        result
    }

    // `anneal`, returning its best solution even if it is worse than the input.
    pub(crate) fn anneal_phase(&self, params: &AnnealParams, monitor: &OptimizationMonitor) -> Result<Self, SolutionError> {
        let initial_quality = self.score().ok_or(SolutionError::NoPrimal)?;
        let started_at = Instant::now();
        monitor.note_best(initial_quality);
        let (seed, seed_quality) = self.search_seed(initial_quality);
        monitor.start_phase();
        monitor.offer_best(seed_quality, || self.with_embedding_of(&seed));
        let context = MutationContext::new(&seed);
        let mut seen = HashSet::from_iter([seed.loop_signature()]);
        let mut selection = monitor.take_selection("loops");
        let mut stats = monitor.mutation_stats_map();
        let mut best = (seed, seed_quality);
        let mut current = best.clone();
        // Set after the first step.
        let mut start_temperature = None;

        for step in 0..params.steps {
            // The fraction of the cooling left.
            let hot = 1. - step as f64 / params.steps as f64;
            let chances = self.loop_chances(&selection, monitor);
            let (children, mut tries) = breed(params.offspring.max(1), &chances, std::slice::from_ref(&current), |parent, mutation| parent.mutate(&context, mutation), &mut stats, monitor);
            let mut offspring = Self::evaluate_offspring(children, &mut seen, best.1);
            // The starting temperature: the median worsening is accepted with chance `ACCEPTANCE`.
            let start = *start_temperature.get_or_insert_with(|| {
                let mut worse = offspring.iter().map(|child| current.1 - child.quality).filter(|&d| d > 0.).collect_vec();
                worse.sort_by(f64::total_cmp);
                let median = worse.get(worse.len() / 2).copied().unwrap_or(0.01 * best.1.abs());
                let start = median / (1. / ACCEPTANCE).ln();
                info!("anneal: starting temperature {start} (median worsening {median})");
                start
            });
            let temperature = start * hot;
            tally(&mut stats, &mut tries, &offspring, best.1);
            selection.record(tries);

            // The (first) best child replaces the current solution if at least as good, else with probability
            // exp(difference / temperature).
            if let Some(i) = offspring.iter().position_min_by(|a, b| b.quality.total_cmp(&a.quality)) {
                let Child { candidate: child, quality, .. } = offspring.swap_remove(i);
                if quality >= current.1 || rand::random::<f64>() < ((quality - current.1) / temperature).exp() {
                    drop_later(std::mem::replace(&mut current, (child, quality)));
                } else {
                    drop_later(child);
                }
            }
            drop_later(offspring);
            if current.1 > best.1 + 1e-12 {
                best = current.clone();
                monitor.offer_best(best.1, || self.with_embedding_of(&best.0));
            }

            monitor.record_mutations(&stats);
            monitor.record(GenerationStats { current: current.1, loops: current.0.loops.len(), ..Default::default() });
            info!("anneal: step {} temperature={temperature:.4} current={} best={} loops={}", step + 1, current.1, best.1, current.0.loops.len());
            if monitor.stopping() {
                break;
            }
        }
        monitor.put_selection("loops", selection);
        info!("anneal: mutation statistics (generated, evaluated, better than current, new best): {stats:?}");
        info!("anneal: mean time per try (ms): {:?}", monitor.mutation_times().into_iter().map(|(name, ms)| (name, ms.round())).collect::<Vec<_>>());
        info!("anneal: best solution with quality {} and {} loops after {:.2?}", best.1, best.0.loops.len(), started_at.elapsed());
        Ok(self.search_result(best.0))
    }

    // The result of an optimization, unless it scores worse than this (input) solution.
    fn better_of(&self, result: Self) -> Self {
        match (self.score(), result.score()) {
            (Some(input), Some(output)) if output < input => {
                info!("anneal: result ({output}) is worse than the input ({input}); keeping the input");
                self.clone()
            }
            (Some(_), None) => self.clone(),
            _ => result,
        }
    }
}
