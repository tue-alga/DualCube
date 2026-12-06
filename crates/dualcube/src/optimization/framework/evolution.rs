//! The evolution of the loop structure (`Search::Evolution`), as in the paper
//! ([Snoep et al. 2025](https://doi.org/10.1111/cgf.70195), section 4.3): mutation and selection only.
//!
//! The population is this solution and the best new initial loop structures. Every generation mutates randomly chosen
//! members into `OFFSPRING` children; the next population is the best half of the members and the best half (rounded
//! up) of the children, more members if there are too few children. It ends after `PATIENCE` generations without a new
//! best solution, which is the result.

use crate::optimization::framework::search::breed;
use crate::prelude::*;
use std::time::Instant;

// The population (mu) and the children per generation (lambda).
const POPULATION: usize = 10;
const OFFSPRING: usize = 30;
// The generations without a new best solution after which the evolution ends (chi).
const PATIENCE: usize = 10;

impl Solution {
    // The evolution (see the module docs), returning its best solution even if it is worse than the input.
    pub(crate) fn evolve_phase(&self, monitor: &OptimizationMonitor) -> Result<Self, SolutionError> {
        let initial_quality = self.score().ok_or(SolutionError::NoPrimal)?;
        let started_at = Instant::now();
        monitor.note_best(initial_quality);
        let (seed, seed_quality) = self.search_seed(initial_quality);
        monitor.start_phase();
        monitor.offer_best(seed_quality, || self.with_embedding_of(&seed));
        let context = MutationContext::new(&seed);
        let mut selection = monitor.take_selection("loops");
        let mut stats = monitor.mutation_stats_map();
        let mut population = seed.first_population(seed_quality);
        let mut best = population[0].clone();
        let (mut generation, mut stale) = (0, 0);

        while stale < PATIENCE && !monitor.stopping() {
            generation += 1;
            let chances = self.loop_chances(&selection, monitor);
            let (children, mut tries) = breed(OFFSPRING, &chances, &population, |parent, mutation| parent.mutate(&context, mutation), &mut stats, monitor);
            // (Only children of this generation count as duplicates: a structure may come back.)
            let mut offspring = Self::evaluate_offspring(children, &mut HashSet::default(), best.1);
            tally(&mut stats, &mut tries, &offspring, best.1);
            selection.record(tries);

            offspring.sort_by(|a, b| b.quality.total_cmp(&a.quality));
            let chosen = offspring.len().min(POPULATION.div_ceil(2));
            let rest = offspring.split_off(chosen);
            drop_later(population.split_off(POPULATION - chosen));
            drop_later(rest);
            population.extend(offspring.into_iter().map(|child| (child.candidate, child.quality)));
            population.sort_by(|a, b| b.1.total_cmp(&a.1));

            stale += 1;
            if population[0].1 > best.1 + 1e-12 {
                best = population[0].clone();
                stale = 0;
                monitor.offer_best(best.1, || self.with_embedding_of(&best.0));
            }
            monitor.record_mutations(&stats);
            monitor.record(GenerationStats { current: population[0].1, loops: population[0].0.loops.len(), ..Default::default() });
            info!("evolve: generation {generation} current={} best={} loops={}", population[0].1, best.1, population[0].0.loops.len());
        }
        monitor.put_selection("loops", selection);
        info!("evolve: mutation statistics (generated, evaluated, better than current, new best): {stats:?}");
        info!("evolve: best solution with quality {} and {} loops after {:.2?}", best.1, best.0.loops.len(), started_at.elapsed());
        Ok(self.search_result(best.0))
    }

    // The first population, best first: this solution (a search seed of the given quality) and the best distinct new
    // initial loop structures, filled up with copies of it if there are too few.
    fn first_population(&self, quality: f64) -> Vec<(Self, f64)> {
        let mut seen = HashSet::from_iter([self.loop_signature()]);
        let mut population = vec![(self.clone(), quality)];
        for (mut candidate, quality) in self.initial_candidates(POPULATION) {
            if population.len() < POPULATION && seen.insert(candidate.loop_signature()) {
                candidate.prepare_as_parent();
                population.push((candidate, quality));
            }
        }
        population.resize(POPULATION, (self.clone(), quality));
        population.sort_by(|a, b| b.1.total_cmp(&a.1));
        population
    }
}
