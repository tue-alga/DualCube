//! What the searches (`Solution::anneal`, `Solution::optimize_layout`) share: breeding offspring; and for the loops,
//! scoring offspring, and the seed and the result of a search.

use crate::prelude::*;
use orx_parallel::{IntoParIter, ParIter};
use std::sync::Arc;
use std::time::Instant;

/// A canonical signature of a loop structure: loops (with direction) rotated to start at their smallest edge, sorted.
pub(crate) type LoopSignature = Vec<(usize, Vec<u64>)>;

/// `count` tries of mutations drawn from `chances` (each timed), of random `parents` (with their quality) by `mutate`:
/// the children with their origin (counted as generated in `stats`), and the tries per mutation.
pub(crate) fn breed<P: Sync, C: Send + Sync>(count: usize, chances: &[(&'static str, f64)], parents: &[(P, f64)], mutate: impl Fn(&P, &'static str) -> Option<C> + Sync, stats: &mut MutationStats, monitor: &OptimizationMonitor) -> (Vec<(C, Origin)>, Tries) {
    let attempts = (0..count)
        .collect_vec()
        .into_par()
        .with_pool(pool())
        .filter_map(|_| {
            let mutation = choose_mutation(chances)?;
            let (parent, parent_quality) = &parents[rand::random_range(0..parents.len())];
            let timer = Instant::now();
            // (A panic in a mutation, e.g. in the intrinsic triangulation on a degenerate split, fails that mutation only.)
            let child = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| mutate(parent, mutation))).unwrap_or_else(|_| {
                warn!("breed: the mutation `{mutation}` panicked; it counts as failed");
                None
            });
            monitor.record_mutation_time(mutation, timer.elapsed());
            Some((mutation, child.map(|child| (child, Origin { mutation, parent_quality: *parent_quality }))))
        })
        .collect::<Vec<_>>();
    count_tries(attempts, stats)
}

impl Solution {
    // Drop the data of the search: the targets, penalties and corners kept for mutations.
    pub(crate) fn drop_search_data(&mut self) {
        self.corner_hint = None;
        self.targets = None;
        self.loop_penalties = None;
    }

    // This solution with the loops, dual, polycube and layout of an embedded candidate, without search data.
    pub(crate) fn with_embedding_of(&self, candidate: &Self) -> Self {
        let mut result = self.clone();
        result.loops = candidate.loops.clone();
        result.order = candidate.order.clone();
        result.dual = candidate.dual.clone();
        result.polycube = candidate.polycube.clone();
        result.layout = candidate.layout.clone();
        result.drop_search_data();
        result
    }

    // The start of a search, prepared as a parent and scored like the offspring: with a fresh quick embedding (not
    // near its possibly optimized corners, which quick embeddings of other structures could not compete with).
    pub(crate) fn search_seed(&self, quality: f64) -> (Self, f64) {
        let mut seed = self.clone();
        seed.prepare_flow();
        let mut scored = seed.clone();
        let (mut seed, quality) = if scored.reconstruct_near(true, FAST_LAYOUT_CANDIDATES, None).is_ok()
            && let Some(quality) = scored.score()
        {
            (scored, quality)
        } else {
            (seed, quality)
        };
        seed.prepare_as_parent();
        (seed, quality)
    }

    // This solution with the loops of `best`, embedded (near its parent's corners); unchanged if that fails.
    pub(crate) fn embed_result(&self, best: Self) -> Self {
        let mut result = self.clone();
        result.loops = best.loops;
        result.order = best.order;
        if result.reconstruct_near(false, self.method.layout_candidates(), best.corner_hint.as_deref()).is_ok() {
            return result;
        }
        warn!("embed_result: the best solution does not embed");
        self.clone()
    }

    // The result of a search with this start: its best solution as scored, or embedded again if it has no layout.
    pub(crate) fn search_result(&self, best: Self) -> Self {
        if best.layout.is_some() { self.with_embedding_of(&best) } else { self.embed_result(best) }
    }

    // Embed, score (see `Solution::score`) and prepare as parents new offspring, skipping duplicates. Those above
    // `best` keep their embedding.
    pub(crate) fn evaluate_offspring(children: Vec<(Self, Origin)>, seen: &mut HashSet<LoopSignature>, best: f64) -> Vec<Child<Self>> {
        children
            .into_iter()
            .filter(|(child, _)| seen.insert(child.loop_signature()))
            .collect_vec()
            .into_par()
            .with_pool(pool())
            .filter_map(|(mut child, origin)| {
                if !child.dual_is_current() {
                    child.dual = Dual::from(child.mesh_ref.clone(), &child.loops);
                }
                // Near the corners of the parent.
                let hint = child.corner_hint.clone();
                child.reconstruct_near(true, FAST_LAYOUT_CANDIDATES, hint.as_deref()).ok()?;
                let quality = child.score()?;
                child.prepare_as_parent();
                // A new best keeps its embedding: it may be the result.
                if quality <= best {
                    child.compact();
                }
                Some(Child { candidate: child, quality, origin })
            })
            .collect()
    }

    // Prepare an evaluated solution as a parent: penalties per face and loop (for targeting), and its corners.
    pub(crate) fn prepare_as_parent(&mut self) {
        if let Some(layout) = &self.layout {
            self.targets = Some(Arc::new(penalty_per_input_face(layout, &self.quality.weights)));
            self.loop_penalties = self.compute_loop_penalties().map(Arc::new);
            self.corner_hint = CornerHint::of(self).map(Arc::new);
        }
    }

    // Drop the embedding of an evaluated solution (layout and polycube).
    pub(crate) fn compact(&mut self) {
        self.layout = None;
        self.polycube = None;
    }

    // A copy with only the loops (and what mutations need); derived data is rebuilt when scoring.
    #[doc(hidden)]
    pub fn clone_loop_state(&self) -> Self {
        Self { loops: self.loops.clone(), order: self.order.clone(), flow_graphs: self.flow_graphs.clone(), method: self.method, quality: self.quality, corner_hint: self.corner_hint.clone(), loop_penalties: self.loop_penalties.clone(), ..Self::new(self.mesh_ref.clone()) }
    }

    /// A canonical signature of the loops, independent of their order and starting edges.
    pub(crate) fn loop_signature(&self) -> LoopSignature {
        self.loops
            .values()
            .map(|lewp| {
                let mut raw = lewp.half_edges(&self.mesh_ref).iter().map(|e| u64::from(e.raw())).collect_vec();
                let start = raw.iter().position_min().unwrap_or(0);
                raw.rotate_left(start);
                (lewp.direction as usize, raw)
            })
            .sorted()
            .collect()
    }
}
