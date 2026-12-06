//! Adaptive choice of the mutations of the loops (`Solution::anneal`) and of the layout (`Solution::optimize_layout`).
//! Adaptive operator selection as in [Fialho et al. 2010](https://doi.org/10.1007/s10472-010-9213-y).

use crate::prelude::*;
use std::collections::VecDeque;

/// The number of past generations whose improvements determine the chances of the mutations.
pub const SELECTION_WINDOW: usize = 30;
/// The smallest chance of an enabled mutation.
#[doc(hidden)]
pub const MIN_CHANCE: f64 = 0.01;

/// Pseudo-tries at the mean success rate per mutation, so rarely tried mutations get about the mean rate.
const SELECTION_PSEUDO_TRIES: f64 = 10.;

/// The mutation that made a child, and the quality of its parent.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Origin {
    pub(crate) mutation: &'static str,
    pub(crate) parent_quality: f64,
}

/// A scored child (a loop structure or a layout).
pub(crate) struct Child<T> {
    pub(crate) candidate: T,
    pub(crate) quality: f64,
    pub(crate) origin: Origin,
}

/// The tries of a mutation, and how many of them improved the best solution.
#[derive(Clone, Copy, Debug, Default)]
#[doc(hidden)]
pub struct TryCount {
    pub tries: usize,
    pub successes: usize,
}

/// Per mutation in one generation: its tries and improvements.
pub(crate) type Tries = HashMap<&'static str, TryCount>;

/// The tries per mutation of one generation (each try: the mutation, and its child if it succeeded), with the children
/// counted as generated in `stats` (see `MutationStats`).
pub(crate) fn count_tries<T>(attempts: Vec<(&'static str, Option<T>)>, stats: &mut MutationStats) -> (Vec<T>, Tries) {
    let mut tries = Tries::default();
    let mut children = vec![];
    for (mutation, child) in attempts {
        tries.entry(mutation).or_default().tries += 1;
        if let Some(child) = child {
            stats.entry(mutation).or_default()[0] += 1;
            children.push(child);
        }
    }
    (children, tries)
}

/// Count scored children as evaluated, better than their parent, and better than `best` in `stats` (see
/// `MutationStats`), and their improvements of `best` in `tries`.
pub(crate) fn tally<T>(stats: &mut MutationStats, tries: &mut Tries, children: &[Child<T>], best: f64) {
    for &Child { quality, origin: Origin { mutation, parent_quality }, .. } in children {
        let entry = stats.entry(mutation).or_default();
        entry[1] += 1;
        if quality > parent_quality {
            entry[2] += 1;
        }
        if quality > best + 1e-12 {
            entry[3] += 1;
            tries.entry(mutation).or_default().successes += 1;
        }
    }
}

/// Chance of a mutation: its prior weight times its rate of improving the best solution in the last
/// `SELECTION_WINDOW` generations, at least `MIN_CHANCE`. Without successes, the prior weights.
#[derive(Default)]
#[doc(hidden)]
pub struct MutationSelection {
    window: VecDeque<Tries>,
}

impl MutationSelection {
    /// Record the tries and improvements per mutation of one generation.
    #[doc(hidden)]
    pub fn record(&mut self, generation: Tries) {
        self.window.push_back(generation);
        while self.window.len() > SELECTION_WINDOW {
            self.window.pop_front();
        }
    }

    // The tries and improvements of a mutation in the window.
    fn counts(&self, name: &str) -> TryCount {
        self.window.iter().filter_map(|generation| generation.get(name)).fold(TryCount::default(), |sum, count| TryCount { tries: sum.tries + count.tries, successes: sum.successes + count.successes })
    }

    /// The given chances with their tries and improvements in the window, for reporting.
    pub(crate) fn report(&self, chances: &[(&'static str, f64)]) -> Vec<(&'static str, MutationChance)> {
        chances
            .iter()
            .map(|&(name, chance)| {
                let TryCount { tries, successes } = self.counts(name);
                (name, MutationChance { chance, tries, successes })
            })
            .collect()
    }

    /// The chances of the mutations with a positive prior weight (the others are switched off).
    #[doc(hidden)]
    pub fn chances(&self, prior: &[(&'static str, f64)]) -> Vec<(&'static str, f64)> {
        let enabled = prior.iter().filter(|(_, weight)| *weight > 0.).copied().collect_vec();
        if enabled.is_empty() {
            return vec![];
        }
        let counts = enabled
            .iter()
            .map(|&(name, _)| {
                let TryCount { tries, successes } = self.counts(name);
                (tries as f64, successes as f64)
            })
            .collect_vec();
        let (tries, successes) = counts.iter().fold((0., 0.), |(t, s), &(tries, successes)| (t + tries, s + successes));
        let weights = if successes > 0. {
            let mean = successes / tries;
            enabled.iter().zip(&counts).map(|(&(_, prior), &(t, s))| prior * (s + SELECTION_PSEUDO_TRIES * mean) / (t + SELECTION_PSEUDO_TRIES)).collect_vec()
        } else {
            enabled.iter().map(|&(_, weight)| weight).collect_vec()
        };
        let total: f64 = weights.iter().sum();
        // At least `MIN_CHANCE` each (if that fits), the rest in proportion to the weights.
        let floor = MIN_CHANCE.min(1. / enabled.len() as f64);
        let rest = 1. - floor * enabled.len() as f64;
        enabled.iter().zip(weights).map(|(&(name, _), weight)| (name, floor + rest * weight / total)).collect()
    }
}

/// The chance of a mutation, with its tries and improvements in the window.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct MutationChance {
    pub chance: f64,
    pub tries: usize,
    pub successes: usize,
}

/// A random element, with a chance proportional plus a small floor, so any can be chosen.
pub(crate) fn pick_weighted<T: Copy>(items: impl IntoIterator<Item = (T, f64)>) -> Option<T> {
    const ELEMENT_FLOOR: f64 = 0.02;
    let mut items = items.into_iter().map(|(item, weight)| (item, if weight.is_finite() { weight.max(0.) } else { 0. })).collect_vec();
    if items.is_empty() {
        return None;
    }
    let mean = items.iter().map(|(_, w)| w).sum::<f64>() / items.len() as f64;
    let floor = if mean > 0. { ELEMENT_FLOOR * mean } else { 1. };
    for (_, weight) in &mut items {
        *weight += floor;
    }
    choose_mutation(&items)
}

/// A random element, with a chance proportional to its weight (negative and NaN weights count as 0). The first
/// element if no weight is positive (or a weight is infinite).
pub(crate) fn choose_mutation<T: Copy>(chances: &[(T, f64)]) -> Option<T> {
    use rand::seq::IndexedRandom;
    chances.choose_weighted(&mut rand::rng(), |(_, chance)| chance.max(0.)).ok().or(chances.first()).map(|&(item, _)| item)
}
