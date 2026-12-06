//! Following and controlling a running optimization (`Solution::optimize`) from another thread.

use crate::prelude::*;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

/// Per mutation: how many were generated, evaluated, better than their parent, and better than the best.
pub(crate) type MutationStats = BTreeMap<&'static str, [usize; 4]>;

/// Statistics of one layout generation or loop step.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GenerationStats {
    pub generation: usize,
    /// The best quality so far, and that of the current solution.
    pub best: f64,
    pub current: f64,
    /// Number of loops (or corners, for the layout) of the current solution.
    pub loops: usize,
    /// Whether this is a layout generation (else of the loops).
    pub layout: bool,
    /// Time since the start of the optimization.
    pub seconds: f64,
    /// On the last generation of a cycle: whether the cycle found a new best solution.
    pub cycle: Option<bool>,
}

/// Settings that can be changed while an optimization runs; they apply from the next step, generation, or cycle.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LiveSettings {
    /// Names of the switched-off mutations of the loops and of the layout.
    pub loops_disabled: BTreeSet<String>,
    pub layout_disabled: BTreeSet<String>,
    /// See `CoupledParams`: the steps of the dual and the primal cycles, the patience of both, and the time limit.
    pub steps: usize,
    /// Children bred and scored per annealing step.
    pub offspring: usize,
    pub primal_steps: usize,
    pub dual_patience: usize,
    pub primal_patience: usize,
    pub max_seconds: f64,
}

/// Follows and controls a running optimization from another thread (e.g., a GUI): statistics, the best solution
/// (if `live`), live settings, and stop requests. Cheap to clone (shared).
#[derive(Clone, Default)]
pub struct OptimizationMonitor {
    inner: Arc<MonitorInner>,
}

#[derive(Default)]
struct MonitorInner {
    live: bool,
    stop: AtomicBool,
    // When the optimization's time is up (see `stopping`).
    deadline: Mutex<Option<Instant>>,
    state: Mutex<MonitorState>,
    settings: Mutex<Option<LiveSettings>>,
}

#[derive(Default)]
struct MonitorState {
    history: Vec<GenerationStats>,
    mutations: MutationStats,
    // Per mutation: total time of its tries (without scoring) and their number.
    mutation_times: BTreeMap<&'static str, (f64, usize)>,
    chances: BTreeMap<&'static str, MutationChance>,
    // The shown solution with a version that increases on change, and its quality.
    best: Option<(usize, Solution)>,
    shown_quality: Option<f64>,
    best_quality: Option<f64>,
    // Adaptive mutation selection per kind (loops or layout), kept over the cycles.
    selections: HashMap<&'static str, MutationSelection>,
    started: Option<Instant>,
    layout: bool,
    stale: [usize; 2],
    dual_done: bool,
    finished: bool,
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

impl OptimizationMonitor {
    /// A monitor that also keeps the best solution, for live views (costs a copy per improvement).
    #[must_use]
    pub fn live() -> Self {
        Self { inner: Arc::new(MonitorInner { live: true, ..MonitorInner::default() }) }
    }

    /// Request the optimization to stop after the current step or generation.
    pub fn stop(&self) {
        self.inner.stop.store(true, Ordering::Relaxed);
    }

    /// Whether a stop was requested, or the time of the optimization is up.
    #[must_use]
    pub fn stopping(&self) -> bool {
        self.inner.stop.load(Ordering::Relaxed) || lock(&self.inner.deadline).is_some_and(|deadline| Instant::now() >= deadline)
    }

    // Stop the steps and generations at `deadline` (none: no time limit).
    pub(crate) fn set_deadline(&self, deadline: Option<Instant>) {
        *lock(&self.inner.deadline) = deadline;
    }

    /// Change the settings of the running optimization.
    pub fn set_settings(&self, settings: LiveSettings) {
        *lock(&self.inner.settings) = Some(settings);
    }

    pub(crate) fn settings(&self) -> Option<LiveSettings> {
        lock(&self.inner.settings).clone()
    }

    fn state(&self) -> MutexGuard<'_, MonitorState> {
        lock(&self.inner.state)
    }

    /// Whether the optimization has finished (including the final embedding).
    #[must_use]
    pub fn finished(&self) -> bool {
        self.state().finished
    }

    /// The time since the start of the optimization (`None` before its first generation).
    #[must_use]
    pub fn elapsed(&self) -> Option<f64> {
        self.state().started.map(|started| started.elapsed().as_secs_f64())
    }

    /// The statistics of all steps and generations so far.
    #[must_use]
    pub fn history(&self) -> Vec<GenerationStats> {
        self.state().history.clone()
    }

    /// Per mutation: how many were generated, evaluated, better than their parent, and better than the best.
    #[must_use]
    pub fn mutation_stats(&self) -> Vec<(&'static str, [usize; 4])> {
        self.state().mutations.iter().map(|(&name, &counts)| (name, counts)).collect()
    }

    pub(crate) fn mutation_stats_map(&self) -> MutationStats {
        self.state().mutations.clone()
    }

    pub(crate) fn record_mutations(&self, stats: &MutationStats) {
        self.state().mutations = stats.clone();
    }

    /// The mean time per try of every mutation (without scoring), in milliseconds.
    #[must_use]
    pub fn mutation_times(&self) -> Vec<(&'static str, f64)> {
        self.state().mutation_times.iter().map(|(&name, &(seconds, count))| (name, 1e3 * seconds / count.max(1) as f64)).collect()
    }

    pub(crate) fn record_mutation_time(&self, name: &'static str, time: Duration) {
        let mut state = self.state();
        let entry = state.mutation_times.entry(name).or_default();
        entry.0 += time.as_secs_f64();
        entry.1 += 1;
    }

    // Record the chances of one kind of mutations (keeping the other kind).
    pub(crate) fn record_chances(&self, chances: &[(&'static str, MutationChance)]) {
        self.state().chances.extend(chances.iter().copied());
    }

    /// The current chance of every mutation (see `MutationSelection`).
    #[must_use]
    pub fn mutation_chances(&self) -> Vec<(&'static str, MutationChance)> {
        self.state().chances.iter().map(|(&name, &chance)| (name, chance)).collect()
    }

    /// The solution to show with its version, if newer than `version`.
    #[must_use]
    pub fn best_since(&self, version: usize) -> Option<(usize, Solution)> {
        self.state().best.as_ref().filter(|(v, _)| *v > version).map(|(v, solution)| (*v, solution.clone()))
    }

    // Record a step or generation, numbered and timed over all cycles, with the best quality so far.
    pub(crate) fn record(&self, mut stats: GenerationStats) {
        let mut state = self.state();
        stats.generation = state.history.len();
        stats.best = state.best_quality.unwrap_or(stats.current);
        stats.seconds = state.started.get_or_insert_with(Instant::now).elapsed().as_secs_f64();
        state.history.push(stats);
    }

    // A loop or layout phase starts; qualities of phases differ, so the next offer is always shown.
    pub(crate) fn start_phase(&self) {
        self.state().shown_quality = None;
    }

    // Show the solution (if live) if it is better than the shown one; it is only made then.
    pub(crate) fn offer_best(&self, quality: f64, solution: impl FnOnce() -> Solution) {
        self.note_best(quality);
        let shown = self.state().shown_quality;
        if self.inner.live && shown.is_none_or(|shown| quality > shown) {
            let solution = solution();
            let mut state = self.state();
            state.shown_quality = Some(quality);
            let version = state.best.as_ref().map_or(0, |(v, _)| *v) + 1;
            state.best = Some((version, solution));
        }
    }

    // Show a new best result of the optimization (if live), whatever was shown.
    pub(crate) fn show_result(&self, quality: f64, solution: impl FnOnce() -> Solution) {
        self.start_phase();
        self.offer_best(quality, solution);
    }

    // Update the best quality so far.
    pub(crate) fn note_best(&self, quality: f64) {
        let mut state = self.state();
        state.best_quality = Some(state.best_quality.map_or(quality, |best| best.max(quality)));
    }

    #[must_use]
    pub fn best_quality(&self) -> Option<f64> {
        self.state().best_quality
    }

    pub(crate) fn take_selection(&self, kind: &'static str) -> MutationSelection {
        self.state().selections.remove(kind).unwrap_or_default()
    }

    pub(crate) fn put_selection(&self, kind: &'static str, selection: MutationSelection) {
        self.state().selections.insert(kind, selection);
    }

    /// Whether the layout is being optimized (else the loops).
    #[must_use]
    pub fn layout_active(&self) -> bool {
        self.state().layout
    }

    pub(crate) fn set_layout_active(&self, layout: bool) {
        self.state().layout = layout;
    }

    /// Dual and primal cycles in a row without a higher score (see `CoupledParams::dual_patience`), and whether the dual
    /// cycles are done.
    #[must_use]
    pub fn stale_cycles(&self) -> ([usize; 2], bool) {
        let state = self.state();
        (state.stale, state.dual_done)
    }

    // End a cycle: whether it improved, the stale dual and primal cycles in a row now, and whether the dual cycles are
    // done.
    pub(crate) fn end_cycle(&self, improved: bool, stale: [usize; 2], dual_done: bool) {
        let mut state = self.state();
        state.stale = stale;
        state.dual_done = dual_done;
        if let Some(last) = state.history.last_mut() {
            last.cycle = Some(improved);
        }
    }

    /// Mark the optimization as finished.
    pub fn finish(&self) {
        self.state().finished = true;
    }
}
