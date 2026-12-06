//! Live view of a running optimization: the best solution of the current phase (of the loops: dual, or of the layout:
//! primal; see `OptimizationMonitor::best_since`) is rendered while the optimization job runs (outside the single job
//! slot, see [`poll_optimization`]; at most every `OptimizationLive::render_interval`), and the statistics per
//! generation are shown in the optimization window.

use crate::render;
use crate::render::store::RenderObjectStore;
use crate::resources::{Configuration, SolutionResource};
use bevy::prelude::*;
use bevy::tasks::futures_lite::future;
use bevy::tasks::{AsyncComputeTaskPool, Task};
use dualcube::prelude::*;
use std::time::{Duration, Instant};

/// A render of the best solution.
struct LiveRender {
    /// The version of the best solution (see `OptimizationMonitor::best_since`).
    version: usize,
    solution: Solution,
    store: RenderObjectStore,
    /// When the render started.
    started: Instant,
}

/// The monitor of the current (or last) optimization, and the rendering of its best solution so far.
#[derive(Resource)]
pub struct OptimizationLive {
    pub monitor: Option<OptimizationMonitor>,
    /// The statistics of the earlier optimizations (shown before the current one in the chart).
    pub past: Vec<Vec<GenerationStats>>,
    /// Whether the optimization window is shown.
    pub open: bool,
    /// An optimization asked for from the top bar: the optimization window starts it (as its compute button).
    pub start: bool,
    // The version of the best solution that was last rendered.
    seen: usize,
    // The render of the best solution (if it changed since `seen`), with its version.
    refresh: Option<Task<Option<LiveRender>>>,
    // When the last render finished.
    rendered_at: Option<Instant>,
    /// The live view renders the best solution of a running optimization this many seconds after its last render
    /// finished (the first one at once): twice the time of the last render, so rendering takes at most a third of the
    /// time.
    pub render_interval: f64,
    // The time of the last render: from its start to its result on the main thread (copy, smoothing, render, hand-over).
    render_time: Option<f64>,
}

impl Default for OptimizationLive {
    fn default() -> Self {
        Self { monitor: None, past: vec![], open: false, start: false, seen: 0, refresh: None, rendered_at: None, render_interval: 1., render_time: None }
    }
}

impl OptimizationLive {
    /// Start following a new optimization.
    pub fn start(&mut self) -> OptimizationMonitor {
        if let Some(previous) = &self.monitor {
            let history = previous.history();
            if !history.is_empty() {
                self.past.push(history);
            }
        }
        let monitor = OptimizationMonitor::live();
        self.monitor = Some(monitor.clone());
        self.seen = 0;
        self.refresh = None;
        self.rendered_at = None;
        monitor
    }

    /// Forget the optimizations so far (e.g., for a new model); the window and the render interval stay.
    pub fn reset(&mut self) {
        self.stop();
        *self = Self { open: self.open, render_interval: self.render_interval, ..Self::default() };
    }

    /// The time of the last live render, in seconds.
    pub fn render_time(&self) -> Option<f64> {
        self.render_time
    }

    /// Stop the running optimization (if any).
    pub fn stop(&self) {
        if let Some(monitor) = &self.monitor {
            monitor.stop();
        }
    }

    /// Whether an optimization is running.
    pub fn running(&self) -> bool {
        self.monitor.as_ref().is_some_and(|m| !m.finished())
    }
}

/// Renders the best solution of the running optimization when it changed, at most every
/// `OptimizationLive::render_interval` (after the last render finished).
pub(super) fn poll_optimization(mut live: ResMut<'_, OptimizationLive>, mut solution_resource: ResMut<'_, SolutionResource>, mut render_object_store: ResMut<'_, RenderObjectStore>, configuration: Res<'_, Configuration>) {
    // The resources are passed as `ResMut` (not dereferenced): only an actual change may mark them as changed, as
    // a changed render store respawns all renders.
    poll(live.bypass_change_detection(), &mut solution_resource, &mut render_object_store, &configuration);
}

// See `poll_optimization`. Results that arrive after the optimization finished are dropped (the final result replaces them).
fn poll(live: &mut OptimizationLive, solution_resource: &mut ResMut<'_, SolutionResource>, render_object_store: &mut ResMut<'_, RenderObjectStore>, configuration: &Configuration) {
    let running = live.running();
    if let Some(task) = &mut live.refresh
        && let Some(result) = future::block_on(future::poll_once(task))
    {
        live.refresh = None;
        if let Some(LiveRender { version, solution, store, started }) = result {
            live.seen = version;
            live.rendered_at = Some(Instant::now());
            let seconds = started.elapsed().as_secs_f64();
            live.render_time = Some(seconds);
            live.render_interval = 2. * seconds;
            if running {
                // The replaced solution and renders are freed on another thread (they are large).
                let replaced = (std::mem::replace(&mut solution_resource.current_solution, solution), std::mem::replace(&mut **render_object_store, store));
                AsyncComputeTaskPool::get().spawn(async move { drop(replaced) }).detach();
            }
        }
    }
    if !running || live.refresh.is_some() {
        return;
    }
    // Render the best solution (when it changed) at most every `render_interval`.
    let interval = Duration::from_secs_f64(live.render_interval.max(0.));
    if live.rendered_at.is_some_and(|rendered| rendered.elapsed() < interval) {
        return;
    }
    let Some(monitor) = live.monitor.clone() else {
        return;
    };
    let seen = live.seen;
    let configuration = configuration.clone();
    let started = Instant::now();
    live.refresh = Some(AsyncComputeTaskPool::get().spawn(async move {
        // (Copied here, not on the main thread: the solution is large, and the optimization waits for the copy.)
        let (version, best) = monitor.best_since(seen)?;
        // (On the side pool: on the pool of the optimization, its parallel parts wait behind the optimization.)
        let (solution, store) = on_side_pool(crate::prioritize_thread, || {
            // The polycube with the lengths of the layout.
            let mut best = best;
            if best.resize_polycube(false).is_err() {
                warn!("Failed to resize the polycube of the best solution");
            }
            let store = render::refresh(&best, &configuration);
            (best, store)
        });
        Some(LiveRender { version, solution, store, started })
    }));
}
