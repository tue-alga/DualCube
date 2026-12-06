//! Benchmarks: timed optimization runs over a set of models, written to one folder per session:
//!
//! - `session.json`: configuration and all runs (see [`Session::load`]),
//! - `results.md` (tables per model and per run) and `results.csv` (one row per run),
//! - `solutions/<model>_<run>.dc`: each run's solution,
//! - `figures/<model>_<run>_<figure>.png`: its figures, plus `..._small.png` thumbnails.
//!
//! Files are rewritten after every run, so a stopped or crashed session can be resumed.

use crate::figure::{self, Figure, FigureParams, FigureStyle};
use anyhow::Context;
use dualcube::prelude::*;
use serde::{Deserialize, Serialize};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

// The figures saved per run.
const FIGURES: [Figure; 3] = [Figure::LoopStructure, Figure::Segmentation, Figure::Polycube];
// Figure sizes in points (4 pixels per point).
const FIGURE_SIZE: f64 = 200.;
const SMALL_SIZE: f64 = 40.;

/// What a benchmark runs.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BenchmarkParams {
    /// Part of the session folder's name.
    pub name: String,
    /// Meshes (obj).
    pub models: Vec<PathBuf>,
    /// Runs per model.
    pub runs: usize,
    /// Optimization time per run (after initialization), in seconds.
    pub seconds: f64,
    pub params: CoupledParams,
    pub quality: QualityParams,
    /// Share (0 to 1) of the CPU threads to use (see `with_cpu_share`).
    #[serde(default = "full_cpu")]
    pub cpu: f64,
    /// The method of the optimization (the full method without relayout in older sessions).
    #[serde(default = "Method::legacy")]
    pub method: Method,
}

const fn full_cpu() -> f64 {
    1.
}

/// The result of one run.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct RunResult {
    /// Model name, unique in the session.
    pub model: String,
    pub input: PathBuf,
    /// Run number, from 1.
    pub run: usize,
    pub quality: Option<f64>,
    pub loops: usize,
    /// Triangles of the model (0 in older sessions).
    #[serde(default)]
    pub faces: usize,
    pub initialization_seconds: f64,
    pub optimization_seconds: f64,
    /// Optimization steps done.
    pub steps: usize,
    pub error: Option<String>,
    /// Saved files, relative to the session folder.
    pub solution: Option<PathBuf>,
    pub figures: Vec<PathBuf>,
    pub small_figures: Vec<PathBuf>,
    /// Local finish time, YYYY-MM-DD HH:MM:SS (absent in older sessions).
    #[serde(default)]
    pub finished: Option<String>,
}

/// A benchmark session: its configuration and the runs done.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Session {
    pub config: BenchmarkParams,
    /// Start and finish time, YYYY-MM-DD HH:MM:SS (local time; older sessions: UTC).
    pub started: String,
    pub finished: Option<String>,
    pub runs: Vec<RunResult>,
}

/// The results of a model over its runs.
#[derive(Clone, Debug)]
pub struct ModelSummary {
    pub model: String,
    pub runs: usize,
    /// Runs with a result.
    pub succeeded: usize,
    pub best: Option<f64>,
    pub mean: Option<f64>,
    pub worst: Option<f64>,
    pub mean_loops: f64,
    pub mean_seconds: f64,
    /// Mean optimization steps.
    pub mean_generations: f64,
}

impl Session {
    /// Reads a session from its folder.
    pub fn load(dir: &Path) -> anyhow::Result<Self> {
        let path = dir.join("session.json");
        let text = std::fs::read_to_string(&path).with_context(|| format!("reading {}", path.display()))?;
        serde_json::from_str(&text).with_context(|| format!("parsing {}", path.display()))
    }

    /// Writes the session files (see the module docs).
    pub fn save(&self, dir: &Path) -> anyhow::Result<()> {
        std::fs::write(dir.join("session.json"), serde_json::to_string_pretty(self)?)?;
        std::fs::write(dir.join("results.csv"), self.csv())?;
        std::fs::write(dir.join("results.md"), self.markdown())?;
        Ok(())
    }

    /// The results per model, in the order of the configuration.
    #[must_use]
    pub fn summaries(&self) -> Vec<ModelSummary> {
        let mut models: Vec<&str> = vec![];
        for run in &self.runs {
            if !models.contains(&run.model.as_str()) {
                models.push(&run.model);
            }
        }
        models
            .into_iter()
            .map(|model| {
                let runs = self.runs.iter().enumerate().filter(|(_, r)| r.model == model).collect::<Vec<_>>();
                let qualities = runs.iter().filter_map(|(_, r)| r.quality).collect::<Vec<_>>();
                let n = runs.len().max(1) as f64;
                let mean = |f: fn(&RunResult) -> f64| runs.iter().map(|(_, r)| f(r)).sum::<f64>() / n;
                ModelSummary {
                    model: model.to_owned(),
                    runs: runs.len(),
                    succeeded: qualities.len(),
                    best: qualities.iter().copied().reduce(f64::max),
                    mean: (!qualities.is_empty()).then(|| qualities.iter().sum::<f64>() / qualities.len() as f64),
                    worst: qualities.iter().copied().reduce(f64::min),
                    mean_loops: mean(|r| r.loops as f64),
                    mean_seconds: mean(|r| r.initialization_seconds + r.optimization_seconds),
                    mean_generations: mean(|r| r.steps as f64),
                }
            })
            .collect()
    }

    fn csv(&self) -> String {
        let mut csv = String::from("model,run,quality,loops,initialization_seconds,optimization_seconds,steps,error,solution,input,faces\n");
        for r in &self.runs {
            let _ = writeln!(csv, "{},{},{},{},{:.2},{:.2},{},{},{},{},{}",r.model, r.run, r.quality.map_or(String::new(), |q| format!("{q:.6}")), r.loops, r.initialization_seconds, r.optimization_seconds, r.steps, r.error.as_deref().unwrap_or("").replace(',', ";"), r.solution.as_ref().map_or(String::new(), |p| p.display().to_string()), r.input.display(), r.faces);
        }
        csv
    }

    fn markdown(&self) -> String {
        let quality = |q: Option<f64>| q.map_or("-".to_owned(), |q| format!("{q:.4}"));
        let c = &self.config;
        let mut md = format!(
            "# Benchmark {}\n\nStarted {}{}. {} models, {} runs per model, {} s of optimization per run \
             ({} annealing steps per dual cycle, {} hill-climbing steps per primal cycle, {} children per step).\n\n",
            c.name,
            self.started,
            self.finished.as_ref().map_or(" (not finished)".to_owned(), |f| format!(", finished {f}")),
            c.models.len(),
            c.runs,
            c.seconds,
            c.params.loops.steps,
            c.params.primal_steps,
            c.params.loops.offspring,
        );
        md.push_str("## Per model\n\n| model | runs | best | mean | worst | loops | generations | seconds |\n|---|---:|---:|---:|---:|---:|---:|---:|\n");
        for s in self.summaries() {
            let _ = writeln!(md, "| {} | {}/{} | {} | {} | {} | {:.1} | {:.0} | {:.0} |", s.model, s.succeeded, s.runs, quality(s.best), quality(s.mean), quality(s.worst), s.mean_loops, s.mean_generations, s.mean_seconds);
        }
        md.push_str("\n## Per run\n\n| model | run | quality | loops | generations | initialization (s) | optimization (s) | figures | solution | error |\n|---|---:|---:|---:|---:|---:|---:|---|---|---|\n");
        for r in &self.runs {
            // Thumbnails linking to the full figures.
            let figures = r
                .small_figures
                .iter()
                .zip(&r.figures)
                .map(|(small, large)| {
                    let link = |p: &PathBuf| p.display().to_string().replace('\\', "/");
                    format!("[![]({})]({})", link(small), link(large))
                })
                .collect::<Vec<_>>()
                .join(" ");
            let _ = writeln!(md, "| {} | {} | {} | {} | {} | {:.1} | {:.0} | {figures} | {} | {} |", r.model, r.run, quality(r.quality), r.loops, r.steps, r.initialization_seconds, r.optimization_seconds, r.solution.as_ref().map_or(String::new(), |p| p.display().to_string()), r.error.as_deref().unwrap_or(""));
        }
        md
    }
}

/// Shared state of a running benchmark, for display and stopping.
#[derive(Clone, Default)]
pub struct BenchmarkProgress(Arc<Mutex<ProgressState>>);

#[derive(Default)]
pub struct ProgressState {
    /// Session folder, and the session so far.
    pub dir: Option<PathBuf>,
    pub session: Option<Session>,
    /// Run in progress (model, run), and runs done out of the total.
    pub current: Option<(String, usize)>,
    pub done: usize,
    pub total: usize,
    pub finished: bool,
    stop: bool,
    monitor: Option<OptimizationMonitor>,
}

impl BenchmarkProgress {
    pub fn state(&self) -> MutexGuard<'_, ProgressState> {
        self.0.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Stops after the current run's optimization, keeping its result so far.
    pub fn stop(&self) {
        let mut state = self.state();
        state.stop = true;
        if let Some(monitor) = &state.monitor {
            monitor.stop();
        }
    }

    #[must_use]
    pub fn stopping(&self) -> bool {
        self.state().stop
    }
}

// Local time as YYYY-MM-DD HH:MM:SS.
fn now() -> String {
    chrono::Local::now().format("%Y-%m-%d %H:%M:%S").to_string()
}

/// A name usable in file names (letters, digits, `-` and `_`).
fn file_name(name: &str) -> String {
    name.chars().map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '_' }).collect()
}

/// The obj meshes directly in `dir`, sorted.
#[must_use]
pub fn models_in(dir: &Path) -> Vec<PathBuf> {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return vec![];
    };
    let is = |p: &Path, ext: &str| p.extension().is_some_and(|e| e.eq_ignore_ascii_case(ext));
    let mut models = entries.filter_map(Result::ok).map(|e| e.path()).filter(|p| is(p, "obj")).collect::<Vec<_>>();
    models.sort();
    models
}

/// Runs a benchmark in a new session folder in `output`, reporting to `progress`. Returns the session folder.
pub fn run_benchmark(config: BenchmarkParams, output: &Path, style: &FigureStyle, progress: &BenchmarkProgress) -> anyhow::Result<PathBuf> {
    let started = now();
    let dir = output.join(format!("{}_{}", started.replace([' ', ':'], "-"), file_name(&config.name)));
    for sub in ["solutions", "figures"] {
        std::fs::create_dir_all(dir.join(sub)).with_context(|| format!("creating {}", dir.display()))?;
    }
    run_session(Session { config, started, finished: None, runs: vec![] }, dir, style, progress)
}

/// Resumes a session in `dir`, doing only the missing runs.
pub fn resume_benchmark(dir: &Path, style: &FigureStyle, progress: &BenchmarkProgress) -> anyhow::Result<PathBuf> {
    let mut session = Session::load(dir)?;
    session.finished = None;
    run_session(session, dir.to_path_buf(), style, progress)
}

// Model names: the file stem, prefixed by its folder if stems clash.
fn model_names(models: &[PathBuf]) -> Vec<String> {
    let lossy = |name: Option<&std::ffi::OsStr>| name.map_or_else(String::new, |s| s.to_string_lossy().into_owned());
    let stems = models.iter().map(|p| lossy(p.file_stem())).collect::<Vec<_>>();
    models.iter().zip(&stems).map(|(path, stem)| if stems.iter().filter(|s| *s == stem).count() > 1 { format!("{}-{stem}", lossy(path.parent().and_then(Path::file_name))) } else { stem.clone() }).collect()
}

// Does the session's missing runs.
fn run_session(mut session: Session, dir: PathBuf, style: &FigureStyle, progress: &BenchmarkProgress) -> anyhow::Result<PathBuf> {
    let config = session.config.clone();
    let names = model_names(&config.models);
    session.save(&dir)?;
    {
        let mut state = progress.state();
        state.dir = Some(dir.clone());
        state.session = Some(session.clone());
        state.total = config.models.len() * config.runs;
        state.done = session.runs.len();
    }
    'models: for (path, name) in config.models.iter().zip(&names) {
        for run in 1..=config.runs {
            // Done already (resumed session).
            if session.runs.iter().any(|r| r.model == *name && r.run == run) {
                continue;
            }
            if progress.stopping() {
                break 'models;
            }
            progress.state().current = Some((name.clone(), run));
            info!("benchmark: {name}, run {run}");
            let mut result = RunResult { model: name.clone(), input: path.clone(), run, ..RunResult::default() };
            if let Err(error) = run_once(&mut result, &config, &dir, style, progress) {
                result.error = Some(error);
            }
            result.finished = Some(now());
            session.runs.push(result);
            session.save(&dir)?;
            let mut state = progress.state();
            state.session = Some(session.clone());
            state.done += 1;
        }
    }
    session.finished = Some(now());
    session.save(&dir)?;
    let mut state = progress.state();
    state.session = Some(session);
    state.current = None;
    state.finished = true;
    Ok(dir)
}

// One run (of `result`'s model and number): initialize, optimize for the configured time, and save the result and its
// figures. An error that ends the run is returned; later ones are recorded in `result`.
fn run_once(result: &mut RunResult, config: &BenchmarkParams, dir: &Path, style: &FigureStyle, progress: &BenchmarkProgress) -> Result<(), String> {
    let mut solution = crate::import_solution(&result.input).map_err(|err| format!("reading the model: {err:#}"))?;
    result.faces = solution.mesh_ref.nr_faces();
    solution.quality = config.quality;
    solution.set_method(config.method);
    let timer = Instant::now();
    solution.initialize();
    result.initialization_seconds = timer.elapsed().as_secs_f64();
    if solution.layout.is_none() {
        return Err("the initialization failed".to_owned());
    }

    let optimized = optimize_for(solution, config, progress, result);
    result.quality = optimized.score();
    result.loops = optimized.loops.len();

    let stem = format!("{}_{}", file_name(&result.model), result.run);
    let file = PathBuf::from("solutions").join(format!("{stem}.dc"));
    match crate::export_solution(&optimized, &dir.join(&file)) {
        Ok(()) => result.solution = Some(file),
        Err(err) => result.error = Some(format!("saving the solution: {err:#}")),
    }
    save_figures(optimized, &stem, dir, style, result);
    Ok(())
}

// Optimizes on a separate thread until the configured time is up (or the benchmark is stopped); records the time and
// steps in `result`. If it fails, the error is recorded and the result is the best solution found before it (if any).
fn optimize_for(solution: Solution, config: &BenchmarkParams, progress: &BenchmarkProgress, result: &mut RunResult) -> Solution {
    // (Live: it keeps the best solution so far, which is the result if the optimization fails.)
    let monitor = OptimizationMonitor::live();
    progress.state().monitor = Some(monitor.clone());
    let timer = Instant::now();
    let (start, m, params, cpu) = (solution.clone(), monitor.clone(), config.params, config.cpu);
    let handle = std::thread::spawn(move || with_cpu_share(cpu, || start.optimize(&params, &m)));
    while timer.elapsed().as_secs_f64() < config.seconds && !handle.is_finished() && !monitor.stopping() {
        std::thread::sleep(Duration::from_millis(100));
    }
    monitor.stop();
    let optimized = handle.join();
    progress.state().monitor = None;
    result.optimization_seconds = timer.elapsed().as_secs_f64();
    result.steps = monitor.history().len();
    result.error = Some(match optimized {
        Ok(Ok(optimized)) => return optimized,
        Ok(Err(err)) => format!("the optimization failed: {err}"),
        Err(_) => "the optimization panicked".to_owned(),
    });
    monitor.best_since(0).map_or(solution, |(_, best)| best)
}

// Saves the figures (large and small) of a run, with finished (smoothed) paths as in the GUI if the method straightens
// its paths.
fn save_figures(solution: Solution, stem: &str, dir: &Path, style: &FigureStyle, result: &mut RunResult) {
    let mut shown = solution.clone();
    if solution.method.straighten && shown.finish_layout().is_err() {
        shown = solution;
    }
    for (size, suffix) in [(FIGURE_SIZE, ""), (SMALL_SIZE, "_small")] {
        let params = FigureParams { size, ..FigureParams::default() };
        for figure in FIGURES {
            let Some(svg) = figure::figure_svg(&shown, figure, &params, style) else {
                continue;
            };
            let file = PathBuf::from("figures").join(format!("{stem}_{}{suffix}.png", figure.slug()));
            match figure::save_figure(&svg, &dir.join(&file)) {
                Ok(()) => if suffix.is_empty() { &mut result.figures } else { &mut result.small_figures }.push(file),
                Err(err) => warn!("benchmark: saving {}: {err:#}", file.display()),
            }
        }
    }
}
