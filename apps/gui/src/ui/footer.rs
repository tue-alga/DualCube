//! The bottom panel: the axes, the statistics of the model and the solution, the usage of the CPU and the memory (and
//! the frame rate, on hover), the status of the jobs, and the latest log message (captured from the log, see `capture`).

use super::theme::{WARNING, sized_text, sized_text_format, text_color, text_color2, to_color32, warn_color};
use super::widgets::{sep, timer_animation};
use crate::colors::{self, Perspective};
use crate::controls::InteractiveMode;
use crate::diagnostics::LatestUsage;
use crate::jobs::JobState;
use crate::resources::{Configuration, SolutionResource};
use bevy::diagnostic::{DiagnosticsStore, FrameTimeDiagnosticsPlugin};
use bevy::log::{BoxedLayer, Level, tracing, tracing_subscriber::Layer};
use bevy::prelude::*;
use bevy::tasks::futures_lite::future;
use bevy::tasks::{AsyncComputeTaskPool, Task};
use bevy_egui::egui::{Align, Label, Layout, Panel, text::LayoutJob};
use dualcube::prelude::*;
use std::sync::{Arc, Mutex};

const STAT_SIZE: f32 = 8.0;
// Warn above this share of the memory of the system in use (%).
const MEMORY_WARNING: f64 = 85.;

/// The score of the current layout, with the benchmark's fidelity and compactness of its labeling (see
/// `dualcube::optimization::quality`), recomputed only when the layout or the quality criterion changes, in the
/// background (computing it takes too long for a frame); the previous values show until then.
#[derive(Default)]
pub(super) struct ScoreCache {
    key: Option<(usize, usize, u64, [u64; 4])>,
    scores: Scores,
    computing: Option<Task<Scores>>,
}

/// The score, the labeling fidelity and the labeling corners.
type Scores = (Option<f64>, Option<f64>, Option<usize>);

impl ScoreCache {
    fn get(&mut self, solution: &Solution, quality: &QualityParams) -> Option<Scores> {
        let layout = solution.layout.as_ref()?;
        let w = quality.weights;
        let key = (solution.loops.len(), layout.granulated_mesh.nr_faces(), layout.alignment.unwrap_or(f64::NAN).to_bits(), [w.fidelity, w.complexity, w.features, w.distortion].map(f64::to_bits));
        if self.key != Some(key) {
            self.key = Some(key);
            // (The features depend on the mesh and the loops only.)
            let mut loops = Solution::new(solution.mesh_ref.clone());
            loops.loops = solution.loops.clone();
            loops.quality = solution.quality;
            let layout = layout.clone();
            self.computing = Some(AsyncComputeTaskPool::get().spawn(async move {
                let report = QualityReport::compute(loops.loops.len(), loops.unseparated_features(), &layout, QualityTerms { labeling: true, ..QualityTerms::needed(&w) });
                (report.score(&w), report.labeling_fidelity, report.labeling_corners)
            }));
        }
        if let Some(scores) = self.computing.as_mut().and_then(|task| future::block_on(future::poll_once(task))) {
            self.computing = None;
            self.scores = scores;
        }
        Some(self.scores)
    }
}

/// Shows the bottom panel.
pub(super) fn show(mut egui_ctx: bevy_egui::EguiContexts<'_, '_>, console: Res<'_, Console>, conf: Res<'_, Configuration>, usage: Res<'_, LatestUsage>, diagnostics: Res<'_, DiagnosticsStore>, job_state: Res<'_, JobState>, time: Res<'_, Time>, solution: Res<'_, SolutionResource>, mut score_cache: Local<'_, ScoreCache>) -> Result<(), BevyError> {
    let current = &solution.current_solution;
    let mesh = &current.mesh_ref;
    let mut entries = vec![];
    if mesh.nr_verts() > 0 {
        let genus = crate::resources::genus(mesh).map_or_else(|| "-".to_owned(), |g| g.to_string());
        let (score, fidelity, corners) = score_cache.get(current, &conf.quality).filter(|_| current.polycube.is_some()).unwrap_or_default();
        // (Each value in a field of its own width, in the monospaced font: the entries stay in place as they change.)
        let decimals = |value: Option<f64>| value.map_or_else(|| "-".to_owned(), |value| format!("{value:.4}"));
        let (score, fidelity) = (decimals(score), decimals(fidelity));
        let corners = corners.map_or_else(|| "-".to_owned(), |corners| corners.to_string());
        entries.extend([format!("V {:>7}", mesh.nr_verts()), format!("E {:>7}", mesh.nr_edges() / 2), format!("F {:>7}", mesh.nr_faces()), format!("genus {genus:>2}"), format!("loops {:>3}", current.loops.len()), format!("score {score:>6}"), format!("fidelity {fidelity:>6}"), format!("corners {corners:>5}")]);
    }
    let mut entries: Vec<_> = entries.into_iter().map(|entry| (entry, text_color())).collect();

    // The processors this program keeps busy and its memory, and warnings when the memory of the system is nearly full
    // or other programs take much of the processors. All measurements (and the frame rate) on hover.
    let usage = usage.get();
    let processors = std::thread::available_parallelism().map_or(1, usize::from);
    let busy = usage.process_cpu / 100. * processors as f64;
    let width = processors.to_string().len();
    entries.push((format!("CPU {busy:>width$.0}/{processors}"), text_color()));
    entries.push((format!("{:>5.1} GiB", usage.process_memory), text_color()));
    if usage.system_memory > MEMORY_WARNING {
        entries.push((format!("{WARNING}memory {:.0}% full", usage.system_memory), warn_color()));
    }
    let fps = diagnostics.get(&FrameTimeDiagnosticsPlugin::FPS).and_then(|d| d.smoothed()).unwrap_or(0.);
    let details = format!(
        "this program: {:.0}% of the processors ({busy:.1} of {processors}), {:.2} GiB of memory\n\
         system: {:.0}% of the processors, {:.0}% of the memory in use\n\
         {fps:.0} frames per second",
        usage.process_cpu, usage.process_memory, usage.system_cpu, usage.system_memory
    );
    match conf.interactive_mode {
        InteractiveMode::None => {}
        InteractiveMode::LoopModification => {
            entries.push(("editing loops".to_owned(), text_color()));
        }
        InteractiveMode::SegmentationModification => {
            entries.push(("editing corners".to_owned(), text_color()));
        }
    }
    // The running job.
    let status = job_state.request.map_or_else(|| "idle".to_owned(), |job| format!("{job}  {}", timer_animation(&time)));
    entries.push((format!("{status:<24}"), text_color()));

    let mut root = super::root_ui(egui_ctx.ctx_mut()?, "footer root");
    Panel::bottom(super::FOOTER).show_separator_line(false).show(&mut root, |ui| {
        sep(ui);
        ui.with_layout(Layout::left_to_right(Align::TOP), |ui| {
            ui.add_space(30.);
            // The right-handed coordinate tripod, colored per axis.
            let mut tripod = LayoutJob::default();
            tripod.append("right-hand: ", 0.0, sized_text_format(STAT_SIZE, text_color()));
            for (i, direction) in DIRECTIONS.into_iter().enumerate() {
                if i > 0 {
                    tripod.append(", ", 0.0, sized_text_format(STAT_SIZE, text_color()));
                }
                let color = to_color32(colors::from_direction(direction, Perspective::Primal));
                tripod.append(["+X", "+Y", "+Z"][i], 0.0, sized_text_format(STAT_SIZE, color));
            }
            ui.label(tripod);
            let mut stats = LayoutJob::default();
            for (entry, color) in entries {
                stats.append("  |  ", 0.0, sized_text_format(9.0, text_color()));
                stats.append(&entry, 0.0, sized_text_format(STAT_SIZE, color));
            }
            ui.label(stats).on_hover_text(details);
            if let Some(line) = console.0.lock().ok().and_then(|line| line.clone()) {
                let color = match line.level {
                    Level::ERROR | Level::WARN => warn_color(),
                    Level::INFO => text_color(),
                    _ => text_color2(),
                };
                let mark = if matches!(line.level, Level::ERROR | Level::WARN) { WARNING } else { "" };
                let message = format!("{mark}{}: {}", line.level, line.text);
                ui.label(sized_text(" | ", 9.0, text_color()));
                ui.add(Label::new(sized_text(&message, STAT_SIZE, color)).truncate()).on_hover_text(message);
            }
            ui.with_layout(Layout::right_to_left(Align::TOP), |ui| {
                ui.add_space(30.);
                ui.label(sized_text("DualCube by snoep", 9.0, text_color()));
            });
        });
        ui.add_space(5.);
    });
    Ok(())
}

/// A message of the log, with its level.
#[derive(Clone)]
pub struct LogLine {
    text: String,
    level: Level,
}

/// The latest message of the log, shared with the threads that log.
#[derive(Resource, Clone, Default)]
pub struct Console(Arc<Mutex<Option<LogLine>>>);

/// The log layer that keeps the latest message for the footer (see `LogPlugin::custom_layer`).
pub fn capture(app: &mut App) -> Option<BoxedLayer> {
    let console = Console::default();
    app.insert_resource(console.clone());
    Some(console.boxed())
}

impl<S: tracing::Subscriber> Layer<S> for Console {
    fn on_event(&self, event: &tracing::Event<'_>, _: bevy::log::tracing_subscriber::layer::Context<'_, S>) {
        let mut visitor = MessageVisitor(None);
        event.record(&mut visitor);
        if let Some(text) = visitor.0
            && let Ok(mut latest) = self.0.lock()
        {
            *latest = Some(LogLine { text, level: *event.metadata().level() });
        }
    }
}

struct MessageVisitor(Option<String>);

impl tracing::field::Visit for MessageVisitor {
    fn record_str(&mut self, field: &tracing::field::Field, value: &str) {
        if field.name() == "message" {
            self.0 = Some(value.to_owned());
        }
    }

    fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
        if field.name() == "message" {
            self.0 = Some(format!("{value:?}"));
        }
    }
}
