//! The optimization window (see `Solution::optimize`): buttons to optimize, stop, and reset, the progress (generation,
//! cycle and phase, the best primal and dual quality, the current quality), a chart of the qualities per step and
//! generation (over all runs so far), the steps of the annealing and the generations of the layout per cycle, the live
//! renders, the weights of the quality criterion, and a table of the mutations (of the loops, and of the layout): a
//! toggle per mutation, its statistics, and its current chance to be chosen. The settings can be
//! changed while the optimization runs (from its next step or cycle). Styled like the menus (see `theme`, `widgets`).

use super::theme::{TEXT_SIZE, WARNING, bg_color, colored_text, dim_color, line_color, outline_color, text, text_color, text_color2, warn_color};
use super::widgets::{button, check, floating_window, hint, label, row, space, tag};
use crate::jobs::{Job, JobState, OptimizationLive};
use crate::resources::{Configuration, SolutionResource};
use bevy::prelude::*;
use bevy_egui::egui::{self, Color32, DragValue, Grid, Pos2, Rect, Sense, Stroke, Vec2};
use dualcube::prelude::*;
use rustc_hash::FxHashMap as HashMap;
use std::collections::BTreeSet;

const CHART_HEIGHT: f32 = 150.;
// The smallest height of the settings below the chart; they scroll when they are taller.
const SETTINGS_HEIGHT: f32 = 120.;
// The height of what is between the chart and the settings: the legend and the divider.
const BETWEEN_HEIGHT: f32 = 40.;
// The width and the height of the window at first (the height no more than the main view allows).
const WIDTH: f32 = 480.;
const HEIGHT: f32 = 780.;

/// The mutations of the layout, by their names in the statistics.
const LAYOUT_MUTATIONS: [&str; 1] = ["corner"];

// The weights of the quality criterion (number fields), with a button to restore the defaults; with the terms of the
// given report (of the current solution): their values, weighted, and the quality they sum up to (see
// `QualityReport::score`).
pub(crate) fn quality_weights(ui: &mut egui::Ui, weights: &mut QualityWeights, report: Option<&QualityReport>) {
    let defaults = QualityWeights { score: weights.score, ..QualityWeights::default() };
    let value = |v: Option<f64>| v.map_or_else(|| "-".to_owned(), |v| format!("{v:.4}"));
    let values = [report.and_then(|r| r.fidelity), report.map(|r| r.loops as f64), report.and_then(|r| r.features), report.and_then(|r| r.distortion)];
    Grid::new("quality weights").num_columns(4).spacing([12., 4.]).show(ui, |ui| {
        for header in ["TERM", "WEIGHT", "VALUE", "WEIGHTED"] {
            label(ui, header, text_color2());
        }
        ui.end_row();
        let mut penalty = Some(0.);
        for ((name, weight), v) in [("fidelity", &mut weights.fidelity), ("complexity / loop", &mut weights.complexity), ("features / unseparated", &mut weights.features), ("map distortion (fast)", &mut weights.distortion)].into_iter().zip(values) {
            label(ui, name, text_color2());
            ui.add(DragValue::new(weight).range(0.0..=100.).speed(0.01).max_decimals(3));
            // (A term without weight does not count, as in `QualityReport::penalty`.)
            let weighted = if *weight == 0. { Some(0.) } else { v.map(|v| *weight * v) };
            penalty = penalty.zip(weighted).map(|(p, w)| p + w);
            if name.starts_with("complexity") {
                label(ui, &v.map_or_else(|| "-".to_owned(), |v| format!("{v} loops")), text_color2());
            } else {
                label(ui, &value(v), text_color2());
            }
            label(ui, &value(weighted), text_color());
            ui.end_row();
        }
        let score_name = if weights.score == Score::Alignment { "alignment - complexity" } else { "quality 1/(1+P)" };
        for (name, bold) in [("penalty P", false), (score_name, true)] {
            label(ui, name, text_color2());
            ui.label("");
            ui.label("");
            if bold {
                tag(ui, &value(report.and_then(|r| r.score(weights))));
            } else {
                label(ui, &value(penalty), text_color());
            }
            ui.end_row();
        }
    });
    if report.is_none() {
        hint(ui, "needs a layout");
    }
    if *weights != defaults && button(ui, "defaults") {
        *weights = defaults;
    }
}

// A row with one button per value of a switch of the method.
fn choice<T: Copy + PartialEq>(ui: &mut egui::Ui, name: &str, value: &mut T, options: &[(&str, T)]) {
    label(ui, name, text_color2());
    ui.horizontal(|ui| {
        for &(option, v) in options {
            ui.selectable_value(value, v, text(option));
        }
    });
    ui.end_row();
}

// The method of the optimization (see `Method`): its switches (the presets are in the top bar, the initialization is
// that of the pipeline); used from the next start. A new score brings its default quality weights.
fn method(ui: &mut egui::Ui, method: &mut Method, quality: &mut QualityParams) {
    let score = method.score;
    Grid::new("method").num_columns(2).spacing([12., 4.]).show(ui, |ui| {
        choice(ui, "search", &mut method.search, &[("annealing", Search::Annealing), ("evolution", Search::Evolution)]);
        choice(ui, "mutations", &mut method.mutations, &[("targeted", Mutations::Targeted), ("random", Mutations::Random)]);
        choice(ui, "loop cost", &mut method.loop_cost, &[("flow", LoopCost::Flow), ("angle", LoopCost::Angle)]);
        choice(ui, "score", &mut method.score, &[("penalty", Score::Penalty), ("alignment", Score::Alignment)]);
        choice(ui, "corners", &mut method.corners, &[("normals", CornerRule::Normals), ("labels", CornerRule::Labels)]);
        choice(ui, "path cost", &mut method.path_cost, &[("ridges", PathCost::Ridges), ("alignment", PathCost::Alignment)]);
        for (name, value) in [("primal cycles", &mut method.primal_cycles), ("straighten paths", &mut method.straighten), ("refit loops", &mut method.refit_loops), ("relocate (relayout)", &mut method.relocate)] {
            label(ui, name, text_color2());
            check(ui, value, "");
            ui.end_row();
        }
    });
    hint(ui, "from the next start");
    if method.score != score {
        *quality = method.quality();
    }
}

/// Shows the optimization window once it was opened (with the optimization button of the menu).
pub fn show(
    mut egui_ctx: bevy_egui::EguiContexts<'_, '_>,
    mut live: ResMut<'_, OptimizationLive>,
    mut conf: ResMut<'_, Configuration>,
    solution: Res<'_, SolutionResource>,
    job_state: Res<'_, JobState>,
    mut jobs: MessageWriter<'_, Job>,
    // The quality terms of the current solution (computed when shown, until the solution changes).
    mut report: Local<'_, Option<Option<QualityReport>>>,
) -> Result<(), BevyError> {
    if solution.is_changed() {
        *report = None;
    }
    if !live.open && live.monitor.is_none() {
        return Ok(());
    }
    // Without a layout, the optimization initializes first.
    let ready = job_state.request.is_none() && solution.current_solution.mesh_ref.nr_verts() > 0;
    let conf = &mut *conf;
    let monitor = live.monitor.clone();
    let history = monitor.as_ref().map(OptimizationMonitor::history).unwrap_or_default();
    let running = live.running();
    // (Asked for from the top bar.)
    let (mut start, mut reset) = (std::mem::take(&mut live.start) && ready && !running, false);

    let ctx = egui_ctx.ctx_mut()?;
    // At first at the top right of the main view (movable).
    let pos = super::main_area(ctx).right_top() + Vec2::new(-15. - WIDTH, 45.);
    let header = |ui: &mut egui::Ui| {
        // (Right to left.) Optimize (from the current solution) and reset (forget the optimizations so far, their
        // chart and statistics, and clear the solution: only the input mesh stays), or stop; then the status.
        if running {
            if let Some(m) = &monitor
                && !m.stopping()
                && button(ui, "stop")
            {
                m.stop();
            }
        } else {
            for (name, action) in [("reset", &mut reset), ("compute", &mut start)] {
                if ready && button(ui, name) {
                    *action = true;
                } else if !ready {
                    label(ui, name, text_color2());
                }
            }
        }
        let (status, color) = match &monitor {
            Some(m) if m.stopping() && running => ("⚠ stopping after this generation", warn_color()),
            Some(_) if running => ("running", text_color2()),
            Some(_) => ("finished", text_color2()),
            None => ("ready", text_color2()),
        };
        label(ui, status, color);
    };
    let height = HEIGHT.min(super::main_area(ctx).height() - 60.);
    floating_window(ctx, "Optimization", pos, Vec2::new(WIDTH, height), header, |ui| {
        // The progress, and the chart (always shown, empty before the first run, so the window keeps its size); the
        // settings below them.
        // (While it runs: the time since its start, every second.)
        let elapsed = monitor.as_ref().filter(|_| running).and_then(OptimizationMonitor::elapsed);
        if elapsed.is_some() {
            ui.ctx().request_repaint_after(std::time::Duration::from_secs(1));
        }
        progress(ui, &history, monitor.as_ref().and_then(OptimizationMonitor::best_quality), elapsed);
        space(ui);
        let mut runs = live.past.clone();
        runs.push(history.clone());
        // The chart and the settings below it share the height of the window, in a ratio set by dragging the
        // divider between them (kept); the settings scroll when they are taller than their part.
        let share_id = egui::Id::new("optimization chart share");
        let share = ui.ctx().data(|d| d.get_temp::<f32>(share_id)).unwrap_or(0.5);
        let total = (ui.available_height() - BETWEEN_HEIGHT).min(ui.ctx().content_rect().height()).max(CHART_HEIGHT + SETTINGS_HEIGHT);
        let chart_height = (share * total).floor().clamp(CHART_HEIGHT, total - SETTINGS_HEIGHT);
        chart(ui, &runs, chart_height);
        if let Some(share) = divider(ui, chart_height, total) {
            ui.ctx().data_mut(|d| d.insert_temp(share_id, share));
        }
        egui::ScrollArea::vertical().id_salt("optimization settings").max_height(total - chart_height).auto_shrink([false, false]).show(ui, |ui| {
            egui::CollapsingHeader::new(text("PARAMETERS")).default_open(true).show(ui, |ui| {
                // Alternating dual cycles (annealing steps of the loops; the starting temperature follows from the model, see
                // `dualcube::optimization::framework::annealing`) and primal cycles (generations of the layout); the dual
                // cycles stop after so many in a row without a higher dual score, then all after so many primal ones without a
                // higher primal score (0: never), or at the time limit. From the next cycle.
                let (stale, dual_done) = monitor.as_ref().filter(|_| running).map_or(([0, 0], false), OptimizationMonitor::stale_cycles);
                // (While it runs: how many there were in a row so far.)
                let now = |ui: &mut egui::Ui, stale: usize, of: usize| {
                    if running {
                        let text = format!("· now {stale} of {of}");
                        if stale > 0 { label(ui, &format!("{WARNING}{text}"), warn_color()) } else { hint(ui, &text) }
                    }
                };
                row(ui, "dual cycle", |ui| {
                    ui.add(DragValue::new(&mut conf.anneal.steps).range(0..=1000));
                    ui.label(colored_text("annealing steps", text_color2()));
                });
                row(ui, "annealing step", |ui| {
                    ui.add(DragValue::new(&mut conf.anneal.offspring).range(1..=256));
                    ui.label(colored_text("candidates bred and scored", text_color2())).on_hover_text("Changes to the current loops made and scored in every annealing step; the best one is considered.");
                });
                row(ui, "primal cycle", |ui| {
                    ui.add(DragValue::new(&mut conf.primal_steps).range(1..=1000));
                    ui.label(colored_text("hill-climbing steps", text_color2()));
                });
                row(ui, "dual stops after", |ui| {
                    ui.add(DragValue::new(&mut conf.dual_patience).range(0..=1000));
                    ui.label(colored_text("cycles w/o a higher dual score", text_color2())).on_hover_text("0: never");
                    if dual_done {
                        hint(ui, "· done");
                    } else {
                        now(ui, stale[0], conf.dual_patience);
                    }
                });
                row(ui, "primal stops after", |ui| {
                    ui.add(DragValue::new(&mut conf.primal_patience).range(0..=1000));
                    ui.label(colored_text("cycles w/o a higher primal score", text_color2())).on_hover_text("0: never; counted once the dual cycles are done");
                    if dual_done {
                        now(ui, stale[1], conf.primal_patience);
                    }
                });
                row(ui, "time limit", |ui| {
                    check(ui, &mut conf.time_limit, colored_text("", text_color()));
                    ui.add_enabled(conf.time_limit, DragValue::new(&mut conf.max_minutes).range(0.1..=1440.).speed(0.5).max_decimals(1).suffix(" min"));
                });
                // The live renders of the best solution (with smoothed paths): the time between them, twice the time of the
                // last render (copy, smoothing, render and hand-over), and that time.
                row(ui, "render every", |ui| {
                    label(ui, &short_duration(live.render_interval), dim_color());
                    if let Some(seconds) = live.render_time() {
                        hint(ui, &format!("· last render {}", short_duration(seconds)));
                    }
                });
            });
            // The mutations of the loops (dual) and of the layout (primal).
            egui::CollapsingHeader::new(text("MUTATIONS")).default_open(false).show(ui, |ui| {
                mutation_table(ui, [(&LOOP_MUTATIONS[..], &mut conf.anneal_disabled), (&LAYOUT_MUTATIONS[..], &mut conf.layout_disabled)], monitor.as_ref());
            });
            // The weights of the quality of the dual and of the primal phase (see `QualityWeights`); used from the next start.
            let report = report.get_or_insert_with(|| solution.current_solution.quality_report());
            egui::CollapsingHeader::new(text("DUAL QUALITY")).default_open(false).show(ui, |ui| {
                quality_weights(ui, &mut conf.quality.weights, report.as_ref());
            });
            egui::CollapsingHeader::new(text("PRIMAL QUALITY")).default_open(false).show(ui, |ui| {
                quality_weights(ui, &mut conf.primal_weights, report.as_ref());
            });
            egui::CollapsingHeader::new(text("METHOD")).default_open(false).show(ui, |ui| {
                let conf = &mut *conf;
                method(ui, &mut conf.method, &mut conf.quality);
            });
        });
    });

    let settings = LiveSettings { loops_disabled: conf.anneal_disabled.clone(), layout_disabled: conf.layout_disabled.clone(), steps: conf.anneal.steps, offspring: conf.anneal.offspring, primal_steps: conf.primal_steps, dual_patience: conf.dual_patience, primal_patience: conf.primal_patience, max_seconds: conf.max_seconds() };
    if running && let Some(m) = &monitor {
        // Applied from the next step (or cycle).
        m.set_settings(settings);
    } else if start {
        let monitor = live.start();
        monitor.set_settings(settings);
        jobs.write(Job::optimize(solution.current_solution.clone(), conf.clone(), monitor));
    } else if reset {
        // The optimizations so far, and the solution.
        live.reset();
        jobs.write(Job::clear(solution.current_solution.clone(), conf.clone()));
    }
    Ok(())
}

// The mutations in groups (e.g., of the loops and of the layout, one after the other; with the mutations that are
// switched off): per mutation its current chance to be chosen, a toggle, how many were tried, improved on their parent, and improved the best; the mean
// time of a try; the success (its rate of improving the best, normalized over the switched-on mutations of its group)
// over the whole run and in the last generations; and its chance to be chosen (based on the latter). Switched-off
// mutations are darkened.
fn mutation_table(ui: &mut egui::Ui, groups: [(&[&str], &mut BTreeSet<String>); 2], monitor: Option<&OptimizationMonitor>) {
    fn by_name<T>(list: Option<Vec<(&'static str, T)>>) -> HashMap<&'static str, T> {
        list.unwrap_or_default().into_iter().collect()
    }
    let stats = by_name(monitor.map(OptimizationMonitor::mutation_stats));
    let chances = by_name(monitor.map(OptimizationMonitor::mutation_chances));
    let times = by_name(monitor.map(OptimizationMonitor::mutation_times));
    let rate = |successes: usize, tries: usize| (tries > 0).then(|| successes as f64 / tries as f64);
    let all_time = |name: &str| {
        let [tries, _, _, best] = stats.get(name).copied().unwrap_or_default();
        rate(best, tries)
    };
    let recent_rate = |name: &str| chances.get(name).and_then(|w| rate(w.successes, w.tries));
    // ("-": not tried; 0% when tried, also when no mutation of the group succeeded.)
    let normalized = |value: Option<f64>, total: f64| match value {
        Some(value) if total > 0. => format!("{:.1}%", 100. * value / total),
        Some(_) => "0.0%".to_owned(),
        None => "-".to_owned(),
    };
    Grid::new("mutations").num_columns(8).spacing([15., 2.]).show(ui, |ui| {
        let recent = format!("LAST {SELECTION_WINDOW}");
        for header in ["CHANCE", "MUTATION", "TRIES", "IMPROVED", "NEW BEST", "MS", "SUCCESS", recent.as_str()] {
            label(ui, header, text_color2());
        }
        ui.end_row();
        for (mutations, disabled) in groups {
            let enabled = || mutations.iter().filter(|&&name| !disabled.contains(name));
            let all_time_total: f64 = enabled().filter_map(|name| all_time(name)).sum();
            let recent_total: f64 = enabled().filter_map(|name| recent_rate(name)).sum();
            for &name in mutations {
                let mut switched_on = !disabled.contains(name);
                let color = if switched_on { text_color() } else { dim_color() };
                let chance = chances.get(name).filter(|_| switched_on);
                label(ui, &chance.map_or_else(|| "-".to_owned(), |w| format!("{:.0}%", 100. * w.chance)), color);
                if check(ui, &mut switched_on, colored_text(name, color)).changed() {
                    if switched_on {
                        disabled.remove(name);
                    } else {
                        disabled.insert(name.to_owned());
                    }
                }
                let [tries, _, improved, best] = stats.get(name).copied().unwrap_or_default();
                for count in [tries, improved, best] {
                    label(ui, &count.to_string(), color);
                }
                label(ui, &times.get(name).map_or_else(|| "-".to_owned(), |ms| format!("{ms:.1}")), color);
                label(ui, &normalized(all_time(name).filter(|_| switched_on), all_time_total), color);
                label(ui, &normalized(recent_rate(name).filter(|_| switched_on), recent_total), color);
                ui.end_row();
            }
        }
    });
}

// The progress: the generation, its cycle and phase, the best quality so far of the primal solutions (with an
// optimized layout: the best of the optimization, see `OptimizationMonitor::best_quality`) and of the dual solutions
// (see `dual_ceiling`), the quality of the current solution, the time of a generation (the last one, and the mean of
// its phase), and the time (`elapsed`: live while it runs).
fn progress(ui: &mut egui::Ui, history: &[GenerationStats], best: Option<f64>, elapsed: Option<f64>) {
    super::widgets::ruled(ui, |ui| progress_grid(ui, history, best, elapsed));
}

fn progress_grid(ui: &mut egui::Ui, history: &[GenerationStats], best: Option<f64>, elapsed: Option<f64>) {
    Grid::new("optimization progress").num_columns(8).spacing([16., 0.]).show(ui, |ui| {
        for caption in ["generation", "cycle", "phase", "best primal", "best dual", "current", "per generation", "time"] {
            label(ui, &caption.to_uppercase(), text_color2());
        }
        ui.end_row();
        let Some(last) = history.last() else {
            for placeholder in ["-", "-", "-", "-.----", "-.----", "-.----", "-", "-"] {
                hint(ui, placeholder);
            }
            ui.end_row();
            return;
        };
        let quality = |q: Option<f64>| q.map_or_else(|| "-.----".to_owned(), |q| format!("{q:.4}"));
        label(ui, &last.generation.to_string(), text_color());
        label(ui, &cycles(history).last().copied().unwrap_or(1).to_string(), text_color());
        label(ui, phase_name(last.layout), text_color());
        tag(ui, &quality(best.or(Some(last.best))));
        label(ui, &quality(dual_ceiling(history).last().copied().flatten()), text_color());
        label(ui, &quality(Some(last.current)), text_color());
        // The last generation, and the mean of the generations of the current phase.
        let n = history.len();
        let last_time = (n >= 2).then(|| last.seconds - history[n - 2].seconds);
        let phase_start = history.iter().rposition(|s| s.layout != last.layout).map_or(0, |i| i + 1);
        let phase = &history[phase_start.saturating_sub(1)..];
        let mean = (phase.len() >= 2).then(|| (last.seconds - phase[0].seconds) / (phase.len() - 1) as f64);
        let text = match (last_time, mean) {
            (Some(last), Some(mean)) => format!("{} · mean {}", short_duration(last), short_duration(mean)),
            _ => "-".to_owned(),
        };
        label(ui, &text, text_color());
        label(ui, &duration(elapsed.unwrap_or(last.seconds)), text_color());
        ui.end_row();
    });
}

// A short duration: in milliseconds below a second, else in seconds.
fn short_duration(seconds: f64) -> String {
    if seconds < 1. { format!("{:.0} ms", 1e3 * seconds) } else { format!("{seconds:.1} s") }
}

// A duration: in seconds, in minutes after a minute, and in hours after an hour.
fn duration(seconds: f64) -> String {
    if seconds < 60. {
        format!("{seconds:.0} s")
    } else if seconds < 3600. {
        format!("{}:{:02} min", (seconds / 60.) as u64, seconds as u64 % 60)
    } else {
        format!("{}:{:02} h", (seconds / 3600.) as u64, (seconds as u64 / 60) % 60)
    }
}

// The name of a phase: of the layout (primal), else of the loops (dual).
fn phase_name(layout: bool) -> &'static str {
    if layout { "primal" } else { "dual" }
}

// Per generation of an optimization: the best quality of its dual phases so far (none before the first). The annealing
// scores its loops with a quick layout, so these are lower than the qualities with an optimized layout (primal).
fn dual_ceiling(run: &[GenerationStats]) -> Vec<Option<f64>> {
    run.iter()
        .scan(None, |best: &mut Option<f64>, s| {
            if !s.layout {
                *best = Some(best.map_or(s.current, |b| b.max(s.current)));
            }
            Some(*best)
        })
        .collect()
}

// Per generation of an optimization: its cycle (from 1; a cycle ends with the generation that has `cycle` set).
fn cycles(run: &[GenerationStats]) -> Vec<usize> {
    run.iter()
        .scan(1, |cycle, s| {
            let current = *cycle;
            *cycle += usize::from(s.cycle.is_some());
            Some(current)
        })
        .collect()
}

// A round step of about `rough` (1, 2, or 5 times a power of ten), and its number of decimals.
fn round_step(rough: f64) -> (f64, usize) {
    let magnitude = 10f64.powf(rough.log10().floor());
    let step = [1., 2., 5.].into_iter().map(|f| f * magnitude).find(|&step| step >= rough).unwrap_or(10. * magnitude);
    (step, (-step.log10().floor()).max(0.) as usize)
}

// The background of the chart: darker than the UI (white in the light UI).
fn chart_color() -> Color32 {
    if super::theme::light() { Color32::WHITE } else { Color32::from_gray(16) }
}

// The color of the current quality in the chart (the best primal and dual quality: `text_color` and `text_color2`).
fn current_color() -> Color32 {
    text_color2().lerp_to_gamma(bg_color(), 0.35)
}

// The divider between the chart (`chart_height` of `total`) and the settings: a line that is dragged to move height from
// one to the other. The new share of the chart, while it is dragged.
fn divider(ui: &mut egui::Ui, chart_height: f32, total: f32) -> Option<f32> {
    let (rect, response) = ui.allocate_exact_size(Vec2::new(ui.available_width(), 9.), Sense::drag());
    let response = response.on_hover_cursor(egui::CursorIcon::ResizeVertical);
    let color = if response.hovered() || response.dragged() { text_color2() } else { line_color() };
    ui.painter().hline(rect.x_range(), rect.center().y, Stroke::new(1., color));
    response.dragged().then(|| (chart_height + response.drag_delta().y) / total)
}

// The qualities per generation, over all runs so far (separated by vertical lines; every run starts anew), on a grid
// with its values at the left: the best primal quality (bright), the best dual quality (gray), and the current
// quality (thin). The dual phases are on a lighter background, with the name of every phase at the top (where it fits).
// All values are shown, on a linear scale with grid lines at one round step (1, 2 or 5 times a power of ten). With a
// legend below. The chart is `height` tall; returns the bottom of the chart (above the legend).
fn chart(ui: &mut egui::Ui, runs: &[Vec<GenerationStats>], height: f32) -> f32 {
    // (Rounded down: a fraction of a pixel more than the window has would widen it every frame.)
    let size = Vec2::new(ui.available_width().floor().max(200.), height);
    let (rect, _) = ui.allocate_exact_size(size, Sense::hover());
    let painter = ui.painter_at(rect);
    // (On black, as the code samples of the Berkeley Mono pages.)
    painter.rect_filled(rect, 0., chart_color());
    painter.rect_stroke(rect, 0., Stroke::new(1., line_color()), egui::StrokeKind::Inside);
    let history = runs.iter().flatten().copied().collect::<Vec<_>>();
    if history.len() >= 2 {
        plot(&painter, rect, runs, &history);
    }
    legend(ui);
    rect.bottom()
}

// The lines of the chart (see `chart`) in `rect`.
fn plot(painter: &egui::Painter, rect: Rect, runs: &[Vec<GenerationStats>], history: &[GenerationStats]) {
    let dual = runs.iter().flat_map(|run| dual_ceiling(run)).collect::<Vec<_>>();
    // (Room for the values of the grid at the left, and for the names of the phases at the top.)
    let inner = Rect::from_min_max(rect.min + Vec2::new(44., 18.), rect.max - Vec2::new(8., 6.));

    // The scale: linear, from the lowest value to a little above the highest.
    let values = history.iter().flat_map(|s| [s.best, s.current]).chain(dual.iter().flatten().copied());
    let (low, high) = values.fold((f64::INFINITY, f64::NEG_INFINITY), |(low, high), v| (low.min(v), high.max(v)));
    let range = (high - low).max(1e-3);
    let (bottom, top) = (low - 0.02 * range, high + 0.05 * range);
    let y = |value: f64| inner.top() + ((top - value) / (top - bottom)) as f32 * inner.height();
    let last = history.len() - 1;
    let x = |index: usize| inner.left() + inner.width() * index as f32 / last as f32;
    let font = egui::FontId::proportional(TEXT_SIZE);

    // The dual phases on a slightly lighter background; the name of every phase that is wide enough.
    let phases = phases(history);
    for (i, &Phase { layout, first, last }) in phases.iter().enumerate() {
        let (left, right) = (x(first), x(last));
        if !layout {
            // (Up to the next phase, the last one to the edge of the chart: no dark gap at the right.)
            let end = phases.get(i + 1).map_or(rect.right() - 1., |next| x(next.first));
            let band = Rect::from_x_y_ranges(left..=end, rect.top() + 1.0..=rect.bottom() - 1.);
            painter.rect_filled(band, 0., chart_color().lerp_to_gamma(outline_color(), 0.25));
        }
        if right - left > 44. {
            painter.text(Pos2::new(left + 4., rect.top() + 3.), egui::Align2::LEFT_TOP, phase_name(layout).to_uppercase(), font.clone(), text_color2());
        }
    }

    // The grid, with its values: every multiple of the smallest round step whose lines are far enough apart.
    let spacing = f64::from(2.2 * TEXT_SIZE / inner.height()) * (top - bottom);
    let (step, decimals) = round_step(spacing);
    for i in (bottom / step).ceil() as i64..=(top / step).floor() as i64 {
        let value = i as f64 * step;
        let y = y(value);
        painter.line_segment([Pos2::new(inner.left(), y), Pos2::new(inner.right(), y)], Stroke::new(1., outline_color()));
        painter.text(Pos2::new(inner.left() - 6., y), egui::Align2::RIGHT_CENTER, format!("{value:.decimals$}"), font.clone(), text_color2());
    }

    // The start of every optimization after the first.
    let mut start = 0;
    for run in &runs[..runs.len() - 1] {
        start += run.len();
        if start > 0 && start < history.len() {
            painter.line_segment([Pos2::new(x(start), rect.top()), Pos2::new(x(start), rect.bottom())], Stroke::new(1., line_color()));
        }
    }

    // The current quality per phase (they score differently), then the best dual quality (from the first dual phase
    // on) and the best primal quality.
    for &Phase { first, last, .. } in &phases {
        let line = (first..=last).map(|i| Pos2::new(x(i), y(history[i].current))).collect();
        painter.add(egui::Shape::line(line, Stroke::new(1., current_color())));
    }
    let dual_line = dual.iter().enumerate().filter_map(|(i, quality)| Some(Pos2::new(x(i), y((*quality)?))));
    painter.add(egui::Shape::line(dual_line.collect(), Stroke::new(2., text_color2())));
    let best_line = history.iter().enumerate().map(|(i, s)| Pos2::new(x(i), y(s.best)));
    painter.add(egui::Shape::line(best_line.collect(), Stroke::new(2., text_color())));
}

/// A phase of an optimization: a run of generations that all optimize the layout (primal) or all the loops (dual).
struct Phase {
    layout: bool,
    /// Its first and last generation (indices in the history).
    first: usize,
    last: usize,
}

fn phases(history: &[GenerationStats]) -> Vec<Phase> {
    let mut phases: Vec<Phase> = vec![];
    for (i, s) in history.iter().enumerate() {
        match phases.last_mut() {
            Some(phase) if phase.layout == s.layout => phase.last = i,
            _ => phases.push(Phase { layout: s.layout, first: i, last: i }),
        }
    }
    phases
}

// The legend of the chart.
fn legend(ui: &mut egui::Ui) {
    ui.horizontal(|ui| {
        for (name, color, width) in [("best primal", text_color(), 2.), ("best dual", text_color2(), 2.), ("current", current_color(), 1.)] {
            let (mark, _) = ui.allocate_exact_size(Vec2::new(16., TEXT_SIZE), Sense::hover());
            ui.painter().line_segment([mark.left_center(), mark.right_center()], Stroke::new(width, color));
            label(ui, name, text_color2());
            space(ui);
        }
    });
}
