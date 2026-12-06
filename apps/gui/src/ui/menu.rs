//! The top panel: the File and Manual menus and the method (the paper's or everything since), the pipeline as a row of
//! stages (input, initialization, optimization), each with its numbered title
//! (which shows its views, see `views`), its options and the action that computes it, and the Style and Settings menus
//! at the right.

use super::theme::{TEXT_SIZE, bg_color, colored_text, hover_color, rule_line, set_light, set_palette, text, text_color, text_color2};
use super::theme::{local_font, local_font_paths, set_ui_font, text_format, to_color32, uses_local_font};
use super::views::{ModelView, ModelViewKind, ViewBar};
use super::widgets::{big_button, boxed_button, button, button_if, check, heading, hint, label, layer_icon, log_slider, menu_button, menu_item, options_button, radio, radio_value, row, sep, slider, space, toggle};
use crate::colors::{self, Perspective};
use crate::controls::InteractiveMode;
use crate::jobs::{Job, JobState, OptimizationLive};
use crate::render::Objects;
use crate::render::slicer::Slice;
use crate::render::store::RenderObjectSettingStore;
use crate::resources::{Configuration, FigureFormat, Initialization, InputResource, MouseSensitivity, SkeletonResource, SolutionResource};
use bevy::prelude::*;
use bevy_egui::egui::text::LayoutJob;
use bevy_egui::egui::{Align, CollapsingHeader, CursorIcon, Layout, MenuBar, Panel, RectAlign};
use bevy_egui::egui::{Rect, Response, ScrollArea, Sense, Slider, Ui, UiBuilder, pos2, vec2};
use bevy_orbit_camera::automatic::AutomaticRotation;
use dualcube::prelude::*;
use std::f32::consts::PI;

/// The formats that a solution can be saved in (see `dualcube_io::export_solution`).
const FORMATS: [(&str, &str); 5] = [("DualCube solution", "dc"), ("mesh with labels (obj)", "obj"), ("labels (flag)", "flag"), ("graph (apg)", "apg"), ("NLR", "nlr")];

/// Shows the top panel.
pub fn show(
    mut egui_ctx: bevy_egui::EguiContexts<'_, '_>, mut jobs: MessageWriter<'_, Job>, mut conf: ResMut<'_, Configuration>, job_state: Res<'_, JobState>, solution: Res<'_, SolutionResource>, mut render_settings: ResMut<'_, RenderObjectSettingStore>, mut live: ResMut<'_, OptimizationLive>, mut view: ResMut<'_, ModelView>, input: Res<'_, InputResource>, skeleton: Res<'_, SkeletonResource>, mut automatic_rotation: ResMut<'_, AutomaticRotation>, mut slice: ResMut<'_, Slice>,
    main_camera: Query<'_, '_, &Transform, With<bevy_orbit_camera::Controller>>,
) -> Result<(), BevyError> {
    // The figures are seen as the model is.
    let to_f64 = |v: Vec3| Vector3D::new(f64::from(v.x), f64::from(v.y), f64::from(v.z));
    let camera = main_camera.single().ok().map(|transform| (to_f64(*transform.forward()), to_f64(*transform.up())));
    let current = &solution.current_solution;
    let mut root = super::root_ui(egui_ctx.ctx_mut()?, "top bar root");
    Panel::top(super::TOP_BAR).show_separator_line(false).show(&mut root, |ui| {
        if job_state.request.is_some() {
            ui.output_mut(|o| o.cursor_icon = CursorIcon::Progress);
        }
        ui.add_space(6.);
        // (The bottom of the options hanging below the row of the top bar, see `below`.)
        let mut hanging = f32::NEG_INFINITY;
        MenuBar::new().ui(ui, |ui| {
            ui.spacing_mut().item_spacing.x += 2.;
            ui.spacing_mut().button_padding.x += 2.;
            ui.add_space(8.);
            // The menus at the right take the width they had the frame before; the rest wraps to the next row
            // where it does not fit.
            let right_id = bevy_egui::egui::Id::new("top bar right width");
            let right_width = ui.ctx().data(|d| d.get_temp::<f32>(right_id)).unwrap_or(0.);
            let left_width = (ui.available_width() - right_width - 16.).max(0.);
            ui.allocate_ui(vec2(left_width, 0.), |ui| {
                ui.horizontal_wrapped(|ui| {
                    let genus_0 = crate::resources::genus(&current.mesh_ref) == Some(0);
                    file_menu(ui, &mut jobs, &mut conf, current, &input.name, camera, &mut automatic_rotation);
                    // (The loops fade while they are edited by hand: the views are refreshed.)
                    if manual_menu(ui, &mut conf) {
                        jobs.write(Job::refresh(current.clone(), conf.clone()));
                    }
                    method_toggle(ui, &mut conf, genus_0);
                    ui.add_space(16.);

                    let followed = live.monitor.as_ref().filter(|_| live.running()).map(|monitor| if monitor.layout_active() { ModelViewKind::Primal } else { ModelViewKind::Dual });
                    let working = job_state.request == Some("initializing loops") || live.running();
                    let mut views = ViewBar::new(&mut render_settings, &mut view, followed, current, &skeleton, working);
                    // The pipeline, one stage after the other: its title (which shows its views), and the action that
                    // computes it with its options below. The stages shown are numbered in order.
                    use ModelViewKind as V;
                    let loaded = current.mesh_ref.nr_verts() > 0;
                    let initialize_number = 2;
                    let optimize_number = initialize_number + 1;
                    stage(ui, 1, |ui| {
                        views.stage(ui, 1, "input", &[V::Input], false);
                        if big_button(ui, "load", true).clicked() {
                            load(&mut jobs, &conf);
                        }
                    });
                    next(ui);
                    // (The views of the initialization are those of its method.)
                    let initializing = job_state.request == Some("initializing loops");
                    let initialized = stage(ui, initialize_number, |ui| {
                        let initial: &[ModelViewKind] = match (conf.initialization, conf.method.init) {
                            (Initialization::Skeleton, _) => &[V::Deflated, V::Raw, V::Skeleton, V::GraySkeleton, V::Patches, V::SkeletonLoops, V::Optimized, V::Combined, V::OptimizedCombined, V::OptimizedSkeleton, V::OptimizedGraySkeleton, V::OptimizedSkeletonLoops, V::Tree, V::Labeled, V::PlacedSkeleton, V::NodeCubes, V::Cubes, V::CubesPrimal, V::CubesDual, V::Lifted, V::Dual],
                            (Initialization::Minimal, _) => &[V::Dual],
                        };
                        views.stage(ui, initialize_number, "initialize", initial, initializing);
                        let compute = big_button(ui, "compute", loaded);
                        let initialize = compute.clicked();
                        if initialize {
                            // A new solution from scratch (and new histories of the optimizations).
                            live.reset();
                            jobs.write(Job::initialize_loops(current.clone(), conf.clone()));
                        }
                        hanging = hanging.max(below(ui, compute.rect, |ui| initialize_options(ui, &mut conf, genus_0)));
                        initialize
                    });
                    next(ui);
                    stage(ui, optimize_number, |ui| {
                        views.stage(ui, optimize_number, "optimize", &[V::Dual, V::Primal], live.running());
                        let action = optimize_action(ui, loaded && job_state.request.is_none(), &mut live);
                        hanging = hanging.max(below(ui, action.rect, |ui| optimize_options(ui, &mut conf, &mut live, current)));
                        post_process_actions(ui, &mut jobs, current, !live.running() && job_state.request.is_none());
                    });
                    views.finish();
                    // (The minimal initialization computes the loops right away: they are shown.)
                    if initialized && conf.initialization == Initialization::Minimal {
                        view.show(ModelViewKind::Dual, &mut render_settings);
                    }
                })
            });
            // At the right: the Settings menu, and the style left of it.
            let right = ui.with_layout(Layout::right_to_left(Align::Min), |ui| {
                settings_menu(ui, &mut jobs, &mut conf, current, &mut automatic_rotation, &mut slice, &mut render_settings);
                style_menu(ui, &mut jobs, &conf, current);
                ui.min_rect().width()
            });
            ui.ctx().data_mut(|d| d.insert_temp(right_id, right.inner));
        });
        // (Room for the options hanging below the last row.)
        let bottom = ui.min_rect().bottom();
        if hanging > bottom {
            ui.add_space(hanging - bottom);
        }
        ui.add_space(6.);
        // (At the bottom of the panel: a dotted rule.)
        let rect = ui.min_rect();
        rule_line(ui, rect.left()..=rect.right(), rect.bottom() - 1.);
    });
    Ok(())
}

/// A stage of the pipeline (the `number`th): its title (see `ViewBar::stage`), options and action, kept together on one
/// row; on the next row of the top bar if it does not fit on this one (by its width the frame before).
fn stage<R>(ui: &mut Ui, number: usize, add_contents: impl FnOnce(&mut Ui) -> R) -> R {
    let id = bevy_egui::egui::Id::new(("pipeline stage width", number));
    let width = ui.ctx().data(|d| d.get_temp::<f32>(id)).unwrap_or(0.);
    if width > ui.available_size_before_wrap().x {
        // (Between the rows: room for the options hanging below the row, see `below`.)
        let hanging = ui.ctx().data(|d| d.get_temp::<f32>(bevy_egui::egui::Id::new(HANGING))).unwrap_or(0.);
        let spacing = ui.spacing().item_spacing;
        ui.spacing_mut().item_spacing.y += hanging;
        ui.end_row();
        ui.spacing_mut().item_spacing = spacing;
    }
    let stage = ui.horizontal(add_contents);
    ui.ctx().data_mut(|d| d.insert_temp(id, stage.response.rect.width()));
    stage.inner
}

/// The key of how far the options of a stage hang below its action (the frame before), see `below`.
const HANGING: &str = "top bar hanging options";

/// The options of a stage, below its action (`above`). They hang below the row of the top bar: they take none of its
/// height, so that what follows on the row stays centered on the same line (the top bar leaves room for them below the
/// row). Returns their bottom.
fn below(ui: &mut Ui, above: Rect, add_contents: impl FnOnce(&mut Ui)) -> f32 {
    let top = above.bottom() + 2.;
    let rect = Rect::from_min_size(pos2(above.left(), top), vec2(above.width().max(200.), 200.));
    let mut options = ui.new_child(UiBuilder::new().max_rect(rect).layout(Layout::left_to_right(Align::Min)));
    add_contents(&mut options);
    let bottom = options.min_rect().bottom();
    ui.ctx().data_mut(|d| d.insert_temp(bevy_egui::egui::Id::new(HANGING), bottom - above.bottom()));
    bottom
}

/// The arrow from one stage of the pipeline to the next.
fn next(ui: &mut Ui) {
    label(ui, "→", text_color2());
}

/// Load, save, the figures for papers (see `dualcube_io::figure`: the model, its loops, its segmentation and its
/// polycube, as seen), and quit.
fn file_menu(ui: &mut Ui, jobs: &mut MessageWriter<'_, Job>, conf: &mut Configuration, solution: &Solution, name: &str, camera: Option<(Vector3D, Vector3D)>, automatic_rotation: &mut AutomaticRotation) {
    menu_button(ui, "file", RectAlign::BOTTOM_START, |ui| {
        if menu_item(ui, "load") {
            load(jobs, conf);
        }
        if menu_item(ui, "save as") {
            let dialog = FORMATS.iter().fold(rfd::FileDialog::new().set_file_name(name), |dialog, (kind, ext)| dialog.add_filter(*kind, &[ext]));
            if let Some(path) = dialog.save_file() {
                // (A dc solution unless a format is named.)
                let ext = path.extension().and_then(|e| e.to_str()).map(str::to_ascii_lowercase);
                let known = ext.is_some_and(|ext| FORMATS.iter().any(|(_, format)| *format == ext));
                jobs.write(Job::export(solution.clone(), if known { path } else { path.with_extension("dc") }));
            }
        }
        sep(ui);
        heading(ui, "Figures");
        ui.horizontal(|ui| {
            for format in FigureFormat::ALL {
                radio_value(ui, &mut conf.figure_format, format, text(format.extension()));
            }
        });
        check(ui, &mut conf.figure_label, text("label"));
        lock_checkbox(ui, conf, automatic_rotation);
        if menu_item(ui, "export")
            && let Some((view, up)) = camera
            && let Some(dir) = rfd::FileDialog::new().pick_folder()
        {
            jobs.write(Job::export_figures(solution.clone(), conf.clone(), dir, name.to_owned(), view, up));
        }
        sep(ui);
        if menu_item(ui, "quit") {
            std::process::exit(0);
        }
    });
}

/// Loads a mesh or a solution, chosen in a file dialog.
fn load(jobs: &mut MessageWriter<'_, Job>, conf: &Configuration) {
    if let Some(path) = rfd::FileDialog::new().add_filter("mesh (obj) or solution (dc)", &["obj", "dc"]).pick_file() {
        jobs.write(Job::import(path, conf.clone()));
    }
}

/// The method of the optimization (see `Method`): the presets, the paper's (SGP 2025) or everything since, lit while
/// the switches are those of one (custom: neither). A preset also takes its own initialization (on genus 0); a new
/// score brings its default quality weights.
fn method_toggle(ui: &mut Ui, conf: &mut Configuration, genus_0: bool) {
    label(ui, "METHOD", text_color2());
    let presets = [("paper", Method::paper(), "the method of the SGP 2025 paper (started from the crossing cube, not random cubes): evolution with random loop additions and removals, loops by angle, score alignment - beta * loops, no post-processing"), ("new", Method::new(), "everything added since the paper: the penalty score, targeted mutations of the loops, primal cycles (hill climbing of the corners), straightened paths, refitted loops, the final layout optimized by relayout")];
    for (name, preset, about) in presets {
        let on = conf.method == preset && (conf.initialization == Initialization::Minimal || !genus_0);
        if toggle(ui, name, on).on_hover_text(about).clicked() {
            if preset.score != conf.method.score {
                conf.quality = preset.quality();
            }
            conf.method = preset;
            if genus_0 {
                conf.initialization = Initialization::Minimal;
            }
        }
    }
}

/// The manual editing modes (see `controls`): the loops (of the chosen direction), or the corners of the segmentation.
/// Whether the mode changed.
fn manual_menu(ui: &mut Ui, conf: &mut Configuration) -> bool {
    let before = conf.interactive_mode;
    menu_button(ui, "manual", RectAlign::BOTTOM_START, |ui| {
        let mode = |ui: &mut Ui, conf: &mut Configuration, mode, name| {
            let mut on = conf.interactive_mode == mode;
            if check(ui, &mut on, text(name)).changed() {
                conf.interactive_mode = if on { mode } else { InteractiveMode::None };
            }
        };
        mode(ui, conf, InteractiveMode::LoopModification, "edit loops");
        ui.horizontal(|ui| {
            for direction in DIRECTIONS {
                let color = to_color32(colors::from_direction(direction, Perspective::Dual));
                if radio(ui, conf.direction == direction, colored_text(&direction.to_string(), color)).clicked() {
                    conf.direction = direction;
                }
            }
        });
        sep(ui);
        mode(ui, conf, InteractiveMode::SegmentationModification, "edit corners");
    });
    conf.interactive_mode != before
}

/// The options of the initialization (new loops): every start (see `Init`): the crossing cube (genus 0 only), or the
/// skeleton (its stages shown, its options as the flags of the command line).
fn initialize_options(ui: &mut Ui, conf: &mut Configuration, genus_0: bool) {
    options_button(ui, |ui| {
        ui.set_width(330.);
        heading(ui, "Method");
        for init in Init::ALL {
            let on = if init == Init::Skeleton { conf.initialization == Initialization::Skeleton } else { conf.initialization == Initialization::Minimal && conf.method.init == init };
            let enabled = !init.genus_0_only() || genus_0;
            let response = ui.add_enabled_ui(enabled, |ui| radio(ui, on, text(init.name()))).inner.on_hover_text(init.about()).on_disabled_hover_text("needs genus 0");
            if response.clicked() {
                conf.method.init = init;
                conf.initialization = if init == Init::Skeleton { Initialization::Skeleton } else { Initialization::Minimal };
            }
        }
        sep(ui);
        match (conf.initialization, conf.method.init) {
            (Initialization::Minimal, init) => {
                heading(ui, init.name());
                hint(ui, init.about());
            }
            (Initialization::Skeleton, _) => {
                heading(ui, "Skeleton");
                check(ui, &mut conf.skeleton_options.refine_embedding, text("embedding refinement"));
                check(ui, &mut conf.skeleton_options.smooth_boundaries, text("smooth boundaries"));
                sep(ui);
                heading(ui, "Contraction");
                row(ui, "step", |ui| ui.add(Slider::new(&mut conf.skeleton_options.contraction_step, 1.1..=8.0).logarithmic(true)));
                row(ui, "max iterations", |ui| ui.add(Slider::new(&mut conf.skeleton_options.max_iterations, 1..=500).logarithmic(true)));
                sep(ui);
                heading(ui, "Surgery");
                let options = &mut conf.skeleton_options.surgery;
                log_slider(ui, "shape weight", &mut options.shape_weight, 100.);
                log_slider(ui, "sampling weight", &mut options.sampling_weight, 100.);
                log_slider(ui, "handle bonus", &mut options.handle_bonus, 1.0e9);
                if button(ui, "defaults") {
                    conf.skeleton_options = Default::default();
                }
            }
        }
        space(ui);
        hint(ui, "applies on COMPUTE");
    });
}

/// The options of the optimization: the weights of its quality, its post-processing (each step kept only if it raises
/// the score), and its window with all its settings.
fn optimize_options(ui: &mut Ui, conf: &mut Configuration, live: &mut OptimizationLive, current: &Solution) {
    options_button(ui, |ui| {
        ui.set_width(440.);
        // The weights of the quality of the dual and of the primal phase (as in the optimization window), with the terms of
        // the current solution (computed once per layout).
        thread_local! {
            static REPORT: std::cell::RefCell<Option<(Option<u64>, usize, Option<QualityReport>)>> = const { std::cell::RefCell::new(None) };
        }
        let key = (current.layout.as_ref().map(dualcube::prelude::Layout::paths_fingerprint), current.loops.len());
        let report = REPORT.with_borrow_mut(|cached| {
            if cached.as_ref().is_none_or(|(fingerprint, loops, _)| (*fingerprint, *loops) != key) {
                *cached = Some((key.0, key.1, current.quality_report()));
            }
            cached.as_ref().and_then(|(_, _, report)| report.clone())
        });
        heading(ui, "Dual quality");
        super::optimization::quality_weights(ui, &mut conf.quality.weights, report.as_ref());
        sep(ui);
        heading(ui, "Primal quality");
        super::optimization::quality_weights(ui, &mut conf.primal_weights, report.as_ref());
        sep(ui);
        heading(ui, "Post-processing");
        check(ui, &mut conf.method.straighten, text("straighten paths"));
        check(ui, &mut conf.method.refit_loops, text("refit loops"));
        check(ui, &mut conf.method.relocate, text("relocate (relayout)"));
        hint(ui, "each kept only if it raises the score");
        sep(ui);
        if button(ui, "all settings") {
            live.open = true;
        }
        hint(ui, "the method and mutations: in the optimization window");
    });
}

/// The action of the optimization: compute it (in its window, opened), or stop it while it runs. Its button.
fn optimize_action(ui: &mut Ui, ready: bool, live: &mut OptimizationLive) -> Response {
    if let Some(monitor) = live.monitor.as_ref().filter(|_| live.running()) {
        let stop = big_button(ui, "stop", !monitor.stopping());
        if stop.clicked() {
            monitor.stop();
        }
        stop
    } else {
        let compute = big_button(ui, "compute", ready);
        if compute.clicked() {
            live.open = true;
            live.start = true;
        }
        compute
    }
}

/// The steps of the post-processing of the optimization, each on request (`idle`: nothing else runs), in their order:
/// the paths straightened, the loops refitted to the layout, and the layout relocated by relayout.
fn post_process_actions(ui: &mut Ui, jobs: &mut MessageWriter<'_, Job>, current: &Solution, idle: bool) {
    let ready = idle && current.layout.is_some();
    if button_if(ui, "straighten", ready) {
        jobs.write(Job::straighten_paths(current.clone()));
    }
    if button_if(ui, "refit", ready) {
        jobs.write(Job::refit_loops(current.clone()));
    }
    if button_if(ui, "relayout", ready) {
        jobs.write(Job::relocate_layout(current.clone()));
    }
}

/// The style menu (top right, as in Polycuber): the color schemes of the axes, each shown by its colors, and the UI
/// light or dark. The views are refreshed in the new colors.
fn style_menu(ui: &mut Ui, jobs: &mut MessageWriter<'_, Job>, conf: &Configuration, current: &Solution) {
    let chosen = colors::palette();
    let response = boxed_button(ui, swatch(chosen, &format!("STYLE: {}", chosen.name.to_uppercase()), text_color()), true);
    super::popup::popup(&response).align(RectAlign::BOTTOM_END).show(|ui| {
        // A table (as the TR-100 report): the schemes by name, with the colors of their faces and loops; the one
        // chosen inverted.
        scheme_header(ui);
        for (index, palette) in colors::PALETTES.iter().enumerate() {
            let selected = palette.name == chosen.name;
            if scheme_row(ui, palette, selected).clicked() && !selected {
                set_palette(index);
                jobs.write(Job::refresh(current.clone(), conf.clone()));
            }
        }
        sep(ui);
        ui.horizontal(|ui| {
            label(ui, "MODE", text_color2());
            for light in [false, true] {
                let name = if light { "light" } else { "dark" };
                if toggle(ui, name, super::theme::light() == light).clicked() {
                    set_light(ui.ctx(), light);
                }
            }
        });
    });
}

// The columns of the table of the schemes (see `scheme_row`): the name, the faces, the loops.
const SCHEME_WIDTH: f32 = 200.;
const SCHEME_FACES: f32 = 116.;
const SCHEME_LOOPS: f32 = 158.;

// The heading of the table of the schemes, on a dotted rule.
fn scheme_header(ui: &mut Ui) {
    let (rect, _) = ui.allocate_exact_size(vec2(SCHEME_WIDTH, 16.), Sense::hover());
    let font = bevy_egui::egui::FontId::monospace(TEXT_SIZE);
    for (x, caption) in [(6., "SCHEME"), (SCHEME_FACES, "FACES"), (SCHEME_LOOPS, "LOOPS")] {
        ui.painter().text(pos2(rect.left() + x, rect.center().y), bevy_egui::egui::Align2::LEFT_CENTER, caption, font.clone(), text_color2());
    }
    rule_line(ui, rect.left()..=rect.right(), rect.bottom());
    ui.add_space(3.);
}

// A row of the table of the schemes: its name, and three squares each of the colors of its faces and loops; inverted
// when `selected`, lighter when hovered.
fn scheme_row(ui: &mut Ui, palette: &colors::Palette, selected: bool) -> Response {
    let (rect, response) = ui.allocate_exact_size(vec2(SCHEME_WIDTH, 18.), Sense::click());
    let (fill, color) = if selected {
        (text_color(), bg_color())
    } else if response.hovered() {
        (hover_color(), text_color())
    } else {
        (bevy_egui::egui::Color32::TRANSPARENT, text_color())
    };
    let painter = ui.painter();
    painter.rect_filled(rect, 0., fill);
    painter.text(pos2(rect.left() + 6., rect.center().y), bevy_egui::egui::Align2::LEFT_CENTER, palette.name.to_uppercase(), bevy_egui::egui::FontId::monospace(TEXT_SIZE), color);
    for (x, kolors) in [(SCHEME_FACES, &palette.faces), (SCHEME_LOOPS, &palette.loops)] {
        for (i, &kolor) in kolors.iter().enumerate() {
            let min = pos2(rect.left() + x + 11. * i as f32, rect.center().y - 4.5);
            painter.rect_filled(Rect::from_min_size(min, vec2(9., 9.)), 0., to_color32(kolor));
        }
    }
    response
}

// A color scheme by its colors (of the faces, and of the loops if they differ) and `name`.
fn swatch(palette: &colors::Palette, name: &str, color: bevy_egui::egui::Color32) -> LayoutJob {
    let squares = |job: &mut LayoutJob, colors: &[colors::Kolor; 3]| {
        for &c in colors {
            job.append("■", 0., text_format(to_color32(c)));
        }
    };
    let mut job = LayoutJob::default();
    squares(&mut job, &palette.faces);
    if palette.loops != palette.faces {
        job.append(" ", 0., text_format(color));
        squares(&mut job, &palette.loops);
    }
    job.append(&format!("  {name}"), 0., text_format(color));
    job
}

/// The layers of an object that color the same surface (so only one of them can be seen at a time).
fn surface_colorings(object: Objects) -> &'static [&'static str] {
    match object {
        Objects::InputMesh => &["gray", "black", "lambert", "features", "protrusions", "segmentation", "alignment"],
        Objects::PolycubeMap => &["gray", "black", "colored"],
        _ => &[],
    }
}

/// The Settings menu (top right, opening to the left), in two columns: the loop width, the feature size and the
/// layers of every object (scrollable); the font, the slice and the camera (automatic rotation, mouse sensitivity,
/// up axis).
fn settings_menu(ui: &mut Ui, jobs: &mut MessageWriter<'_, Job>, conf: &mut Configuration, current: &Solution, automatic_rotation: &mut AutomaticRotation, slice: &mut ResMut<'_, Slice>, render_settings: &mut RenderObjectSettingStore) {
    menu_button(ui, "settings", RectAlign::BOTTOM_END, |ui| {
        ui.horizontal_top(|ui| {
            ui.vertical(|ui| {
                ui.set_width(250.);
                // (Applied once the slider is let go.)
                let released = |r: Response| r.drag_stopped() || (r.changed() && !r.dragged());
                let loop_width = row(ui, "loop width", |ui| ui.add(Slider::new(&mut conf.loop_width, 0.001..=0.03).logarithmic(true)));
                if released(loop_width) {
                    jobs.write(Job::refresh(current.clone(), conf.clone()));
                }
                space(ui);
                heading(ui, "Layers");
                // (Scrolls when taller than half the screen, so the menu stays on it.)
                let max_height = 0.5 * ui.ctx().content_rect().height();
                ScrollArea::vertical().id_salt("layers").max_height(max_height).show(ui, |ui| {
                    let RenderObjectSettingStore { objects, icons, .. } = render_settings;
                    for object in Objects::ALL {
                        let Some(setting) = objects.get_mut(&object) else {
                            continue;
                        };
                        CollapsingHeader::new(text(&object.to_string())).default_open(object == Objects::InputMesh).show(ui, |ui| {
                            let mut shown = None;
                            for name in &setting.labels {
                                if let Some(visible) = setting.visible.get_mut(name) {
                                    // (The layers without content are dimmed.)
                                    let icon = icons.get(&(object, name.clone()));
                                    let color = if icon.is_some() { text_color() } else { text_color2() };
                                    ui.horizontal(|ui| {
                                        layer_icon(ui, icon);
                                        if check(ui, visible, colored_text(name, color)).changed() && *visible {
                                            shown = Some(name.clone());
                                        }
                                    });
                                }
                            }
                            // The colorings of a surface lie on top of each other: one at a time.
                            let colorings = surface_colorings(object);
                            if let Some(shown) = shown
                                && colorings.contains(&shown.as_str())
                            {
                                for (name, visible) in &mut setting.visible {
                                    if *name != shown && colorings.contains(&name.as_str()) {
                                        *visible = false;
                                    }
                                }
                            }
                        });
                    }
                });
            });
            ui.separator();
            ui.vertical(|ui| {
                ui.set_width(310.);
                // The font of the UI: the local one (see `theme::local_font`), or JetBrains Mono.
                heading(ui, "Font");
                match local_font() {
                    Some((path, _)) => {
                        let mut local = uses_local_font();
                        let name = path.file_name().map_or_else(String::new, |n| n.to_string_lossy().into_owned());
                        if check(ui, &mut local, text(&format!("local ({name})"))).changed() {
                            set_ui_font(ui.ctx(), local);
                        }
                        label(ui, &path.display().to_string(), text_color2());
                    }
                    None => {
                        label(ui, "JetBrains Mono; none found in:", text_color2());
                        for path in local_font_paths() {
                            label(ui, &path.display().to_string(), text_color2());
                        }
                    }
                }
                space(ui);
                heading(ui, "Slice");
                // (On a copy: the slice only counts as changed when it is, see `store::sync_renders`.)
                let mut sliced = **slice;
                check(ui, &mut sliced.shown, text("show planes (drag them; Esc hides)"));
                check(ui, &mut sliced.ghost, text("ghost of the part cut away"));
                // Per axis, the part kept: from one plane to the other.
                for (axis, name) in ["x", "y", "z"].into_iter().enumerate() {
                    let [lo, hi] = &mut sliced.keep[axis];
                    slider(ui, &format!("{name} from"), lo, 0.0..=1.0);
                    *hi = hi.max(*lo);
                    slider(ui, &format!("{name} to"), hi, 0.0..=1.0);
                    *lo = lo.min(*hi);
                }
                if button_if(ui, "reset", sliced.cuts()) {
                    sliced.keep = Slice::default().keep;
                }
                slice.set_if_neq(sliced);
                space(ui);
                heading(ui, "Camera");
                lock_checkbox(ui, conf, automatic_rotation);
                ui.add_enabled_ui(!conf.camera_locked, |ui| check(ui, &mut automatic_rotation.enabled, text("auto-rotate")));
                slider(ui, "speed", &mut automatic_rotation.sensitivity, -PI..=PI);
                space(ui);
                heading(ui, "Mouse");
                let sensitivity = &mut conf.mouse_sensitivity;
                log_slider(ui, "rotate", &mut sensitivity.rotate, 1.);
                log_slider(ui, "translate", &mut sensitivity.translate, 3.);
                log_slider(ui, "zoom", &mut sensitivity.zoom, 1.);
                row(ui, "presets", |ui| {
                    for (name, preset) in [("PRECISE", MouseSensitivity::PRECISE), ("DEFAULT", MouseSensitivity::default())] {
                        if button(ui, name) {
                            *sensitivity = preset;
                        }
                    }
                });
                space(ui);
                row(ui, "up axis", |ui| {
                    for direction in DIRECTIONS {
                        let axis = Vec3::AXES[direction as usize];
                        for (up, sign) in [(axis, "+"), (-axis, "-")] {
                            let name = format!("{sign}{direction:?}");
                            if toggle(ui, &name, conf.camera_up == up).clicked() && !conf.camera_locked {
                                conf.camera_up = up;
                            }
                        }
                    }
                });
            });
        });
    });
}

/// Locks the camera so it cannot move between stills; locking also stops automatic rotation.
fn lock_checkbox(ui: &mut Ui, conf: &mut Configuration, automatic_rotation: &mut AutomaticRotation) {
    if check(ui, &mut conf.camera_locked, text("lock camera")).changed() && conf.camera_locked {
        automatic_rotation.enabled = false;
    }
}
