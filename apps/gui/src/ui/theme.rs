//! The style of the UI: its colors (light or dark, saved between runs with the color scheme), its font, and its text
//! formats.

use crate::colors;
use bevy::prelude::*;
use bevy_egui::egui::FontFamily::{self, Proportional};
use bevy_egui::egui::epaint::Shadow;
use bevy_egui::egui::{Color32, CornerRadius, FontData, FontId, Stroke, TextFormat, TextStyle, Ui, text};
use std::ops::RangeInclusive;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

/// The UI has no colors (only the models do): what warns (marked by `WARNING`) is as bright as the text.
pub fn warn_color() -> Color32 {
    text_color()
}

/// The one mark of the UI, before what warns.
pub const WARNING: &str = "⚠ ";

/// The one font size of the UI.
pub const TEXT_SIZE: f32 = 11.;

// Whether the UI (and the background of the views) is light (see `set_light`).
static LIGHT: AtomicBool = AtomicBool::new(false);

pub fn light() -> bool {
    LIGHT.load(Relaxed)
}

fn gray(dark: u8, light: u8) -> Color32 {
    Color32::from_gray(if self::light() { light } else { dark })
}

/// The text (names, buttons, values).
pub fn text_color() -> Color32 {
    gray(228, 8)
}

/// The secondary text (captions, statuses).
pub fn text_color2() -> Color32 {
    gray(150, 62)
}

/// The text of what is switched off or not available.
pub fn dim_color() -> Color32 {
    gray(96, 128)
}

/// The background of the UI, and of the views (see `render::clear_color`): the panels and windows are told from the
/// views only by their outlines.
pub fn bg_color() -> Color32 {
    gray(20, 255)
}

pub fn outline_color() -> Color32 {
    gray(72, 140)
}

/// The color of all the lines of the UI: the rules, the boxes, the windows and menus, and the outlines of the buttons
/// and toggles (brighter, in `text_color`, where hovered).
pub fn line_color() -> Color32 {
    gray(100, 112)
}

/// The shadow of the boxes and menus, as on the Berkeley Mono pages (of U.S. Graphics): offset, without blur.
pub fn hard_shadow() -> Shadow {
    Shadow { offset: [2, 2], blur: 0, spread: 0, color: shadow_color() }
}

/// The fill of a hovered button, and of a pressed one.
pub fn hover_color() -> Color32 {
    gray(38, 234)
}

pub fn pressed_color() -> Color32 {
    gray(64, 212)
}

/// The color of the hard shadows (darker than the background).
pub fn shadow_color() -> Color32 {
    gray(4, 200)
}

/// A horizontal rule: a line, as all the lines of the UI (see `line_color`).
pub fn rule_line(ui: &Ui, x: RangeInclusive<f32>, y: f32) {
    // (On the pixel grid, so it stays 1 pixel wide.)
    let y = y.floor() + 0.5;
    ui.painter().hline(x, y, Stroke::new(1., line_color()));
}

/// Switch the UI between light and dark (and save the choice, see `load_style`).
pub fn set_light(ctx: &bevy_egui::egui::Context, light: bool) {
    LIGHT.store(light, Relaxed);
    ctx.all_styles_mut(|style| style.visuals = visuals());
    save_style();
}

/// Use the color scheme with the given index in `colors::PALETTES` (and save the choice, see `load_style`).
pub fn set_palette(index: usize) {
    colors::set_palette(index);
    save_style();
}

// The saved style: the name of the color scheme, and `light` or `dark`.
fn style_path() -> Option<PathBuf> {
    std::env::var_os("APPDATA").map(|dir| PathBuf::from(dir).join("DualCube").join("style.txt"))
}

/// Use the saved style (see `set_palette` and `set_light`), if any. Before the app starts.
pub fn load_style() {
    let Some(saved) = style_path().and_then(|path| std::fs::read_to_string(path).ok()) else {
        return;
    };
    for line in saved.lines().map(str::trim) {
        if let Some(index) = colors::PALETTES.iter().position(|p| p.name == line) {
            colors::set_palette(index);
        }
        if line == "light" || line == "dark" {
            LIGHT.store(line == "light", Relaxed);
        }
    }
}

fn save_style() {
    let Some(path) = style_path() else { return };
    let contents = format!("{}\n{}\n", colors::palette().name, if light() { "light" } else { "dark" });
    // (Not saved if the folder cannot be written: the style still applies now.)
    let _ = std::fs::create_dir_all(path.parent().unwrap_or(&path)).and_then(|()| std::fs::write(&path, contents));
}

/// A color of `colors` as an egui color.
pub const fn to_color32(color: colors::Kolor) -> Color32 {
    Color32::from_rgb((color[0] * 255.) as u8, (color[1] * 255.) as u8, (color[2] * 255.) as u8)
}

/// Sets the theme once the primary egui context is created.
pub fn setup(ui: &mut bevy_egui::EguiContexts<'_, '_>) -> Result<(), BevyError> {
    let ctx = ui.ctx_mut()?;
    ctx.all_styles_mut(|style| {
        style.visuals = visuals();
        style.text_styles = [TextStyle::Heading, TextStyle::Body, TextStyle::Monospace, TextStyle::Button, TextStyle::Small].map(|text_style| (text_style, FontId::new(TEXT_SIZE, Proportional))).into();
        style.spacing.item_spacing = bevy_egui::egui::vec2(8., 4.);
        style.spacing.button_padding = bevy_egui::egui::vec2(6., 2.);
        style.spacing.interact_size.y = 16.;
        style.spacing.slider_width = 80.;
        // (Flat: no fade at the edges of the scroll areas, which egui paints in a color that is not the window's.)
        style.spacing.scroll.fade.strength = 0.;
        style.interaction.selectable_labels = false;
        // (Snappy: the menus open, and the sections fold, at once.)
        style.animation_time = 0.;
    });
    ctx.set_fonts(font_definitions(local_font().is_some()));
    Ok(())
}

// The look of the UI (light or dark, see `light`): flat, without rounding.
fn visuals() -> bevy_egui::egui::Visuals {
    let zero = CornerRadius::same(0);
    let mut visuals = if light() { bevy_egui::egui::Visuals::light() } else { bevy_egui::egui::Visuals::dark() };
    visuals.window_fill = bg_color();
    visuals.panel_fill = bg_color();
    // What is selected (in the dropdowns and the selectable labels): a gray, not the blue of egui.
    visuals.selection.bg_fill = gray(56, 214);
    visuals.selection.stroke = Stroke::new(0., text_color());
    visuals.menu_corner_radius = zero;
    // (The menus as the boxes of the top bar: outlined, with a hard shadow.)
    visuals.popup_shadow = hard_shadow();
    visuals.window_stroke = Stroke::new(1., line_color());
    visuals.window_corner_radius = zero;
    let widgets = &mut visuals.widgets;
    // (The separators of egui, e.g. between the columns of the settings.)
    widgets.noninteractive.bg_stroke = Stroke::new(1., line_color());
    // The widgets of egui (fields, dropdowns, menu items) told apart by their fill (as in Blender 2.7x), without
    // strokes or expansion: egui counts a stroke in the size of a widget, so one on hover would move what is around it.
    // (The boxed buttons and the toggles draw their outlines themselves, see `widgets`.)
    widgets.inactive.weak_bg_fill = gray(32, 242);
    widgets.inactive.bg_fill = gray(46, 226);
    widgets.hovered.weak_bg_fill = hover_color();
    widgets.hovered.bg_fill = gray(62, 210);
    // (Pressed: a darker gray, not inverted; the text keeps its color, as most of it is colored by the caller.)
    widgets.active.weak_bg_fill = pressed_color();
    widgets.active.bg_fill = pressed_color();
    widgets.active.fg_stroke = Stroke::new(1., text_color());
    widgets.open.weak_bg_fill = hover_color();
    for widget in [&mut widgets.inactive, &mut widgets.hovered, &mut widgets.active, &mut widgets.open] {
        widget.bg_stroke.width = 0.;
        widget.expansion = 0.;
    }
    for widget in [&mut widgets.inactive, &mut widgets.open, &mut widgets.noninteractive, &mut widgets.hovered, &mut widgets.active] {
        widget.corner_radius = zero;
    }
    visuals
}

/// Use the local font (see `local_font`) for the UI, or the embedded `JetBrains Mono`.
pub fn set_ui_font(ctx: &bevy_egui::egui::Context, local: bool) {
    ctx.set_fonts(font_definitions(local));
}

/// Whether the UI uses the local font (see `set_ui_font`).
pub fn uses_local_font() -> bool {
    USE_LOCAL_FONT.load(Relaxed)
}

static USE_LOCAL_FONT: AtomicBool = AtomicBool::new(false);

// The fonts of the UI: the local font (if asked and available) or `JetBrains Mono` (SIL Open Font License), with a
// fallback for symbols such as arrows.
fn font_definitions(local: bool) -> bevy_egui::egui::FontDefinitions {
    let font = match local_font() {
        Some((path, bytes)) if local => {
            info!("UI font: {}", path.display());
            USE_LOCAL_FONT.store(true, Relaxed);
            FontData::from_owned(bytes.clone())
        }
        _ => {
            USE_LOCAL_FONT.store(false, Relaxed);
            FontData::from_static(include_bytes!("../../assets/JetBrainsMono-Regular.ttf"))
        }
    };
    let mut fonts = bevy_egui::egui::FontDefinitions::default();
    fonts.font_data.insert(String::from("font"), font.into());
    let fallback = FontData::from_static(include_bytes!("../../assets/UnifontExMono.ttf"));
    fonts.font_data.insert(String::from("UnifontExMono"), fallback.into());
    for family in [FontFamily::Monospace, Proportional] {
        fonts.families.insert(family, vec![String::from("font"), String::from("UnifontExMono")]);
    }
    fonts
}

/// The local font of the UI, if there is one (read once; never embedded or distributed), with its path: the first of
/// `local_font_paths` that can be read (OTF or TTF; WOFF2 cannot be read). Otherwise the UI uses `JetBrains Mono` (SIL
/// Open Font License, embedded).
pub fn local_font() -> Option<&'static (PathBuf, Vec<u8>)> {
    static LOCAL: std::sync::OnceLock<Option<(PathBuf, Vec<u8>)>> = std::sync::OnceLock::new();
    LOCAL.get_or_init(|| local_font_paths().into_iter().find_map(|path| std::fs::read(&path).ok().map(|bytes| (path, bytes)))).as_ref()
}

/// Where the local font of the UI is looked for: the file in the environment variable `DUALCUBE_FONT`, and
/// `font.otf` or `font.ttf` in a `DualCube` folder in `%APPDATA%` (roaming), `%LOCALAPPDATA%`, or the user's
/// `AppData\Roaming` and `AppData\Local`.
pub fn local_font_paths() -> Vec<PathBuf> {
    let env = |name: &str| std::env::var_os(name).map(PathBuf::from);
    let profile = env("USERPROFILE");
    let folders = [env("APPDATA"), env("LOCALAPPDATA"), profile.as_ref().map(|p| p.join("AppData").join("Roaming")), profile.as_ref().map(|p| p.join("AppData").join("Local"))].into_iter().flatten().map(|dir| dir.join("DualCube"));
    let mut paths: Vec<PathBuf> = env("DUALCUBE_FONT").into_iter().collect();
    for dir in folders {
        for name in ["font.otf", "font.ttf"] {
            let path = dir.join(name);
            if !paths.contains(&path) {
                paths.push(path);
            }
        }
    }
    paths
}

/// The text format used throughout the UI.
pub fn text_format(color: Color32) -> TextFormat {
    sized_text_format(TEXT_SIZE, color)
}

/// The text format with another size (the statistics in the footer).
pub fn sized_text_format(size: f32, color: Color32) -> TextFormat {
    TextFormat { font_id: FontId { size, family: FontFamily::Monospace }, color, ..Default::default() }
}

pub fn sized_text(string: &str, size: f32, color: Color32) -> text::LayoutJob {
    let mut job = text::LayoutJob::default();
    job.append(string, 0.0, sized_text_format(size, color));
    job
}

pub fn colored_text(string: &str, color: Color32) -> text::LayoutJob {
    sized_text(string, TEXT_SIZE, color)
}

pub fn text(string: &str) -> text::LayoutJob {
    colored_text(string, text_color())
}

/// The frame of the floating windows: like the boxes of the top bar, outlined, with a hard shadow.
pub fn window_frame() -> bevy_egui::egui::Frame {
    bevy_egui::egui::Frame { fill: bg_color(), stroke: Stroke::new(1., line_color()), corner_radius: CornerRadius::same(0), inner_margin: bevy_egui::egui::Margin { left: 16, right: 12, top: 10, bottom: 10 }, shadow: hard_shadow(), ..bevy_egui::egui::Frame::default() }
}
