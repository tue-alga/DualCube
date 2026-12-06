//! Small reusable egui widgets, and the floating window shared by the windows.

use super::theme::{TEXT_SIZE, bg_color, colored_text, dim_color, hover_color, line_color, outline_color, pressed_color, rule_line, shadow_color, text_color, text_color2, to_color32, window_frame};
use crate::render::store::{LayerIcon, LayerKind};
use bevy::prelude::Time;
use bevy_egui::egui::epaint::RectShape;
use bevy_egui::egui::{Align, Align2, Button, Color32, Context, CursorIcon, FontId, Frame, Id, Label, Layout, Margin, Pos2, Rect, RectAlign, Response, Sense, Shape, Slider, Stroke, StrokeKind, TextStyle, Ui, Vec2, WidgetText, Window, emath};
use std::ops::RangeInclusive;

/// A dotted rule across, as on the Berkeley Mono pages.
pub fn sep(ui: &mut Ui) {
    ui.add_space(5.);
    rule(ui);
    ui.add_space(5.);
}

// A dotted rule across the width of `ui` (as laid out), without widening it.
fn rule(ui: &mut Ui) {
    let (rect, _) = ui.allocate_exact_size(Vec2::new(0., 1.), Sense::hover());
    let across = ui.max_rect().x_range();
    rule_line(ui, across.min..=across.max, rect.center().y);
}

/// The heading of a section: in capitals, on a dotted rule.
pub fn heading(ui: &mut Ui, name: &str) {
    label(ui, &name.to_uppercase(), text_color());
    rule(ui);
    ui.add_space(2.);
}

pub fn space(ui: &mut Ui) {
    ui.add_space(5.);
}

pub fn label(ui: &mut Ui, label: &str, color: Color32) {
    ui.label(colored_text(label, color));
}

/// A hint (a unit, a timing, what something needs): dimmed.
pub fn hint(ui: &mut Ui, text: &str) {
    label(ui, text, dim_color());
}

/// The width of the labels at the left of the rows (see `row`).
const ROW_LABEL_WIDTH: f32 = 136.;

/// A row: `name` at the left, in capitals (in a column of its own, so the widgets of the rows line up), then what
/// `add_contents` adds.
pub fn row<R>(ui: &mut Ui, name: &str, add_contents: impl FnOnce(&mut Ui) -> R) -> R {
    ui.horizontal(|ui| {
        let size = Vec2::new(ROW_LABEL_WIDTH, ui.spacing().interact_size.y);
        let (rect, _) = ui.allocate_exact_size(size, Sense::hover());
        ui.painter().text(rect.left_center(), Align2::LEFT_CENTER, name.to_uppercase(), FontId::monospace(TEXT_SIZE), text_color2());
        add_contents(ui)
    })
    .inner
}

pub fn slider<T: emath::Numeric>(ui: &mut Ui, label: &str, value: &mut T, range: RangeInclusive<T>) {
    row(ui, label, |ui| ui.add(Slider::new(value, range)));
}

/// A logarithmic slider from 0 to `max`.
pub fn log_slider<T: emath::Numeric>(ui: &mut Ui, label: &str, value: &mut T, max: T) {
    row(ui, label, |ui| ui.add(Slider::new(value, RangeInclusive::new(T::from_f64(0.), max)).logarithmic(true)));
}

/// An action: a boxed button (see `boxed_button`), in capitals.
pub fn button(ui: &mut Ui, name: &str) -> bool {
    button_if(ui, name, true)
}

/// An action that can only be taken when `enabled` (else dimmed).
pub fn button_if(ui: &mut Ui, name: &str, enabled: bool) -> bool {
    let color = if enabled { text_color() } else { dim_color() };
    boxed_button(ui, colored_text(&name.to_uppercase(), color), enabled).clicked()
}

/// The action of a stage of the pipeline: a boxed button (see `boxed_button`) larger than the others, in capitals.
pub fn big_button(ui: &mut Ui, name: &str, enabled: bool) -> Response {
    let color = if enabled { text_color() } else { dim_color() };
    ui.scope(|ui| {
        ui.spacing_mut().button_padding += Vec2::new(8., 1.);
        boxed_button(ui, colored_text(&name.to_uppercase(), color), enabled)
    })
    .inner
}

/// An action in a menu: a plain row, in capitals.
pub fn menu_item(ui: &mut Ui, name: &str) -> bool {
    ui.button(colored_text(&name.to_uppercase(), text_color())).clicked()
}

/// A boxed button (see `boxed_button`, in capitals) that opens the menu `add_contents`, aligned to the button as
/// `align`.
pub fn menu_button(ui: &mut Ui, name: &str, align: RectAlign, add_contents: impl FnOnce(&mut Ui)) {
    let response = boxed_button(ui, colored_text(&name.to_uppercase(), text_color()), true);
    super::popup::popup(&response).align(align).show(add_contents);
}

/// The options of an action (a menu), unlike the actions themselves (boxed buttons): flat and underlined like the views
/// in the top bar, with their small triangle, lighter when hovered; it opens the menu `add_contents` below it.
pub fn options_button(ui: &mut Ui, add_contents: impl FnOnce(&mut Ui)) {
    let fill = ui.painter().add(Shape::Noop);
    // (Room for the triangle: two spaces.)
    let button = Button::new(colored_text("OPTIONS  ", text_color2())).frame(true).fill(Color32::TRANSPARENT).stroke(Stroke::NONE);
    let response = ui.add(button);
    let rect = response.rect;
    if response.hovered() {
        ui.painter().set(fill, Shape::rect_filled(rect, 0., hover_color()));
    }
    let center = Pos2::new(rect.right() - 9., rect.center().y);
    let triangle = vec![center + Vec2::new(-3., -1.5), center + Vec2::new(3., -1.5), center + Vec2::new(0., 2.)];
    ui.painter().add(Shape::convex_polygon(triangle, text_color2(), Stroke::NONE));
    let y = rect.bottom() - 0.5;
    ui.painter().line_segment([Pos2::new(rect.left(), y), Pos2::new(rect.right(), y)], Stroke::new(1., line_color()));
    super::popup::popup(&response).align(RectAlign::BOTTOM_START).show(add_contents);
}

/// A choice among others: a boxed button (see `boxed_button`, in capitals), inverted while `selected`.
pub fn toggle(ui: &mut Ui, name: &str, selected: bool) -> Response {
    let color = if selected { bg_color() } else { text_color() };
    boxed(ui, colored_text(&name.to_uppercase(), color), true, selected)
}

/// A button in the style of the U.S. Graphics pages (of Berkeley Mono), with any content (see `button` for an action):
/// outlined, on a hard shadow (left out while it is pressed, as if pressed into it); brighter when hovered. Not
/// `enabled`, it is only outlined (and not faded, so its dimmed text stays readable).
pub fn boxed_button(ui: &mut Ui, text: impl Into<WidgetText>, enabled: bool) -> Response {
    boxed(ui, text, enabled, false)
}

// A boxed button, inverted (light) while `selected` (its text then in `bg_color`).
fn boxed(ui: &mut Ui, text: impl Into<WidgetText>, enabled: bool, selected: bool) -> Response {
    let (shadow, frame) = (ui.painter().add(Shape::Noop), ui.painter().add(Shape::Noop));
    // (With the padding of a framed button, but drawn here.)
    let button = Button::new(text).frame(true).fill(Color32::TRANSPARENT).stroke(Stroke::NONE);
    let response = if enabled { ui.add(button) } else { ui.add(button.sense(Sense::hover())) };
    let rect = response.rect;
    let pressed = enabled && response.is_pointer_button_down_on();
    let (fill, stroke) = match (enabled, pressed, response.hovered()) {
        (false, _, _) => (Color32::TRANSPARENT, outline_color()),
        (true, true, _) => (pressed_color(), text_color()),
        (true, false, _) if selected => (text_color(), text_color()),
        (true, false, true) => (hover_color(), text_color()),
        (true, false, false) => (bg_color(), line_color()),
    };
    if enabled && !pressed {
        let offset = rect.translate(Vec2::splat(2.));
        ui.painter().set(shadow, Shape::rect_filled(offset, 0., shadow_color()));
    }
    let outline = RectShape::new(rect, 0., fill, Stroke::new(1., stroke), StrokeKind::Inside);
    ui.painter().set(frame, outline);
    response
}

/// A checkbox: a square of 1-pixel lines, filled while on (as on the U.S. Graphics pages).
pub fn check(ui: &mut Ui, value: &mut bool, text: impl Into<WidgetText>) -> Response {
    let mut response = toggle_box(ui, *value, text, false);
    if response.clicked() {
        *value = !*value;
        response.mark_changed();
    }
    response
}

/// The icon of a layer in the list of layers: a square for a surface (only outlined while translucent), a line for
/// lines, in the layer's most common colors side by side; nothing (but its space) for a layer without content.
pub fn layer_icon(ui: &mut Ui, icon: Option<&LayerIcon>) -> Response {
    let (rect, response) = ui.allocate_exact_size(Vec2::new(14., 10.), Sense::hover());
    let Some(icon) = icon else {
        return response;
    };
    let painter = ui.painter();
    let colors = &icon.colors[..];
    let kind = icon.kind;
    let swatch = match kind {
        LayerKind::Surface => rect,
        LayerKind::Translucent => rect.shrink(2.),
        LayerKind::Lines => Rect::from_center_size(rect.center(), Vec2::new(rect.width(), 3.)),
    };
    let width = swatch.width() / colors.len().max(1) as f32;
    for (i, &color) in colors.iter().enumerate() {
        let left = swatch.left() + i as f32 * width;
        let part = Rect::from_x_y_ranges(left..=left + width, swatch.y_range());
        painter.rect_filled(part, 0., to_color32(color));
    }
    if kind != LayerKind::Lines {
        painter.rect_stroke(rect, 0., Stroke::new(1., line_color()), StrokeKind::Inside);
    }
    response
}

/// A radio button: a circle of 1-pixel lines, with a dot while `selected`.
pub fn radio(ui: &mut Ui, selected: bool, text: impl Into<WidgetText>) -> Response {
    toggle_box(ui, selected, text, true)
}

/// A radio button that sets `current` to `alternative`.
pub fn radio_value<T: PartialEq>(ui: &mut Ui, current: &mut T, alternative: T, text: impl Into<WidgetText>) -> Response {
    let mut response = radio(ui, *current == alternative, text);
    if response.clicked() && *current != alternative {
        *current = alternative;
        response.mark_changed();
    }
    response
}

// The box (or circle, if `round`) of a checkbox or radio button, then `text`; brighter when hovered.
fn toggle_box(ui: &mut Ui, on: bool, text: impl Into<WidgetText>, round: bool) -> Response {
    const SIZE: f32 = 10.;
    let galley = text.into().into_galley(ui, None, f32::INFINITY, TextStyle::Button);
    let gap = if galley.size().x > 0. { 6. } else { 0. };
    let height = galley.size().y.max(ui.spacing().interact_size.y);
    let (rect, response) = ui.allocate_exact_size(Vec2::new(SIZE + gap + galley.size().x, height), Sense::click());
    let mark = Rect::from_center_size(Pos2::new(rect.left() + SIZE / 2., rect.center().y), Vec2::splat(SIZE));
    let color = if response.hovered() { text_color() } else { line_color() };
    let painter = ui.painter();
    if round {
        let center = mark.center();
        painter.circle(center, SIZE / 2. - 0.5, bg_color(), Stroke::new(1., color));
        if on {
            painter.circle_filled(center, SIZE / 2. - 3., text_color());
        }
    } else {
        let outline = RectShape::new(mark, 0., bg_color(), Stroke::new(1., color), StrokeKind::Inside);
        painter.add(outline);
        if on {
            painter.rect_filled(mark.shrink(2.5), 0., text_color());
        }
    }
    let at = Pos2::new(mark.right() + gap, rect.center().y - galley.size().y / 2.);
    painter.galley(at, galley, text_color());
    response
}

/// What stands out (a title, the number of a stage, the best quality): on an inverted tag, in place of bold (the font
/// has none). Clickable.
pub fn tag(ui: &mut Ui, text: &str) -> Response {
    Frame::new().fill(text_color()).stroke(Stroke::new(1., text_color())).inner_margin(Margin::symmetric(3, 0)).show(ui, |ui| ui.add(Label::new(colored_text(text, bg_color())).sense(Sense::click()))).inner
}

/// A small looping animation indicating that a job is running.
pub fn timer_animation(time: &Time) -> &'static str {
    const FRAMES: [&str; 6] = ["●○○○", "○●○○", "○○●○", "○○○●", "○○●○", "○●○○"];
    FRAMES[(time.elapsed_secs() * 6.) as usize % FRAMES.len()]
}

/// A ruled section: `add_contents` in a box of 1-pixel lines (as the tables of the TR-100 report).
pub fn ruled<R>(ui: &mut Ui, add_contents: impl FnOnce(&mut Ui) -> R) -> R {
    Frame::new()
        .stroke(Stroke::new(1., line_color()))
        .inner_margin(Margin::symmetric(8, 5))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            add_contents(ui)
        })
        .inner
}

/// A floating window, styled like the panels, at first with its top left at `pos` (movable): a title row (clicking
/// the title collapses the window to it) with `header` at its right (laid out right to left), and `body` below it.
pub fn floating_window(ctx: &Context, title: &str, pos: Pos2, size: Vec2, header: impl FnOnce(&mut Ui), body: impl FnOnce(&mut Ui)) {
    let id = Id::new(("collapsed window", title));
    let collapsed = ctx.data(|d| d.get_temp(id).unwrap_or(false));
    Window::new(title).title_bar(false).frame(window_frame()).default_pos(pos).default_size(size).min_width(200.).resizable(!collapsed).show(ctx, |ui| {
        ui.horizontal(|ui| {
            let title = tag(ui, &title.to_uppercase()).on_hover_cursor(CursorIcon::PointingHand);
            if title.clicked() {
                ui.ctx().data_mut(|d| d.insert_temp(id, !collapsed));
            }
            ui.with_layout(Layout::right_to_left(Align::Center), header);
        });
        if !collapsed {
            sep(ui);
            body(ui);
        }
    });
}

/// A floating window like `floating_window`, without a title row or margin: for what shows what it is (e.g., the
/// polycube, whose image reaches the outline).
pub fn bare_window(ctx: &Context, id: &str, pos: Pos2, size: Vec2, body: impl FnOnce(&mut Ui)) {
    Window::new(id).title_bar(false).frame(window_frame().inner_margin(Margin::ZERO)).default_pos(pos).default_size(size).min_width(200.).show(ctx, body);
}
