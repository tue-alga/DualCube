//! The views of the model: each shows a set of layers of its render (see `ModelViewKind::layers`), chosen in the view
//! bar of the top panel. While an optimization runs, the view follows what it works on.

use super::theme::{bg_color, dim_color, hover_color, line_color, outline_color, text_color, text_format};
use crate::render::Objects;
use crate::render::objects::skeleton::SkeletonLayer;
use crate::render::store::{RenderObjectSetting, RenderObjectSettingStore};
use crate::resources::SkeletonResource;
use bevy::prelude::*;
use bevy_egui::egui::text::LayoutJob;
use bevy_egui::egui::{Button, Color32, Pos2, Response, Sense, Shape, Stroke, TextFormat, Ui, Vec2};
use dualcube::prelude::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModelViewKind {
    Input,
    Deflated,
    Raw,
    Skeleton,
    /// The skeleton with gray nodes.
    GraySkeleton,
    Patches,
    /// The patch boundaries (the skeleton's loops) on the plain input mesh.
    SkeletonLoops,
    /// The skeleton loops with those of the cut system wider.
    Optimized,
    /// A minimal cut system of the optimized skeleton (a view only; the pipeline does not use it).
    Combined,
    /// The optimized patches with the optimized skeleton.
    OptimizedCombined,
    /// The labeled optimized skeleton on the mesh.
    OptimizedSkeleton,
    /// The optimized skeleton with gray nodes.
    OptimizedGraySkeleton,
    /// The optimized patch boundaries on the plain input mesh.
    OptimizedSkeletonLoops,
    /// The tree labeling, before cycle repairs.
    Tree,
    Labeled,
    /// The labeled skeleton at its placed node positions.
    PlacedSkeleton,
    /// The node cubes on their positions, with the placed skeleton.
    NodeCubes,
    Cubes,
    /// The cubes with only the nodes colored.
    CubesPrimal,
    /// The cubes with only the edges colored.
    CubesDual,
    /// The template's cubes in gray with its loops.
    /// The template's cubes in gray with its lifted loops (the patch boundaries).
    /// The labeled patch boundaries, before the template's other loops are drawn.
    Lifted,
    Dual,
    Primal,
}

impl ModelViewKind {
    fn label(self) -> &'static str {
        match self {
            Self::Input => "Input",
            Self::Deflated => "Deflated",
            Self::Raw => "Raw",
            Self::Skeleton => "Skeleton",
            Self::GraySkeleton => "Skeleton gray",
            Self::Patches => "Patches",
            Self::SkeletonLoops => "Skeleton loops",
            Self::Optimized => "Optimized",
            Self::Combined => "Combined",
            Self::OptimizedCombined => "Optimized combined",
            Self::OptimizedSkeleton => "Optimized skeleton",
            Self::OptimizedGraySkeleton => "Optimized skeleton gray",
            Self::OptimizedSkeletonLoops => "Optimized skeleton loops",
            Self::Tree => "Tree",
            Self::Labeled => "Labeled",
            Self::PlacedSkeleton => "Placed skeleton",
            Self::NodeCubes => "Node cubes",
            Self::Cubes => "Cubes",
            Self::CubesPrimal => "Cubes primal",
            Self::CubesDual => "Cubes dual",
            Self::Lifted => "Lifted",
            Self::Dual => "Dual",
            Self::Primal => "Primal",
        }
    }

    fn layers(self) -> &'static [&'static str] {
        use SkeletonLayer as Layer;
        match self {
            Self::Input => &["lambert", "wireframe"],
            Self::Deflated => const { &[Layer::Deflated.label()] },
            Self::Raw => const { &[Layer::Raw.label(), "wireframe"] },
            Self::Skeleton => const { &[Layer::Skeleton.label(), "wireframe"] },
            Self::GraySkeleton => const { &[Layer::GraySkeleton.label(), "wireframe"] },
            Self::Patches => const { &[Layer::Patches.label(), Layer::Boundaries.label()] },
            Self::SkeletonLoops => const { &["lambert", Layer::Boundaries.label()] },
            Self::Optimized => const { &[Layer::OptimizedPatches.label(), Layer::OptimizedBoundaries.label()] },
            Self::Combined => const { &["wireframe", Layer::TranslucentPatches.label(), Layer::Skeleton.label()] },
            Self::OptimizedCombined => const { &["wireframe", Layer::TranslucentOptimizedPatches.label(), Layer::OptimizedSkeleton.label()] },
            Self::OptimizedSkeleton => const { &[Layer::OptimizedSkeleton.label(), "wireframe"] },
            Self::OptimizedGraySkeleton => const { &[Layer::OptimizedGraySkeleton.label(), "wireframe"] },
            Self::OptimizedSkeletonLoops => const { &["lambert", Layer::OptimizedBoundaries.label()] },
            Self::Tree => const { &[Layer::TreeLabeled.label(), "wireframe"] },
            Self::PlacedSkeleton => const { &[Layer::PlacedSkeleton.label()] },
            Self::NodeCubes => const { &[Layer::NodeCubes.label(), Layer::NodeCubeEdges.label(), Layer::PlacedSkeleton.label()] },
            Self::Cubes => const { &[Layer::Cubes.label(), Layer::CubeEdges.label()] },
            Self::CubesPrimal => const { &[Layer::CubesPrimal.label(), Layer::CubeEdges.label()] },
            Self::CubesDual => const { &[Layer::CubesDual.label(), Layer::CubeEdges.label()] },
            Self::Labeled => const { &[Layer::Labeled.label(), "wireframe"] },
            Self::Lifted => const { &["black", Layer::LiftedLoops.label()] },
            Self::Dual => &["black", "paths", "flat paths", "x-loops", "y-loops", "z-loops"],
            Self::Primal => &["segmentation", "paths", "flat paths"],
        }
    }

    /// Whether there is something to show in this view (`working`: an initialization or optimization runs).
    fn available(self, solution: &Solution, skeleton: &SkeletonResource, working: bool) -> bool {
        match self {
            Self::Input => true,
            Self::Dual => !solution.loops.is_empty() || working,
            Self::Primal => solution.layout.is_some() || working,
            Self::Skeleton | Self::GraySkeleton | Self::Raw | Self::Combined | Self::Patches | Self::SkeletonLoops => skeleton.extraction().is_some(),
            Self::Deflated => skeleton.contracted_mesh().is_some(),
            Self::PlacedSkeleton | Self::NodeCubes | Self::Cubes | Self::CubesPrimal | Self::CubesDual => skeleton.progress.realized.is_some(),
            Self::Optimized | Self::OptimizedCombined | Self::OptimizedSkeleton | Self::OptimizedGraySkeleton | Self::OptimizedSkeletonLoops => skeleton.progress.optimized.is_some(),
            Self::Labeled => skeleton.progress.labeled.is_some() || skeleton.progress.labeling.is_some(),
            Self::Tree => skeleton.progress.labeling.as_ref().is_some_and(|a| a.tree_skeleton.is_some()),
            Self::Lifted => skeleton.progress.drawing.as_ref().is_some_and(|d| !d.lifted.is_empty()),
        }
    }
}

/// Show exactly the given layers of the model. The combined view shows the labeled skeleton in place of the skeleton
/// once there is one.
pub(crate) fn apply_render_preset(store: &mut RenderObjectSettingStore, layers: &[&str]) {
    let Some(settings) = store.objects.get_mut(&Objects::InputMesh) else {
        return;
    };
    let (skeleton, labeled) = (SkeletonLayer::Skeleton.label(), SkeletonLayer::Labeled.label());
    let labeled_combined = layers.contains(&SkeletonLayer::TranslucentPatches.label()) && layers.contains(&skeleton) && settings.visible.contains_key(labeled);
    for (label, visible) in &mut settings.visible {
        *visible = if labeled_combined && (label == skeleton || label == labeled) { label == labeled } else { layers.contains(&label.as_str()) };
    }
}

/// The view of the model: the one shown, the one the running optimization asked for last, and the one to show once
/// the layers of a new render are known (see `apply_pending_view`). Hovering a view in the view bar shows it, clicking
/// keeps it.
#[derive(Default, Resource)]
pub struct ModelView {
    // The layers of the model before the hovered view was shown (restored when the mouse leaves it).
    saved: Option<RenderObjectSetting>,
    hovered: Option<ModelViewKind>,
    pub(crate) active: Option<ModelViewKind>,
    followed: Option<ModelViewKind>,
    pub(crate) pending: Option<ModelViewKind>,
}

impl ModelView {
    pub fn show_when_ready(&mut self, view: ModelViewKind) {
        self.pending = Some(view);
    }

    pub fn show(&mut self, view: ModelViewKind, store: &mut RenderObjectSettingStore) {
        apply_render_preset(store, view.layers());
        self.active = Some(view);
        self.saved = None;
    }

    pub fn show_input(&mut self, store: &mut RenderObjectSettingStore) {
        *self = Self::default();
        self.show(ModelViewKind::Input, store);
    }
}

pub fn apply_pending_view(mut view: ResMut<'_, ModelView>, mut settings: ResMut<'_, RenderObjectSettingStore>, skeleton_layers: Res<'_, crate::render::objects::skeleton::SkeletonLayers>) {
    // (Not before the skeleton layers are built: the view sets their visibility.)
    if skeleton_layers.pending() {
        return;
    }
    if let Some(name) = view.pending.take() {
        view.show(name, &mut settings);
    }
}

/// The view bar: the titles of the stages of the pipeline, each with its views (dimmed until computed), placed by the
/// caller (see `stage`), then `finish`. A view shows while hovered and is kept when clicked.
pub(super) struct ViewBar<'a> {
    store: &'a mut RenderObjectSettingStore,
    view: &'a mut ModelView,
    solution: &'a Solution,
    skeleton: &'a SkeletonResource,
    working: bool,
    clicked: Option<ModelViewKind>,
    hovered: Option<ModelViewKind>,
}

impl<'a> ViewBar<'a> {
    /// `followed`: the view of what the running optimization works on (the dual while it anneals the loops, the primal
    /// while it optimizes the layout); a view chosen meanwhile is kept until it switches between the two. `working`: an
    /// initialization or optimization runs.
    pub(super) fn new(store: &'a mut RenderObjectSettingStore, view: &'a mut ModelView, followed: Option<ModelViewKind>, solution: &'a Solution, skeleton: &'a SkeletonResource, working: bool) -> Self {
        // (Not while a view is hovered; then once the mouse leaves it.)
        if followed != view.followed && view.hovered.is_none() {
            view.followed = followed;
            if let Some(followed) = followed {
                view.show(followed, store);
            }
        }
        Self { store, view, solution, skeleton, working, clicked: None, hovered: None }
    }

    fn available(&self, kind: ModelViewKind) -> bool {
        kind.available(self.solution, self.skeleton, self.working)
    }

    // A view: flat (as a tab, not boxed as the actions are), in capitals, underlined in the top bar (`tab`), lighter
    // when hovered, inverted while shown; a menu of views (`menu`) with a small triangle at its right. A stage title
    // starts with its `number` on a tag (only outlined while not `lit`: it blinks while the stage is computed).
    fn view_button(ui: &mut Ui, name: &str, number: Option<(usize, bool)>, enabled: bool, shown: bool, tab: bool, menu: bool) -> Response {
        let color = match (enabled, shown) {
            (false, _) => dim_color(),
            (true, true) => bg_color(),
            (true, false) => text_color(),
        };
        let fill = ui.painter().add(Shape::Noop);
        let mut job = LayoutJob::default();
        if let Some((number, lit)) = number {
            // (The tag inverted against the button: dark on light while shown.)
            let (ink, paper) = if shown { (bg_color(), text_color()) } else { (text_color(), bg_color()) };
            let (tag_color, background) = if lit { (paper, ink) } else { (ink, Color32::TRANSPARENT) };
            job.append(&format!(" {number:02} "), 0., TextFormat { background, ..text_format(tag_color) });
            job.append(" ", 0., text_format(color));
        }
        // (Room for the triangle: two spaces.)
        let name = if menu { format!("{}  ", name.to_uppercase()) } else { name.to_uppercase() };
        job.append(&name, 0., text_format(color));
        let button = Button::new(job).frame(true).fill(Color32::TRANSPARENT).stroke(Stroke::NONE);
        let response = if enabled { ui.add(button) } else { ui.add(button.sense(Sense::hover())) };
        let rect = response.rect;
        if enabled && shown {
            ui.painter().set(fill, Shape::rect_filled(rect, 0., text_color()));
        } else if enabled && response.hovered() {
            ui.painter().set(fill, Shape::rect_filled(rect, 0., hover_color()));
        }
        if menu {
            let center = Pos2::new(rect.right() - 9., rect.center().y);
            let triangle = vec![center + Vec2::new(-3., -1.5), center + Vec2::new(3., -1.5), center + Vec2::new(0., 2.)];
            ui.painter().add(Shape::convex_polygon(triangle, color, Stroke::NONE));
        }
        if tab && !shown {
            let y = rect.bottom() - 0.5;
            let underline = if enabled { line_color() } else { outline_color() };
            ui.painter().line_segment([Pos2::new(rect.left(), y), Pos2::new(rect.right(), y)], Stroke::new(1., underline));
        }
        response
    }

    // A view: an item of the menu of a stage.
    fn button(&mut self, ui: &mut Ui, kind: ModelViewKind) {
        let enabled = self.available(kind);
        let shown = self.view.active == Some(kind);
        let response = Self::view_button(ui, kind.label(), None, enabled, shown, false, false);
        if response.clicked() {
            self.clicked = Some(kind);
        }
        if enabled && response.hovered() {
            self.hovered = Some(kind);
        }
    }

    /// The title of a stage of the pipeline: its number (blinking while `busy`) and its `name`, which shows its view,
    /// or opens the menu of its `views` when it has several (`name: view` while one of them is shown).
    pub(super) fn stage(&mut self, ui: &mut Ui, number: usize, name: &str, views: &[ModelViewKind], busy: bool) {
        let lit = !busy || ui.input(|i| i.time).fract() < 0.5;
        if busy {
            ui.ctx().request_repaint();
        }
        let shown = self.view.active.filter(|kind| views.contains(kind));
        let enabled = views.iter().any(|&kind| self.available(kind));
        if let &[kind] = views {
            let response = Self::view_button(ui, name, Some((number, lit)), enabled, shown.is_some(), true, false).on_hover_text(format!("show the {}", kind.label().to_lowercase()));
            if response.clicked() {
                self.clicked = Some(kind);
            }
            if enabled && response.hovered() {
                self.hovered = Some(kind);
            }
            return;
        }
        let text = shown.map_or_else(|| name.to_owned(), |kind| format!("{name}: {}", kind.label()));
        let response = Self::view_button(ui, &text, Some((number, lit)), enabled, shown.is_some(), true, true);
        super::popup::popup(&response).show(|ui| {
            for &kind in views {
                self.button(ui, kind);
            }
        });
    }

    /// Shows the clicked view, or the hovered one (restoring the layers from before the previous preview).
    pub(super) fn finish(self) {
        let (store, view) = (self.store, self.view);
        if let Some(kind) = self.clicked {
            view.show(kind, store);
            view.hovered = Some(kind);
            return;
        }
        if self.hovered != view.hovered {
            if let Some(saved) = view.saved.take()
                && let Some(settings) = store.objects.get_mut(&Objects::InputMesh)
            {
                *settings = saved;
            }
            if let Some(kind) = self.hovered {
                view.saved = store.objects.get(&Objects::InputMesh).cloned();
                apply_render_preset(store, kind.layers());
            }
            view.hovered = self.hovered;
        }
    }
}
