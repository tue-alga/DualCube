//! The main view and the polycube window.
//!
//! The model (input mesh) is the main view: the main camera renders it into the area that the menus leave free. No
//! egui area covers that area, so the mouse reaches the camera controls and the interactive tools there. The polycube
//! is shown in a floating window, styled like the other windows: the model mapped onto the polycube, toon-shaded as the
//! model, with the loops (black, for the dual views) or the segmentation (for the other views) as in the main view.

use super::widgets::bare_window;
use crate::render::Objects;
use crate::render::camera::{CameraFor, CameraHandles};
use crate::render::store::{RenderObjectSettingStore, RenderObjectStore};
use crate::resources::SolutionResource;
use crate::ui::{ModelView, ModelViewKind};
use bevy::prelude::*;
use bevy_egui::egui::{self, Color32, LayerId, Pos2, Rect, Vec2};

/// What the polycube window shows: it follows the view of the model (the loops for the dual views, the segmentation
/// otherwise).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PolycubeMode {
    /// The loops on the polycube (black).
    Dual,
    /// The segmentation on the polycube.
    Primal,
}

impl PolycubeMode {
    fn of(view: Option<ModelViewKind>) -> Self {
        match view {
            Some(ModelViewKind::Dual) => Self::Dual,
            _ => Self::Primal,
        }
    }

    // The visible layers of the polycube (map) in this mode (both objects share these labels).
    fn layers(self) -> &'static [&'static str] {
        match self {
            Self::Dual => &["black", "x-loops", "y-loops", "z-loops", "paths", "flat paths"],
            Self::Primal => &["colored", "paths", "flat paths"],
        }
    }
}

/// The main view's area, and the state of the polycube window.
#[derive(Resource)]
pub struct ViewResource {
    /// The area of the main view, in physical pixels (the main camera's viewport).
    pub main: Option<Rect>,
    /// The object in the polycube window: the polycube map (toon-shaded as the model), or the polycube while there is
    /// no map.
    pub polycube_object: Objects,
    // The mode and object whose layers were last applied (applied again when either changes).
    applied: Option<(PolycubeMode, Objects)>,
    /// The size of the polycube window's image, in physical pixels: its texture is rendered at this size, so the lines
    /// on it are as wide as on the main view.
    pub polycube_size: Option<UVec2>,
}

impl Default for ViewResource {
    fn default() -> Self {
        Self { main: None, polycube_object: Objects::PolycubeMap, applied: None, polycube_size: None }
    }
}

impl ViewResource {
    /// Whether the given object is currently shown (only shown objects are rendered).
    pub fn shows(&self, object: Objects) -> bool {
        match object {
            Objects::InputMesh => true,
            Objects::Polycube | Objects::PolycubeMap => self.polycube_object == object,
        }
    }
}

/// Records the main view's area (for the main camera), draws the axes gizmo in its corner, and shows the polycube
/// window.
pub fn show(mut egui_ctx: bevy_egui::EguiContexts<'_, '_>, handles: Res<'_, CameraHandles>, mut view: ResMut<'_, ViewResource>, mut render_settings: ResMut<'_, RenderObjectSettingStore>, axes_texture: Res<'_, bevy_axes_gizmo::AxesGizmoTexture>, solution: Res<'_, SolutionResource>, store: Res<'_, RenderObjectStore>, model_view: Res<'_, ModelView>) -> Result<(), BevyError> {
    // Follow the view of the model, on the polycube map when there is one.
    view.polycube_object = if store.objects.contains_key(&Objects::PolycubeMap) { Objects::PolycubeMap } else { Objects::Polycube };
    let wanted = (PolycubeMode::of(model_view.active), view.polycube_object);
    if view.applied != Some(wanted)
        && let Some(setting) = render_settings.objects.get_mut(&wanted.1)
    {
        for (label, visible) in &mut setting.visible {
            *visible = wanted.0.layers().contains(&label.as_str());
        }
        view.applied = Some(wanted);
    }
    let axes = egui_ctx.add_image(bevy_egui::EguiTextureHandle::Strong(axes_texture.0.clone()));
    let object = view.polycube_object;
    let texture = handles.map.get(&CameraFor(object)).map(|h| egui_ctx.add_image(bevy_egui::EguiTextureHandle::Strong(h.clone())));
    let ctx = egui_ctx.ctx_mut()?;

    // The area left by the panels (drawn before this system) is the main view.
    let area = super::main_area(ctx);
    let scale = ctx.pixels_per_point();
    view.main = Some(Rect::from_min_max((area.min.to_vec2() * scale).to_pos2(), (area.max.to_vec2() * scale).to_pos2()));

    // The axes gizmo, on the background layer (it does not take the mouse).
    let size = 200.;
    ctx.layer_painter(LayerId::background()).image(axes, Rect::from_min_size(Pos2::new(area.left(), area.bottom() - size), Vec2::splat(size)), Rect::from_min_max(Pos2::ZERO, Pos2::new(1., 1.)), Color32::WHITE);

    // The polycube window only shows up once there is a polycube.
    if solution.current_solution.polycube.is_none() {
        return Ok(());
    }
    let pos = area.left_top() + Vec2::new(15., 45.);
    bare_window(ctx, "Polycube", pos, Vec2::new(340., 380.), |ui| {
        let Some(texture) = texture else {
            return;
        };
        let [w, h] = ui.available_size().max(Vec2::splat(50.)).into();
        let size = UVec2::new((w * scale).round() as u32, (h * scale).round() as u32).max(UVec2::ONE);
        if view.polycube_size != Some(size) {
            view.polycube_size = Some(size);
        }
        ui.add(egui::Image::new(egui::load::SizedTexture::new(texture, [w, h])));
    });
    Ok(())
}
