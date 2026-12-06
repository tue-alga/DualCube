//! The contraction window: a slider over the stages of the mesh contraction (before the first iteration up to the
//! result), shown in the deflated layer. Only shown while that layer is visible.

use super::theme::{text, text_color2};
use super::widgets::{floating_window, label};
use crate::render::Objects;
use crate::render::objects::skeleton::SkeletonLayer;
use crate::render::store::RenderObjectSettingStore;
use crate::resources::SkeletonResource;
use bevy::prelude::*;
use bevy_egui::egui::{self, Vec2};

pub fn show(mut egui_ctx: bevy_egui::EguiContexts<'_, '_>, mut skeleton: ResMut<'_, SkeletonResource>, render_settings: Res<'_, RenderObjectSettingStore>) -> Result<(), BevyError> {
    let visible = render_settings.objects.get(&Objects::InputMesh).and_then(|object| object.visible.get(SkeletonLayer::Deflated.label())).is_some_and(|&visible| visible);
    if !visible || skeleton.contracted_mesh().is_none() {
        return Ok(());
    }
    let Some(stages) = skeleton.contraction_stages.clone() else {
        return Ok(());
    };
    let last = stages.len().saturating_sub(1);
    let mut stage = skeleton.contraction_stage.unwrap_or(last).min(last);
    let status = match stage {
        0 => "input".to_owned(),
        s if s == last => format!("result ({last} iterations)"),
        s => format!("after iteration {s}"),
    };

    let ctx = egui_ctx.ctx_mut()?;
    // At first at the bottom left of the main view (movable).
    let pos = super::main_area(ctx).left_bottom() + Vec2::new(15., -90.);
    floating_window(ctx, "Contraction", pos, Vec2::new(320., 0.), |ui| label(ui, &status, text_color2()), |ui| {
        ui.add(egui::Slider::new(&mut stage, 0..=last).text(text("iteration")));
    });

    // Only write on change, so the deflated layer is not rebuilt every frame.
    let chosen = (stage != last).then_some(stage);
    if skeleton.contraction_stage != chosen {
        skeleton.contraction_stage = chosen;
    }
    Ok(())
}