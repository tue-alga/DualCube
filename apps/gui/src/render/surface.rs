//! The materials of the surfaces: shaded in their vertex colors (unlit or toon, see `surface.wesl`), sliced
//! open (see `slicer`), and, while opaque, offset in depth so the lines on them stay visible.
//!
//! The offset is slope-scaled (as `glPolygonOffset`): the surfaces are pushed back in depth by a few pixels' worth of
//! their depth slope, so a line on a surface wins where the surface is seen at a grazing angle (where a wide line would
//! sink into it), while the lines themselves need no depth bias: a line behind a (thin) part of the mesh stays hidden
//! at any zoom.
//!
//! Both sides of the surfaces are drawn (the back sides shaded as the front sides), so the inside shows where they are
//! sliced open.

use bevy::mesh::MeshVertexBufferLayoutRef;
use bevy::pbr::{ExtendedMaterial, MaterialExtension, MaterialExtensionKey, MaterialExtensionPipeline};
use bevy::prelude::*;
use bevy::render::render_resource::{AsBindGroup, RenderPipelineDescriptor, ShaderType, SpecializedMeshPipelineError};
use bevy::shader::ShaderRef;
use bevy_toon::ToonMaterial;

const SHADER: &str = "embedded://gui/render/surface.wesl";

/// The offset, in multiples of the largest depth slope of a triangle per pixel: about the half-width (in pixels) of
/// the widest lines (the loops), with a margin. Negative: away from the camera.
const SLOPE_SCALE: f32 = -3.;
/// The constant offset, in units of the depth precision (for the surfaces seen face-on).
const CONSTANT: i32 = -1000;

/// How a surface is shaded (see `surface.wesl`).
#[derive(Clone, Copy, Debug)]
pub enum Shading {
    /// In its colors.
    Unlit = 0,
    /// Lit from the camera, in bands.
    Toon = 1,
    /// The part sliced away, as a faint ghost (only that part is drawn).
    Ghost = 3,
}

/// The parameters of a surface material (see `surface.wesl`).
#[derive(Clone, Copy, Debug, Default, Reflect, ShaderType)]
pub struct SurfaceParams {
    /// The box kept by the slice, in the world (see `slicer::Slice::kept_in_world`); the rest is cut away.
    pub keep_min: Vec4,
    pub keep_max: Vec4,
    pub shading: u32,
}

impl SurfaceParams {
    pub fn new(shading: Shading, keep: (Vec3, Vec3)) -> Self {
        let mut params = Self { shading: shading as u32, ..default() };
        params.set_keep(keep);
        params
    }

    /// Follows the slice.
    pub fn set_keep(&mut self, (min, max): (Vec3, Vec3)) {
        self.keep_min = min.extend(0.);
        self.keep_max = max.extend(0.);
    }
}

/// An opaque surface (see the module).
#[derive(Asset, AsBindGroup, Reflect, Debug, Clone, Default)]
pub struct Surface {
    #[uniform(100)]
    pub params: SurfaceParams,
}

impl MaterialExtension for Surface {
    fn fragment_shader() -> ShaderRef {
        SHADER.into()
    }

    fn specialize(_pipeline: &MaterialExtensionPipeline, descriptor: &mut RenderPipelineDescriptor, _layout: &MeshVertexBufferLayoutRef, _key: MaterialExtensionKey<Self>) -> Result<(), SpecializedMeshPipelineError> {
        descriptor.primitive.cull_mode = None;
        if let Some(depth_stencil) = descriptor.depth_stencil.as_mut() {
            depth_stencil.bias.constant = CONSTANT;
            depth_stencil.bias.slope_scale = SLOPE_SCALE;
        }
        Ok(())
    }
}

/// A translucent surface (blended, in the alpha of its colors; not offset), sliced as the opaque ones; also the ghost
/// of the part sliced away (see `Shading::Ghost`).
#[derive(Asset, AsBindGroup, Reflect, Debug, Clone, Default)]
pub struct TranslucentSurface {
    #[uniform(100)]
    pub params: SurfaceParams,
}

impl MaterialExtension for TranslucentSurface {
    fn fragment_shader() -> ShaderRef {
        SHADER.into()
    }

    fn alpha_mode() -> Option<AlphaMode> {
        Some(AlphaMode::Blend)
    }

    fn specialize(_pipeline: &MaterialExtensionPipeline, descriptor: &mut RenderPipelineDescriptor, _layout: &MeshVertexBufferLayoutRef, _key: MaterialExtensionKey<Self>) -> Result<(), SpecializedMeshPipelineError> {
        descriptor.primitive.cull_mode = None;
        Ok(())
    }
}

/// The material of the opaque surfaces.
pub type SurfaceMaterial = ExtendedMaterial<ToonMaterial, Surface>;
/// The material of the translucent surfaces.
pub type TranslucentMaterial = ExtendedMaterial<ToonMaterial, TranslucentSurface>;

pub struct SurfacePlugin;

impl Plugin for SurfacePlugin {
    fn build(&self, app: &mut App) {
        bevy::asset::embedded_asset!(app, "surface.wesl");
        app.add_plugins((MaterialPlugin::<SurfaceMaterial>::default(), MaterialPlugin::<TranslucentMaterial>::default()));
    }
}
