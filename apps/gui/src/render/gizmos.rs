//! Shared helpers of the renders: the conversion to view space, the color maps of the faces, and the lines of the
//! loops, the paths and the flow graphs.

use crate::colors::{self, Kolor, Perspective};
use bevy::prelude::*;
use dualcube::prelude::*;
use rustc_hash::FxHashMap as HashMap;

/// The gizmos drawn every frame (the previews of the interactive modes), in front of the surfaces.
#[derive(Default, Reflect, GizmoConfigGroup)]
pub struct PerpetualGizmos {}

/// The loop previewed in the manual editing where it is in front: as the loops (as wide, hidden by the mesh).
#[derive(Default, Reflect, GizmoConfigGroup)]
pub struct PreviewFrontGizmos {}

/// The loop previewed in the manual editing where it is behind: thin and faint, through the mesh (so its back side
/// shows as such).
#[derive(Default, Reflect, GizmoConfigGroup)]
pub struct PreviewBehindGizmos {}

pub fn setup(mut config_store: ResMut<'_, GizmoConfigStore>) {
    let (perp_gizmos, _) = config_store.config_mut::<PerpetualGizmos>();
    perp_gizmos.depth_bias = -1.0;
    let (front, _) = config_store.config_mut::<PreviewFrontGizmos>();
    front.line.width = super::objects::input_mesh::LOOP_WIDTH;
    front.line.joints = GizmoLineJoint::Round(8);
    let (behind, _) = config_store.config_mut::<PreviewBehindGizmos>();
    behind.depth_bias = -1.0;
    behind.line.width = 1.5;
}

pub fn vector3d_to_vec3(v: Vector3D) -> Vec3 {
    Vec3::new(v.x as f32, v.y as f32, v.z as f32)
}

pub fn world_to_view(v: Vector3D, translation: Vector3D, scale: f64) -> Vec3 {
    vector3d_to_vec3(v * scale + translation)
}

pub fn uniform_color_map<M: Tag>(mesh: &mehsh::prelude::Mesh<M>, color: Kolor) -> HashMap<FaceKey<M>, Kolor> {
    mesh.face_ids().into_iter().map(|face_id| (face_id, color)).collect()
}

pub fn segmentation_color_map(layout: &Layout, polycube: &Polycube) -> HashMap<FaceID, Kolor> {
    let mut color_map = HashMap::default();
    for &patch_id in &polycube.structure.face_ids() {
        let (dir, _) = to_principal_direction(polycube.structure.normal(patch_id).normalize());
        let color = colors::from_direction(dir, Perspective::Primal);
        // The layout may be incomplete (e.g., when placing the paths failed).
        let Some(patch) = layout.face_to_patch.get(&patch_id) else {
            continue;
        };
        for &triangle_id in &patch.faces {
            color_map.insert(triangle_id, color);
        }
    }
    color_map
}

// Only the cheapest moves of the flow graphs are drawn (all of them would hide the mesh).
const FLOW_GRAPH_DRAWN_PERCENT: f32 = 20.0;

/// The cheapest moves (`FLOW_GRAPH_DRAWN_PERCENT` of those with a positive weight) as arrows.
pub fn flow_graph_gizmos(edges: &[(EdgeID, EdgeID, f64)], mesh: &mehsh::prelude::Mesh<INPUT>, base_color: Kolor, translation: Vector3D, scale: f64) -> GizmoAsset {
    let mut gizmos = GizmoAsset::new();
    let mut weights = edges.iter().map(|&(_, _, weight)| weight).filter(|&weight| weight > 1e-9).collect::<Vec<_>>();
    weights.sort_by(f64::total_cmp);
    let keep_count = (weights.len() as f32 * FLOW_GRAPH_DRAWN_PERCENT / 100.0).ceil() as usize;
    if keep_count == 0 {
        return gizmos;
    }
    let threshold = weights[keep_count - 1];
    let color = colors::to_bevy(base_color);
    for &(from, to, weight) in edges {
        if weight > 1e-9 && weight <= threshold {
            let at = |edge| world_to_view(mesh.position(edge), translation, scale);
            gizmos.arrow(at(from), at(to), color);
        }
    }
    gizmos
}

/// A polyline through `frames` as screen-space lines (with round joints), lifted by
/// `lift` along their normals so that the surface does not cover them.
pub fn frame_lines(asset: &mut GizmoAsset, frames: &[LoopFrame], closed: bool, lift: f64, color: Color, translation: Vector3D, scale: f64) {
    let at = |f: &LoopFrame| world_to_view(f.position + f.normal * lift, translation, scale);
    let mut points: Vec<Vec3> = frames.iter().map(at).collect();
    if closed && let Some(&first) = points.first() {
        points.push(first);
    }
    if points.len() >= 2 {
        asset.linestrip(points, color);
    }
}

/// The paths as lines (see `Solution::path_bands`): those between patches with different normals (the edges of the
/// polycube), and all paths, lifted by `lift`.
pub fn path_lines(bands: &[PathBand], lift: f64, translation: Vector3D, scale: f64) -> [GizmoAsset; 2] {
    let mut assets = [GizmoAsset::new(), GizmoAsset::new()];
    for band in bands {
        if !band.flat {
            frame_lines(&mut assets[0], &band.frames, false, lift, colors::to_bevy(colors::PATH), translation, scale);
        }
        frame_lines(&mut assets[1], &band.frames, false, lift, colors::to_bevy(colors::PATH), translation, scale);
    }
    assets
}

/// Half the width of the loops (`width`: a fraction of the diagonal of the mesh's bounding box).
pub fn loop_half_width<M: Tag>(mesh: &mehsh::prelude::Mesh<M>, width: f64) -> f64 {
    let (min, max) = mesh.vert_ids().iter().map(|&v| mesh.position(v)).fold((Vector3D::repeat(f64::INFINITY), Vector3D::repeat(f64::NEG_INFINITY)), |(min, max), p| (min.inf(&p), max.sup(&p)));
    0.5 * width * (max - min).norm().max(1e-12)
}
