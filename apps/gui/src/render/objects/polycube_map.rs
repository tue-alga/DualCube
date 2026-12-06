//! Render object for the polycube-map (the input mesh mapped onto the polycube).

use super::super::gizmos::{frame_lines, loop_half_width, path_lines, segmentation_color_map, uniform_color_map};
use super::super::store::{RenderAsset, RenderObject};
use super::input_mesh::{FLAT_PATH_WIDTH, LOOP_LIFT, PATH_LIFT, PATH_WIDTH, loop_width};
use crate::colors::{self, Perspective};
use crate::resources::Configuration;
use bevy::prelude::*;
use dualcube::prelude::*;

/// The render of the polycube map: the mapped mesh (black, and gray and colored shaded as the input mesh), the mapped
/// triangles, and the paths (flat and non-flat) and loops on it.
pub(crate) fn build(solution: &Solution, configuration: &Configuration) -> Option<RenderObject> {
    let (layout, polycube) = (solution.layout.as_ref()?, solution.polycube.as_ref()?);
    let resized = layout.resized_polycube();
    let map = layout.intrinsic_polycube_map(&resized)?;
    let mesh = &layout.mesh_on_polycube(&map)?;
    let (scale, translation) = mesh.scale_translation();
    let half = loop_half_width(mesh, configuration.loop_width);
    // The lines and the meshes (independent) in parallel.
    let lines = || {
        // The paths as lines (as on the model), lifted off the polycube.
        let paths = path_lines(&solution.path_bands_on(mesh, half), PATH_LIFT * half, translation, scale);
        // The loops carried over onto the polycube, lifted higher than the paths (as on the model).
        let mut loops = DIRECTIONS.map(|_| GizmoAsset::new());
        for (loop_id, frames) in solution.loop_bands_on(mesh, half) {
            let direction = solution.loops[loop_id].direction;
            let color = colors::from_direction(direction, Perspective::Dual);
            frame_lines(&mut loops[direction as usize], &frames, true, LOOP_LIFT * half, colors::to_bevy(color), translation, scale);
        }
        (paths, loops)
    };
    // The polycube-mapped triangle mesh is the granulated mesh with other positions: shaded with its normals.
    let meshes = || {
        let colored = mehsh::integrations::bevy::to_bevy_mapped(mesh, &layout.granulated_mesh.to_mesh(), [&uniform_color_map(mesh, colors::charcoal()), &uniform_color_map(mesh, colors::LIGHT_GRAY), &segmentation_color_map(layout, polycube)]);
        (colored, mehsh::integrations::bevy::gizmos(mesh, colors::GRAY))
    };
    let (([paths, flat_paths], [x_loops, y_loops, z_loops]), ([black, gray, colored], triangles)) = pool().join(lines, meshes);

    let mut object = RenderObject::default();
    object.add("black", RenderAsset::mesh(black)).add("gray", RenderAsset::mesh(gray)).add("colored", RenderAsset::mesh(colored));
    object.gizmo(triangles, 2., "triangles").gizmo(paths, PATH_WIDTH, "paths").gizmo(flat_paths, FLAT_PATH_WIDTH, "flat paths").gizmo(x_loops, loop_width(), "x-loops").gizmo(y_loops, loop_width(), "y-loops").gizmo(z_loops, loop_width(), "z-loops");
    Some(object)
}
