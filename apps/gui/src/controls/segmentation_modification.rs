//! Moving the corners of the segmentation: alt+click selects the nearest corner, click moves it, escape deselects.

use super::{Controls, GranulatedLookup};
use crate::colors;
use crate::jobs::Job;
use crate::render::gizmos::{PerpetualGizmos, vector3d_to_vec3};
use crate::render::store::MeshProperties;
use bevy::prelude::*;
use dualcube::prelude::*;

pub(super) fn update(controls: &mut Controls<'_, '_>, position: Vector3D) {
    let Controls { mouse, keyboard, input, solution, cache, gizmos, jobs, .. } = controls;
    let Some(layout) = &solution.current_solution.layout else {
        return;
    };
    // (On the layout's surface as an ordinary mesh, with the same keys.)
    let mesh = &layout.granulated_mesh.to_mesh();
    let key = (mesh.nr_verts(), mesh.nr_faces(), layout.alignment.unwrap_or(f64::NAN).to_bits());
    let granulated = match &mut cache.granulated_lookup {
        Some(cached) if cached.layout == key => cached,
        slot => slot.insert(GranulatedLookup { layout: key, lookup: mesh.kdtree() }),
    };
    let nearest_vert = granulated.lookup.nearest(&position.into()).1;
    let properties = &input.properties;

    // The corner nearest to the mouse, which alt+click selects.
    let hovered_corner = if solution.selected_corner.is_none() {
        let (&polycube_corner, &corner) = layout.vert_to_corner.iter().min_by_key(|&(_, &corner)| OrderedFloat(mesh.position(corner).metric_distance(&mesh.position(nearest_vert)))).unwrap();
        mark(gizmos, properties, mesh, corner, 0.2, colors::DARK_GRAY);
        Some(polycube_corner)
    } else {
        None
    };

    // The selected corner, and an arrow to where it would be moved.
    if let Some(selected) = solution.selected_corner {
        let corner = *layout.vert_to_corner.get_by_left(&selected).unwrap();
        let (from, from_normal) = mark(gizmos, properties, mesh, corner, 0.1, colors::BLACK);
        let (to, to_normal) = mark(gizmos, properties, mesh, nearest_vert, 0.1, colors::BLACK);
        gizmos.arrow(from + 0.2 * from_normal, to + 0.1 * to_normal, colors::to_bevy(colors::BLACK));
    }

    if keyboard.pressed(KeyCode::Escape) {
        solution.selected_corner = None;
    } else if mouse.pressed(MouseButton::Left) {
        if keyboard.pressed(KeyCode::AltLeft) {
            if hovered_corner.is_some() {
                solution.selected_corner = hovered_corner;
            }
        } else if let Some(corner) = solution.selected_corner {
            jobs.write(Job::move_corner(solution.current_solution.clone(), corner, nearest_vert));
            solution.selected_corner = None;
        }
    }
}

/// Marks a vertex of the granulated mesh with its normal and a circle of the given radius; returns its position and
/// normal in the view.
fn mark(gizmos: &mut Gizmos<'_, '_, PerpetualGizmos>, properties: &MeshProperties, mesh: &mehsh::prelude::Mesh<INPUT>, vert: VertID, radius: f32, color: colors::Kolor) -> (Vec3, Vec3) {
    let position = properties.to_view(mesh.position(vert));
    let normal = vector3d_to_vec3(mesh.normal(vert));
    let color = colors::to_bevy(color);
    gizmos.line(position, position + normal, color);
    gizmos.circle(Isometry3d::new(position, Quat::from_rotation_arc(Vec3::Z, normal.normalize())), radius, color);
    (position, normal)
}
