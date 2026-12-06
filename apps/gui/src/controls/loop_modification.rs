//! Adding loops through anchors (click: anchor, enter: add the previewed loop) and removing them (delete).

use super::{Controls, LoopPreviewKey, draw_edgepair_arrow, draw_loop_preview};
use crate::colors::{self, Perspective};
use crate::jobs::Job;
use bevy::prelude::*;
use dualcube::prelude::*;

pub(super) fn update(controls: &mut Controls<'_, '_>, position: Vector3D, nearest_face: FaceID) {
    let Controls { mouse, keyboard, input, solution, cache, gizmos, preview, configuration, jobs, .. } = controls;

    // The edge pair opposite to the nearest vertex of the hovered face: the anchor under the mouse.
    let nearest_vert = input.mesh.vertices(nearest_face).min_by_key(|&v| OrderedFloat(position.metric_distance(&input.mesh.position(v)))).unwrap();
    let edgepair = input.mesh.edges_in_face_with_vert(nearest_face, nearest_vert).unwrap();

    solution.current_solution.prepare_flow();

    let direction = configuration.direction;
    if cache.locked_loop_direction.is_some_and(|locked| locked != direction) {
        cache.reset_loop();
    }
    let preview_color = colors::from_direction(direction, Perspective::Dual);
    let anchor_color = colors::to_bevy(preview_color);

    for &anchor in configuration.loop_anchors.iter().chain([&edgepair]) {
        draw_edgepair_arrow(gizmos, input, anchor, anchor_color);
    }

    let preview_key = LoopPreviewKey { direction, hover: edgepair, anchors: configuration.loop_anchors.clone() };
    if cache.loop_preview_key.as_ref() != Some(&preview_key) {
        let solution = &solution.current_solution;
        cache.loop_preview_gaps = None;
        // Valid loops: the cheapest loop through the hovered edge that is valid by construction (only for a single
        // anchor, and if the current loops form a valid loop structure).
        if configuration.loop_anchors.is_empty() && solution.dual.is_ok() {
            cache.loop_preview = solution.valid_loops_through(direction, edgepair[0], 6, &Default::default()).into_iter().next().map(|((edges, _, gaps), _)| {
                cache.loop_preview_positions = solution.loop_positions_preview(&edges, direction);
                cache.loop_preview_gaps = Some(gaps);
                edges
            });
        } else {
            let mut anchors = configuration.loop_anchors.clone();
            anchors.push(edgepair);
            cache.loop_preview = solution.find_anchored_loop(&anchors, direction).map(|(edges, _)| {
                cache.loop_preview_positions = solution.loop_positions_preview(&edges, direction);
                edges
            });
        }
        cache.loop_preview_key = Some(preview_key);
    }

    if cache.loop_preview.is_some() {
        draw_loop_preview(preview, input, &cache.loop_preview_positions, preview_color);
    }

    if keyboard.just_pressed(KeyCode::Escape) {
        configuration.loop_anchors.clear();
        cache.reset_loop();
    }

    if mouse.just_pressed(MouseButton::Left) {
        configuration.loop_anchors.push(edgepair);
        cache.locked_loop_direction = Some(direction);
        cache.reset_preview();
        debug!("loop anchors now: {:?}", configuration.loop_anchors);
    }

    if keyboard.just_pressed(KeyCode::Enter)
        && let Some(edges) = cache.loop_preview.clone()
    {
        configuration.loop_anchors.clear();
        cache.reset_loop();
        jobs.write(Job::add_loop(solution.current_solution.clone(), edges, direction, cache.loop_preview_gaps.take(), keyboard.pressed(KeyCode::ShiftLeft), configuration.clone()));
    }

    if keyboard.just_pressed(KeyCode::Delete) {
        let reversed = [edgepair[1], edgepair[0]];
        if let Some(loop_id) = solution.current_solution.loops.keys().find(|&loop_id| {
            let pairs = solution.current_solution.loop_pairs(loop_id);
            pairs.contains(&edgepair) || pairs.contains(&reversed)
        }) {
            jobs.write(Job::remove_loop(solution.current_solution.clone(), loop_id, keyboard.pressed(KeyCode::ShiftLeft), configuration.clone()));
        }
    }
}
