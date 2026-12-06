//! Jobs for manual loop edits (adding and removing dual loops).

use super::{Job, JobResult};
use crate::resources::Configuration;
use dualcube::prelude::*;

impl Job {
    /// Add a loop along a path (into the given gaps, for valid loops; see `Solution::add_path`). The loop is only added if
    /// the result is a valid loop structure, unless `force` is set (e.g., to construct an initial loop structure by hand).
    pub fn add_loop(solution: Solution, edges: Vec<EdgeID>, direction: Direction, gaps: Option<Vec<(usize, usize)>>, force: bool, configuration: Configuration) -> Self {
        Self::new("adding loop", move || {
            let mut candidate = solution.clone();
            if candidate.add_path(&edges, direction, gaps.clone()).is_none() {
                warn!("Loop not added: it would touch another loop.");
                return None;
            }
            if let Err(err) = Dual::from(candidate.mesh_ref.clone(), &candidate.loops) {
                if !force {
                    warn!("Loop not added: the loop structure would not be valid ({err}). Hold Shift to add it anyway.");
                    return None;
                }
                warn!("Adding loop although the loop structure is not valid (forced): {err}");
            }
            Some(JobResult::LoopsChanged { solution: candidate, configuration: configuration.clone() })
        })
    }

    /// Remove a loop. The loop is only removed if the result is a valid loop structure, unless `force` is set.
    pub fn remove_loop(solution: Solution, loop_id: LoopID, force: bool, configuration: Configuration) -> Self {
        Self::new("removing loop", move || {
            let mut candidate = solution.clone();
            candidate.del_loop(loop_id);
            if let Err(err) = Dual::from(candidate.mesh_ref.clone(), &candidate.loops) {
                if !force {
                    warn!("Loop not removed: the loop structure would not be valid ({err}). Hold Shift to remove it anyway.");
                    return None;
                }
                warn!("Removing loop although the loop structure is not valid (forced): {err}");
            }
            Some(JobResult::LoopsChanged { solution: candidate, configuration: configuration.clone() })
        })
    }
}
