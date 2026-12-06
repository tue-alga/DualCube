//! The loops of the skeleton method as the first loop structure.

use crate::prelude::*;

impl Solution {
    /// Initialize the loop structure from the skeleton of the surface (any genus): its loops (see
    /// `adopt_skeleton_loops`). Returns whether they embed.
    pub fn initialize_from_skeleton(&mut self) -> bool {
        let mesh = self.mesh_ref.clone();
        let skeleton = match skeleton::skeletonize::run(&mesh) {
            Ok(skeleton) => skeleton,
            Err(error) => {
                warn!("initialize: no skeleton: {error}");
                return false;
            }
        };
        let mut progress = skeleton::pipeline::Progress::from_skeleton(skeleton);
        if let Err(failure) = progress.run_through(&mesh, skeleton::pipeline::Stage::LoopDrawing) {
            warn!("initialize: the skeleton method failed: {failure}");
            return false;
        }
        self.adopt_skeleton_loops(&mut progress)
    }

    /// Install the drawn skeleton loops. Returns whether they embed; if they do not, they stay installed.
    pub fn adopt_skeleton_loops(&mut self, progress: &mut skeleton::pipeline::Progress) -> bool {
        let Some(loops) = progress.loops.clone() else {
            return false;
        };
        self.replace_loops(loops);
        // (The dual structure of the drawing, if it is on this mesh: built once, see `reconstruct_near`.)
        if let Some(dual) = progress.drawing.as_ref().and_then(|drawing| drawing.dual.clone()).filter(|dual| std::sync::Arc::ptr_eq(&dual.mesh_ref, &self.mesh_ref)) {
            self.dual = Ok(dual);
        }
        self.reconstruct_solution(false).is_ok()
    }
}
