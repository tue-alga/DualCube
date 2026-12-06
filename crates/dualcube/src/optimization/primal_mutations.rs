//! Hill climbing of the layout (corner positions and paths) for a fixed loop structure and polycube.
//!
//! The mutation, bounded by the patches, not the loop regions (see `Layout::begin_mutation`):
//! - `corner`: move a corner by a geodesic step (`Layout::step_corner`): `DIRECTIONS` directions evenly around it (at a
//!   random offset), all of one length, drawn log-uniformly between a hundredth and a half of its shortest path; the
//!   best is kept.
//!
//! Every step tries `OFFSPRING` mutations of the layout; the best replaces it if it is better, on a compact surface
//! (`Layout::compact`: only its paths inserted into the input, so the surface does not grow over the steps). Better is
//! by the score without the distortion of the polycube map (see `Solution::layout_search_score`): with the loops fixed,
//! a layout change moves the fidelity, which needs no map; the distortion is relayout's (see `relocate_layout`). The
//! result is the layout with the highest score (distortion included) of those the climb went through; never worse than
//! the input.

use crate::optimization::framework::search::breed;
use crate::prelude::*;
use std::sync::OnceLock;
use std::time::Instant;

// Mutations tried per step.
const OFFSPRING: usize = 16;

// Directions tried per corner move.
const DIRECTIONS: usize = 6;

impl Solution {
    /// The layout with its embedding optimized by relayout (`mesher_quad::relocated_layout`: distortion, the polycube
    /// labels and the creases), if it scores higher (by `self.quality`); else this solution. Its paths count as finished
    /// (`Solution::finish_layout` does not straighten them again; `Solution::straighten_layout` does, on request).
    pub fn relocate_layout(&self, monitor: &OptimizationMonitor) -> Result<Self, SolutionError> {
        let started_at = Instant::now();
        let layout = self.layout.as_ref().ok_or(SolutionError::NoPrimal)?;
        let score = self.layout_score();
        let before = score(layout).ok_or(SolutionError::NoPrimal)?;
        let corners = layout.vert_to_corner.len();
        monitor.record(layout_stats(before, corners));
        monitor.note_best(before);
        monitor.start_phase();
        let relocated = match relocated_layout(layout) {
            Ok(relocated) => relocated,
            Err(error) => {
                info!("relocate_layout: {error}");
                return Ok(self.clone());
            }
        };
        let after = score(&relocated);
        info!("relocate_layout: quality {before} -> {after:?} in {:.2?}", started_at.elapsed());
        let Some(after) = after.filter(|&after| after > before) else {
            return Ok(self.clone());
        };
        monitor.record(layout_stats(after, corners));
        let mut relocated = relocated;
        relocated.smoothed = Some(relocated.paths_fingerprint());
        let result = self.with_layout(relocated);
        monitor.offer_best(after, || result.clone());
        Ok(result)
    }

    /// Hill-climb the layout for `steps` steps (see the module docs).
    pub fn optimize_layout(&self, steps: usize, monitor: &OptimizationMonitor) -> Result<Self, SolutionError> {
        let started_at = Instant::now();
        let input_quality = self.score().ok_or(SolutionError::NoPrimal)?;
        let seed = self.layout.clone().ok_or(SolutionError::NoPrimal)?;
        if !seed.is_complete() {
            return Err(SolutionError::NoPrimal);
        }

        let weights = self.quality.weights;
        // (The climb by `score`, the result by `full`, see the module docs.)
        let (score, full) = (self.layout_search_score(), self.layout_score());

        let seed_quality = score(&seed).ok_or(SolutionError::NoPrimal)?;
        let (seed, seed_quality) = reroute_paths(seed, seed_quality, &weights, &score);
        let corners = seed.vert_to_corner.len();
        let mut current_full = full(&seed).ok_or(SolutionError::NoPrimal)?;
        let mut kept = (seed.clone(), current_full);
        let mut current = (Member::new(seed), seed_quality);
        let mut stats = monitor.mutation_stats_map();
        let mut best = seed_quality;
        let mut selection = monitor.take_selection("layout");
        monitor.record(layout_stats(current_full, corners));
        monitor.note_best(input_quality);
        monitor.start_phase();
        monitor.offer_best(current_full, || self.with_layout(kept.0.clone()));
        info!("optimize_layout: start quality={current_full} (search {seed_quality})");

        for step in 0..steps {
            // The prior weight of the mutation: 0 if it is switched off while running.
            let off = monitor.settings().is_some_and(|settings| settings.layout_disabled.contains("corner"));
            let chances = selection.chances(&[("corner", if off { 0. } else { 1. })]);
            monitor.record_chances(&selection.report(&chances));
            let (children, mut tries) = breed(OFFSPRING, &chances, std::slice::from_ref(&current), |parent, _| move_corner(&parent.layout, parent.penalties(&weights), &score), &mut stats, monitor);
            let mut children = children.into_iter().map(|((candidate, quality), origin)| Child { candidate, quality, origin }).collect_vec();
            tally(&mut stats, &mut tries, &children, best);
            selection.record(tries);
            // The best child replaces the layout if it is better, compact (see `Layout::compact`; scored again, as its
            // paths may run straighter).
            if let Some(index) = children.iter().position_max_by(|a, b| a.quality.total_cmp(&b.quality)) {
                let Child { candidate: mut child, quality, .. } = children.swap_remove(index);
                let compact = quality > current.1 + 1e-12 && child.compact().is_ok();
                if let Some(quality) = compact.then(|| score(&child)).flatten().filter(|&quality| quality > current.1 + 1e-12) {
                    current_full = full(&child).unwrap_or(f64::NEG_INFINITY);
                    if current_full > kept.1 {
                        kept = (child.clone(), current_full);
                        monitor.offer_best(current_full, || self.with_layout(kept.0.clone()));
                    }
                    drop_later(std::mem::replace(&mut current, (Member::new(child), quality)));
                } else {
                    drop_later(child);
                }
            }
            drop_later(children);

            monitor.record_mutations(&stats);
            monitor.record(layout_stats(current_full, corners));
            best = best.max(current.1);
            info!("optimize_layout: step {} best={} (search {best}) ({:.2?})", step + 1, kept.1, started_at.elapsed());
            if monitor.stopping() {
                break;
            }
        }

        monitor.put_selection("layout", selection);
        drop_later(current);
        let mut result = self.with_layout(kept.0);
        if result.resize_polycube(false).is_err() {
            warn!("optimize_layout: resizing the polycube failed");
        }
        let output_quality = result.score();
        info!("optimize_layout: quality {input_quality} -> {output_quality:?} in {:.2?}; mutations (generated, evaluated, better than parent, new best): {stats:?}", started_at.elapsed());
        match output_quality {
            Some(quality) if quality >= input_quality => Ok(result),
            _ => Ok(self.clone()),
        }
    }

    /// Finish the layout: straighten all its paths (`Layout::straighten_paths`). The layout is unchanged if they
    /// cannot be straightened.
    pub fn finish_layout(&mut self) -> Result<(), SolutionError> {
        let layout = self.layout.as_mut().ok_or(SolutionError::NoPrimal)?;
        if !layout.is_smoothed() {
            layout.straighten_paths()?;
            layout.smoothed = Some(layout.paths_fingerprint());
        }
        Ok(())
    }

    /// Straighten the paths of the layout on request: also paths that count as finished (relocated by relayout, see
    /// `relocate_layout`), unlike `finish_layout`. On failure the layout stays as it was.
    pub fn straighten_layout(&mut self) -> Result<(), SolutionError> {
        let layout = self.layout.as_mut().ok_or(SolutionError::NoPrimal)?;
        let mark = layout.smoothed.take();
        self.finish_layout().inspect_err(|_| {
            if let Some(layout) = self.layout.as_mut() {
                layout.smoothed = mark;
            }
        })
    }

    // The quality of this solution with a given layout (see `QualityReport::compute`).
    pub(crate) fn layout_score(&self) -> impl Fn(&Layout) -> Option<f64> + Sync + use<> {
        let (loops, features, quality) = (self.loops.len(), self.unseparated_features(), self.quality);
        move |layout: &Layout| QualityReport::compute(loops, features, layout, QualityTerms::needed(&quality.weights)).score(&quality.weights)
    }

    // `layout_score` without the distortion of the polycube map: what the climb of the layout goes by (see the module
    // docs).
    pub(crate) fn layout_search_score(&self) -> impl Fn(&Layout) -> Option<f64> + Sync + use<> {
        let (loops, features) = (self.loops.len(), self.unseparated_features());
        let weights = QualityWeights { distortion: 0., ..self.quality.weights };
        move |layout: &Layout| QualityReport::compute(loops, features, layout, QualityTerms::needed(&weights)).score(&weights)
    }

    fn with_layout(&self, layout: Layout) -> Self {
        let mut solution = self.clone();
        solution.layout = Some(layout);
        solution
    }
}

// Reroute every path of a layout once (worst first), kept where it improves the score: paths placed early in the
// embedding are often far from where the score wants them. Returns the layout and its score.
fn reroute_paths(mut layout: Layout, mut quality: f64, weights: &QualityWeights, score: LayoutScore<'_>) -> (Layout, f64) {
    let started_at = Instant::now();
    let penalties = element_penalties(&layout, weights);
    let edges = layout.polycube_edges().into_iter().map(|edge| (edge, penalties.paths.get(&edge).copied().unwrap_or(0.))).sorted_by(|(_, a), (_, b)| b.total_cmp(a)).collect_vec();
    let mut replaced = 0;
    for (edge, _) in edges {
        let mut child = layout.clone();
        child.begin_mutation();
        let placed = child.reroute_path(edge).is_ok();
        child.end_mutation();
        if placed
            && child.is_complete()
            && child.compact().is_ok()
            && let Some(child_quality) = score(&child)
            && child_quality > quality
        {
            (layout, quality) = (child, child_quality);
            replaced += 1;
        }
    }
    info!("optimize_layout: {replaced} paths computed again (quality {quality}) in {:.2?}", started_at.elapsed());
    (layout, quality)
}

// The corner mutation: a corner (picked by penalty) moved by its best geodesic step (see the module docs), with the
// score of the result; `None` if no step completes the layout.
fn move_corner(parent: &Layout, penalties: &ElementPenalties, score: LayoutScore<'_>) -> Option<(Layout, f64)> {
    let mut child = parent.clone();
    child.begin_mutation();
    let corner = pick_weighted(parent.vert_to_corner.left_values().map(|&corner| (corner, penalties.corners.get(&corner).copied().unwrap_or(0.))))?;
    let structure = &parent.polycube_ref.structure;
    let shortest = structure.edges(corner).filter_map(|edge| parent.path_length(edge)).fold(f64::INFINITY, f64::min);
    if !shortest.is_finite() {
        return None;
    }
    let length = shortest / 2. * 0.01f64.powf(rand::random::<f64>());
    let offset = rand::random::<f64>();
    let blocked = child.step_blocked(corner);
    (0..DIRECTIONS)
        .filter_map(|k| {
            let turn = 1. - (k as f64 + offset) / DIRECTIONS as f64;
            let mut moved = child.clone();
            moved.step_corner_blocked(corner, turn, length, &blocked).ok()?;
            moved.end_mutation();
            moved.is_complete().then_some(())?;
            let quality = score(&moved)?;
            Some((moved, quality))
        })
        .max_by(|a, b| a.1.total_cmp(&b.1))
}

// A layout with the penalties per corner and path, computed when it is first mutated.
struct Member {
    layout: Layout,
    penalties: OnceLock<ElementPenalties>,
}

impl Member {
    fn new(layout: Layout) -> Self {
        Self { layout, penalties: OnceLock::new() }
    }

    fn penalties(&self, weights: &QualityWeights) -> &ElementPenalties {
        self.penalties.get_or_init(|| element_penalties(&self.layout, weights))
    }
}

// The statistics of a layout generation (numbered and timed by `OptimizationMonitor::record`).
fn layout_stats(quality: f64, corners: usize) -> GenerationStats {
    GenerationStats { current: quality, loops: corners, layout: true, ..Default::default() }
}
