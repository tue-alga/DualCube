//! The loop mutations of the annealing and the evolution (`Solution::mutate`). Every changed structure is checked
//! (rebuilt) before it is kept; added loops follow cycles of the loop regions that are valid by construction:
//! - `add (0 to 1)`: a loop through a badly aligned triangle or a point of interest, along random cycles through its
//!   region (`LoopSampler::sample_new_loops`);
//! - `add feature`: capture a protrusion, or loops of two or three axes through a badly aligned region;
//! - `replace (1 to 1)`: a loop (by penalty) by one along a sampled fixing cycle of its removal
//!   (`LoopSampler::sample_new_loops`);
//! - `merge (2 to 1)`: two neighboring loops of one axis (by penalty) by one, likewise;
//! - `remove (1 to 0)`: remove a loop whose removal keeps the structure valid (`Dual::check_removal`);
//! - `remove (2 to 0)` to `remove (5 to 0)`: remove that many bad loops (tangling or coiling, see `bad_loops`) that
//!   touch each other (bound a common region): from a bad loop, the worst of the loops touching those taken (bad ones
//!   first), if the structure stays valid;
//! - `replace (3 to 1)`: three close neighboring loops of one axis (picked by how little lies between them) by one loop,
//!   as `merge (2 to 1)`;
//! - `replace (3 to 2)`: likewise by two loops, along sampled fixing cycles of the removal of the first two and of the
//!   last two; only the result must be valid (not the structure with only one of them added);
//! - `union (2 to 3)` and `intersection (2 to 3)`: as Polycuber's union and intersection of two loops of one axis
//!   that bound a common region: a third loop around both, in their zone (`add_outline_loop`). Side by side (one common
//!   region `R`): from `R` around the first loop and back into `R`, then around the second (union only). Stacked (two
//!   common regions `R1`, `R2`): from `R1` along one arc of the first loop to `R2`, then along one arc of the second
//!   back. Every route is found by `LoopSampler::find_crossing_loop_through`: crossing exactly the loops that the
//!   loops it follows cross, in their order. Of the valid ones, the union is the longest, the intersection the
//!   shortest;
//! - `union (2 to 1)` and `intersection (2 to 1)`: likewise, and the two loops removed (only the result must be valid);
//! - `split (1 to 2)`: where a loop runs close to itself (a pinch, see `Solution::pinches`), cut it open on both close
//!   passes and reconnect its two arcs into two loops, each following one arc (crossing the loops it crosses, in
//!   order). Preferably at a crossing pinch, two close crossings with one loop `c`: cut around both crossings, one new
//!   loop closes along `c` on one side of it, the other on its other side (`Solution::split_across`), crossing exactly
//!   what `c` crosses there. Else over free bridges between the passes, crossing whatever loops of other axes lie
//!   between them (`LoopSampler::find_bridged_loop`), cutting out whole segments around where they stay close (else
//!   just around their closest points). The inverse of the side-by-side `union (2 to 1)`;
//! - `join (2 to 1)`: two loops of one axis that run close together (on the same side of the surface) by one (a join,
//!   see `Solution::joins`): where they run the same way at two places, the new loop switches from one to the other
//!   at both (keeping one's part between them and the other's part beyond them, and dropping the rest); where they run
//!   the other way, the stretch is dropped from both and the rests reconnected. Over short bridges
//!   (`Solution::join_at`). The inverse of `split (1 to 2)`. After both, loops left with fewer than 4 crossings (e.g.,
//!   small loops that only served a part of a replaced loop) are removed;
//! - `shortcut (1 to 1)`: where a loop runs close to itself (a pinch), keep one of the two loops a split there would
//!   give (one arc, closed over the bridge or along the loop crossed there) and drop the other arc (e.g., a loop that
//!   runs down a leg and back up is capped higher up); the longer arc first;
//! - `reconnect`: the general form of the four above (see `reconnect`): cut out the pieces where one or two loops run
//!   close together (at one or two places) and close the open paths left into loops in another way, each end to a
//!   start, any path possibly dropped;
//! - `flatten (2 to 1)`: two loops of one axis that run side by side the same way (a contact, see
//!   `Solution::contacts`; picked by its length, not tabu) by one loop along a sampled fixing cycle of their removal, as
//!   `merge (2 to 1)` (no reconnection of such loops keeps one loop with its orientation);
//! - `add random` and `remove random` (`Mutations::Random`), as in the paper: up to `MAX_ADDED` loops per axis at random
//!   places, along random cycles that visit few regions (`LoopSampler::sample_fewest_regions_loop`), or a random loop
//!   removed.
//!
//! What fails on a loop structure is tabu for the later mutations of it (`Tabu`): cycles along which no valid loop was
//! found or whose loop made the structure invalid, and loops that could not be replaced.

use crate::prelude::*;
use crate::preprocessing::features::FeatureIndex;

pub mod reconnect;
use rand::seq::{IndexedRandom, SliceRandom};
use std::sync::Arc;

/// The loop mutations, by their names in the statistics.
pub const LOOP_MUTATIONS: [&str; 22] = ["add (0 to 1)", "add feature", "replace (1 to 1)", "merge (2 to 1)", "remove (1 to 0)", "add random", "remove random", "remove (2 to 0)", "remove (3 to 0)", "remove (4 to 0)", "remove (5 to 0)", "replace (3 to 1)", "replace (3 to 2)", "union (2 to 3)", "intersection (2 to 3)", "union (2 to 1)", "intersection (2 to 1)", "split (1 to 2)", "join (2 to 1)", "shortcut (1 to 1)", "reconnect", "flatten (2 to 1)"];

// The prior weight of every loop mutation (of `LOOP_MUTATIONS`; `Mutations::Targeted` adapts them to their success by
// `MutationSelection`).
const fn loop_prior(mutations: Mutations) -> [f64; 22] {
    match mutations {
        Mutations::Targeted => [0.3, 0.1, 0.35, 0.1, 0.15, 0., 0., 0.05, 0.04, 0.03, 0.02, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05],
        Mutations::Random => [0., 0., 0., 0., 0., 0.5, 0.5, 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.],
    }
}

// The sets of bad loops that `remove (2 to 0)` to `remove (5 to 0)` try, and the pairs of cycles `replace (3 to 2)`
// tries.
const BAD_SETS: usize = 6;
const PAIR_TRIES: usize = 12;
// The routes of a union or intersection loop that are searched.
const OUTLINE_ROUTES: usize = 24;
// A pinch of a loop (`Solution::pinches`): where it runs close to itself, with the shorter arc between the two passes
// at least this many times as long as their distance. `split (1 to 2)` tries this many pinches.
const PINCH: f64 = 3.;
// The two passes of a pinch lie on the same side of the surface: their normals (of the input faces at their closest
// points) make an angle less than this (else the loop runs around a thin part, e.g. down both sides of a chair leg;
// at a junction of two parts they may lie on both, at about a right angle).
const PINCH_FACING: f64 = 120f64.to_radians();
// A split cuts along the whole stretch where the two passes stay within this many times the pinch distance of each
// other (else just around their closest points).
const PINCH_REACH: f64 = 1.5;
const SPLIT_TRIES: usize = 4;
// A split that leaves a region with more than 6 sides tries one more loop, of this many sampled per axis.
const SPLIT_EXTRA_SAMPLES: usize = 4;
// Two loops share a stretch (a join, `Solution::joins`) where they run within this fraction of the bounding box
// diagonal of each other, along at least `JOIN_MIN` of it (up to `JOIN_SLACK` points in a row may lie farther).
// `join (2 to 1)` tries this many joins.
const JOIN_CLOSE: f64 = 0.03;
const JOIN_MIN: f64 = 0.05;
const JOIN_SLACK: usize = 3;
const JOIN_TRIES: usize = 3;
// After a split or join, loops left with fewer than 4 crossings are removed, up to this many times.
const SPARSE_ROUNDS: usize = 2;
// Crossing pinches (cut around a loop crossed twice, see `Solution::split_across`) give valid splits far more often.
const ACROSS_BONUS: f64 = 4.;
// The points per pass between which the distance of a pinch is measured.
const PINCH_SAMPLES: usize = 40;

// The most loops per axis that `add random` adds (delta max of the paper).
const MAX_ADDED: usize = 2;

// The cycles `add (0 to 1)`, `replace (1 to 1)` and `merge (2 to 1)` sample (see `LoopSampler::sample_new_loops`).
const CYCLE_SAMPLES: usize = 6;

// Probability that a targeted loop starts at a point of interest (else at a badly aligned triangle).
const INTEREST: f64 = 0.3;
// Feature regions (`Solution::feature_regions`) consist of triangles more than this angle off their label; loops
// through one start from up to this many faces nearest to its middle.
const FEATURE_ANGLE: f64 = 45f64.to_radians();
const FEATURE_ANCHORS: usize = 8;

/// Data shared by all mutations of one run.
pub(crate) struct MutationContext {
    /// Points of interest: faces weighted by smoothed absolute Gaussian curvature.
    interest: Vec<(FaceID, f64)>,
    features: Arc<FeatureIndex>,
}

impl MutationContext {
    pub(crate) fn new(solution: &Solution) -> Self {
        let mesh = &solution.mesh_ref;
        Self { interest: points_of_interest(mesh), features: crate::preprocessing::features::feature_index(mesh) }
    }

    fn sample_interest(&self) -> Option<FaceID> {
        pick_proportional(&self.interest)
    }
}

// The faces around the vertices with the largest absolute Gaussian curvature (after smoothing), weighted by it.
fn points_of_interest(mesh: &Mesh<INPUT>) -> Vec<(FaceID, f64)> {
    let verts = mesh.vert_ids();
    let index = ids::DenseIndex::of(&verts);
    let mut curvature = verts.iter().map(|&v| mesh.defect(v)).collect_vec();
    // Mass-preserving smoothing: noise cancels out, concentrations remain.
    for _ in 0..5 {
        let mut next = vec![0.; curvature.len()];
        for (i, &v) in verts.iter().enumerate() {
            let neighbors = mesh.neighbors(v).filter_map(|n| index.get(&n)).collect_vec();
            let share = curvature[i] / (neighbors.len() + 1) as f64;
            next[i] += share;
            for j in neighbors {
                next[j] += share;
            }
        }
        curvature = next;
    }
    // Only the faces around the vertices with the largest absolute curvature.
    let mut magnitudes = curvature.iter().map(|k| k.abs()).collect_vec();
    magnitudes.sort_by(f64::total_cmp);
    let threshold = magnitudes.get(magnitudes.len().saturating_sub(1 + magnitudes.len() / 50)).copied().unwrap_or(0.);
    mesh.face_ids()
        .into_iter()
        .map(|face| {
            let weight = mesh.vertices(face).map(|v| curvature[index[&v]].abs()).filter(|&k| k >= threshold).sum::<f64>();
            (face, weight)
        })
        .filter(|&(_, w)| w > 0.)
        .collect_vec()
}

// A random element, with a chance proportional to its weight; `None` if the weights sum to at most 0.
fn pick_proportional<T: Copy>(items: &[(T, f64)]) -> Option<T> {
    if items.iter().map(|(_, w)| w).sum::<f64>() <= 0. {
        return None;
    }
    choose_mutation(items)
}

impl Solution {
    // The chances of the loop mutations that are not switched off (reported to the monitor).
    pub(crate) fn loop_chances(&self, selection: &MutationSelection, monitor: &OptimizationMonitor) -> Vec<(&'static str, f64)> {
        let disabled = monitor.settings().map(|s| s.loops_disabled).unwrap_or_default();
        let prior = LOOP_MUTATIONS.into_iter().zip(loop_prior(self.method.mutations)).map(|(name, prior)| (name, if disabled.contains(name) { 0. } else { prior })).collect_vec();
        let chances = match self.method.mutations {
            Mutations::Targeted => selection.chances(&prior),
            Mutations::Random => prior.into_iter().filter(|&(_, prior)| prior > 0.).collect(),
        };
        // All are reported (unused ones with chance 0).
        let reported = LOOP_MUTATIONS.map(|name| (name, chances.iter().find(|(mutation, _)| *mutation == name).map_or(0., |&(_, chance)| chance)));
        monitor.record_chances(&selection.report(&reported));
        chances
    }

    /// A child made by the named loop mutation (of `LOOP_MUTATIONS`), with this solution prepared as a parent; `None`
    /// if it fails. For tests and tools.
    #[doc(hidden)]
    pub fn try_mutation(&self, mutation: &'static str) -> Option<Self> {
        let mut parent = self.clone();
        parent.prepare_as_parent();
        parent.mutate(&MutationContext::new(&parent), mutation)
    }

    // A child made by the given mutation (see the module docs); `None` if it fails.
    pub(crate) fn mutate(&self, context: &MutationContext, mutation: &'static str) -> Option<Self> {
        let mut child = self.clone_loop_state();
        // The parent's dual is up to date until loops are added or removed.
        child.dual = self.dual.clone();
        let done = match mutation {
            "add (0 to 1)" => child.add_sampled_loop(self, context),
            "add feature" => child.add_feature_loops(self, context),
            "replace (1 to 1)" => self.badly_aligned_loop().and_then(|id| child.replace_by_one(&[id], CYCLE_SAMPLES)).is_some(),
            "merge (2 to 1)" => child.merge_weighted().is_some(),
            "remove (1 to 0)" => child.remove_valid_loop(self).is_some(),
            "add random" => child.add_random_loops(),
            "remove random" => child.remove_random_loop(self).is_some(),
            "remove (2 to 0)" => child.remove_bad_loops(self, 2).is_some(),
            "remove (3 to 0)" => child.remove_bad_loops(self, 3).is_some(),
            "remove (4 to 0)" => child.remove_bad_loops(self, 4).is_some(),
            "remove (5 to 0)" => child.remove_bad_loops(self, 5).is_some(),
            "replace (3 to 1)" => self.close_triple().and_then(|old| child.replace_by_one(&old, CYCLE_SAMPLES)).is_some(),
            "replace (3 to 2)" => self.close_triple().and_then(|old| child.replace_by_two(&old)).is_some(),
            "union (2 to 3)" => child.add_outline_loop(true, false).is_some(),
            "intersection (2 to 3)" => child.add_outline_loop(false, false).is_some(),
            "union (2 to 1)" => child.add_outline_loop(true, true).is_some(),
            "intersection (2 to 1)" => child.add_outline_loop(false, true).is_some(),
            "split (1 to 2)" => child.split_loop().is_some(),
            "join (2 to 1)" => child.join_loops().is_some(),
            "shortcut (1 to 1)" => child.shortcut_loop().is_some(),
            "reconnect" => child.reconnect_loops().is_some(),
            "flatten (2 to 1)" => child.flatten_pair().is_some(),
            _ => false,
        };
        done.then_some(child)
    }

    // Add up to `MAX_ADDED` loops per axis, each from a random place, if the structure stays valid. Returns whether one
    // was added.
    fn add_random_loops(&mut self) -> bool {
        let edges = self.mesh_ref.edge_ids();
        let mut added = false;
        for axis in DIRECTIONS {
            for _ in 0..rand::random_range(0..=MAX_ADDED) {
                let found = edges.choose(&mut rand::rng()).and_then(|&edge| {
                    let sampler = self.loop_sampler();
                    let start = (edge, rand::random_range(0..=sampler.crossing_count(edge)));
                    sampler.sample_fewest_regions_loop(&*self.current_dual()?, axis, start)
                });
                if let Some((edges, _, gaps)) = found {
                    added |= self.add_if_valid(&edges, axis, gaps);
                }
            }
        }
        added
    }

    // Remove a random loop whose removal keeps the structure valid.
    fn remove_random_loop(&mut self, parent: &Self) -> Option<()> {
        let removable = parent.dual.as_ref().ok()?.removable_loops().into_iter().collect_vec();
        self.del_loop(*removable.choose(&mut rand::rng())?);
        Some(())
    }

    // Capture a protrusion that is not captured yet (picked by size), or else add loops of several axes through a
    // badly aligned region (by penalty) or a point of interest. Returns whether a loop was added.
    fn add_feature_loops(&mut self, parent: &Self, context: &MutationContext) -> bool {
        let protrusions = &context.features.protrusions;
        let open = protrusions.iter().enumerate().filter(|(_, p)| !parent.captures(p)).map(|(i, p)| (i, p.weight));
        if let Some(i) = pick_weighted(open) {
            let before = self.loops.len();
            self.capture_protrusion(&protrusions[i]);
            return self.loops.len() > before;
        }
        // Then a loop between two protrusions that no loop separates: through the middle of the shortest path between
        // them, of the axis along which they lie apart the most (its level sets run between them).
        let pairs = parent.unseparated_with_middles();
        if let Some(k) = pick_weighted(pairs.iter().enumerate().map(|(k, ([i, j], _))| (k, protrusions[*i].weight.min(protrusions[*j].weight)))) {
            let ([i, j], middle) = pairs[k];
            let apart = self.mesh_ref.position(protrusions[j].tip) - self.mesh_ref.position(protrusions[i].tip);
            let axis = DIRECTIONS.into_iter().max_by(|&a, &b| apart[a as usize].abs().total_cmp(&apart[b as usize].abs())).unwrap_or_default();
            let faces = self.mesh_ref.faces(middle).collect_vec();
            return self.add_loop_from_faces(faces, axis);
        }
        let mut axes = DIRECTIONS;
        axes.shuffle(&mut rand::rng());
        let axes = &axes[..rand::random_range(2..=3)];
        let regions = parent.targets.as_deref().map(|targets| parent.feature_regions(targets)).unwrap_or_default();
        let faces = match pick_weighted(regions.iter().enumerate().map(|(i, (penalty, _))| (i, *penalty))) {
            Some(i) => {
                // Faces near its middle in random order, so children try different anchors.
                let faces = &regions[i].1;
                let mut near = faces[..faces.len().min(2 * FEATURE_ANCHORS)].to_vec();
                near.shuffle(&mut rand::rng());
                near
            }
            None => match context.sample_interest() {
                Some(face) => vec![face],
                None => return false,
            },
        };
        // Per axis, a valid loop from the first of the faces that has one.
        axes.iter().filter(|&&axis| self.add_loop_from_faces(faces.iter().take(FEATURE_ANCHORS).copied(), axis)).count() > 0
    }

    // Rebuild the dual of the loops; returns whether they are valid (else the dual stays as it was).
    pub(crate) fn rebuild_dual(&mut self) -> bool {
        Dual::from(self.mesh_ref.clone(), &self.loops).map(|dual| self.dual = Ok(dual)).is_ok()
    }

    // Add a loop along a path through the given gaps if the loops stay valid (rebuilding the dual); returns whether it was
    // added.
    pub(crate) fn add_if_valid(&mut self, edges: &[EdgeID], axis: Direction, gaps: Vec<(usize, usize)>) -> bool {
        let Some(loop_id) = self.add_path(edges, axis, Some(gaps)) else {
            return false;
        };
        if self.rebuild_dual() {
            return true;
        }
        self.del_loop(loop_id);
        false
    }

    // Remove a loop whose removal keeps the structure valid; bad loops more likely.
    fn remove_valid_loop(&mut self, parent: &Self) -> Option<()> {
        let removable = parent.dual.as_ref().ok()?.removable_loops();
        let loop_id = pick_weighted(removable.into_iter().filter(|loop_id| self.loops.contains_key(*loop_id)).map(|loop_id| (loop_id, parent.loop_penalty(loop_id))))?;
        self.del_loop(loop_id);
        Some(())
    }

    // Remove `count` bad loops that touch each other (see the module docs), if the structure stays valid: a few sets
    // are tried.
    fn remove_bad_loops(&mut self, parent: &Self, count: usize) -> Option<()> {
        let dual = parent.dual.as_ref().ok()?;
        let badness = parent.bad_loops();
        if badness.is_empty() {
            return None;
        }
        let touching = touching_loops(dual);
        for _ in 0..BAD_SETS {
            let mut set = vec![pick_weighted(badness.iter().map(|(&id, &bad)| (id, bad)))?];
            while set.len() < count {
                let frontier = set.iter().filter_map(|id| touching.get(id)).flatten().copied().filter(|id| !set.contains(id)).unique().collect_vec();
                let bad = frontier.iter().filter_map(|&id| Some((id, *badness.get(&id)?))).collect_vec();
                let next = if bad.is_empty() { pick_weighted(frontier.iter().map(|&id| (id, parent.loop_penalty(id)))) } else { pick_weighted(bad) };
                let Some(next) = next else {
                    break;
                };
                set.push(next);
            }
            if set.len() < count {
                continue;
            }
            let mut trial = self.clone_loop_state();
            for &id in &set {
                trial.del_loop(id);
            }
            if trial.rebuild_dual() {
                *self = trial;
                return Some(());
            }
        }
        None
    }

    // Three neighboring loops of one axis (the middle one bounds a common region with each of the others) that are not
    // tabu to replace, picked by how close they are: the fewer vertices in the regions between them, the likelier.
    fn close_triple(&self) -> Option<[LoopID; 3]> {
        let dual = self.dual.as_ref().ok()?;
        let between = self.merge_pairs().into_iter().map(|(pair, regions)| (pair, regions.iter().map(|&r| dual.region_to_verts(r).len()).sum::<usize>())).collect::<HashMap<_, _>>();
        let gap = |a: LoopID, b: LoopID| between.get(&(a.min(b), a.max(b))).copied();
        let mut neighbors: HashMap<LoopID, Vec<LoopID>> = HashMap::default();
        for &(a, b) in between.keys() {
            neighbors.entry(a).or_default().push(b);
            neighbors.entry(b).or_default().push(a);
        }
        let triples = neighbors.iter().flat_map(|(&middle, around)| around.iter().array_combinations().map(move |[&a, &c]| [a, middle, c])).filter(|triple| !self.replacement_tabu(triple));
        pick_weighted(triples.filter_map(|[a, m, c]| Some(([a, m, c], 1. / (1. + (gap(a, m)? + gap(m, c)?) as f64)))))
    }

    // Replace three neighboring loops `[a, b, c]` (of one axis, `b` in the middle) by two new loops: one along a sampled
    // fixing cycle of the removal of `a` and `b`, one of `b` and `c` (else two of all three; see `replace_by_one`). The
    // first pair (cheapest first) with which the structure is valid; the structure with only one of them added need
    // not be. If none is, replacing them is tabu.
    fn replace_by_two(&mut self, old: &[LoopID; 3]) -> Option<()> {
        let axis = self.loops[old[0]].direction;
        let old_exits = old.iter().map(|&id| self.loops[id].exits(&self.mesh_ref)).collect_vec();
        let dual = self.dual.as_ref().ok()?;
        let tabu = dual.tabu().clone();
        let same_as_old = |edges: &[EdgeID]| old_exits.iter().any(|exits| loop_exits(&self.mesh_ref, edges).into_iter().map(|i| edges[i]).eq(exits.iter().copied()));
        let sample = |removed: &[LoopID]| self.loop_sampler().sample_new_loops(dual, removed, axis, None, CYCLE_SAMPLES, &HashSet::default()).into_iter().map(|(candidate, _)| candidate).filter(|(edges, _, _)| !same_as_old(edges)).collect_vec();
        let (left, right, all) = (sample(&old[..2]), sample(&old[1..]), sample(old));
        let pairs = left.iter().cartesian_product(&right).chain(all.iter().array_combinations().map(|[x, y]| (x, y)));
        for ((first, _, first_gaps), (second, _, second_gaps)) in pairs.take(PAIR_TRIES) {
            let mut trial = self.clone_loop_state();
            if trial.add_path(first, axis, Some(first_gaps.clone())).is_none() || trial.add_path(second, axis, Some(second_gaps.clone())).is_none() {
                continue;
            }
            for &id in old {
                trial.del_loop(id);
            }
            if trial.rebuild_dual() {
                *self = trial;
                return Some(());
            }
        }
        tabu.insert(replacement(old));
        None
    }

    // Add the union (or intersection) loop of two loops of one axis that bound a common region, picked by their penalty
    // (see the module docs), and with `replace` remove the two; the result must be valid.
    fn add_outline_loop(&mut self, union: bool, replace: bool) -> Option<()> {
        let pairs = self.merge_pairs();
        let (a, b) = pick_weighted(pairs.keys().map(|&(a, b)| ((a, b), self.loop_penalty(a) + self.loop_penalty(b))))?;
        let regions = &pairs[&(a, b)];
        let dual = self.dual.as_ref().ok()?;
        let axis = self.loops[a].direction;
        let sampler = self.loop_sampler();
        let (along_a, along_b) = (crossings_along(dual, a), crossings_along(dual, b));
        // The loops crossed from beside `segment` (by rank) to beside `to` (going `forward`, or back), along a loop.
        let crossed = |along: &[(LoopRegionID, LoopRegionID, LoopID)], from: usize, to: usize, forward: bool| -> Vec<LoopID> {
            let n = along.len();
            let steps = if forward { (to + n - from) % n } else { (from + n - to) % n };
            // (Around the whole loop when `to` is `from`.)
            let steps = if steps == 0 { n } else { steps };
            (0..steps).map(|k| if forward { along[(from + 1 + k) % n].2 } else { along[(from + n - k) % n].2 }).collect()
        };
        // The segments (by rank) of a loop beside a region.
        let beside = |along: &[(LoopRegionID, LoopRegionID, LoopID)], region: LoopRegionID| along.iter().positions(|&(left, right, _)| left == region || right == region).collect_vec();
        let mut routes: Vec<(GapNode, GapNode, Vec<LoopID>, Vec<LoopID>)> = vec![];
        // Stacked: along an arc of each, between two common regions.
        for [&r1, &r2] in regions.iter().array_combinations() {
            let (Some(&start), Some(&end)) = (sampler.gaps_in_region(dual, r1, 1).first(), sampler.gaps_in_region(dual, r2, 1).first()) else {
                continue;
            };
            let (Some(&a1), Some(&a2), Some(&b1), Some(&b2)) = (beside(&along_a, r1).first(), beside(&along_a, r2).first(), beside(&along_b, r1).first(), beside(&along_b, r2).first()) else {
                continue;
            };
            for (fa, fb) in [(true, true), (true, false), (false, true), (false, false)] {
                routes.push((start, end, crossed(&along_a, a1, a2, fa), crossed(&along_b, b2, b1, fb)));
            }
        }
        // Side by side: around both loops, through one common region (union only).
        if union {
            for &region in regions {
                let gaps = sampler.gaps_in_region(dual, region, 2);
                let (Some(&ra), Some(&rb), &[start, end]) = (beside(&along_a, region).first(), beside(&along_b, region).first(), &gaps[..]) else {
                    continue;
                };
                for (fa, fb) in [(true, true), (true, false), (false, true), (false, false)] {
                    routes.push((start, end, crossed(&along_a, ra, ra, fa), crossed(&along_b, rb, rb, fb)));
                }
            }
        }
        // Every valid result, with its length; the union is the longest, the intersection the shortest.
        let mut valid = vec![];
        for (start, end, there, back) in routes.into_iter().take(OUTLINE_ROUTES) {
            let Some((edges, _, gaps)) = sampler.find_crossing_loop_through(axis, start, end, [&there, &back]) else {
                continue;
            };
            let mut trial = self.clone_loop_state();
            let Some(added) = trial.add_path(&edges, axis, Some(gaps)) else {
                continue;
            };
            if replace {
                trial.del_loop(a);
                trial.del_loop(b);
            }
            if trial.rebuild_dual() {
                let length = trial.loops[added].positions(&self.mesh_ref).iter().circular_tuple_windows().map(|(p, q)| (q - p).norm()).sum::<f64>();
                valid.push((length, trial));
            }
        }
        let best = if union { valid.into_iter().max_by(|x, y| x.0.total_cmp(&y.0)) } else { valid.into_iter().min_by(|x, y| x.0.total_cmp(&y.0)) };
        *self = best?.1;
        Some(())
    }

    /// The pinches of the loops (see `Pinch`): pairs of passes of a loop with at least 4 crossings along each arc
    /// between them, where the shorter arc between their closest points is at least `PINCH` times as long as their
    /// distance, on the same side of the surface (`PINCH_FACING`); and crossing pinches: two crossings of a loop with
    /// one other loop, with the same ratio and facing.
    #[doc(hidden)]
    pub fn pinches(&self) -> Vec<Pinch> {
        let Ok(dual) = self.dual.as_ref() else {
            return vec![];
        };
        let mesh = &self.mesh_ref;
        let mut pinches = vec![];
        for (loop_id, l) in &self.loops {
            let points = l.positions(mesh);
            let starts = pass_starts(dual, loop_id, &points);
            let (n, m) = (starts.len(), points.len());
            // Crossing pinches: two crossings with one loop, close together.
            if let Some((_, total, at)) = loop_arcs(mesh, l, dual, loop_id) {
                let crossings = intersections_along(dual, loop_id);
                for [k1, k2] in (0..n).array_combinations() {
                    let c = crossings[k1].1;
                    if crossings[k2].1 != c {
                        continue;
                    }
                    let (x1, x2) = (dual.intersection(crossings[k1].0), dual.intersection(crossings[k2].0));
                    let distance = (x1.position - x2.position).norm();
                    let forward = (at[k2] - at[k1]).rem_euclid(total);
                    let ratio = forward.min(total - forward) / distance.max(1e-12);
                    if ratio >= PINCH && mesh.normal(x1.face).angle(&mesh.normal(x2.face)) < PINCH_FACING {
                        let nearest = |x: Vector3D| (0..m).min_by_key(|&s| OrderedFloat((points[s] - x).norm())).unwrap_or(0);
                        pinches.push(Pinch { loop_id, passes: [k1, k2], points: [nearest(x1.position), nearest(x2.position)], distance, ratio, across: Some(c) });
                    }
                }
            }
            let Some(faces) = l.segment_faces(mesh).filter(|_| n >= 8) else {
                continue;
            };
            let mut arc = vec![0.];
            for (p, q) in points.iter().tuple_windows() {
                arc.push(arc[arc.len() - 1] + (q - p).norm());
            }
            let total = arc[m - 1] + (points[0] - points[m - 1]).norm();
            // Up to `PINCH_SAMPLES` points of every pass.
            let sampled = (0..n)
                .map(|rank| {
                    let (from, to) = (starts[rank], starts[(rank + 1) % n]);
                    let count = (to + m - from) % m + 1;
                    (0..count).step_by(count.div_ceil(PINCH_SAMPLES).max(1)).map(|k| (from + k) % m).collect_vec()
                })
                .collect_vec();
            for i in 0..n {
                for j in i + 4..=i + n - 4 {
                    if j >= n {
                        break;
                    }
                    let Some((&a, &b)) = sampled[i].iter().cartesian_product(&sampled[j]).min_by_key(|&(&a, &b)| OrderedFloat((points[a] - points[b]).norm())) else {
                        continue;
                    };
                    let distance = (points[a] - points[b]).norm();
                    let forward = (arc[b] - arc[a]).rem_euclid(total);
                    let ratio = forward.min(total - forward) / distance.max(1e-12);
                    if ratio >= PINCH && mesh.normal(faces[a]).angle(&mesh.normal(faces[b])) < PINCH_FACING {
                        pinches.push(Pinch { loop_id, passes: [i, j], points: [a, b], distance, ratio, across: None });
                    }
                }
            }
        }
        pinches
    }

    // Split a loop at a pinch (picked by its ratio, crossing pinches `ACROSS_BONUS` times likelier) into two loops (see the module docs); the result must be valid.
    fn split_loop(&mut self) -> Option<()> {
        let mut pinches = self.pinches();
        for _ in 0..SPLIT_TRIES {
            let k = pick_weighted(pinches.iter().enumerate().map(|(k, pinch)| (k, pinch.ratio * if pinch.across.is_some() { ACROSS_BONUS } else { 1. })))?;
            let pinch = pinches.swap_remove(k);
            if let Some(child) = self.split_pinch(&pinch, |_, _| ()) {
                *self = child;
                return Some(());
            }
        }
        None
    }

    /// Every attempt of `split (1 to 2)` (or with `shortcut`, of `shortcut (1 to 1)`) at the `count` pinches with the
    /// highest ratio (at most one per loop, place and kind): the pinch, the new loops tried (none, one or two) and the
    /// outcome. For tools that show them.
    #[doc(hidden)]
    pub fn split_attempts(&self, count: usize, shortcut: bool) -> Vec<(Pinch, Vec<Loop>, String)> {
        let mut pinches = self.pinches();
        pinches.sort_by(|a, b| b.ratio.total_cmp(&a.ratio));
        let mesh = &self.mesh_ref;
        let mut chosen: Vec<Pinch> = vec![];
        for pinch in pinches {
            let near = |x: &Pinch| {
                let at = |p: &Pinch, k: usize| self.loops[p.loop_id].points[p.points[k]].position(mesh);
                x.loop_id == pinch.loop_id && x.across.is_some() == pinch.across.is_some() && (0..2).any(|k| (0..2).any(|l| (at(x, k) - at(&pinch, l)).norm() < 4. * pinch.distance.max(x.distance)))
            };
            if chosen.len() < count && !chosen.iter().any(near) {
                chosen.push(pinch);
            }
        }
        let mut attempts = vec![];
        for pinch in chosen {
            let mut tried = vec![];
            let record = |loops: &[Loop], outcome: String| tried.push((loops.to_vec(), outcome));
            let done = if shortcut { self.shortcut_pinch(&pinch, record) } else { self.split_pinch(&pinch, record) };
            if done.is_none() && tried.is_empty() {
                tried.push((vec![], "no cuts or too few crossings".to_owned()));
            }
            attempts.extend(tried.into_iter().map(|(loops, outcome)| (pinch, loops, outcome)));
        }
        attempts
    }

    // Shortcut a loop at a pinch (picked as for `split_loop`; see `shortcut_pinch`).
    fn shortcut_loop(&mut self) -> Option<()> {
        let mut pinches = self.pinches();
        for _ in 0..SPLIT_TRIES {
            let k = pick_weighted(pinches.iter().enumerate().map(|(k, pinch)| (k, pinch.ratio * if pinch.across.is_some() { ACROSS_BONUS } else { 1. })))?;
            let pinch = pinches.swap_remove(k);
            if let Some(child) = self.shortcut_pinch(&pinch, |_, _| ()) {
                *self = child;
                return Some(());
            }
        }
        None
    }

    // The loop of a pinch replaced by one of the two loops a split there would give (see `split_pinch`): one arc,
    // closed over a free bridge (cut as for `split_pinch`) or, at a crossing pinch, along the loop crossed there (see
    // `split_across`); the other arc dropped. The arcs with more crossings first, on either side of the loop. The
    // first valid result (loops left with fewer than 4 crossings removed); every attempt is passed to `record`.
    fn shortcut_pinch(&self, pinch: &Pinch, mut record: impl FnMut(&[Loop], String)) -> Option<Self> {
        let dual = self.dual.as_ref().ok()?;
        let loop_id = pinch.loop_id;
        let axis = self.loops[loop_id].direction;
        // Per arc: where it starts and ends (entered half-edges), what it crosses, and the closing (exact, or free).
        let mut arcs: Vec<(EdgeID, EdgeID, Vec<LoopID>, Option<Vec<LoopID>>)> = vec![];
        if let Some(c) = pinch.across {
            let [k1, k2] = pinch.passes;
            let (along_l, along_c) = (intersections_along(dual, loop_id), intersections_along(dual, c));
            let c1 = along_c.iter().position(|&(x, _)| x == along_l[k1].0)?;
            let c2 = along_c.iter().position(|&(x, _)| x == along_l[k2].0)?;
            let reversed = |mut crossed: Vec<LoopID>| {
                crossed.reverse();
                crossed
            };
            let [p_minus, p_plus, q_minus, q_plus] = cut_around(&self.mesh_ref, &self.loops[loop_id], dual, loop_id, [k1, k2])?;
            for back in [crossed_between(&along_c, c2, c1), reversed(crossed_between(&along_c, c1, c2))].into_iter().filter(|crossed| !crossed.contains(&loop_id)).unique() {
                arcs.push((p_plus, q_minus, crossed_between(&along_l, k1, k2), Some(back.clone())));
                arcs.push((q_plus, p_minus, crossed_between(&along_l, k2, k1), Some(reversed(back))));
            }
        } else {
            for reach in [true, false] {
                if let Some(([p_minus, p_plus, q_minus, q_plus], [first, second])) = cut_pinch(&self.mesh_ref, &self.loops[loop_id], dual, pinch, reach) {
                    arcs.push((p_plus, q_minus, first, None));
                    arcs.push((q_plus, p_minus, second, None));
                }
            }
        }
        arcs.sort_by_key(|(_, _, crossed, _)| std::cmp::Reverse(crossed.len()));
        let sampler = self.loop_sampler();
        for ((from, to, crossed, closing), side) in arcs.into_iter().cartesian_product([false, true]) {
            let ends = sampler.beside(loop_id, from, side).zip(sampler.beside(loop_id, to, side));
            let found = ends.and_then(|(a, b)| match &closing {
                Some(closing) => sampler.find_crossing_loop_through(axis, a, b, [&crossed, closing]),
                None => sampler.find_bridged_loop(axis, a, b, [&crossed, &[]], &[loop_id]),
            });
            let Some((edges, _, gaps)) = found else {
                record(&[], format!("no loop (side {side})"));
                continue;
            };
            let mut child = self.clone_loop_state();
            let Some(new) = child.add_path(&edges, axis, Some(gaps)) else {
                record(&[], "not added".to_owned());
                continue;
            };
            let kept = child.loops[new].clone();
            child.del_loop(loop_id);
            match child.dual_dropping_sparse(&[new]) {
                Ok((dual, dropped)) => {
                    record(&[kept], format!("valid ({dropped} sparse loops removed)"));
                    child.dual = Ok(dual);
                    return Some(child);
                }
                Err(e) => record(&[kept], format!("invalid: {e:?}")),
            }
        }
        None
    }

    // The loop of a pinch split there (see `split_at`); `None` if it cannot be cut there.
    fn split_pinch(&self, pinch: &Pinch, record: impl FnMut(&[Loop], String)) -> Option<Self> {
        if let Some(c) = pinch.across {
            return self.split_across(pinch, c, record);
        }
        let dual = self.dual.as_ref().ok()?;
        let mut record = record;
        // Cut out whole segments around the stretch where the passes stay close, else just around their closest
        // points.
        for reach in [true, false] {
            let Some((cuts, along)) = cut_pinch(&self.mesh_ref, &self.loops[pinch.loop_id], dual, pinch, reach) else {
                continue;
            };
            if along.iter().any(|crossed| crossed.len() < 4) {
                continue;
            }
            if let Some(child) = self.split_at(pinch.loop_id, cuts, [&along[0], &along[1]], &mut record) {
                return Some(child);
            }
        }
        None
    }

    // The loop of a crossing pinch (crossings `k1 < k2` with loop `c`) split there: cut just before and after both
    // crossings, one new loop follows the arc from `k1` to `k2` and closes along `c` on one side of it, the other
    // follows the arc from `k2` to `k1` and closes along `c` on its other side (so the two never close through the
    // same region); each closing crosses exactly the loops that `c` crosses between the two crossings (along either
    // arc of `c`). The first valid result; every attempt is passed to `record`.
    fn split_across(&self, pinch: &Pinch, c: LoopID, mut record: impl FnMut(&[Loop], String)) -> Option<Self> {
        let dual = self.dual.as_ref().ok()?;
        let loop_id = pinch.loop_id;
        let axis = self.loops[loop_id].direction;
        let [k1, k2] = pinch.passes;
        let (along_l, along_c) = (intersections_along(dual, loop_id), intersections_along(dual, c));
        let c1 = along_c.iter().position(|&(x, _)| x == along_l[k1].0)?;
        let c2 = along_c.iter().position(|&(x, _)| x == along_l[k2].0)?;
        let between = crossed_between;
        let reversed = |mut crossed: Vec<LoopID>| {
            crossed.reverse();
            crossed
        };
        // The closings from beside crossing `k2` back to beside `k1` (along either arc of `c`), and the other way.
        let back = [between(&along_c, c2, c1), reversed(between(&along_c, c1, c2))].into_iter().filter(|crossed| !crossed.contains(&loop_id)).unique().collect_vec();
        let forth = back.iter().cloned().map(reversed).collect_vec();
        let Some([p_minus, p_plus, q_minus, q_plus]) = cut_around(&self.mesh_ref, &self.loops[loop_id], dual, loop_id, [k1, k2]) else {
            record(&[], "no cuts".to_owned());
            return None;
        };
        let (first_arc, second_arc) = (between(&along_l, k1, k2), between(&along_l, k2, k1));
        let sampler = self.loop_sampler();
        for (side, closing) in [false, true].into_iter().cartesian_product(&back) {
            let ends = sampler.beside(loop_id, p_plus, side).zip(sampler.beside(loop_id, q_minus, side));
            let Some((edges, _, gaps)) = ends.and_then(|(a, b)| sampler.find_crossing_loop_through(axis, a, b, [&first_arc, closing])) else {
                record(&[], format!("no first loop (side {side}, closing {closing:?})"));
                continue;
            };
            let mut trial = self.clone_loop_state();
            let Some(first) = trial.add_path(&edges, axis, Some(gaps)) else {
                record(&[], "first loop not added".to_owned());
                continue;
            };
            let seconds = {
                let sampler = trial.loop_sampler();
                [false, true].into_iter().cartesian_product(&forth).filter_map(|(side, closing)| sampler.beside(loop_id, q_plus, side).zip(sampler.beside(loop_id, p_minus, side)).and_then(|(a, b)| sampler.find_crossing_loop_through(axis, a, b, [&second_arc, closing]))).collect_vec()
            };
            if seconds.is_empty() {
                record(&[trial.loops[first].clone()], "no second loop".to_owned());
            }
            for (edges, _, gaps) in seconds {
                let mut child = trial.clone_loop_state();
                let Some(second) = child.add_path(&edges, axis, Some(gaps)) else {
                    record(&[trial.loops[first].clone()], "second loop not added".to_owned());
                    continue;
                };
                let new = [child.loops[first].clone(), child.loops[second].clone()];
                child.del_loop(loop_id);
                match child.dual_dropping_sparse(&[first, second]) {
                    Ok((dual, dropped)) => {
                        record(&new, format!("valid ({dropped} sparse loops removed)"));
                        child.dual = Ok(dual);
                        return Some(child);
                    }
                    Err(e) => record(&new, format!("invalid: {e:?}")),
                }
            }
        }
        None
    }

    // The loop `loop_id` replaced by two loops, along the half-edges through which it enters faces where it is cut
    // (`[p-, p+, q-, q+]`, see `cut_pinch`): one from `p+` to `q-` crossing the loops `along[0]` (as the loop does),
    // then back over a bridge to `p+`, the other from `q+` to `p-` crossing `along[1]` and back; each on either side
    // of the loop. The first valid result; every attempt is passed to `record` (the new loops and the outcome).
    fn split_at(&self, loop_id: LoopID, [p_minus, p_plus, q_minus, q_plus]: [EdgeID; 4], along: [&[LoopID]; 2], mut record: impl FnMut(&[Loop], String)) -> Option<Self> {
        let axis = self.loops[loop_id].direction;
        let sampler = self.loop_sampler();
        for side in [false, true] {
            let ends = sampler.beside(loop_id, p_plus, side).zip(sampler.beside(loop_id, q_minus, side));
            let Some((edges, _, gaps)) = ends.and_then(|(a, b)| sampler.find_bridged_loop(axis, a, b, [along[0], &[]], &[loop_id])) else {
                record(&[], format!("no first loop (side {side})"));
                continue;
            };
            let mut trial = self.clone_loop_state();
            let Some(first) = trial.add_path(&edges, axis, Some(gaps)) else {
                record(&[], "first loop not added".to_owned());
                continue;
            };
            let seconds = {
                let sampler = trial.loop_sampler();
                [false, true].into_iter().filter_map(|side| sampler.beside(loop_id, q_plus, side).zip(sampler.beside(loop_id, p_minus, side)).and_then(|(a, b)| sampler.find_bridged_loop(axis, a, b, [along[1], &[]], &[loop_id]))).collect_vec()
            };
            if seconds.is_empty() {
                record(&[trial.loops[first].clone()], "no second loop".to_owned());
            }
            for (edges, _, gaps) in seconds {
                let mut child = trial.clone_loop_state();
                let Some(second) = child.add_path(&edges, axis, Some(gaps)) else {
                    record(&[trial.loops[first].clone()], "second loop not added".to_owned());
                    continue;
                };
                let new = [child.loops[first].clone(), child.loops[second].clone()];
                child.del_loop(loop_id);
                match child.dual_dropping_sparse(&[first, second]) {
                    Ok((dual, dropped)) => {
                        record(&new, format!("valid ({dropped} sparse loops removed)"));
                        child.dual = Ok(dual);
                        return Some(child);
                    }
                    // A region left with more than 6 sides (e.g., where the loop turned between two levels): with one
                    // more loop through it.
                    Err(PropertyViolationError::FaceWithDegreeMoreThanSix) => match self.with_extra_loop(&child, &Dual::last_oversized_face(), &[first, second]) {
                        Some((fixed, extra)) => {
                            record(&[new[0].clone(), new[1].clone(), extra], "valid with an extra loop".to_owned());
                            return Some(fixed);
                        }
                        None => record(&new, "invalid: FaceWithDegreeMoreThanSix (no extra loop helps)".to_owned()),
                    },
                    Err(e) => record(&new, format!("invalid: {e:?}")),
                }
            }
        }
        None
    }

    /// The joins of the loops (see `Join`), from the stretches along which two loops of one axis run within
    /// `JOIN_CLOSE` (of the bounding box diagonal) of each other, on the same side of the surface (`PINCH_FACING`),
    /// along at least `JOIN_MIN` of the diagonal (maximal, but not all of the first; up to `JOIN_SLACK` points in a row
    /// may lie farther). Running the other way: the stretch is dropped from both. Running the same way: at every two
    /// such stretches, the new loop switches from one to the other (at the middle of each), both ways round.
    #[doc(hidden)]
    pub fn joins(&self) -> Vec<Join> {
        let mesh = &self.mesh_ref;
        let close = JOIN_CLOSE * mesh.diagonal();
        let cell = |p: Vector3D| [(p.x / close).floor() as i64, (p.y / close).floor() as i64, (p.z / close).floor() as i64];
        let mut joins = vec![];
        for [a, b] in self.loops.keys().array_combinations() {
            let (la, lb) = (&self.loops[a], &self.loops[b]);
            if la.direction != lb.direction {
                continue;
            }
            let (Some(fa), Some(fb)) = (la.segment_faces(mesh), lb.segment_faces(mesh)) else {
                continue;
            };
            let (pa, pb) = (la.positions(mesh), lb.positions(mesh));
            let (ma, mb) = (pa.len(), pb.len());
            let mut grid: HashMap<[i64; 3], Vec<usize>> = HashMap::default();
            for (t, &q) in pb.iter().enumerate() {
                grid.entry(cell(q)).or_default().push(t);
            }
            // For every point of `a`, the nearest point of `b` if close and on the same side, and whether they run the
            // same way.
            let near = (0..ma)
                .map(|s| {
                    let [x, y, z] = cell(pa[s]);
                    let t = (-1..=1).flat_map(|i| (-1..=1).flat_map(move |j| (-1..=1).map(move |k| [x + i, y + j, z + k]))).filter_map(|c| grid.get(&c)).flatten().copied().min_by_key(|&t| OrderedFloat((pb[t] - pa[s]).norm()))?;
                    let tangent_a = pa[(s + 1) % ma] - pa[(s + ma - 1) % ma];
                    let tangent_b = pb[(t + 1) % mb] - pb[(t + mb - 1) % mb];
                    ((pb[t] - pa[s]).norm() < close && mesh.normal(fa[s]).angle(&mesh.normal(fb[t])) < PINCH_FACING).then_some((t, tangent_a.dot(&tangent_b) >= 0.))
                })
                .collect_vec();
            for same in [false, true] {
                let stretches = stretches_of(&near.iter().map(|n| n.filter(|&(_, way)| way == same).map(|(t, _)| t)).collect_vec(), &pa).into_iter().filter(|&(_, _, length)| length >= JOIN_MIN * mesh.diagonal()).collect_vec();
                let at = |s: usize| near[s].map_or(0, |(t, _)| t);
                if !same {
                    for &(start, end, length) in &stretches {
                        joins.push(Join { loops: [a, b], stretches: [[start, end], [at(end), at(start)]], length, ends: [pa[start], pa[end]] });
                    }
                    continue;
                }
                // The middle (by index) of a stretch.
                let middle = |(start, end, _): (usize, usize, f64)| (start + (end + ma - start) % ma / 2) % ma;
                for [first, second] in stretches.iter().copied().array_combinations() {
                    let (x1, x2) = (middle(first), middle(second));
                    let (y1, y2) = (at(x1), at(x2));
                    let length = first.2 + second.2;
                    // Along `a` from `x1` to `x2` and along `b` from `y2` to `y1`, or the other arcs.
                    joins.push(Join { loops: [a, b], stretches: [[x2, x1], [y1, y2]], length, ends: [pa[x1], pa[x2]] });
                    joins.push(Join { loops: [b, a], stretches: [[y2, y1], [x1, x2]], length, ends: [pa[x1], pa[x2]] });
                }
            }
        }
        joins
    }

    // Join two loops (a join picked by its length) into one (see `join_at`).
    fn join_loops(&mut self) -> Option<()> {
        let mut joins = self.joins();
        for _ in 0..JOIN_TRIES {
            let k = pick_weighted(joins.iter().enumerate().map(|(k, join)| (k, join.length)))?;
            let join = joins.swap_remove(k);
            if let Some(child) = self.join_at(&join, |_, _| ()) {
                *self = child;
                return Some(());
            }
        }
        None
    }

    /// Every attempt of `join (2 to 1)` at the `count` longest joins: the join, the new loop tried (if any) and the
    /// outcome. For tools that show them.
    #[doc(hidden)]
    pub fn join_attempts(&self, count: usize) -> Vec<(Join, Vec<Loop>, String)> {
        let mut joins = self.joins();
        joins.sort_by(|x, y| y.length.total_cmp(&x.length));
        let mut attempts = vec![];
        for join in joins.into_iter().take(count) {
            let mut tried = vec![];
            self.join_at(&join, |loops, outcome| tried.push((loops.to_vec(), outcome)));
            if tried.is_empty() {
                tried.push((vec![], "not tried".to_owned()));
            }
            attempts.extend(tried.into_iter().map(|(loops, outcome)| (join, loops, outcome)));
        }
        attempts
    }

    // The two loops `[a, b]` of a join replaced by one (see `Join`): the new loop follows `a` from the end of its
    // stretch forward to its start (crossing what `a` crosses there), then a bridge to `b`, `b` likewise, and a bridge
    // back; the bridges cross any loops of other axes (and the two). With the new loop on either side of each of the
    // two. The first valid result; every attempt is passed to `record`.
    fn join_at(&self, join: &Join, mut record: impl FnMut(&[Loop], String)) -> Option<Self> {
        let dual = self.dual.as_ref().ok()?;
        let mesh = &self.mesh_ref;
        let [a, b] = join.loops;
        let axis = self.loops[a].direction;
        // Per loop: where the new loop starts along it (the first point on an edge from the end of its stretch), the
        // half-edge it enters there, and the loops it crosses from there to the start of its stretch.
        let rest = |id: LoopID, [start, end]: [usize; 2]| -> Option<(EdgeID, Vec<LoopID>)> {
            let l = &self.loops[id];
            let m = l.points.len();
            let from = (0..m).map(|k| (end + k) % m).find(|&s| matches!(l.points[s], CurvePoint::Edge { .. }))?;
            let (arc, total, at) = loop_arcs(mesh, l, dual, id)?;
            let ahead = |x: f64| (x - arc[from]).rem_euclid(total);
            let crossed = intersections_along(dual, id).into_iter().zip(at).filter(|&(_, x)| ahead(x) < ahead(arc[start])).sorted_by(|x, y| ahead(x.1).total_cmp(&ahead(y.1))).map(|((_, crossed), _)| crossed).collect();
            Some((half_edge_at(mesh, l, from, true)?, crossed))
        };
        let (Some((start_a, rest_a)), Some((start_b, rest_b))) = (rest(a, join.stretches[0]), rest(b, join.stretches[1])) else {
            record(&[], "no cuts".to_owned());
            return None;
        };
        let sampler = self.loop_sampler();
        for (side_a, side_b) in [false, true].into_iter().cartesian_product([false, true]) {
            let (Some(gap_a), Some(gap_b)) = (sampler.beside(a, start_a, side_a), sampler.beside(b, start_b, side_b)) else {
                continue;
            };
            let Some((edges, _, gaps)) = sampler.find_bridged_loop(axis, gap_a, gap_b, [&rest_a, &rest_b], &[a, b]) else {
                record(&[], format!("no loop (sides {side_a}/{side_b})"));
                continue;
            };
            let mut child = self.clone_loop_state();
            let Some(new) = child.add_path(&edges, axis, Some(gaps)) else {
                record(&[], "not added".to_owned());
                continue;
            };
            let joined = child.loops[new].clone();
            child.del_loop(a);
            child.del_loop(b);
            match child.dual_dropping_sparse(&[new]) {
                Ok((dual, dropped)) => {
                    record(&[joined], format!("valid (sides {side_a}/{side_b}, {dropped} sparse loops removed)"));
                    child.dual = Ok(dual);
                    return Some(child);
                }
                Err(e) => record(&[joined], format!("invalid: {e:?} (sides {side_a}/{side_b})")),
            }
        }
        None
    }

    // The dual structure of the loops (see `Dual::from`), first removing the loops that cross the others fewer than 4
    // times (up to `SPARSE_ROUNDS` times; e.g., small loops that only served a part of a replaced loop), unless one of
    // the loops `new` is among them. With the number of loops removed.
    fn dual_dropping_sparse(&mut self, new: &[LoopID]) -> Result<(Dual, usize), PropertyViolationError> {
        let mut dropped = 0;
        for _ in 0..=SPARSE_ROUNDS {
            match Dual::from(self.mesh_ref.clone(), &self.loops) {
                Err(PropertyViolationError::LoopHasTooFewIntersections) => {
                    let sparse = Dual::sparse_loops(&self.mesh_ref, &self.loops).unwrap_or_default();
                    if sparse.is_empty() || sparse.iter().any(|id| new.contains(id)) {
                        return Err(PropertyViolationError::LoopHasTooFewIntersections);
                    }
                    for id in sparse {
                        self.del_loop(id);
                        dropped += 1;
                    }
                }
                result => return result.map(|dual| (dual, dropped)),
            }
        }
        Err(PropertyViolationError::LoopHasTooFewIntersections)
    }

    /// For tools: the valid results of replacing two loops of one axis in several ways: removing either, by one loop
    /// along a sampled fixing cycle of the removal of both (as `merge (2 to 1)`, `samples` cycles), and reconnecting
    /// them at one or two of their contacts (as `reconnect`). Each with a label.
    #[doc(hidden)]
    pub fn replacement_attempts(&self, old: [LoopID; 2], samples: usize) -> Vec<(String, Self)> {
        let mut parent = self.clone();
        parent.prepare_as_parent();
        let child = || {
            let mut child = parent.clone_loop_state();
            child.dual = parent.dual.clone();
            child
        };
        let mut results = vec![];
        for id in old {
            let mut removed = child();
            removed.del_loop(id);
            if removed.rebuild_dual() {
                results.push((format!("remove {id:?}"), removed));
            }
        }
        let mut merged = child();
        if merged.replace_by_one(&old, samples).is_some() {
            results.push(("merge (2 to 1)".to_owned(), merged));
        }
        let contacts = parent.contacts().into_iter().filter(|contact| contact.loops[0] != contact.loops[1] && contact.loops.iter().all(|id| old.contains(id))).collect_vec();
        let cuts = contacts.iter().map(|contact| vec![*contact]).chain(contacts.iter().array_combinations().map(|[x, y]| vec![*x, *y]));
        for cut in cuts {
            let mut outcome = String::new();
            if let Some(reconnected) = parent.reconnect_at(&cut, |_, label| outcome = label) {
                results.push((format!("reconnect at {} contacts: {outcome}", cut.len()), reconnected));
            }
        }
        results
    }

    // Replace the loops `old` (of one axis) by two new loops: a pair of distinct loops along sampled fixing cycles of
    // their removal (`samples` of them, cheapest pairs first, up to `PAIR_TRIES`); only the result must be valid.
    fn replace_by_pair(&mut self, old: &[LoopID], samples: usize) -> Option<()> {
        let axis = self.loops[old[0]].direction;
        let dual = self.dual.as_ref().ok()?;
        let found = self.loop_sampler().sample_new_loops(dual, old, axis, None, samples, &HashSet::default()).into_iter().map(|(candidate, _)| candidate).collect_vec();
        for [(first, _, first_gaps), (second, _, second_gaps)] in found.iter().array_combinations().take(PAIR_TRIES) {
            let mut trial = self.clone_loop_state();
            if trial.add_path(first, axis, Some(first_gaps.clone())).is_none() || trial.add_path(second, axis, Some(second_gaps.clone())).is_none() {
                continue;
            }
            for &id in old {
                trial.del_loop(id);
            }
            if trial.rebuild_dual() {
                *self = trial;
                return Some(());
            }
        }
        None
    }

    /// For tools: the valid results of replacing one loop in several ways: by one loop along a sampled fixing cycle
    /// of its removal (`replace (1 to 1)`), by two such loops (`replace (1 to 2)`), and split or shortcut at its
    /// pinches (`samples` cycles; the pinches with the highest ratio, up to `pinches`). Each with a label.
    #[doc(hidden)]
    pub fn single_replacement_attempts(&self, old: LoopID, samples: usize, pinches: usize) -> Vec<(String, Self)> {
        let mut parent = self.clone();
        parent.prepare_as_parent();
        let child = || {
            let mut child = parent.clone_loop_state();
            child.dual = parent.dual.clone();
            child
        };
        let mut results = vec![];
        let mut one = child();
        if one.replace_by_one(&[old], samples).is_some() {
            results.push(("replace (1 to 1)".to_owned(), one));
        }
        let mut two = child();
        if two.replace_by_pair(&[old], samples).is_some() {
            results.push(("replace (1 to 2)".to_owned(), two));
        }
        let mut own = parent.pinches().into_iter().filter(|pinch| pinch.loop_id == old).collect_vec();
        own.sort_by(|a, b| b.ratio.total_cmp(&a.ratio));
        for pinch in own.into_iter().take(pinches) {
            if let Some(split) = parent.split_pinch(&pinch, |_, _| ()) {
                results.push((format!("split at {:?}", pinch.passes), split));
            }
            if let Some(shortcut) = parent.shortcut_pinch(&pinch, |_, _| ()) {
                results.push((format!("shortcut at {:?}", pinch.passes), shortcut));
            }
        }
        results
    }

    // The loops of `child` (this solution with some loops replaced, the new ones `new`) with one more loop through the
    // face of degree above 6 that made them invalid (around the points `around`): loops of every axis sampled on this
    // solution's structure (`SPLIT_EXTRA_SAMPLES` per axis, see `LoopSampler::sample_new_loops`) from the best anchors
    // of the input faces nearest to the middles between those points, placed among `child`'s loops; the first with
    // which they are valid (loops left with fewer than 4 crossings removed), and that loop.
    fn with_extra_loop(&self, child: &Self, around: &[Vector3D], new: &[LoopID]) -> Option<(Self, Loop)> {
        let dual = self.dual.as_ref().ok()?;
        let mesh = &self.mesh_ref;
        let sampler = self.loop_sampler();
        let middle = around.iter().sum::<Vector3D>() / around.len().max(1) as f64;
        // Points inside the face: between its crossings, pulled toward its middle.
        let inside = around.iter().circular_tuple_windows().map(|(a, b)| (a + b) / 2. * 0.8 + middle * 0.2).collect_vec();
        let faces = mesh.face_ids();
        for axis in DIRECTIONS {
            for point in inside.iter().step_by((inside.len() / 3).max(1)) {
                let Some(face) = faces.iter().copied().min_by_key(|&f| OrderedFloat((mesh.position(f) - point).norm())) else {
                    continue;
                };
                let Some([edge, _]) = self.best_anchor_in_face(face, axis) else {
                    continue;
                };
                let start = (edge, sampler.crossing_count(edge) / 2);
                for ((edges, _, _), _) in sampler.sample_new_loops(dual, &[], axis, Some(start), SPLIT_EXTRA_SAMPLES, &HashSet::default()) {
                    let mut trial = child.clone_loop_state();
                    let Some(extra) = trial.add_path(&edges, axis, None) else {
                        continue;
                    };
                    let kept = new.iter().copied().chain([extra]).collect_vec();
                    if let Ok((dual, _)) = trial.dual_dropping_sparse(&kept) {
                        let l = trial.loops[extra].clone();
                        trial.dual = Ok(dual);
                        return Some((trial, l));
                    }
                }
            }
        }
        None
    }

    // The pairs of loops of one axis that bound a common region, with those regions.
    fn merge_pairs(&self) -> HashMap<(LoopID, LoopID), Vec<LoopRegionID>> {
        let mut pairs: HashMap<(LoopID, LoopID), Vec<LoopRegionID>> = HashMap::default();
        let Ok(dual) = self.dual.as_ref() else {
            return pairs;
        };
        let structure = &dual.loop_structure;
        for region in structure.face_ids() {
            let loops = structure.edges(region).map(|segment| dual.segment_to_loop(segment)).unique().sorted().collect_vec();
            for (i, &a) in loops.iter().enumerate() {
                for &b in &loops[i + 1..] {
                    if self.loops[a].direction == self.loops[b].direction {
                        pairs.entry((a, b)).or_default().push(region);
                    }
                }
            }
        }
        pairs
    }

    // Replace two loops that run side by side the same way (picked by the length of that, not tabu) by one loop
    // (`replace_by_one`, twice the cycles of `merge (2 to 1)`).
    fn flatten_pair(&mut self) -> Option<()> {
        let pairs = self.contacts().into_iter().filter(|contact| contact.same && contact.loops[0] != contact.loops[1] && !self.replacement_tabu(&contact.loops)).collect_vec();
        let k = pick_weighted(pairs.iter().enumerate().map(|(k, contact)| (k, contact.length)))?;
        self.replace_by_one(&pairs[k].loops, 2 * CYCLE_SAMPLES)
    }

    // Replace two neighboring loops of one axis, picked by their penalty (not tabu), by one loop (`replace_by_one`).
    #[doc(hidden)]
    pub fn merge_weighted(&mut self) -> Option<()> {
        let (a, b) = pick_weighted(self.merge_pairs().into_keys().filter(|&(a, b)| !self.replacement_tabu(&[a, b])).map(|(a, b)| ((a, b), self.loop_penalty(a) + self.loop_penalty(b))))?;
        self.replace_by_one(&[a, b], CYCLE_SAMPLES)
    }

    // Replace the loops `old` (of one axis) by one new loop: up to `tries` fixing cycles of their removal
    // (`LoopSampler::sample_new_loops`), sampled by their estimated cost, cheapest found first. The first with which
    // the structure is valid is added and the old loops removed, skipping one through the same edges as the first old
    // loop (see `Loop::exits`); the cycles of the others become tabu (on the structure they were found on). If none
    // is, replacing them is tabu.
    fn replace_by_one(&mut self, old: &[LoopID], tries: usize) -> Option<()> {
        let axis = self.loops[old[0]].direction;
        let old_exits = self.loops[old[0]].exits(&self.mesh_ref);
        let dual = self.dual.as_ref().ok()?;
        let (found, tabu) = (self.loop_sampler().sample_new_loops(dual, old, axis, None, tries, &HashSet::default()), dual.tabu().clone());
        for ((edges, _, gaps), cycle) in found {
            if loop_exits(&self.mesh_ref, &edges).into_iter().map(|i| edges[i]).eq(old_exits.iter().copied()) {
                continue;
            }
            let mut trial = self.clone_loop_state();
            if trial.add_path(&edges, axis, Some(gaps)).is_none() {
                continue;
            }
            for &id in old {
                trial.del_loop(id);
            }
            if trial.rebuild_dual() {
                *self = trial;
                return Some(());
            }
            tabu.insert(cycle);
        }
        tabu.insert(replacement(old));
        None
    }

    // Whether replacing these loops failed before on this loop structure (see `replace_by_one`).
    fn replacement_tabu(&self, old: &[LoopID]) -> bool {
        self.dual.as_ref().is_ok_and(|dual| dual.tabu().contains(&replacement(old)))
    }

    // Add a loop of a random axis through a badly aligned triangle (by penalty) or a point
    // of interest (`INTEREST`): the first valid of the loops from it along random cycles through its region
    // (`LoopSampler::sample_new_loops`), cheapest first. Returns whether one was added.
    fn add_sampled_loop(&mut self, parent: &Self, context: &MutationContext) -> bool {
        let axis = DIRECTIONS[rand::random_range(0..3)];
        let face = (rand::random::<f64>() >= INTEREST).then(|| parent.targets.as_deref().and_then(|targets| pick_proportional(targets))).flatten().or_else(|| context.sample_interest());
        let Some([edge, _]) = face.and_then(|face| self.best_anchor_in_face(face, axis)) else {
            return false;
        };
        let Ok(dual) = self.dual.as_ref() else {
            return false;
        };
        let sampler = self.loop_sampler();
        let gap = sampler.crossing_count(edge) / 2;
        let (found, tabu) = (sampler.sample_new_loops(dual, &[], axis, Some((edge, gap)), CYCLE_SAMPLES, &HashSet::default()), dual.tabu().clone());
        for ((edges, _, gaps), cycle) in found {
            if self.add_if_valid(&edges, axis, gaps) {
                return true;
            }
            tabu.insert(cycle);
        }
        false
    }

    // The penalty of a loop (the mean of the others for a new loop; 1 if unknown).
    fn loop_penalty(&self, loop_id: LoopID) -> f64 {
        let Some(penalties) = &self.loop_penalties else {
            return 1.;
        };
        penalties.get(&loop_id).copied().unwrap_or_else(|| penalties.values().sum::<f64>() / penalties.len().max(1) as f64)
    }

    // The penalty of every loop: the mean penalty of the polycube edges dual to its segments.
    pub(crate) fn compute_loop_penalties(&self) -> Option<HashMap<LoopID, f64>> {
        let dual = self.dual.as_ref().ok()?;
        let layout = self.layout.as_ref()?;
        let polycube = &layout.polycube_ref;
        let penalties = element_penalties(layout, &self.quality.weights);
        let structure = &dual.loop_structure;
        let corner = |region| polycube.region_to_vertex.get_by_left(&region).copied();
        let mut sums: HashMap<LoopID, (f64, usize)> = HashMap::default();
        for segment in structure.edge_ids() {
            let Some((edge, _)) = corner(structure.face(segment)).zip(corner(structure.face(structure.twin(segment)))).and_then(|(u, v)| polycube.structure.edge_between_verts(u, v)) else {
                continue;
            };
            let entry = sums.entry(dual.segment_to_loop(segment)).or_default();
            entry.0 += penalties.paths.get(&edge).copied().unwrap_or(0.);
            entry.1 += 1;
        }
        Some(sums.into_iter().map(|(loop_id, (sum, count))| (loop_id, sum / count.max(1) as f64)).collect())
    }

    // A random loop of the parent (prepared by `prepare_as_parent`) that is not tabu to replace, weighted by its penalty.
    fn badly_aligned_loop(&self) -> Option<LoopID> {
        pick_weighted(self.loops.keys().filter(|&loop_id| !self.replacement_tabu(&[loop_id])).map(|loop_id| (loop_id, self.loop_penalty(loop_id))))
    }

    // Connected regions of faces aligned worse than `FEATURE_ANGLE` (e.g., an ear mapped onto a body patch), by total
    // penalty, each with its faces nearest to its middle first.
    fn feature_regions(&self, targets: &[(FaceID, f64)]) -> Vec<(f64, Vec<FaceID>)> {
        let mesh = &self.mesh_ref;
        let threshold = self.quality.weights.fidelity * flattening_distortion(FEATURE_ANGLE.cos());
        let penalty: HashMap<FaceID, f64> = targets.iter().filter(|&&(face, w)| w > threshold * mesh.size(face)).copied().collect();
        let mut seen = HashSet::default();
        let mut regions = vec![];
        for &start in penalty.keys() {
            if !seen.insert(start) {
                continue;
            }
            let (mut stack, mut faces, mut total) = (vec![start], vec![], 0.);
            let (mut middle, mut area) = (Vector3D::zeros(), 0.);
            while let Some(face) = stack.pop() {
                faces.push(face);
                total += penalty[&face];
                middle += mesh.position(face) * mesh.size(face);
                area += mesh.size(face);
                for neighbor in mesh.neighbors(face) {
                    if penalty.contains_key(&neighbor) && seen.insert(neighbor) {
                        stack.push(neighbor);
                    }
                }
            }
            let middle = middle / area.max(1e-30);
            faces.sort_by_key(|&face| OrderedFloat((mesh.position(face) - middle).norm()));
            regions.push((total, faces));
        }
        regions.sort_by(|a, b| b.0.total_cmp(&a.0));
        regions
    }

    // A valid loop of the given axis (see `Solution::sample_valid_loop`) from the best anchor of the first of the faces
    // that has one; whether one was added.
    pub(crate) fn add_loop_from_faces(&mut self, faces: impl IntoIterator<Item = FaceID>, axis: Direction) -> bool {
        faces.into_iter().any(|face| self.best_anchor_in_face(face, axis).is_some_and(|[start, _]| self.sample_valid_loop(axis, Some(start), 2).is_some_and(|(edges, _, gaps)| self.add_if_valid(&edges, axis, gaps))))
    }

    // The move inside the face that is best aligned with the flow of the given axis (least cost per length).
    pub(crate) fn best_anchor_in_face(&self, face: FaceID, axis: Direction) -> Option<[EdgeID; 2]> {
        let graph = &self.flow_graphs.as_ref()?[axis as usize];
        let mesh = &self.mesh_ref;
        let edges = mesh.edges(face).collect_vec();
        let ranked = edges.iter().copied().cartesian_product(edges.clone()).filter(|(a, b)| a != b).filter_map(|(a, b)| Some(([a, b], OrderedFloat(*graph.moves.edge_weight(a, b)? / (mesh.position(b) - mesh.position(a)).norm().max(1e-12)))));
        ranked.min_by_key(|&(_, rank)| rank).map(|(anchor, _)| anchor)
    }
}

// Along a loop, by rank (from its first point, in its direction; see `LoopSegment`): the regions on both sides of every
// segment, and the loop it crosses where the segment starts.
fn crossings_along(dual: &Dual, loop_id: LoopID) -> Vec<(LoopRegionID, LoopRegionID, LoopID)> {
    let structure = &dual.loop_structure;
    structure
        .edge_ids()
        .into_iter()
        .filter(|&segment| dual.segment_to_loop(segment) == loop_id && dual.segment_to_orientation(segment) == Sign::Positive)
        .map(|segment| {
            let (_, rank, _) = dual.segment_key(segment);
            let (start, _) = dual.segment_to_endpoints(segment);
            let crossed = dual.intersection(start).loops.into_iter().find(|&other| other != loop_id).unwrap_or(loop_id);
            (rank, (structure.face(segment), structure.face(structure.twin(segment)), crossed))
        })
        .sorted_by_key(|&(rank, _)| rank)
        .map(|(_, along)| along)
        .collect()
}

/// Where a loop runs close to itself (see `Solution::pinches`).
#[doc(hidden)]
#[derive(Clone, Copy, Debug)]
pub struct Pinch {
    pub loop_id: LoopID,
    /// The two passes (segments by rank, see `crossings_along`), the first lower.
    pub passes: [usize; 2],
    /// The closest points of the two passes (indices of the points of the loop).
    pub points: [usize; 2],
    pub distance: f64,
    /// The shorter arc between the closest points over their distance.
    pub ratio: f64,
    /// With `Some(c)`, a crossing pinch: `passes` are the two crossings (by rank) of the loop with the loop `c`, around
    /// which it is cut (see `Solution::split_across`), and `points` its points nearest to them.
    pub across: Option<LoopID>,
}

// The index of the point of the loop (with these positions) where every segment of it starts (by rank).
fn pass_starts(dual: &Dual, loop_id: LoopID, points: &[Vector3D]) -> Vec<usize> {
    crossing_positions(dual, loop_id).into_iter().map(|x| (0..points.len()).min_by_key(|&s| OrderedFloat((points[s] - x).norm())).unwrap_or(0)).collect()
}

// The cuts of the loop of a pinch: around both closest points, the half-edges through which it enters faces (see
// `Loop::exits`) about the pinch distance before and after it along the loop (`[p-, p+, q-, q+]`; a cut may span
// crossings, which the bridges then cross), and the loops it crosses from `p+` to `q-` and from `q+` to `p-` (along
// the arcs that are kept), in order.
fn cut_pinch(mesh: &Mesh<INPUT>, l: &Loop, dual: &Dual, pinch: &Pinch, reach: bool) -> Option<([EdgeID; 4], [Vec<LoopID>; 2])> {
    let faces = l.segment_faces(mesh)?;
    let m = l.points.len();
    let (arc, total, at) = loop_arcs(mesh, l, dual, pinch.loop_id)?;
    let crossings = crossings_along(dual, pinch.loop_id).into_iter().zip(at).map(|((_, _, crossed), at)| (crossed, at)).collect_vec();
    let entry = |s: usize| if matches!(l.points[s], CurvePoint::Edge { .. }) { l.points[s].half_edge_in(mesh, faces[(s + m - 1) % m]).map(|e| mesh.twin(e)) } else { None };
    let ahead = |from: f64, to: f64| (to - from).rem_euclid(total);
    let points = l.positions(mesh);
    let offset = |at: usize, s: usize, sign: f64| if sign > 0. { ahead(arc[at], arc[s]) } else { ahead(arc[s], arc[at]) };
    // Half the shorter arc between the two passes: no cut reaches farther.
    let half = pinch.ratio * pinch.distance / 2.;
    // How far (arc length) to cut from point `at`, before it (`-1`) or after it (`1`): with `reach`, as long as the
    // loop stays within `PINCH_REACH` times the pinch distance of its part around point `other` (within `half`);
    // else the pinch distance.
    let extent = |at: usize, other: usize, sign: f64| {
        if !reach {
            return pinch.distance;
        }
        let near = (0..m).filter(|&s| ahead(arc[other], arc[s]).min(ahead(arc[s], arc[other])) < half).collect_vec();
        let mut extent = 0.;
        for k in 1..m {
            let s = if sign > 0. { (at + k) % m } else { (at + m - k) % m };
            if offset(at, s, sign) >= half || near.iter().all(|&t| (points[t] - points[s]).norm() > PINCH_REACH * pinch.distance) {
                break;
            }
            extent = offset(at, s, sign);
        }
        extent.max(pinch.distance)
    };
    // The point with an entry nearest to that far from point `at`; with `reach`, the farthest one before the first
    // crossing beyond that (so whole segments are cut out), if that lies within `half`.
    let cut = |at: usize, other: usize, sign: f64| {
        let target = extent(at, other, sign);
        let beyond = reach.then(|| crossings.iter().map(|&(_, x)| if sign > 0. { ahead(arc[at], x) } else { ahead(x, arc[at]) }).filter(|&x| x > target && x < half).min_by(f64::total_cmp)).flatten();
        let points = (0..m).filter(|&s| entry(s).is_some()).map(|s| (s, offset(at, s, sign))).filter(|&(_, offset)| offset > 0. && offset < total / 2.);
        match beyond {
            Some(limit) => points.filter(|&(_, offset)| offset < limit).max_by(|x, y| x.1.total_cmp(&y.1)).map(|(s, _)| s),
            None => points.min_by(|x, y| (x.1 - target).abs().total_cmp(&(y.1 - target).abs())).map(|(s, _)| s),
        }
    };
    let [p, q] = pinch.points;
    let (p_minus, p_plus, q_minus, q_plus) = (cut(p, q, -1.)?, cut(p, q, 1.)?, cut(q, p, -1.)?, cut(q, p, 1.)?);
    // The two cuts must not overlap: p- < p+ < q- < q+ around the loop.
    let order = [p_plus, q_minus, q_plus].map(|s| ahead(arc[p_minus], arc[s]));
    if order[0] <= 0. || !order.is_sorted_by(|a, b| a < b) {
        return None;
    }
    let crossed = |from: usize, to: usize| crossings.iter().filter(|&&(_, at)| ahead(arc[from], at) < ahead(arc[from], arc[to])).sorted_by(|x, y| ahead(arc[from], x.1).total_cmp(&ahead(arc[from], y.1))).map(|&(crossed, _)| crossed).collect_vec();
    Some(([p_minus, p_plus, q_minus, q_plus].map(|s| entry(s).unwrap_or_default()), [crossed(p_plus, q_minus), crossed(q_plus, p_minus)]))
}

// The arc length of every point of a loop from its first point, its length, and where along it (arc length) it
// crosses the other loops (by rank, as `crossings_along`; on the nearest piece).
fn loop_arcs(mesh: &Mesh<INPUT>, l: &Loop, dual: &Dual, loop_id: LoopID) -> Option<(Vec<f64>, f64, Vec<f64>)> {
    let points = l.positions(mesh);
    let m = points.len();
    let mut arc = vec![0.];
    for (p, q) in points.iter().circular_tuple_windows() {
        arc.push(arc[arc.len() - 1] + (q - p).norm());
    }
    let total = arc.pop()?;
    let at = crossing_positions(dual, loop_id)
        .into_iter()
        .map(|x| {
            (0..m)
                .map(|s| {
                    let (a, b) = (points[s], points[(s + 1) % m]);
                    let length = (b - a).norm();
                    let t = if length > 0. { ((x - a).dot(&(b - a)) / (length * length)).clamp(0., 1.) } else { 0. };
                    ((a + (b - a) * t - x).norm(), arc[s] + t * length)
                })
                .min_by(|x, y| x.0.total_cmp(&y.0))
                .map_or(0., |(_, at)| at)
        })
        .collect();
    Some((arc, total, at))
}

// The half-edges through which a loop enters faces (see `Loop::exits`) nearest before and after its crossings `k1`
// and `k2` (by rank), between its neighboring crossings: `[before k1, after k1, before k2, after k2]`.
fn cut_around(mesh: &Mesh<INPUT>, l: &Loop, dual: &Dual, loop_id: LoopID, [k1, k2]: [usize; 2]) -> Option<[EdgeID; 4]> {
    let entry = |k: usize, after: bool| point_beside(mesh, l, dual, loop_id, k, after).and_then(|s| half_edge_at(mesh, l, s, true));
    Some([entry(k1, false)?, entry(k1, true)?, entry(k2, false)?, entry(k2, true)?])
}

/// Two loops of one axis to be replaced by one (see `Solution::joins`): it follows the first from `stretches[0][1]`
/// forward to `stretches[0][0]`, then the second from `stretches[1][1]` forward to `stretches[1][0]` (indices of
/// their points), with bridges between those ends, which lie close together; the rest of both is dropped.
#[doc(hidden)]
#[derive(Clone, Copy, Debug)]
pub struct Join {
    pub loops: [LoopID; 2],
    pub stretches: [[usize; 2]; 2],
    /// The length of the stretches along which the two run close together.
    pub length: f64,
    /// Where the new loop switches from one to the other (on the first).
    pub ends: [Vector3D; 2],
}

// The maximal stretches of a closed polyline (as `(start, end, length)`, indices of its points from start to end going
// forward) whose points have a value, up to `JOIN_SLACK` points in a row without; none if all have one.
fn stretches_of(values: &[Option<usize>], points: &[Vector3D]) -> Vec<(usize, usize, f64)> {
    let m = values.len();
    let Some(gap) = (0..m).find(|&s| values[s].is_none()) else {
        return vec![];
    };
    let mut stretches = vec![];
    let mut walked = 0;
    while walked < m {
        let start = (gap + walked) % m;
        if values[start].is_none() {
            walked += 1;
            continue;
        }
        let (mut end, mut misses, mut length, mut k) = (start, 0, 0., 1);
        while walked + k < m && misses <= JOIN_SLACK {
            let next = (start + k) % m;
            if values[next].is_some() {
                length += (points[next] - points[end]).norm();
                end = next;
                misses = 0;
            } else {
                misses += 1;
            }
            k += 1;
        }
        stretches.push((start, end, length));
        walked += (end + m - start) % m + 1;
    }
    stretches
}

// The loops crossed strictly between ranks `from` and `to` (going forward) along a loop (see `intersections_along`).
fn crossed_between(along: &[(LoopIntersectionID, LoopID)], from: usize, to: usize) -> Vec<LoopID> {
    let len = along.len();
    (1..(to + len - from) % len).map(|k| along[(from + k) % len].1).collect()
}

// The point of a loop on an input edge nearest before (or after) its crossing `k` (by rank), between its neighboring
// crossings.
fn point_beside(mesh: &Mesh<INPUT>, l: &Loop, dual: &Dual, loop_id: LoopID, k: usize, after: bool) -> Option<usize> {
    let (arc, total, at) = loop_arcs(mesh, l, dual, loop_id)?;
    let n = at.len();
    let ahead = |from: f64, to: f64| (to - from).rem_euclid(total);
    (0..l.points.len())
        .filter(|&s| matches!(l.points[s], CurvePoint::Edge { .. }))
        .filter_map(|s| {
            let (offset, limit) = if after { (ahead(at[k], arc[s]), ahead(at[k], at[(k + 1) % n])) } else { (ahead(arc[s], at[k]), ahead(at[(k + n - 1) % n], at[k])) };
            (offset > 0. && (n == 1 || offset < limit)).then_some((s, offset))
        })
        .min_by(|x, y| x.1.total_cmp(&y.1))
        .map(|(s, _)| s)
}

// The half-edge of the face that a loop enters at its point `s` on an input edge (or, with `entering` false, of the
// face it leaves there; see `Loop::exits`).
fn half_edge_at(mesh: &Mesh<INPUT>, l: &Loop, s: usize, entering: bool) -> Option<EdgeID> {
    let faces = l.segment_faces(mesh)?;
    let exit = l.points[s].half_edge_in(mesh, faces[(s + l.points.len() - 1) % l.points.len()])?;
    Some(if entering { mesh.twin(exit) } else { exit })
}

// Along a loop, by rank: the intersection where every segment starts, and the loop it crosses there.
fn intersections_along(dual: &Dual, loop_id: LoopID) -> Vec<(LoopIntersectionID, LoopID)> {
    let structure = &dual.loop_structure;
    structure
        .edge_ids()
        .into_iter()
        .filter(|&segment| dual.segment_to_loop(segment) == loop_id && dual.segment_to_orientation(segment) == Sign::Positive)
        .map(|segment| {
            let (start, _) = dual.segment_to_endpoints(segment);
            let crossed = dual.intersection(start).loops.into_iter().find(|&other| other != loop_id).unwrap_or(loop_id);
            (dual.segment_key(segment).1, (start, crossed))
        })
        .sorted_by_key(|&(rank, _)| rank)
        .map(|(_, along)| along)
        .collect()
}

// Along a loop, by rank (as `crossings_along`): where every segment starts.
fn crossing_positions(dual: &Dual, loop_id: LoopID) -> Vec<Vector3D> {
    let structure = &dual.loop_structure;
    structure
        .edge_ids()
        .into_iter()
        .filter(|&segment| dual.segment_to_loop(segment) == loop_id && dual.segment_to_orientation(segment) == Sign::Positive)
        .map(|segment| (dual.segment_key(segment).1, dual.intersection(dual.segment_to_endpoints(segment).0).position))
        .sorted_by_key(|&(rank, _)| rank)
        .map(|(_, position)| position)
        .collect()
}

// For every loop, the loops it touches: those bounding a common region with it.
fn touching_loops(dual: &Dual) -> HashMap<LoopID, HashSet<LoopID>> {
    let structure = &dual.loop_structure;
    let mut touching: HashMap<LoopID, HashSet<LoopID>> = HashMap::default();
    for region in structure.face_ids() {
        let loops = structure.edges(region).map(|segment| dual.segment_to_loop(segment)).unique().collect_vec();
        for &a in &loops {
            touching.entry(a).or_default().extend(loops.iter().copied().filter(|&b| b != a));
        }
    }
    touching
}

// The tabu entry of replacing these loops (sorted, as in `Tabu`).
fn replacement(old: &[LoopID]) -> Tabu {
    Tabu::Replacement(old.iter().copied().sorted().collect())
}
