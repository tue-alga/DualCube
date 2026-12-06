//! The new loops that can replace removed loops: the directed cycles of a new loop through the loop regions left
//! after removing them (merged across the removed loops) that make the loop structure valid again (conditions 1 to 4
//! of the polycube loop structure, and at least 4 intersections per loop; condition 5, the acyclic level graphs, is
//! checked when the structure is rebuilt), as a tree of all such cycles through one region (`Merged::fixing_tree`), to
//! sample from.

use crate::dual::{Dual, LoopRegionID, LoopSegmentID};
use crate::loops::LoopID;
use crate::prelude::*;

/// A side of a merged region: consecutive segments of one loop along its boundary (fused where they met the removed
/// loops), with the label of that loop.
#[derive(Clone, Debug)]
pub(crate) struct Side {
    pub(crate) loop_id: LoopID,
    pub(crate) label: (Direction, Sign),
    // Its half-edges, in order along the boundary.
    pub(crate) segments: Vec<LoopSegmentID>,
}

/// The loop regions after removing some loops, merged across them, for a new loop of `axis`.
#[derive(Debug)]
pub(crate) struct Merged {
    pub(crate) axis: Direction,
    pub(crate) removed: Vec<LoopID>,
    /// The sides of every merged region, in order along its boundary.
    pub(crate) regions: Vec<Vec<Side>>,
    /// The merged region and side of every half-edge that is not removed.
    region_of: HashMap<LoopSegmentID, (usize, usize)>,
    /// The merged region of every region.
    pub(crate) of_region: HashMap<LoopRegionID, usize>,
    /// Whether every merged region is invalid by itself.
    pub(crate) broken: Vec<bool>,
    /// The intersections every remaining loop keeps.
    pub(crate) kept: HashMap<LoopID, usize>,
}

/// The fixing cycles through a merged region, as a tree of their prefixes: every node (a merged region entered through
/// a side; one root per side of the region) with its steps (the side left through, and the next node, or `None` for
/// back to its root), and the roots with steps. Each cycle visits a region at most once; branches that do not return
/// are left out as they are found. Bounded: at most `NODES` nodes, `EXPANSIONS` expansions.
#[derive(Debug, Default)]
pub(crate) struct FixingTree {
    pub(crate) nodes: Vec<(usize, usize)>,
    pub(crate) steps: Vec<Vec<(usize, Option<usize>)>>,
    pub(crate) roots: Vec<usize>,
}

impl Merged {
    /// The merged regions after removing `removed`, or `None` if one is not a disk.
    pub(crate) fn new(dual: &Dual, removed: &[LoopID], axis: Direction) -> Option<Self> {
        let structure = &dual.loop_structure;
        let gone = |segment: LoopSegmentID| removed.contains(&dual.segment_to_loop(segment));

        // Condition 4 (as in `check_removal`): no removed segment merges two regions already merged by others.
        let faces = structure.face_ids();
        let index = ids::DenseIndex::of(&faces);
        let mut merged = petgraph::unionfind::UnionFind::new(faces.len());
        for segment in structure.edge_ids() {
            let twin = structure.twin(segment);
            if !gone(segment) || segment.raw() > twin.raw() {
                continue;
            }
            if !merged.union(index[&structure.face(segment)], index[&structure.face(twin)]) {
                return None;
            }
        }

        // The boundary of every merged region: with the removed loops' segments skipped (continuing in the region on
        // the other side), with consecutive segments of one loop fused into sides.
        let mut region_of: HashMap<LoopSegmentID, (usize, usize)> = HashMap::default();
        let mut regions: Vec<Vec<Side>> = vec![];
        let mut walked: HashSet<LoopSegmentID> = HashSet::default();
        for start in structure.edge_ids() {
            if gone(start) || walked.contains(&start) {
                continue;
            }
            let mut boundary = vec![];
            let mut current = start;
            loop {
                walked.insert(current);
                boundary.push(current);
                let mut next = structure.next(current);
                while gone(next) {
                    next = structure.next(structure.twin(next));
                }
                if next == start {
                    break;
                }
                if boundary.len() > structure.nr_edges() {
                    return None;
                }
                current = next;
            }
            let n = boundary.len();
            let loop_of = |segment: LoopSegmentID| dual.segment_to_loop(segment);
            let offset = (0..n).find(|&i| loop_of(boundary[i]) != loop_of(boundary[(i + n - 1) % n])).unwrap_or(0);
            boundary.rotate_left(offset);
            let index = regions.len();
            let mut sides: Vec<Side> = vec![];
            for &segment in &boundary {
                let id = loop_of(segment);
                if sides.last().is_none_or(|side| side.loop_id != id) {
                    sides.push(Side { loop_id: id, label: (dual.segment_to_direction(segment), dual.segment_to_orientation(segment)), segments: vec![] });
                }
                sides.last_mut()?.segments.push(segment);
                region_of.insert(segment, (index, sides.len() - 1));
            }
            regions.push(sides);
        }
        let of_region = faces
            .iter()
            .filter_map(|&face| {
                let kept = structure.edges(face).find(|&segment| !gone(segment))?;
                Some((face, region_of[&kept].0))
            })
            .collect();
        let broken = regions.iter().map(|sides| sides.len() < 3 || !sides.iter().map(|side| side.label).all_unique()).collect();
        let mut kept: HashMap<LoopID, usize> = dual.loops_ref.keys().filter(|l| !removed.contains(l)).map(|l| (l, 0)).collect();
        for intersection in dual.intersections.values() {
            if intersection.loops.iter().any(|l| removed.contains(l)) {
                continue;
            }
            for l in intersection.loops {
                *kept.entry(l).or_default() += 1;
            }
        }
        Some(Self { axis, removed: removed.to_vec(), regions, region_of, of_region, broken, kept })
    }

    /// The merged region and side across a side: those of the twin of its first half-edge.
    pub(crate) fn across(&self, dual: &Dual, region: usize, side: usize) -> (usize, usize) {
        self.region_of[&dual.loop_structure.twin(self.regions[region][side].segments[0])]
    }

    /// Whether a new loop may enter `region` through side `entry` and leave through side `exit`: both parts (entry to
    /// exit, exit to entry, each with the pieces of both and the new segment) have distinct labels.
    pub(crate) fn passes(&self, region: usize, entry: usize, exit: usize) -> bool {
        let axis = self.axis;
        let sides = &self.regions[region];
        let n = sides.len();
        if entry == exit || sides[entry].label.0 == axis || sides[exit].label.0 == axis {
            return false;
        }
        let arc = |from: usize, to: usize, new: Sign| {
            let mut labels = vec![(axis, new)];
            let mut i = from;
            loop {
                labels.push(sides[i].label);
                if i == to {
                    break;
                }
                i = (i + 1) % n;
            }
            labels.iter().all_unique()
        };
        arc(entry, exit, Sign::Negative) && arc(exit, entry, Sign::Positive)
    }

    // Whether a closed cycle (through the nodes `path`, leaving them through the sides `exits`) fixes the structure: it
    // visits every broken region, crosses at least 4 loops, and every loop keeps at least 4 intersections.
    fn fixes(&self, path: &[(usize, usize)], exits: &[usize]) -> bool {
        let mut crossed: HashMap<LoopID, usize> = HashMap::default();
        for (&(region, _), &exit) in path.iter().zip(exits) {
            *crossed.entry(self.regions[region][exit].loop_id).or_default() += 1;
        }
        self.broken.iter().enumerate().all(|(r, &b)| !b || path.iter().any(|&(region, _)| region == r)) && exits.len() >= 4 && self.kept.iter().all(|(l, &k)| k + crossed.get(l).copied().unwrap_or(0) >= 4)
    }

    /// The fixing cycles through merged region `start` (see `FixingTree`).
    pub(crate) fn fixing_tree(&self, dual: &Dual, start: usize) -> FixingTree {
        let mut grow = Grow { merged: self, dual, tree: FixingTree::default(), path: vec![], exits: vec![], expansions: 0 };
        for entry in 0..self.regions[start].len() {
            let root = grow.tree.nodes.len();
            grow.tree.nodes.push((start, entry));
            grow.tree.steps.push(vec![]);
            grow.path = vec![(start, entry)];
            if grow.grow(root) {
                grow.tree.roots.push(root);
            }
        }
        grow.tree
    }

    /// The merged regions next to the removed loops.
    pub(crate) fn along_removed(&self, dual: &Dual) -> Vec<usize> {
        let structure = &dual.loop_structure;
        let mut regions = structure.edge_ids().into_iter().filter(|&segment| self.removed.contains(&dual.segment_to_loop(segment))).filter_map(|segment| self.of_region.get(&structure.face(segment)).copied()).collect_vec();
        regions.sort_unstable();
        regions.dedup();
        regions
    }
}

// The growth of a `FixingTree`: the path to the current node, and the sides it left its nodes through.
struct Grow<'m> {
    merged: &'m Merged,
    dual: &'m Dual,
    tree: FixingTree,
    path: Vec<(usize, usize)>,
    exits: Vec<usize>,
    expansions: usize,
}

impl Grow<'_> {
    // Grows the cycles on from `node` (the last of the path); whether any returns to the root.
    fn grow(&mut self, node: usize) -> bool {
        const NODES: usize = 4096;
        const EXPANSIONS: usize = 200_000;
        let (merged, (region, entry)) = (self.merged, self.path[self.path.len() - 1]);
        let mut reaches = false;
        for exit in (0..merged.regions[region].len()).filter(|&exit| merged.passes(region, entry, exit)) {
            let next = merged.across(self.dual, region, exit);
            if next.0 == self.path[0].0 {
                if next == self.path[0] && merged.fixes(&self.path, &[&self.exits[..], &[exit]].concat()) {
                    self.tree.steps[node].push((exit, None));
                    reaches = true;
                }
                continue;
            }
            if self.tree.nodes.len() >= NODES || self.expansions >= EXPANSIONS || self.path.iter().any(|&(r, _)| r == next.0) {
                continue;
            }
            self.expansions += 1;
            let child = self.tree.nodes.len();
            self.tree.nodes.push(next);
            self.tree.steps.push(vec![]);
            self.path.push(next);
            self.exits.push(exit);
            if self.grow(child) {
                self.tree.steps[node].push((exit, Some(child)));
                reaches = true;
            } else {
                // (Nothing after `child` returns either.)
                self.tree.nodes.truncate(child);
                self.tree.steps.truncate(child);
            }
            self.path.pop();
            self.exits.pop();
        }
        reaches
    }
}
