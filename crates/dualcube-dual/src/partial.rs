//! The combinatorial topology of loops that need not form a valid dual structure yet (crossings, regions with
//! holes), to check that a drawing of loops matches a template up to correspondence.

use crate::arrangement::Arrangement;
use crate::prelude::*;
use crate::prelude::{Loop, LoopID, PropertyViolationError};
use slotmap::SlotMap;

/// Identifies another topology's regions and crossings, indexed by this topology's.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Correspondence {
    pub regions: Vec<usize>,
    pub crossings: Vec<usize>,
}

/// The combinatorics of a set of loops on the surface, which need not form a valid dual structure yet.
#[derive(Clone, Debug)]
pub struct PartialTopology {
    /// The crossings (indices into `crossings`) of every loop, in order along it.
    pub along: HashMap<LoopID, Vec<usize>>,
    pub crossings: Vec<[LoopID; 2]>,
    pub regions: usize,
    // The regions left and right of the piece of a loop after its `i`-th crossing (or of a loop without crossings).
    #[doc(hidden)]
    pub sides: HashMap<(LoopID, usize), [usize; 2]>,
    // Whether the second loop of every crossing crosses the first from right to left.
    #[doc(hidden)]
    pub positive: Vec<bool>,
    // The Euler characteristic of every region, so regions with holes or handles are told apart.
    chi: Vec<i64>,
}

impl PartialTopology {
    pub fn new(mesh: &Mesh<INPUT>, loops: &SlotMap<LoopID, Loop>) -> Result<Self, PropertyViolationError> {
        Self::from_arrangement(&Arrangement::new(mesh, loops)?)
    }

    pub(crate) fn from_arrangement(arrangement: &Arrangement) -> Result<Self, PropertyViolationError> {
        let components = arrangement.components();
        let chi = arrangement.region_euler(&components);
        let mut sides = HashMap::default();
        let (crossings, positive) = (0..arrangement.crossings.len()).map(|i| arrangement.crossing_loops(i)).unzip();
        for (&id, along) in &arrangement.loop_crossings {
            if along.is_empty() {
                let cells = arrangement.isolated_sides(id).ok_or(PropertyViolationError::UnknownError)?;
                sides.insert((id, 0), cells.map(|c| components.cells[c]));
            } else {
                for (i, &crossing) in along.iter().enumerate() {
                    let cells = arrangement.cells_after_crossing(id, crossing).ok_or(PropertyViolationError::UnknownError)?;
                    sides.insert((id, i), cells.map(|c| components.cells[c]));
                }
            }
        }
        Ok(Self { along: arrangement.loop_crossings.clone(), crossings, positive, sides, regions: components.count, chi })
    }

    /// Exact topology of closed loops in a loop map.
    pub fn from_map(map: &crate::loop_map::LoopMap) -> Self {
        use crate::loop_map::{Piece, Point};
        let (region, regions) = map.regions();
        let chi = map.euler(&region, regions);
        let chains = map.chains();
        let mut index = HashMap::default();
        let mut crossings = Vec::new();
        let mut positive = Vec::new();
        let mut along = HashMap::default();
        let mut sides = HashMap::default();
        let mut ids: Vec<_> = chains.keys().copied().collect();
        ids.sort();
        for &id in &ids {
            let chain = &chains[&id];
            let mut list = vec![];
            for &h in chain {
                let v = map.halves[h].origin;
                if map.points[v] != Point::Crossing {
                    continue;
                }
                let c = *index.entry(v).or_insert_with(|| {
                    // The other loop's direction, counterclockwise from this one's.
                    let out = map.outgoing(v);
                    let p = out.iter().position(|&o| o == h).unwrap();
                    let (other, forward) = (1..out.len())
                        .find_map(|d| match map.halves[out[(p + d) % out.len()]].piece {
                            Piece::Loop(l, f) if l != id => Some((l, f)),
                            _ => None,
                        })
                        .unwrap();
                    crossings.push([id, other]);
                    positive.push(forward);
                    crossings.len() - 1
                });
                sides.insert(
                    (id, list.len()),
                    [
                        region[map.halves[h].face],
                        region[map.halves[map.halves[h].twin].face],
                    ],
                );
                list.push(c);
            }
            if list.is_empty() {
                let h = chain[0];
                sides.insert(
                    (id, 0),
                    [
                        region[map.halves[h].face],
                        region[map.halves[map.halves[h].twin].face],
                    ],
                );
            }
            along.insert(id, list);
        }
        Self {
            along,
            crossings,
            regions,
            sides,
            positive,
            chi,
        }
    }

    /// The Euler characteristic of every region.
    #[must_use]
    pub fn euler(&self) -> &[i64] {
        &self.chi
    }

    /// Reverse one loop's traversal without changing its geometry or rebuilding the arrangement.
    pub fn reverse_loop(&mut self, id: LoopID) {
        let along = self.along.get_mut(&id).expect("loop belongs to this topology");
        if along.is_empty() {
            self.sides.get_mut(&(id, 0)).unwrap().swap(0, 1);
            return;
        }
        let count = along.len();
        let sides: Vec<_> = (0..count).map(|i| self.sides[&(id, i)]).collect();
        for &crossing in along.iter() {
            self.positive[crossing] = !self.positive[crossing];
        }
        along.reverse();
        for i in 0..count {
            // After a reversed crossing is the interval before its original occurrence.
            let [left, right] = sides[(2 * count - 2 - i) % count];
            self.sides.insert((id, i), [right, left]);
        }
    }

    /// Exact correspondence preserving loop IDs, orientation, boundary cycles, and region genus.
    /// Cyclic starting points along loops and unmarked crossing IDs may differ.
    pub fn equivalent(&self, other: &Self) -> bool {
        !self.correspondences(other, 1).is_empty()
    }

    /// Bounded alternatives for symmetric partial arrangements.
    pub fn correspondences(&self, other: &Self, limit: usize) -> Vec<Correspondence> {
        if self.regions != other.regions || self.crossings.len() != other.crossings.len() || self.along.len() != other.along.len() || self.along.iter().any(|(id, a)| other.along.get(id).is_none_or(|b| a.len() != b.len())) {
            return vec![];
        }
        let mut regions = vec![None; self.regions];
        for (&id, along) in &self.along {
            if along.is_empty() && !self.match_sides(other, self.sides[&(id, 0)], other.sides[&(id, 0)], &mut regions) {
                return vec![];
            }
        }
        let mut result = Vec::new();
        self.match_crossings(other, vec![None; self.crossings.len()], regions, limit, &mut result);
        result
    }

    /// Crossing partners and outgoing old regions along one newly inserted loop.
    pub fn insertion_itinerary(mesh: &Mesh<INPUT>, before: &SlotMap<LoopID, Loop>, after: &SlotMap<LoopID, Loop>, id: LoopID) -> Result<Vec<(LoopID, usize)>, PropertyViolationError> {
        let old = Arrangement::new(mesh, before)?;
        let components = old.components().cells;
        let new = Arrangement::new(mesh, after)?;
        new.loop_crossings[&id]
            .iter()
            .map(|&crossing| {
                let ([a, b], _) = new.crossing_loops(crossing);
                let partner = if a == id { b } else { a };
                let region = new.region_after_in(&old, &components, id, crossing).ok_or(PropertyViolationError::UnknownError)?;
                Ok((partner, region))
            })
            .collect()
    }

    fn match_sides(&self, other: &Self, a: [usize; 2], b: [usize; 2], map: &mut [Option<usize>]) -> bool {
        for (a, b) in a.into_iter().zip(b) {
            if self.chi[a] != other.chi[b] {
                return false;
            }
            match map[a] {
                Some(old) if old == b => {}
                None if !map.contains(&Some(b)) => map[a] = Some(b),
                _ => return false,
            }
        }
        true
    }

    fn match_crossings(&self, other: &Self, map: Vec<Option<usize>>, regions: Vec<Option<usize>>, limit: usize, results: &mut Vec<Correspondence>) {
        if results.len() >= limit {
            return;
        }
        let Some(start) = map.iter().position(Option::is_none) else {
            let mut result = regions;
            for i in 0..result.len() {
                if result[i].is_none() {
                    let Some(j) = (0..other.regions).find(|&j| !result.contains(&Some(j)) && self.chi[i] == other.chi[j]) else {
                        return;
                    };
                    result[i] = Some(j);
                }
            }
            let result = Correspondence { regions: result.into_iter().map(Option::unwrap).collect(), crossings: map.into_iter().map(Option::unwrap).collect() };
            if !results.contains(&result) {
                results.push(result);
            }
            return;
        };
        for target in 0..other.crossings.len() {
            if map.contains(&Some(target)) {
                continue;
            }
            let (mut mapping, mut region_mapping) = (map.clone(), regions.clone());
            if self.propagate(other, (start, target), &mut mapping, &mut region_mapping) {
                self.match_crossings(other, mapping, region_mapping, limit, results);
            }
            if results.len() >= limit {
                return;
            }
        }
    }

    // Map crossing `a` to `b`, and then the crossings that follow along both of their loops. False if impossible.
    fn propagate(&self, other: &Self, (a, b): (usize, usize), map: &mut [Option<usize>], regions: &mut [Option<usize>]) -> bool {
        let mut pending = vec![(a, b)];
        while let Some((a, b)) = pending.pop() {
            if let Some(old) = map[a] {
                if old != b {
                    return false;
                }
                continue;
            }
            let (pair, target) = (self.crossings[a], other.crossings[b]);
            let same = pair == target && self.positive[a] == other.positive[b];
            let swapped = pair == [target[1], target[0]] && self.positive[a] != other.positive[b];
            if map.contains(&Some(b)) || !(same || swapped) {
                return false;
            }
            map[a] = Some(b);
            for id in pair {
                let (from, to) = (&self.along[&id], &other.along[&id]);
                let i = from.iter().position(|&c| c == a).unwrap();
                let j = to.iter().position(|&c| c == b).unwrap();
                if !self.match_sides(other, self.sides[&(id, i)], other.sides[&(id, j)], regions) {
                    return false;
                }
                pending.push((from[(i + 1) % from.len()], to[(j + 1) % to.len()]));
            }
        }
        true
    }
}
