//! A* search ([Hart, Nilsson & Raphael 1968](https://doi.org/10.1109/TSSC.1968.300136)) and Dijkstra's algorithm
//! ([Dijkstra 1959](https://doi.org/10.1007/BF01386390)) over implicit graphs: the graph is a successor function, so
//! the nodes can be any hashable values. [`Landmarks`] gives tight A* bounds for a fixed graph (ALT), and
//! [`shortest_paths`] the distances from sources to every node of a graph with nodes `0..n`.
//!
//! A [`Search`] keeps its buffers between runs, so repeated searches do not allocate. Every node is stored once, with
//! its cost, its heuristic (evaluated once per node), its parent and the label of the edge it was reached by; the
//! successor function sees that label, so it can depend on how a node was reached. A hash table maps every node to
//! its index and current cost, so a step to a node that was reached at least as cheaply before touches only the
//! table. The open list is a binary heap without decrease-key: an improved node is pushed again and its stale entries
//! are skipped, which is usually faster ([Chen et al. 2007](https://www.cs.utexas.edu/~ramach/papers/TR-07-54.pdf)).
//! Ties of the estimate go to the larger cost, the node closer to the goal
//! ([Asai & Fukunaga 2016](https://doi.org/10.1609/aaai.v30i1.10093)).
//!
//! ```
//! // The cheapest path from 1 to 13 by steps of +1 (cost 1) and *2 (cost 3).
//! let mut search = fastar::Search::new();
//! let path = search
//!     .run([(1u32, 0u32)], |&n, _, out: &mut Vec<_>| out.extend([(n + 1, 1, ()), (n * 2, 3, ())]), |_| 0, |&n| n == 13)
//!     .unwrap();
//! assert_eq!(path.cost, 9);
//! assert_eq!(path.nodes, [1, 2, 3, 6, 12, 13]);
//! ```

mod dense;
mod landmarks;

pub use dense::{ShortestPaths, shortest_paths};
pub use landmarks::Landmarks;

use hashbrown::HashTable;
use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::hash::{BuildHasher, Hash};

/// A path cost: non-negative and totally ordered (no NaN), with a sum.
pub trait Cost: Copy + PartialOrd {
    const ZERO: Self;
    #[must_use]
    fn plus(self, other: Self) -> Self;
}

macro_rules! cost {
    ($($t:ty: $zero:expr),*) => {$(
        impl Cost for $t {
            const ZERO: Self = $zero;
            #[inline(always)]
            fn plus(self, other: Self) -> Self {
                self + other
            }
        }
    )*};
}
cost!(f32: 0., f64: 0., u8: 0, u16: 0, u32: 0, u64: 0, u128: 0, usize: 0, i8: 0, i16: 0, i32: 0, i64: 0, i128: 0, isize: 0);

/// Pairs compare lexicographically: the second cost breaks ties of the first.
impl<A: Cost, B: Cost> Cost for (A, B) {
    const ZERO: Self = (A::ZERO, B::ZERO);
    #[inline(always)]
    fn plus(self, other: Self) -> Self {
        (self.0.plus(other.0), self.1.plus(other.1))
    }
}

/// Why a search found no path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// No reachable node is a goal.
    NoPath,
    /// The search expanded or reached more nodes than its limit.
    Limit,
}

/// A cheapest path: its nodes from a start to a goal, the labels of its edges (one fewer), and its cost.
#[derive(Clone, Debug, PartialEq)]
pub struct Path<N, C, E> {
    pub nodes: Vec<N>,
    pub edges: Vec<E>,
    pub cost: C,
}

struct Record<N, C, E> {
    node: N,
    g: C,
    h: C,
    parent: u32,
    edge: Option<E>,
}

// An entry of the open list: the estimate and cost of a node when it was pushed.
struct Open<C> {
    f: C,
    g: C,
    index: u32,
}

// The heap pops the greatest: the smallest estimate, then the largest cost.
impl<C: Cost> Ord for Open<C> {
    #[inline(always)]
    fn cmp(&self, other: &Self) -> Ordering {
        if self.f < other.f {
            Ordering::Greater
        } else if other.f < self.f {
            Ordering::Less
        } else if self.g > other.g {
            Ordering::Greater
        } else if self.g < other.g {
            Ordering::Less
        } else {
            Ordering::Equal
        }
    }
}

impl<C: Cost> PartialOrd for Open<C> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl<C: Cost> PartialEq for Open<C> {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl<C: Cost> Eq for Open<C> {}

const NONE: u32 = u32::MAX;

/// A reusable search over nodes `N` with costs `C` and edge labels `E`.
pub struct Search<N, C, E = ()> {
    records: Vec<Record<N, C, E>>,
    open: BinaryHeap<Open<C>>,
    // Every reached node, its index and its current cost.
    table: HashTable<(N, u32, C)>,
    successors: Vec<(N, C, E)>,
    expanded: usize,
    max_expanded: usize,
    max_reached: usize,
}

impl<N: Clone + Eq + Hash, C: Cost, E: Clone> Default for Search<N, C, E> {
    fn default() -> Self {
        Self::new()
    }
}

impl<N: Clone + Eq + Hash, C: Cost, E: Clone> Search<N, C, E> {
    #[must_use]
    pub fn new() -> Self {
        Self { records: Vec::new(), open: BinaryHeap::new(), table: HashTable::new(), successors: Vec::new(), expanded: 0, max_expanded: usize::MAX, max_reached: usize::MAX }
    }

    /// Fail with [`Error::Limit`] after expanding more than `expanded` nodes, or reaching more than `reached`.
    #[must_use]
    pub fn limit(mut self, expanded: usize, reached: usize) -> Self {
        self.max_expanded = expanded;
        self.max_reached = reached;
        self
    }

    /// The number of nodes expanded by the last run.
    #[must_use]
    pub fn expanded(&self) -> usize {
        self.expanded
    }

    /// The number of nodes reached by the last run.
    #[must_use]
    pub fn reached(&self) -> usize {
        self.records.len()
    }

    /// The cheapest path from one of the `starts` (each with its initial cost) to a node that is a `success`.
    ///
    /// `successors` pushes the successors of a node, each with the cost of the step and an edge label, given the label
    /// of the edge the node was reached by (`None` at a start). `heuristic` estimates the cost from a node to a goal;
    /// the path is cheapest if it never overestimates (admissible), and every node is expanded at most once if it
    /// also never decreases by more than a step costs (consistent). A zero heuristic is Dijkstra's algorithm.
    ///
    /// # Errors
    /// [`Error::NoPath`] if no goal is reachable, [`Error::Limit`] if the search exceeds its limits.
    pub fn run(&mut self, starts: impl IntoIterator<Item = (N, C)>, mut successors: impl FnMut(&N, Option<&E>, &mut Vec<(N, C, E)>), mut heuristic: impl FnMut(&N) -> C, mut success: impl FnMut(&N) -> bool) -> Result<Path<N, C, E>, Error> {
        self.records.clear();
        self.open.clear();
        self.table.clear();
        self.expanded = 0;
        for (node, g) in starts {
            self.relax(node, g, NONE, None, &mut heuristic);
        }
        let mut buffer = std::mem::take(&mut self.successors);
        let result = loop {
            let Some(Open { g, index, .. }) = self.open.pop() else {
                break Err(Error::NoPath);
            };
            let record = &self.records[index as usize];
            // A stale entry: the node was reached more cheaply after it was pushed.
            if g > record.g {
                continue;
            }
            if success(&record.node) {
                break Ok(self.path(index));
            }
            self.expanded += 1;
            if self.expanded > self.max_expanded {
                break Err(Error::Limit);
            }
            buffer.clear();
            successors(&record.node, record.edge.as_ref(), &mut buffer);
            for (node, step, edge) in buffer.drain(..) {
                self.relax(node, g.plus(step), index, Some(edge), &mut heuristic);
            }
            if self.records.len() > self.max_reached {
                break Err(Error::Limit);
            }
        };
        self.successors = buffer;
        result
    }

    #[inline(always)]
    fn relax(&mut self, node: N, g: C, parent: u32, edge: Option<E>, heuristic: &mut impl FnMut(&N) -> C) {
        let hash = |node: &N| rustc_hash::FxBuildHasher.hash_one(node);
        let fresh = self.records.len() as u32;
        match self.table.entry(hash(&node), |(n, _, _)| *n == node, |(n, _, _)| hash(n)) {
            hashbrown::hash_table::Entry::Occupied(entry) => {
                let (_, index, cost) = entry.into_mut();
                if g < *cost {
                    *cost = g;
                    let record = &mut self.records[*index as usize];
                    record.g = g;
                    record.parent = parent;
                    record.edge = edge;
                    self.open.push(Open { f: g.plus(record.h), g, index: *index });
                }
            }
            hashbrown::hash_table::Entry::Vacant(entry) => {
                entry.insert((node.clone(), fresh, g));
                let h = heuristic(&node);
                self.records.push(Record { node, g, h, parent, edge });
                self.open.push(Open { f: g.plus(h), g, index: fresh });
            }
        }
    }

    fn path(&self, goal: u32) -> Path<N, C, E> {
        let mut indices = vec![];
        let mut index = goal;
        while index != NONE {
            indices.push(index);
            index = self.records[index as usize].parent;
        }
        indices.reverse();
        let records = indices.iter().map(|&i| &self.records[i as usize]);
        Path { nodes: records.clone().map(|r| r.node.clone()).collect(), edges: records.skip(1).map(|r| r.edge.clone().expect("an edge to every non-start node")).collect(), cost: self.records[goal as usize].g }
    }
}

#[cfg(test)]
mod tests;
