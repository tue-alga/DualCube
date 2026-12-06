//! Shortest paths in a graph with non-negative edge lengths ([Dijkstra 1959](https://doi.org/10.1007/BF01386390)).

use std::cmp::Reverse;
use std::collections::BinaryHeap;

/// The shortest paths from a set of sources in a graph with vertices `0..n`: the distance of every vertex (infinite if
/// it was not reached), the vertex before it on its path (`usize::MAX` for a source or a vertex not reached), and the
/// vertex the search stopped at (if any).
#[derive(Clone, Debug)]
pub struct ShortestPaths {
    pub distance: Vec<f64>,
    pub before: Vec<usize>,
    pub stopped_at: Option<usize>,
}

impl ShortestPaths {
    /// The path from its source to a reached vertex (both included); empty if it was not reached.
    #[must_use]
    pub fn path_to(&self, v: usize) -> Vec<usize> {
        if !self.distance[v].is_finite() {
            return vec![];
        }
        let mut path = vec![v];
        while let Some(&u) = path.last().map(|&w| &self.before[w]).filter(|&&u| u != usize::MAX) {
            path.push(u);
        }
        path.reverse();
        path
    }
}

/// The shortest paths from `sources` (all at distance zero) in a graph with vertices `0..n`, over the edges given by
/// `neighbors` (every neighbor of a vertex with the length of the edge to it, at least zero). The search stops at the
/// first vertex settled for which `stop` holds (so its path is a shortest one to any such vertex), else when all
/// reachable vertices are settled. Ties are settled in the order of the vertices, so the result does not depend on the
/// order of the neighbors.
pub fn shortest_paths<I: IntoIterator<Item = (usize, f64)>>(n: usize, sources: impl IntoIterator<Item = usize>, mut neighbors: impl FnMut(usize) -> I, mut stop: impl FnMut(usize) -> bool) -> ShortestPaths {
    let mut distance = vec![f64::INFINITY; n];
    let mut before = vec![usize::MAX; n];
    // (Distances by their bits, which order non-negative floats like their values.)
    let mut queue = BinaryHeap::new();
    for v in sources {
        distance[v] = 0.;
        queue.push(Reverse((0f64.to_bits(), v)));
    }
    while let Some(Reverse((bits, v))) = queue.pop() {
        let d = f64::from_bits(bits);
        if d > distance[v] {
            continue;
        }
        if stop(v) {
            return ShortestPaths { distance, before, stopped_at: Some(v) };
        }
        for (w, length) in neighbors(v) {
            let next = d + length;
            if next < distance[w] {
                distance[w] = next;
                before[w] = v;
                queue.push(Reverse((next.to_bits(), w)));
            }
        }
    }
    ShortestPaths { distance, before, stopped_at: None }
}
