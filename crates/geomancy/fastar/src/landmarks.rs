//! A* bounds by landmarks and the triangle inequality (ALT, [Goldberg & Harrelson 2005](https://dl.acm.org/doi/10.5555/1070432.1070455)):
//! for every landmark `L`, `d(v, t) >= d(L, t) - d(L, v)` and `d(v, t) >= d(v, L) - d(t, L)`. On a fixed graph these
//! bounds are usually much tighter than geometric ones, so far fewer nodes are expanded. They are admissible and
//! consistent, and stay so for any search whose steps cost at least those of the graph (such as a search over states
//! that project onto its nodes).

/// The distances from and to a few landmarks of a fixed directed graph with non-negative costs.
#[derive(Clone)]
pub struct Landmarks {
    count: usize,
    // Per node, its distances from (`from`) and to (`to`) the landmarks, one after the other.
    from: Vec<f64>,
    to: Vec<f64>,
    landmarks: Vec<usize>,
}

impl std::fmt::Debug for Landmarks {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Landmarks").field("landmarks", &self.landmarks).finish_non_exhaustive()
    }
}

// A graph in compressed sparse rows.
struct Graph {
    offsets: Vec<usize>,
    targets: Vec<u32>,
    costs: Vec<f64>,
}

impl Graph {
    fn new(n: usize, mut edges: Vec<(u32, u32, f64)>) -> Self {
        edges.sort_unstable_by_key(|e| e.0);
        let mut offsets = vec![0; n + 1];
        for &(a, _, _) in &edges {
            offsets[a as usize + 1] += 1;
        }
        for i in 0..n {
            offsets[i + 1] += offsets[i];
        }
        Self { offsets, targets: edges.iter().map(|e| e.1).collect(), costs: edges.iter().map(|e| e.2).collect() }
    }

    // The distances from `source`.
    fn distances(&self, source: usize) -> Vec<f64> {
        let n = self.offsets.len() - 1;
        crate::shortest_paths(n, [source], |v| (self.offsets[v]..self.offsets[v + 1]).map(move |i| (self.targets[i] as usize, self.costs[i])), |_| false).distance
    }
}

impl Landmarks {
    /// `count` landmarks of the graph with nodes `0..n`, whose `successors` push every out-edge with its (non-negative)
    /// cost. The landmarks are chosen far apart (farthest selection): each next one is a node not reached from the
    /// ones before, or else the node farthest from them. This takes two Dijkstra searches per landmark (the ones
    /// towards the landmarks in parallel).
    #[must_use]
    pub fn new(n: usize, count: usize, mut successors: impl FnMut(usize, &mut Vec<(usize, f64)>)) -> Self {
        let mut edges = vec![];
        let mut out = vec![];
        for v in 0..n {
            out.clear();
            successors(v, &mut out);
            edges.extend(out.iter().map(|&(w, cost)| (v as u32, w as u32, cost)));
        }
        let reverse = Graph::new(n, edges.iter().map(|&(a, b, c)| (b, a, c)).collect());
        let forward = Graph::new(n, edges);

        let count = count.min(n);
        let mut landmarks = vec![];
        let mut from = vec![f64::INFINITY; n * count];
        let mut nearest = vec![f64::INFINITY; n];
        let farthest = |d: &[f64]| (0..d.len()).filter(|&v| d[v].is_finite()).max_by(|&a, &b| d[a].total_cmp(&d[b]));
        let mut next = if n == 0 { None } else { farthest(&forward.distances(0)) };
        while let Some(landmark) = next.filter(|_| landmarks.len() < count) {
            let i = landmarks.len();
            landmarks.push(landmark);
            for (v, d) in forward.distances(landmark).into_iter().enumerate() {
                from[v * count + i] = d;
                nearest[v] = nearest[v].min(d);
            }
            next = nearest.iter().position(|d| d.is_infinite()).or_else(|| farthest(&nearest));
            next = next.filter(|v| !landmarks.contains(v));
        }

        let reverse = &reverse;
        let towards: Vec<Vec<f64>> = std::thread::scope(|scope| {
            let threads: Vec<_> = landmarks.iter().map(|&l| scope.spawn(move || reverse.distances(l))).collect();
            threads.into_iter().map(|t| t.join().expect("a Dijkstra search")).collect()
        });
        let mut to = vec![f64::INFINITY; n * count];
        for (i, distances) in towards.iter().enumerate() {
            for (v, &d) in distances.iter().enumerate() {
                to[v * count + i] = d;
            }
        }
        Self { count, from, to, landmarks }
    }

    /// The landmarks.
    #[must_use]
    pub fn landmarks(&self) -> &[usize] {
        &self.landmarks
    }

    /// A lower bound on the distance from `v` to `t` (infinite if `t` is unreachable from `v`).
    #[must_use]
    pub fn bound(&self, v: usize, t: usize) -> f64 {
        self.towards(t)(v)
    }

    /// The lower bounds on the distances to `t`, by node: a heuristic for a search towards `t`.
    pub fn towards(&self, t: usize) -> impl Fn(usize) -> f64 + '_ {
        let k = self.count;
        let (from_t, to_t) = (&self.from[t * k..(t + 1) * k], &self.to[t * k..(t + 1) * k]);
        move |v| {
            let (from_v, to_v) = (&self.from[v * k..(v + 1) * k], &self.to[v * k..(v + 1) * k]);
            // (`max` skips the NaN of two infinite distances.)
            (0..k).fold(0., |bound: f64, i| bound.max(from_t[i] - from_v[i]).max(to_v[i] - to_t[i]))
        }
    }
}
