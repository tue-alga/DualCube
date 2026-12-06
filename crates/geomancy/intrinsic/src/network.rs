//! Networks of edge paths in an intrinsic triangulation, pulled taut into geodesics by intrinsic edge flips, without
//! the paths crossing or touching (FlipOut: "You Can Find Geodesic Paths in Triangle Meshes by Just Flipping Edges",
//! Sharp & Crane 2020, <https://doi.org/10.1145/3414685.3417839>). Joints whose wedge contains another path are skipped,
//! so paths never cross or touch. The straightened paths are traced back onto the input exactly (see `trace_path`).
//!
//! ```
//! use intrinsic::{Intrinsic, Network};
//!
//! // A closed, consistently oriented triangle mesh (here a tetrahedron).
//! let positions = [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];
//! let triangles = [[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]];
//! let mesh = Intrinsic::from_triangles(&positions, &triangles).unwrap();
//!
//! // A path of edges: from vertex 1 over vertex 3 to vertex 2.
//! let path = vec![mesh.halfedge(1, 3).unwrap(), mesh.halfedge(3, 2).unwrap()];
//! let mut network = Network::new(mesh.clone(), vec![path], Default::default());
//! network.straighten(100, 1_000_000);
//!
//! // Pulled taut, it is the edge from 1 to 2.
//! assert!((network.length() - 2f64.sqrt()).abs() < 1e-9);
//! ```

use super::Intrinsic;
use rustc_hash::{FxHashMap as HashMap, FxHashSet as HashSet};
use std::f64::consts::PI;

// Joints with angles larger than this are considered straight.
const STRAIGHT: f64 = PI - 1e-6;
// Stop when a sweep shortens the paths by less than this fraction (the last sweeps gain little at a high cost).
const CONVERGED: f64 = 1e-4;

/// A network of paths in an intrinsic triangulation (every path is a sequence of halfedges).
pub struct Network {
    triangulation: Intrinsic,
    paths: Vec<Vec<usize>>,
    path_verts: HashMap<usize, usize>,
    path_edges: HashSet<usize>,
    // Path edges that may not be moved (e.g., because they follow sharp features).
    pinned: HashSet<usize>,
    flips: usize,
}

impl Network {
    /// The `pinned` edges (see `Intrinsic::edge`) stay in place.
    pub fn new(triangulation: Intrinsic, paths: Vec<Vec<usize>>, pinned: HashSet<usize>) -> Self {
        let mut network = Self { triangulation, paths, path_verts: HashMap::default(), path_edges: HashSet::default(), pinned, flips: 0 };
        for path in network.paths.clone() {
            network.register(&path, 1);
        }
        network
    }

    // Add (`sign` = 1) or remove (`sign` = -1) the vertices and edges of a sequence of halfedges.
    fn register(&mut self, halfedges: &[usize], sign: isize) {
        for &h in halfedges {
            let edge = self.triangulation.edge(h);
            if sign > 0 {
                self.path_edges.insert(edge);
            } else {
                self.path_edges.remove(&edge);
            }
            for v in [self.triangulation.root(h), self.triangulation.tip(h)] {
                let count = self.path_verts.entry(v).or_insert(0);
                *count = count.saturating_add_signed(sign);
                if *count == 0 {
                    self.path_verts.remove(&v);
                }
            }
        }
    }

    /// The intrinsic triangulation the paths live in (it changes with every flip).
    pub fn triangulation(&self) -> &Intrinsic {
        &self.triangulation
    }

    /// The paths, as halfedges of [`Network::triangulation`].
    pub fn paths(&self) -> &[Vec<usize>] {
        &self.paths
    }

    /// The number of flips so far (including the undone ones).
    pub fn flips(&self) -> usize {
        self.flips
    }

    /// The total length of the paths.
    pub fn length(&self) -> f64 {
        self.paths.iter().flatten().map(|&h| self.triangulation.length(h)).sum()
    }

    // Try to shorten the joint between halfedges `i - 1` and `i` of path `p`. Returns whether it was shortened.
    fn flip_out(&mut self, p: usize, i: usize) -> bool {
        let t = &self.triangulation;
        let to_a = t.twin(self.paths[p][i - 1]);
        let to_c = self.paths[p][i];
        if self.pinned.contains(&t.edge(to_a)) || self.pinned.contains(&t.edge(to_c)) {
            return false;
        }

        // The wedge with the smallest angle.
        let (Some(left), Some(right)) = (t.sweep(to_c, to_a), t.sweep(to_a, to_c)) else {
            return false;
        };
        let (left_angle, right_angle) = (t.sweep_angle(&left), t.sweep_angle(&right));
        let (wedge, angle, starts_at_a) = if left_angle <= right_angle { (left, left_angle, false) } else { (right, right_angle, true) };
        // (A wedge of fewer than two halfedges has no joint to shorten.)
        if angle >= STRAIGHT || wedge.len() < 2 {
            return false;
        }

        // The joint must be flexible: no other paths inside its wedge.
        if wedge[1..wedge.len() - 1].iter().any(|&h| self.path_edges.contains(&t.edge(h))) {
            return false;
        }

        // Flip edges out of the wedge.
        let start = wedge[0];
        let end = wedge[wedge.len() - 1];
        let mut records = vec![];
        let arc = loop {
            let t = &self.triangulation;
            let Some(sweep) = t.sweep(start, end) else {
                break None;
            };
            let flippable = (1..sweep.len() - 1).find(|&j| {
                let n = t.tip(sweep[j]);
                let beta = t.corner(t.prev(sweep[j - 1])) + t.corner(t.next(sweep[j]));
                beta < STRAIGHT && n != t.root(start) && t.degree(n) > 2 && !t.flip_is_degenerate(sweep[j])
            });
            match flippable {
                Some(j) if records.len() < 10_000 => {
                    records.push(self.triangulation.flip(sweep[j]));
                }
                Some(_) => break None,
                None => {
                    // Any remaining angle below pi means the wedge could not be emptied.
                    let blocked = (1..sweep.len() - 1).any(|j| t.corner(t.prev(sweep[j - 1])) + t.corner(t.next(sweep[j])) < STRAIGHT);
                    break (!blocked).then(|| sweep[..sweep.len() - 1].iter().map(|&h| t.next(h)).collect::<Vec<_>>());
                }
            }
        };

        // The new path (along the outer arc of the wedge) may not touch other paths.
        let t = &self.triangulation;
        let valid = arc.as_ref().is_some_and(|arc| arc[..arc.len() - 1].iter().all(|&h| !self.path_verts.contains_key(&t.tip(h))) && (arc.len() > 1 || !self.path_edges.contains(&t.edge(arc[0]))));
        if !valid {
            for record in records.iter().rev() {
                self.triangulation.undo(record);
            }
            // (Undone flips cost as much: they count toward the budget.)
            self.flips += 2 * records.len();
            return false;
        }

        let arc = arc.unwrap();
        let segment = if starts_at_a { arc } else { arc.iter().rev().map(|&h| self.triangulation.twin(h)).collect() };
        let old = vec![self.paths[p][i - 1], self.paths[p][i]];
        self.register(&old, -1);
        self.register(&segment, 1);
        self.paths[p].splice(i - 1..=i, segment);
        self.flips += records.len();
        true
    }

    /// Shorten all paths until every (flexible) joint is straight, a sweep hardly shortens them, the budget of flips is
    /// used (also by the attempts that are undone), or the deadline has passed.
    pub fn straighten(&mut self, max_sweeps: usize, max_flips: usize) {
        let mut length = self.length();
        for _ in 0..max_sweeps {
            let mut changed = false;
            for p in 0..self.paths.len() {
                let mut i = 1;
                while i < self.paths[p].len() {
                    if self.flips > max_flips {
                        return;
                    }
                    if self.flip_out(p, i) {
                        changed = true;
                        i = (i - 1).max(1);
                    } else {
                        i += 1;
                    }
                }
            }
            let shorter = self.length();
            if !changed || length - shorter < CONVERGED * length {
                break;
            }
            length = shorter;
        }
    }
}
