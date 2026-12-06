//! Nearest-vertex queries with a k-d tree.

use crate::prelude::*;

/// The vertices of a mesh in a k-d tree, for nearest-vertex queries. The tree is implicit: the points of a range are
/// split at its middle item, the median along the axis of its depth (x, y, z, x, ...), into the ranges before and after.
pub struct VertLocation<M: Tag> {
    // The points and their vertices, in the order of the tree.
    points: Vec<[f64; 3]>,
    verts: Vec<VertKey<M>>,
}

impl<M: Tag> VertLocation<M> {
    /// The vertex nearest to the given point, with its squared distance. Panics for a mesh without vertices.
    #[must_use]
    pub fn nearest(&self, point: &[f64; 3]) -> (f64, VertKey<M>) {
        assert!(!self.points.is_empty(), "a mesh with vertices");
        let mut best = (f64::INFINITY, 0);
        self.search(point, 0, self.points.len(), 0, &mut best);
        (best.0, self.verts[best.1])
    }

    // The nearest of the items `lo..hi` (a subtree at `depth`) into `best`, if nearer.
    fn search(&self, point: &[f64; 3], lo: usize, hi: usize, depth: usize, best: &mut (f64, usize)) {
        if lo >= hi {
            return;
        }
        let mid = lo + (hi - lo) / 2;
        let p = &self.points[mid];
        let distance = (0..3).map(|d| (point[d] - p[d]).powi(2)).sum::<f64>();
        if distance < best.0 {
            *best = (distance, mid);
        }
        let axis = depth % 3;
        let offset = point[axis] - p[axis];
        let (near, far) = if offset < 0. { ((lo, mid), (mid + 1, hi)) } else { ((mid + 1, hi), (lo, mid)) };
        self.search(point, near.0, near.1, depth + 1, best);
        // (The other side only if it can be nearer: its points are at least `offset` away along the axis.)
        if offset * offset < best.0 {
            self.search(point, far.0, far.1, depth + 1, best);
        }
    }
}

impl<M: Tag> std::fmt::Debug for VertLocation<M> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "VertLocation({} vertices)", self.verts.len())
    }
}

// Orders `items` into the implicit tree of a subtree at `depth` (see `VertLocation`).
fn build<K: Copy>(items: &mut [([f64; 3], K)], depth: usize) {
    if items.len() <= 1 {
        return;
    }
    let (axis, mid) = (depth % 3, items.len() / 2);
    items.select_nth_unstable_by(mid, |a, b| a.0[axis].total_cmp(&b.0[axis]));
    let (before, rest) = items.split_at_mut(mid);
    build(before, depth + 1);
    build(&mut rest[1..], depth + 1);
}

impl<M: Tag> Mesh<M> {
    /// The vertices in a k-d tree (see `VertLocation`).
    #[must_use]
    pub fn kdtree(&self) -> VertLocation<M> {
        let mut items = self.vert_ids().into_iter().map(|v| (self.position(v).into(), v)).collect_vec();
        build(&mut items, 0);
        let (points, verts) = items.into_iter().unzip();
        VertLocation { points, verts }
    }
}
