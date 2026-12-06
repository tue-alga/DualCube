//! Geodesic distances: from sources to every vertex over the surface (by fast marching), and the approximate average
//! geodesic distance, by edge-path distances (see `shortest_paths`).

use crate::intrinsic::InputMesh;
use crate::prelude::{HasVertices, Mesh, Tag, VertKey};
use crate::utils::primitives::Vector3D;
use fastar::shortest_paths;
use rustc_hash::FxHashSet as HashSet;
use std::cmp::Reverse;
use std::collections::BinaryHeap;

/// The geodesic distance over the surface from the nearest of `sources` to every vertex of a closed triangle mesh, by
/// fast marching (Kimmel & Sethian 1998) over its intrinsic Delaunay triangulation, with every triangle update from a
/// point source unfolded into the plane (as in Novotni & Klein 2002), so that distances within flat parts are exact.
/// Indexed by the slot of the vertex key (`v.index()`); infinite for vertices not reached and for empty slots. `None` if
/// a face is not a triangle.
///
/// Unlike the edge-path distances of `shortest_paths`, which only go along edges and overestimate, these cross faces.
#[must_use]
pub fn distances<M: Tag>(mesh: &Mesh<M>, sources: impl IntoIterator<Item = VertKey<M>>) -> Option<Vec<f64>> {
    if mesh.face_ids().into_iter().any(|f| mesh.vertices(f).count() != 3) {
        return None;
    }
    let input = InputMesh::new(mesh);
    let mut t = input.triangulation;
    // (Flips keep the vertices; if they cannot all be made, the triangulation is still valid, just not Delaunay.)
    t.make_delaunay(&HashSet::default());
    let n = t.vertices();
    let mut distance = vec![f64::INFINITY; n];
    let mut done = vec![false; n];
    // (Distances by their bits, which order non-negative floats like their values.)
    let mut queue = BinaryHeap::new();
    for s in sources {
        let v = input.vert_index[&s];
        distance[v] = 0.;
        queue.push(Reverse((0f64.to_bits(), v)));
    }
    while let Some(Reverse((bits, v))) = queue.pop() {
        let d = f64::from_bits(bits);
        if done[v] || d > distance[v] {
            continue;
        }
        done[v] = true;
        // Every triangle (v, a, b) around v: along its edges, and across it from v and a vertex already done.
        for h in t.around(v) {
            let (a, b) = (t.tip(h), t.root(t.prev(h)));
            let (va, ab, bv) = (t.length(h), t.length(t.next(h)), t.length(t.prev(h)));
            let mut candidates = [(a, d + va), (b, f64::INFINITY), (a, f64::INFINITY)];
            if done[a] {
                candidates[1].1 = across(d, distance[a], va, bv, ab);
            }
            if done[b] {
                candidates[2].1 = across(d, distance[b], bv, va, ab);
            }
            for (w, dw) in candidates {
                if dw < distance[w] {
                    distance[w] = dw;
                    queue.push(Reverse((dw.to_bits(), w)));
                }
            }
        }
    }
    let mut by_slot = vec![f64::INFINITY; mesh.verts.slots()];
    for (i, v) in input.verts.iter().enumerate() {
        by_slot[v.index()] = distance[i];
    }
    Some(by_slot)
}

/// The distance to corner C of triangle ABC (with sides `ab`, `ac`, `bc`) from a point source at distances `to_a` and
/// `to_b` from A and B, on the other side of AB, unfolded into the plane: straight from the source if that line crosses
/// AB, otherwise along AC or BC.
fn across(to_a: f64, to_b: f64, ab: f64, ac: f64, bc: f64) -> f64 {
    let along = (to_a + ac).min(to_b + bc);
    // A at the origin, B on the positive x-axis, C above it and the source below it.
    let c_x = (ac * ac + ab * ab - bc * bc) / (2. * ab);
    let c_y = (ac * ac - c_x * c_x).max(0.).sqrt();
    let s_x = (to_a * to_a + ab * ab - to_b * to_b) / (2. * ab);
    let s_y2 = to_a * to_a - s_x * s_x;
    if c_y <= 0. || s_y2 < 0. || !s_y2.is_finite() {
        return along;
    }
    let s_y = -s_y2.sqrt();
    // Where the line from the source to C crosses the x-axis.
    let x = s_x + (c_x - s_x) * -s_y / (c_y - s_y);
    if (0. ..=ab).contains(&x) { (c_x - s_x).hypot(c_y - s_y).min(along) } else { along }
}

/// The shortest edge-path distances from `source` (see `shortest_paths`) in a graph with vertex `positions` and
/// adjacency lists `neighbors` (indices); infinite for unreachable vertices.
fn edge_distances(positions: &[Vector3D], neighbors: &[Vec<usize>], source: usize) -> Vec<f64> {
    shortest_paths(positions.len(), [source], |v| neighbors[v].iter().map(move |&n| (n, (positions[n] - positions[v]).norm())), |_| false).distance
}

/// The approximate average geodesic distance ([Hilaga et al. 2001](https://doi.org/10.1145/383259.383282)) of every
/// vertex of a graph (as in `edge_distances`): the mean edge-path distance to `sources` sources, found by farthest
/// point sampling from vertex 0 ([Katz et al. 2005](https://doi.org/10.1007/s00371-005-0344-9)). Unreachable sources
/// count as distance zero.
#[must_use]
pub fn average_geodesic_distance(positions: &[Vector3D], neighbors: &[Vec<usize>], sources: usize) -> Vec<f64> {
    let n = positions.len();
    let sources = sources.min(n).max(1);
    let mut sum = vec![0.; n];
    let mut nearest = vec![f64::INFINITY; n];
    let mut source = 0;
    for _ in 0..sources {
        let distance = edge_distances(positions, neighbors, source);
        for (i, &d) in distance.iter().enumerate() {
            if d.is_finite() {
                sum[i] += d;
            }
            nearest[i] = nearest[i].min(d);
        }
        source = (0..n).max_by(|&a, &b| nearest[a].total_cmp(&nearest[b])).unwrap_or(0);
    }
    sum.iter().map(|s| s / sources as f64).collect()
}
