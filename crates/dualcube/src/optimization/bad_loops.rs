//! Bad loops: loops that tangle (run close and parallel to a loop of another axis, or to another turn of themselves) or
//! coil (turn around their axis more than once). Going around holes is fine. Removing a set of such loops that touch
//! each other is a loop mutation (`remove (2 to 0)` to `remove (5 to 0)`, see `loop_mutations`).
//!
//! - Tangle: the loops resampled every `STEP` (of the bounding box diagonal), with tangents over `WINDOW`; a sample is close if a sample of a loop of
//!   another axis, or of its own loop more than `OWN_GAP` away along it, lies within `CLOSE`, with tangents within
//!   `PARALLEL` of parallel (crossings and same-axis neighbors do not count). A loop tangles if its close length is at
//!   least `TANGLED`.
//! - Coil: the turns of the loop around its axis, about its centroid; it coils above `COILED` turns.

use crate::prelude::*;

// Relative to the diagonal of the bounding box of the mesh.
const STEP: f64 = 0.002;
const CLOSE: f64 = 0.005;
const OWN_GAP: f64 = 0.06;
const WINDOW: f64 = 0.01;
const TANGLED: f64 = 0.02;
// Degrees.
const PARALLEL: f64 = 25.;
const COILED: f64 = 1.6;

// A sample of a loop: its loop (by index), its position along it, its point and its unit tangent.
struct Sample {
    curve: usize,
    at: f64,
    point: Vector3D,
    tangent: Vector3D,
}

impl Solution {
    /// The badness of every bad loop (others are left out): its close length relative to `TANGLED` if it tangles, plus
    /// its turns relative to `COILED` if it coils (see the module docs).
    #[must_use]
    pub fn bad_loops(&self) -> HashMap<LoopID, f64> {
        let mesh = &self.mesh_ref;
        let positions = mesh.vert_ids().into_iter().map(|v| mesh.position(v)).collect_vec();
        let Some(&first) = positions.first() else {
            return HashMap::default();
        };
        let (min, max) = positions.iter().fold((first, first), |(min, max), p| (min.inf(p), max.sup(p)));
        let diagonal = (max - min).norm();
        if diagonal <= 0. {
            return HashMap::default();
        }
        let (step, close) = (STEP * diagonal, CLOSE * diagonal);

        let ids = self.loops.keys().collect_vec();
        let mut samples = vec![];
        let mut lengths = vec![];
        for (curve, &loop_id) in ids.iter().enumerate() {
            let points = self.loops[loop_id].points.iter().map(|p| p.position(mesh)).collect_vec();
            let n = points.len();
            let mut along = 0.;
            let mut next = 0.;
            for i in 0..n {
                let (a, b) = (points[i], points[(i + 1) % n]);
                let length = (b - a).norm();
                if length <= 0. {
                    continue;
                }
                let tangent = (b - a) / length;
                while next < along + length {
                    samples.push(Sample { curve, at: next, point: a + tangent * (next - along), tangent });
                    next += step;
                }
                along += length;
            }
            lengths.push(along);
        }
        // Tangents over `WINDOW` before and after (so the staircases of loops along mesh edges count by their course).
        let window = ((WINDOW / STEP).round() as usize).max(1);
        let mut start = 0;
        while start < samples.len() {
            let curve = samples[start].curve;
            let end = samples[start..].iter().position(|s| s.curve != curve).map_or(samples.len(), |n| start + n);
            let n = end - start;
            let points = samples[start..end].iter().map(|s| s.point).collect_vec();
            for i in 0..n {
                let d = points[(i + window) % n] - points[(i + n - window % n) % n];
                if d.norm() > 0. {
                    samples[start + i].tangent = d.normalize();
                }
            }
            start = end;
        }

        // Close samples, through a grid of cells of size `close`.
        let cell = |p: &Vector3D| [(p.x / close).floor() as i64, (p.y / close).floor() as i64, (p.z / close).floor() as i64];
        let mut grid: HashMap<[i64; 3], Vec<usize>> = HashMap::default();
        for (i, s) in samples.iter().enumerate() {
            grid.entry(cell(&s.point)).or_default().push(i);
        }
        let parallel = PARALLEL.to_radians().cos();
        let axis = |curve: usize| self.loops[ids[curve]].direction;
        let mut close_length = vec![0.; ids.len()];
        for s in &samples {
            let [x, y, z] = cell(&s.point);
            let is_close = (-1..=1).flat_map(|dx| (-1..=1).flat_map(move |dy| (-1..=1).map(move |dz| [x + dx, y + dy, z + dz]))).filter_map(|c| grid.get(&c)).flatten().any(|&j| {
                let o = &samples[j];
                let counts = if o.curve == s.curve {
                    let gap = (o.at - s.at).abs();
                    gap.min(lengths[s.curve] - gap) > OWN_GAP * diagonal
                } else {
                    axis(o.curve) != axis(s.curve)
                };
                counts && (o.point - s.point).norm() < close && o.tangent.dot(&s.tangent).abs() > parallel
            });
            if is_close {
                close_length[s.curve] += step;
            }
        }

        // Turns around the axis, about the centroid.
        let mut badness = HashMap::default();
        for (curve, &loop_id) in ids.iter().enumerate() {
            let own = samples.iter().filter(|s| s.curve == curve).map(|s| s.point).collect_vec();
            if own.len() < 3 {
                continue;
            }
            let centroid = own.iter().sum::<Vector3D>() / own.len() as f64;
            let normal = Vector3D::from(axis(curve));
            let flat = own.iter().map(|p| {
                let d = p - centroid;
                d - normal * d.dot(&normal)
            });
            let flat = flat.collect_vec();
            let angle: f64 = (0..flat.len()).map(|i| {
                let (u, v) = (flat[i], flat[(i + 1) % flat.len()]);
                u.cross(&v).dot(&normal).atan2(u.dot(&v))
            }).sum();
            let turns = angle.abs() / std::f64::consts::TAU;
            let tangle = close_length[curve] / (TANGLED * diagonal);
            let bad = (if tangle >= 1. { tangle } else { 0. }) + (if turns > COILED { turns / COILED } else { 0. });
            if bad > 0. {
                badness.insert(loop_id, bad);
            }
        }
        badness
    }
}
