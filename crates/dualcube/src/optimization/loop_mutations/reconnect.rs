//! The general cut-and-reconnect loop mutation (`reconnect`). Where pieces of one or two loops of one axis run close
//! together (contacts, see `Solution::contacts`), those pieces are cut out (windows, extended to whole segments where
//! that stays local), which leaves open paths; these are closed into loops again in another way: every end to the
//! start of a path (so every loop keeps its orientation), over a short free bridge (crossing only loops of other axes
//! and the loops replaced, see `LoopSampler::find_chained_loop`), and any path may be dropped. A split (1 to 2), a join
//! (2 to 1), a shortcut (1 to 1), a crossover join of two contacts (2 to 1) and a swap of tails (2 to 2) are all such
//! reconnections. The first valid one is kept (loops left with fewer than 4 crossings removed).

use super::*;

// Pieces of loops are in contact where they run within `JOIN_CLOSE` (of the bounding box diagonal) of each other, on
// the same side of the surface (`PINCH_FACING`), along at least `CONTACT_MIN` of the diagonal; two pieces of one loop
// only if the loop between them is at least `PINCH` times as long as their distance.
const CONTACT_MIN: f64 = 0.02;
// A window extends to the nearest crossing beyond its piece (cutting out whole segments) if that lies within this many
// times `JOIN_CLOSE` of the diagonal of the piece's end (else it ends with the piece).
const WINDOW_REACH: f64 = 2.;
// A bridge joins the end of a path to the start of a path at most this many times `JOIN_CLOSE` of the diagonal apart.
const BRIDGE_REACH: f64 = 4.;
// The reconnections tried per cut, and the cuts a mutation tries (a cut of two contacts with a chance of one half).
const RECONNECT_TRIES: usize = 6;
const CUT_TRIES: usize = 3;

/// Where pieces of one or two loops of one axis run close together (see `Solution::contacts`): along a stretch of the
/// first (indices of its points, from start to end going forward) and a stretch of the second (the same loop for a
/// pinch), running the same way (`same`) or the other way.
#[doc(hidden)]
#[derive(Clone, Copy, Debug)]
pub struct Contact {
    pub loops: [LoopID; 2],
    pub stretches: [[usize; 2]; 2],
    pub same: bool,
    /// The length of the first stretch.
    pub length: f64,
    /// Where the first stretch starts and ends.
    pub ends: [Vector3D; 2],
}

// An open path left of a loop once its windows are cut out: from its start (a point on an input edge, where it enters
// the half-edge `entry`) forward to its end, crossing the loops `crossed`. `next` is the path that followed it.
#[derive(Clone, Debug)]
struct OpenPath {
    loop_id: LoopID,
    entry: EdgeID,
    crossed: Vec<LoopID>,
    start: Vector3D,
    end: Vector3D,
    next: usize,
}

// A loop along the points of a loop: their positions, the input faces of the segments from them, the arc length at
// every one (from the first), the length, and where along it (arc length) it crosses other loops.
struct Along {
    points: Vec<Vector3D>,
    faces: Vec<FaceID>,
    arc: Vec<f64>,
    total: f64,
}

impl Along {
    fn new(mesh: &Mesh<INPUT>, l: &Loop) -> Option<Self> {
        let points = l.positions(mesh);
        let faces = l.segment_faces(mesh)?;
        let mut arc = vec![0.];
        for (p, q) in points.iter().circular_tuple_windows() {
            arc.push(arc[arc.len() - 1] + (q - p).norm());
        }
        let total = arc.pop()?;
        Some(Self { points, faces, arc, total })
    }

    // The arc length from `from` forward to `to`.
    fn ahead(&self, from: f64, to: f64) -> f64 {
        (to - from).rem_euclid(self.total)
    }

    // The position at arc length `x` (of the last point before it).
    fn at(&self, x: f64) -> Vector3D {
        self.points[self.arc.partition_point(|&a| a <= x.rem_euclid(self.total)).saturating_sub(1)]
    }
}

impl Solution {
    /// The contacts of the loops (see `Contact`): maximal stretches (as `Solution::joins`), a pinch once.
    #[doc(hidden)]
    pub fn contacts(&self) -> Vec<Contact> {
        let mesh = &self.mesh_ref;
        let close = JOIN_CLOSE * mesh.diagonal();
        let cell = |p: Vector3D| [(p.x / close).floor() as i64, (p.y / close).floor() as i64, (p.z / close).floor() as i64];
        let along: HashMap<LoopID, Along> = self.loops.iter().filter_map(|(id, l)| Some((id, Along::new(mesh, l)?))).collect();
        let ids = self.loops.keys().filter(|id| along.contains_key(id)).sorted().collect_vec();
        let mut contacts = vec![];
        for (i, &a) in ids.iter().enumerate() {
            for &b in &ids[i..] {
                if self.loops[a].direction != self.loops[b].direction {
                    continue;
                }
                let (la, lb) = (&along[&a], &along[&b]);
                let (pa, pb) = (&la.points, &lb.points);
                let (ma, mb) = (pa.len(), pb.len());
                let mut grid: HashMap<[i64; 3], Vec<usize>> = HashMap::default();
                for (t, &q) in pb.iter().enumerate() {
                    grid.entry(cell(q)).or_default().push(t);
                }
                // For every point of `a`, the nearest point of `b` if close (far enough along it for `b` = `a`) and on
                // the same side, and whether they run the same way.
                let near = (0..ma)
                    .map(|s| {
                        let [x, y, z] = cell(pa[s]);
                        let t = (-1..=1)
                            .flat_map(|i| (-1..=1).flat_map(move |j| (-1..=1).map(move |k| [x + i, y + j, z + k])))
                            .filter_map(|c| grid.get(&c))
                            .flatten()
                            .copied()
                            .filter(|&t| {
                                let distance = (pb[t] - pa[s]).norm();
                                distance < close && (a != b || { let apart = la.ahead(la.arc[s], la.arc[t]); apart.min(la.total - apart) >= PINCH * distance.max(close / 4.) })
                            })
                            .min_by_key(|&t| OrderedFloat((pb[t] - pa[s]).norm()))?;
                        let same = (pa[(s + 1) % ma] - pa[(s + ma - 1) % ma]).dot(&(pb[(t + 1) % mb] - pb[(t + mb - 1) % mb])) >= 0.;
                        (mesh.normal(la.faces[s]).angle(&mesh.normal(lb.faces[t])) < PINCH_FACING).then_some((t, same))
                    })
                    .collect_vec();
                for same in [false, true] {
                    for (start, end, length) in stretches_of(&near.iter().map(|n| n.filter(|&(_, way)| way == same).map(|(t, _)| t)).collect_vec(), pa) {
                        let (Some((t_start, _)), Some((t_end, _))) = (near[start], near[end]) else {
                            continue;
                        };
                        let other = if same { [t_start, t_end] } else { [t_end, t_start] };
                        // (A pinch is found from both of its pieces: once.)
                        if length < CONTACT_MIN * mesh.diagonal() || (a == b && other[0] < start) {
                            continue;
                        }
                        contacts.push(Contact { loops: [a, b], stretches: [[start, end], other], same, length, ends: [pa[start], pa[end]] });
                    }
                }
            }
        }
        contacts
    }

    // Reconnect at a contact, or (with a chance of one half) at two contacts of the same loops (picked by length).
    pub(super) fn reconnect_loops(&mut self) -> Option<()> {
        let contacts = self.contacts();
        for _ in 0..CUT_TRIES {
            let first = pick_weighted(contacts.iter().enumerate().map(|(k, contact)| (k, contact.length)))?;
            let loops = contacts[first].loops;
            let companion = rand::random_bool(0.5).then(|| pick_weighted(contacts.iter().enumerate().filter(|&(k, contact)| k != first && contact.loops.iter().all(|id| loops.contains(id))).map(|(k, contact)| (k, contact.length)))).flatten();
            let cut = std::iter::once(first).chain(companion).map(|k| contacts[k]).collect_vec();
            if let Some(child) = self.reconnect_at(&cut, |_, _| ()) {
                *self = child;
                return Some(());
            }
        }
        None
    }

    /// Every attempt of `reconnect` at the `count` longest contacts, and at the `count` pairs of contacts of the same
    /// two loops with the longest total: the contacts, the new loops tried and the outcome. For tools that show them.
    #[doc(hidden)]
    pub fn reconnect_attempts(&self, count: usize) -> Vec<(Vec<Contact>, Vec<Loop>, String)> {
        let mut contacts = self.contacts();
        contacts.sort_by(|x, y| y.length.total_cmp(&x.length));
        let pairs = contacts.iter().array_combinations().filter(|[x, y]| x.loops[0] != x.loops[1] && y.loops.iter().all(|id| x.loops.contains(id)) && x.loops.iter().all(|id| y.loops.contains(id))).map(|[x, y]| vec![*x, *y]).sorted_by(|x, y| (y[0].length + y[1].length).total_cmp(&(x[0].length + x[1].length))).take(count);
        let cuts = contacts.iter().take(count).map(|contact| vec![*contact]).chain(pairs).collect_vec();
        let mut attempts = vec![];
        for cut in cuts {
            let mut tried = vec![];
            self.reconnect_at(&cut, |loops, outcome| tried.push((loops.to_vec(), outcome)));
            if tried.is_empty() {
                tried.push((vec![], "nothing to try".to_owned()));
            }
            attempts.extend(tried.into_iter().map(|(loops, outcome)| (cut.clone(), loops, outcome)));
        }
        attempts
    }

    // The loops of the contacts with their pieces cut out and the open paths left closed into loops in another way
    // (see the module docs): every way to close some of the paths, each end to a start within `BRIDGE_REACH` (not the
    // way they were), the ways keeping the most paths (then crossings) first, up to `RECONNECT_TRIES`. Every loop of a
    // way is routed on either side of its paths (both for loops of up to two paths, else the same side for all). The
    // first valid result; every attempt is passed to `record`.
    pub(super) fn reconnect_at(&self, contacts: &[Contact], mut record: impl FnMut(&[Loop], String)) -> Option<Self> {
        let dual = self.dual.as_ref().ok()?;
        let mesh = &self.mesh_ref;
        let close = JOIN_CLOSE * mesh.diagonal();
        let involved = contacts.iter().flat_map(|contact| contact.loops).unique().collect_vec();
        let axis = self.loops[involved[0]].direction;
        // The windows per loop (arc lengths from, to), and the open paths left.
        let mut windows: HashMap<LoopID, Vec<[usize; 2]>> = HashMap::default();
        for contact in contacts {
            for k in 0..2 {
                windows.entry(contact.loops[k]).or_default().push(contact.stretches[k]);
            }
        }
        let mut paths: Vec<OpenPath> = vec![];
        for &loop_id in &involved {
            let l = &self.loops[loop_id];
            let along = Along::new(mesh, l)?;
            let (_, _, at) = loop_arcs(mesh, l, dual, loop_id)?;
            let crossed: Vec<(LoopID, f64)> = intersections_along(dual, loop_id).into_iter().map(|(_, c)| c).zip(at).collect();
            // A window: its stretch, extended to just past the crossing beyond each end within reach.
            let mut cuts = windows[&loop_id]
                .iter()
                .map(|&[s0, s1]| {
                    let (from, to) = (along.arc[s0], along.arc[s1]);
                    let before = crossed.iter().map(|&(_, x)| along.ahead(x, from)).filter(|&d| d > 0. && d < WINDOW_REACH * close).min_by(f64::total_cmp);
                    let after = crossed.iter().map(|&(_, x)| along.ahead(to, x)).filter(|&d| d > 0. && d < WINDOW_REACH * close).min_by(f64::total_cmp);
                    // (Just past the crossing before, and just before the crossing after.)
                    let epsilon = 1e-9 * along.total;
                    (before.map_or(from, |d| from - d + epsilon).rem_euclid(along.total), after.map_or(to, |d| to + d - epsilon).rem_euclid(along.total))
                })
                .collect_vec();
            // In order along the loop, not overlapping.
            let origin = cuts[0].0;
            cuts.sort_by(|x, y| along.ahead(origin, x.0).total_cmp(&along.ahead(origin, y.0)));
            let spans = cuts.iter().map(|&(from, to)| (along.ahead(origin, from), along.ahead(origin, from) + along.ahead(from, to))).collect_vec();
            if spans.iter().circular_tuple_windows().any(|(x, y)| x.1 >= if y.0 > x.0 { y.0 } else { y.0 + along.total }) {
                record(&[], "windows overlap".to_owned());
                return None;
            }
            let first = paths.len();
            let n = cuts.len();
            for k in 0..n {
                // From the end of window `k` to the start of the next.
                let ((window, from), to) = (cuts[k], cuts[(k + 1) % n].0);
                let (inside, length) = (along.ahead(window, from), along.ahead(from, to));
                // The start: the last point on an edge before the window's end (else the first after it), so the crossing
                // there is kept.
                let starts = (0..along.points.len()).filter(|&s| matches!(l.points[s], CurvePoint::Edge { .. }));
                let before = starts.clone().map(|s| (s, along.ahead(along.arc[s], from))).filter(|&(_, d)| d > 0. && d < inside).min_by(|x, y| x.1.total_cmp(&y.1));
                let after = || starts.map(|s| (s, along.ahead(from, along.arc[s]))).filter(|&(_, d)| d < length).min_by(|x, y| x.1.total_cmp(&y.1));
                let (start, _) = before.or_else(after)?;
                let begin = along.arc[start];
                let crossings = crossed.iter().filter(|&&(_, x)| along.ahead(begin, x) < along.ahead(begin, to)).sorted_by(|x, y| along.ahead(begin, x.1).total_cmp(&along.ahead(begin, y.1))).map(|&(c, _)| c).collect();
                paths.push(OpenPath { loop_id, entry: half_edge_at(mesh, l, start, true)?, crossed: crossings, start: along.points[start], end: along.at(to), next: first + (k + 1) % n });
            }
        }
        // The ways to close some of the paths: a successor for every path kept.
        let reach = BRIDGE_REACH * close;
        let n = paths.len();
        let mut ways = vec![];
        for subset in 1..(1usize << n) {
            let kept = (0..n).filter(|&i| subset & (1 << i) != 0).collect_vec();
            for successors in kept.iter().copied().permutations(kept.len()) {
                let next: HashMap<usize, usize> = kept.iter().copied().zip(successors).collect();
                if kept.len() == n && next.iter().all(|(&i, &j)| paths[i].next == j) {
                    continue;
                }
                if next.iter().any(|(&i, &j)| (paths[i].end - paths[j].start).norm() > reach) {
                    continue;
                }
                // Its loops (cycles of successors), each crossing some loop.
                let mut cycles = vec![];
                let mut seen = HashSet::default();
                for &i in &kept {
                    if !seen.insert(i) {
                        continue;
                    }
                    let mut cycle = vec![i];
                    let mut j = next[&i];
                    while j != i {
                        seen.insert(j);
                        cycle.push(j);
                        j = next[&j];
                    }
                    cycles.push(cycle);
                }
                if cycles.iter().any(|cycle| cycle.iter().all(|&i| paths[i].crossed.is_empty())) {
                    continue;
                }
                let crossings: usize = kept.iter().map(|&i| paths[i].crossed.len()).sum();
                ways.push((kept.len(), crossings, cycles));
            }
        }
        ways.sort_by_key(|&(kept, crossings, _)| std::cmp::Reverse((kept, crossings)));
        'ways: for (kept, _, cycles) in ways.into_iter().take(RECONNECT_TRIES) {
            let label = format!("{} to {} ({kept} of {n} paths kept)", involved.len(), cycles.len());
            let mut trial = self.clone_loop_state();
            let mut new = vec![];
            for cycle in &cycles {
                let found = {
                    let sampler = trial.loop_sampler();
                    let sides: Vec<Vec<bool>> = if cycle.len() <= 2 { (0..1usize << cycle.len()).map(|bits| (0..cycle.len()).map(|i| bits & (1 << i) != 0).collect()).collect() } else { vec![vec![false; cycle.len()], vec![true; cycle.len()]] };
                    sides.into_iter().find_map(|sides| {
                        let gaps = cycle.iter().zip(&sides).map(|(&i, &side)| sampler.beside(paths[i].loop_id, paths[i].entry, side)).collect::<Option<Vec<_>>>()?;
                        let pieces = gaps.into_iter().zip(cycle).map(|(gap, &i)| (gap, paths[i].crossed.as_slice())).collect_vec();
                        sampler.find_chained_loop(axis, &pieces, &involved)
                    })
                };
                let Some(id) = found.and_then(|(edges, _, gaps)| trial.add_path(&edges, axis, Some(gaps))) else {
                    record(&new.iter().map(|&id| trial.loops[id].clone()).collect_vec(), format!("{label}: no route"));
                    continue 'ways;
                };
                new.push(id);
            }
            let loops = new.iter().map(|&id| trial.loops[id].clone()).collect_vec();
            for &id in &involved {
                trial.del_loop(id);
            }
            match trial.dual_dropping_sparse(&new) {
                Ok((dual, dropped)) => {
                    record(&loops, format!("{label}: valid ({dropped} sparse loops removed)"));
                    trial.dual = Ok(dual);
                    return Some(trial);
                }
                Err(e) => record(&loops, format!("{label}: invalid: {e:?}")),
            }
        }
        None
    }
}
