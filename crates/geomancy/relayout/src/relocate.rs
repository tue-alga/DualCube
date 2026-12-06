//! Optimization by relocation, without gradients.
//!
//! An arc moves to the straight line between its corners in the joint harmonic map of its two patches onto two
//! rectangles side by side (the arc free between them). A corner of valence `k` moves to the centre of the joint
//! harmonic map of its `k` patches onto a fan of parallelograms around it (with angles `2 pi / k` at the centre), and
//! its arcs to the spokes of that fan. Arcs (and corners) whose patches are disjoint move at once; every move stays in
//! the patches it maps, so the layout stays valid.

use crate::{
    Map, Set, V2,
    cut::Cut,
    energy::{self, Energy, Weights},
    layout::{Layout, Side},
    mesh::Mesh,
    param,
    surface::Point,
    trace,
};
use rayon::prelude::*;
use std::f64::consts::TAU;

#[derive(Clone, Debug)]
pub struct Options {
    pub iterations: usize,
    /// Stop when an iteration lowers the energy by less than this fraction.
    pub tolerance: f64,
    pub corners: bool,
    pub arcs: bool,
    pub weights: Weights,
    /// Per patch, the direction it should face, and the weight of facing it (see `energy::Setup::labels`).
    pub labels: Option<(Vec<crate::V3>, f64)>,
    /// The largest inner angle at a corner of a patch (see `energy::Setup::corner_limit`).
    pub corner_limit: Option<f64>,
    /// The creases, and the weight of the crease length inside a patch (see `energy::Setup::features`).
    pub features: Option<(std::sync::Arc<crate::features::Features>, f64)>,
    pub verbose: bool,
}

impl Default for Options {
    fn default() -> Self {
        Self { iterations: 50, tolerance: 1e-4, corners: true, arcs: true, weights: Weights::default(), labels: None, corner_limit: Some(150.), features: None, verbose: true }
    }
}

#[derive(Clone, Debug)]
pub struct Iteration {
    pub energy: Energy,
    pub seconds: f64,
    pub moved_corners: usize,
    pub moved_arcs: usize,
    pub failed: usize,
}

/// Groups of items whose patches are disjoint (greedy coloring).
fn independent(sets: &[Vec<usize>]) -> Vec<Vec<usize>> {
    let mut classes: Vec<(Set<usize>, Vec<usize>)> = vec![];
    for (i, set) in sets.iter().enumerate() {
        match classes.iter_mut().find(|(used, _)| set.iter().all(|p| !used.contains(p))) {
            Some((used, items)) => {
                used.extend(set.iter().copied());
                items.push(i);
            }
            None => classes.push((set.iter().copied().collect(), vec![i])),
        }
    }
    classes.into_iter().map(|(_, items)| items).collect()
}

/// Per corner, its patches in order around it (each with the index of its side leaving the corner); `None` where the
/// corner is irregular (an arc from it to itself, or a patch at it twice).
pub fn rings(layout: &Layout) -> Vec<Option<Vec<(usize, usize)>>> {
    let mut at: Vec<Vec<(usize, usize)>> = vec![vec![]; layout.corners.len()];
    for (p, sides) in layout.patches.iter().enumerate() {
        for (k, side) in sides.iter().enumerate() {
            at[side.start(layout)].push((p, k));
        }
    }
    (0..layout.corners.len())
        .map(|c| {
            let items = &at[c];
            if items.is_empty() || layout.arcs.iter().any(|a| a.ends[0] == c && a.ends[1] == c) {
                return None;
            }
            let mut patches: Vec<usize> = items.iter().map(|x| x.0).collect();
            patches.sort();
            patches.dedup();
            if patches.len() != items.len() {
                return None;
            }
            // The next patch around: the one whose side arriving at the corner is this one's leaving side.
            let mut ring = vec![items[0]];
            loop {
                let (p, k) = *ring.last()?;
                let out = layout.patches[p][k].arc;
                let next = items.iter().copied().find(|&(q, j)| q != p && layout.patches[q][(j + 3) % 4].arc == out)?;
                if next == ring[0] {
                    break;
                }
                if ring.len() > items.len() {
                    return None;
                }
                ring.push(next);
            }
            (ring.len() == items.len()).then_some(ring)
        })
        .collect()
}

/// Where a corner moves in the joint map of its patches.
#[derive(Clone, Copy, Debug)]
pub enum Target {
    /// This fraction of the way to the centre.
    Centre(f64),
    /// In this direction, by this fraction of the mean spoke.
    Offset(f64, f64),
    /// At the nearest vertex of the surface on a crease (`true`: where creases meet, end or turn) inside the patches.
    Crease(bool),
}

struct Context<'a> {
    mesh: &'a Mesh,
    cut: &'a Cut,
    layout: &'a Layout,
    lengths: Vec<f64>,
    features: Option<&'a crate::features::Features>,
}

impl Context<'_> {
    fn length(&self, side: Side) -> f64 {
        self.lengths[side.arc]
    }

    /// The mean length of patch `p` along its side `k` (with the opposite side).
    fn extent(&self, p: usize, k: usize) -> f64 {
        let sides = self.layout.patches[p];
        (self.length(sides[k]) + self.length(sides[(k + 2) % 4])) / 2.
    }

    fn region(&self, patches: &[usize]) -> (Vec<usize>, Set<usize>) {
        let list: Vec<usize> = patches.iter().flat_map(|&p| self.cut.patch_triangles[p].iter().copied()).collect();
        let set = list.iter().copied().collect();
        (list, set)
    }

    /// The arc between its two patches, as the straight line in their joint map.
    /// (Per shape `(s1, s2)`: the arc as the curve `x = w sin^2(pi y / l) (s1 + 2 s2 cos(pi y / l))` in the joint map,
    /// for `w` the narrower of the two patches; `(0, 0)` is the straight line.)
    fn move_arc(&self, a: usize, sides: [Option<(usize, usize)>; 2], shapes: &[(f64, f64)]) -> Vec<Option<Vec<Point>>> {
        self.move_arc_inner(a, sides, shapes).unwrap_or_else(|| vec![None; shapes.len()])
    }

    fn move_arc_inner(&self, a: usize, sides: [Option<(usize, usize)>; 2], shapes: &[(f64, f64)]) -> Option<Vec<Option<Vec<Point>>>> {
        let ((p, i), (q, j)) = (sides[0]?, sides[1]?);
        if p == q {
            return None;
        }
        let (sp, sq) = (self.layout.patches[p], self.layout.patches[q]);
        // (Patches that share another arc would fix it twice.)
        if sp.iter().any(|s| s.arc != a && sq.iter().any(|t| t.arc == s.arc)) {
            return None;
        }
        let l = (self.extent(p, i) + self.extent(q, j)) / 2.;
        let (wp, wq) = (self.extent(p, (i + 1) % 4), self.extent(q, (j + 1) % 4));
        // P to the left of the arc (x < 0), Q to the right, the arc from (0, 0) to (0, l).
        let mut fixed: Map<usize, V2> = Map::default();
        let corners_p = [V2::new(0., l), V2::new(-wp, l), V2::new(-wp, 0.), V2::new(0., 0.)];
        for m in 1..4 {
            param::along(self.cut, &self.cut.side_vertices(sp[(i + m) % 4]), corners_p[m - 1], corners_p[m], &mut fixed);
        }
        let corners_q = [V2::new(0., 0.), V2::new(wq, 0.), V2::new(wq, l), V2::new(0., l)];
        for m in 1..4 {
            param::along(self.cut, &self.cut.side_vertices(sq[(j + m) % 4]), corners_q[m - 1], corners_q[m], &mut fixed);
        }
        let (list, set) = self.region(&[p, q]);
        let uv = param::harmonic(self.cut, &list, &fixed, param::Weights::Cotan).ok()?;
        let vertices = &self.cut.arc_vertices[a];
        let (start, end) = (vertices[0], vertices[vertices.len() - 1]);
        let blocked: Set<usize> = fixed.keys().copied().collect();
        let around = trace::around(self.cut, &list);
        let w = wp.min(wq);
        let trace_shape = |&(s1, s2): &(f64, f64)| -> Option<Vec<Point>> {
            let mut points = vec![self.cut.origins[start]];
            if s1 == 0. && s2 == 0. {
                points.extend(trace::trace(self.mesh, self.cut, &set, &around, &uv, &blocked, trace::Start::Vertex(start), uv[&start], end)?);
                return Some(points);
            }
            const PIECES: usize = 12;
            let curve = |k: usize| {
                let y = l * k as f64 / PIECES as f64;
                // (Both shapes leave the corners along the straight line: their slopes vanish at the ends.)
                let t = std::f64::consts::PI * y / l;
                let bump = t.sin() * t.sin();
                V2::new(w * (s1 * bump + 2. * s2 * bump * t.cos()), y)
            };
            let (mut from, mut at) = (trace::Start::Vertex(start), uv[&start]);
            for k in 1..=PIECES {
                let target = if k == PIECES { trace::End::Vertex(end) } else { trace::End::Point(curve(k)) };
                let (piece, triangle) = trace::trace_to(self.mesh, self.cut, &set, &around, &uv, &blocked, from, at, target)?;
                points.extend(piece);
                if k < PIECES {
                    from = trace::Start::Inside(triangle?);
                    at = curve(k);
                }
            }
            Some(points)
        };
        let mut candidates: Vec<Option<Vec<Point>>> = shapes.iter().map(trace_shape).collect();
        // Along the creases, if both corners are on them and a crease path joins them inside the two patches.
        if let Some(features) = self.features
            && let (Point::Vertex(u), Point::Vertex(v)) = (self.cut.origins[start], self.cut.origins[end])
            && features.on(u)
            && features.on(v)
        {
            let inner: Set<crate::mesh::Vert> = list.iter().flat_map(|&t| self.cut.triangles[t]).filter(|x| !blocked.contains(x)).filter_map(|x| if let Point::Vertex(w) = self.cut.origins[x] { Some(w) } else { None }).collect();
            if let Some(path) = features.path(u, v, |w| inner.contains(&w))
                && path.len() > 1
            {
                candidates.push(Some(path.into_iter().map(Point::Vertex).collect()));
            }
        }
        Some(candidates)
    }

    /// The corner moved to `target` in the joint map of its patches, with its arcs as the straight spokes from there.
    #[allow(clippy::type_complexity, reason = "the new corner and its arcs (by index, with their points), as in `Move`")]
    fn move_corner(&self, c: usize, ring: &[(usize, usize)], target: Target) -> Option<(Point, Vec<(usize, Vec<Point>)>)> {
        let k = ring.len();
        if k < 3 {
            return None;
        }
        // Spoke m is the side of patch m leaving the corner (and the side of patch m + 1 arriving at it).
        let spoke_arcs: Vec<usize> = ring.iter().map(|&(p, out)| self.layout.patches[p][out].arc).collect();
        let mut distinct = spoke_arcs.clone();
        distinct.sort();
        distinct.dedup();
        if distinct.len() != k {
            return None;
        }
        let radius: Vec<f64> = (0..k)
            .map(|m| {
                let (p, out) = ring[m];
                let (q, q_out) = ring[(m + 1) % k];
                (self.extent(p, out) + self.extent(q, (q_out + 3) % 4)) / 2.
            })
            .collect();
        let spoke = |m: usize| -> V2 {
            let angle = -TAU * m as f64 / k as f64;
            V2::new(angle.cos(), angle.sin()) * radius[m]
        };
        let mut fixed: Map<usize, V2> = Map::default();
        for (m, &(p, out)) in ring.iter().enumerate() {
            // Patch m lies between spoke m (leaving) and spoke m - 1 (arriving).
            let (s_out, s_in) = (spoke(m), spoke((m + k - 1) % k));
            let x = s_out + s_in;
            let sides = self.layout.patches[p];
            param::along(self.cut, &self.cut.side_vertices(sides[(out + 1) % 4]), s_out, x, &mut fixed);
            param::along(self.cut, &self.cut.side_vertices(sides[(out + 2) % 4]), x, s_in, &mut fixed);
        }
        let patches: Vec<usize> = ring.iter().map(|x| x.0).collect();
        let (list, set) = self.region(&patches);
        let uv = param::harmonic(self.cut, &list, &fixed, param::Weights::Cotan).ok()?;
        let here = uv[&self.cut.corner_vertices[c]];
        let target = match target {
            Target::Centre(step) => here * (1. - step),
            Target::Offset(angle, fraction) => here + V2::new(angle.cos(), angle.sin()) * fraction * radius.iter().sum::<f64>() / k as f64,
            Target::Crease(corners) => {
                let features = self.features?;
                let at = self.cut.positions[self.cut.corner_vertices[c]];
                let x = list.iter().flat_map(|&t| self.cut.triangles[t]).filter(|x| !fixed.contains_key(x)).filter(|&x| matches!(self.cut.origins[x], Point::Vertex(v) if features.on(v) && (!corners || features.corners.contains(&v)))).min_by(|&x, &y| (self.cut.positions[x] - at).norm().total_cmp(&(self.cut.positions[y] - at).norm()))?;
                // (Already there.)
                if self.cut.origins[x].key() == self.layout.corners[c].key() {
                    return None;
                }
                uv[&x]
            }
        };
        let (t, bary) = crate::param::locate(self.cut, &list, &uv, target)?;
        let centre = self.cut.point_in(self.mesh, t, bary);
        let blocked: Set<usize> = fixed.keys().copied().collect();
        let around = trace::around(self.cut, &list);
        let mut arcs = vec![];
        for &a in &spoke_arcs {
            let vertices = &self.cut.arc_vertices[a];
            let far = if self.layout.arcs[a].ends[0] == c { vertices[vertices.len() - 1] } else { vertices[0] };
            let mut points = trace::trace(self.mesh, self.cut, &set, &around, &uv, &blocked, trace::Start::Inside(t), target, far)?;
            points.insert(0, centre);
            if self.layout.arcs[a].ends[0] != c {
                points.reverse();
            }
            arcs.push((a, points));
        }
        Some((centre, arcs))
    }
}

/// Removes repeated points; with `simplify`, also the points inside faces (but the ends): the arc then runs straight
/// through every face, between the points where it crosses the edges.
fn clean(points: Vec<Point>, simplify: bool) -> Vec<Point> {
    let n = points.len();
    let mut result: Vec<Point> = vec![];
    for (k, p) in points.into_iter().enumerate() {
        if simplify && k > 0 && k + 1 < n && matches!(p, Point::Face(..)) {
            continue;
        }
        if result.last().is_none_or(|q| q.key() != p.key()) {
            result.push(p);
        }
    }
    result
}

/// A move of one item (a corner or an arc): its new corner positions and arcs, and the patches it changes.
struct Move {
    item: usize,
    corners: Vec<(usize, Point)>,
    arcs: Vec<(usize, Vec<Point>)>,
    patches: Vec<usize>,
}

struct State<'a> {
    mesh: &'a Mesh,
    setup: energy::Setup,
    cut: Cut,
    /// Per patch, its energy (not divided by the area).
    energy: Vec<f64>,
}

impl State<'_> {
    /// The objective and its parts that are not distortion (flips, corners, creases, labels), divided by the area.
    fn breakdown(&self, layout: &Layout) -> String {
        let parts: Vec<[f64; 4]> = (0..layout.patches.len()).into_par_iter().map(|p| energy::patch_energy(&self.cut, layout, p, &self.setup).map(|e| e.terms).unwrap_or_default()).collect();
        let sum = parts.iter().fold([0.; 4], |s, t| std::array::from_fn(|k| s[k] + t[k] / self.setup.area));
        format!("objective {:.6} (flips {:.4}, corners {:.4}, creases {:.4}, labels {:.4})", self.total(), sum[0], sum[1], sum[2], sum[3])
    }

    fn patch_energies(&self, layout: &Layout, cut: &Cut, patches: &[usize]) -> Vec<f64> {
        patches.par_iter().map(|&p| energy::patch_energy(cut, layout, p, &self.setup).map(|e| e.energy).unwrap_or(f64::INFINITY)).collect()
    }

    /// Applies the moves (of disjoint patches) and keeps those that lower the energy of their patches; the items kept.
    fn apply(&mut self, layout: &mut Layout, moves: Vec<Move>) -> Vec<usize> {
        let previous = layout.clone();
        for simplify in [true, false] {
            for m in &moves {
                for &(c, p) in &m.corners {
                    layout.corners[c] = p;
                }
                for (a, points) in &m.arcs {
                    layout.arcs[*a].points = clean(points.clone(), simplify);
                }
            }
            let Ok(cut) = Cut::build(self.mesh, layout) else {
                *layout = previous.clone();
                continue;
            };
            let touched: Vec<usize> = moves.iter().flat_map(|m| m.patches.iter().copied()).collect();
            let after: Map<usize, f64> = touched.iter().copied().zip(self.patch_energies(layout, &cut, &touched)).collect();
            let mut kept = vec![];
            for m in &moves {
                let old: f64 = m.patches.iter().map(|&p| self.energy[p]).sum();
                let new: f64 = m.patches.iter().map(|&p| after[&p]).sum();
                if new < old * (1. - 1e-9) {
                    kept.push(m.item);
                } else {
                    for &(c, _) in &m.corners {
                        layout.corners[c] = previous.corners[c];
                    }
                    for (a, _) in &m.arcs {
                        layout.arcs[*a].points = previous.arcs[*a].points.clone();
                    }
                }
            }
            let cut = if kept.len() == moves.len() {
                cut
            } else {
                match Cut::build(self.mesh, layout) {
                    Ok(cut) => cut,
                    Err(_) => {
                        *layout = previous.clone();
                        return vec![];
                    }
                }
            };
            for (p, e) in touched.iter().copied().zip(self.patch_energies(layout, &cut, &touched)) {
                self.energy[p] = e;
            }
            self.cut = cut;
            return kept;
        }
        vec![]
    }

    /// The energy of the patches of every move after it (`None` where the moves cannot be made), without making them.
    fn trial(&self, layout: &mut Layout, moves: &[Move]) -> Vec<Option<f64>> {
        let previous = layout.clone();
        let mut result = vec![None; moves.len()];
        for simplify in [true, false] {
            for m in moves {
                for &(c, p) in &m.corners {
                    layout.corners[c] = p;
                }
                for (a, points) in &m.arcs {
                    layout.arcs[*a].points = clean(points.clone(), simplify);
                }
            }
            let cut = Cut::build(self.mesh, layout);
            if let Ok(cut) = &cut {
                let touched: Vec<usize> = moves.iter().flat_map(|m| m.patches.iter().copied()).collect();
                let after: Map<usize, f64> = touched.iter().copied().zip(self.patch_energies(layout, cut, &touched)).collect();
                for (k, m) in moves.iter().enumerate() {
                    result[k] = Some(m.patches.iter().map(|&p| after[&p]).sum());
                }
            }
            for m in moves {
                for &(c, _) in &m.corners {
                    layout.corners[c] = previous.corners[c];
                }
                for (a, _) in &m.arcs {
                    layout.arcs[*a].points = previous.arcs[*a].points.clone();
                }
            }
            if cut.is_ok() {
                break;
            }
        }
        result
    }

    fn total(&self) -> f64 {
        self.energy.iter().sum::<f64>() / self.setup.area
    }
}

pub fn optimize(mesh: &Mesh, layout: &mut Layout, options: &Options) -> Result<Vec<Iteration>, String> {
    let timer = std::time::Instant::now();
    let arc_patches = layout.arc_patches();
    let ring = rings(layout);
    let corner_patches: Vec<Vec<usize>> = ring.iter().map(|r| r.as_ref().map(|r| r.iter().map(|x| x.0).collect()).unwrap_or_default()).collect();
    let corner_classes = independent(&corner_patches);
    let arc_patch_lists: Vec<Vec<usize>> = arc_patches.iter().map(|s| s.iter().flatten().map(|x| x.0).collect()).collect();
    let arc_classes = independent(&arc_patch_lists);
    let cut = Cut::build(mesh, layout)?;
    let mut setup = energy::Setup::new(&cut, options.weights);
    setup.labels = options.labels.clone();
    setup.flip_penalty = 100.;
    setup.corner_limit = options.corner_limit;
    setup.corner_penalty = 10.;
    setup.features = options.features.clone();
    let energies: Vec<f64> = (0..layout.patches.len()).into_par_iter().map(|p| energy::patch_energy(&cut, layout, p, &setup).map(|e| e.energy)).collect::<Result<_, _>>()?;
    let mut state = State { mesh, setup, cut, energy: energies };
    let start = energy::evaluate(&state.cut, layout, options.weights)?;
    if options.verbose {
        println!("iteration 0: energy {:.6} (stretch {:.4}, flipped {} = {:.2e} of the area), {} corner groups, {} arc groups, {:.3} s", start.total, start.stretch, start.flipped, start.flipped_area, corner_classes.len(), arc_classes.len(), timer.elapsed().as_secs_f64());
        println!("  {}", state.breakdown(layout));
    }
    let mut history = vec![Iteration { energy: start, seconds: timer.elapsed().as_secs_f64(), moved_corners: 0, moved_arcs: 0, failed: 0 }];
    let mut radius = vec![0.25; layout.corners.len()];
    let mut arc_radius = vec![0.1; layout.arcs.len()];
    let mut shaping = false;
    let mut previous_total = state.total();
    let mut stalled = 0;
    for iteration in 1..=options.iterations {
        let (mut moved_corners, mut moved_arcs, mut failed) = (0, 0, 0);
        if options.corners {
            // Per group: the centre and six offsets (by the corner's radius) are tried at once for all its corners; every
            // corner takes the best that lowers its energy.
            let turn = iteration as f64 * 0.5;
            let mut targets: Vec<Target> = vec![Target::Centre(1.)];
            targets.extend((0..6).map(|d| Target::Offset(turn + d as f64 * TAU / 6., 0.)));
            if options.features.is_some() {
                targets.extend([Target::Crease(true), Target::Crease(false)]);
            }
            for class in &corner_classes {
                let active: Vec<usize> = class.iter().copied().filter(|&c| ring[c].is_some() && radius[c] >= 1. / 128.).collect();
                let mut best: Map<usize, (f64, Move)> = Map::default();
                for target in &targets {
                    let moves: Vec<Move> = {
                        let lengths = state.cut.arc_vertices.iter().map(|v| state.cut.length(v)).collect();
                        let context = Context { mesh, cut: &state.cut, layout, lengths, features: options.features.as_ref().map(|(f, _)| &**f) };
                        active
                            .par_iter()
                            .filter_map(|&c| {
                                let t = match *target {
                                    Target::Offset(angle, _) => Target::Offset(angle, radius[c]),
                                    other => other,
                                };
                                context.move_corner(c, ring[c].as_ref().unwrap(), t).map(|(p, arcs)| Move { item: c, corners: vec![(c, p)], arcs, patches: corner_patches[c].clone() })
                            })
                            .collect()
                    };
                    let energies = state.trial(layout, &moves);
                    for (m, e) in moves.into_iter().zip(energies) {
                        let Some(e) = e else { continue };
                        let old: f64 = m.patches.iter().map(|&p| state.energy[p]).sum();
                        if e < old * (1. - 1e-9) && best.get(&m.item).is_none_or(|(b, _)| e < *b) {
                            best.insert(m.item, (e, m));
                        }
                    }
                }
                let kept = state.apply(layout, best.into_values().map(|(_, m)| m).collect());
                for &c in &active {
                    if kept.contains(&c) {
                        radius[c] = (radius[c] * 1.5).min(0.5);
                        moved_corners += 1;
                    } else {
                        radius[c] /= 2.;
                        failed += 1;
                    }
                }
            }
        }
        if options.arcs {
            // Per group: the straight line of the joint map, and bulges and S-curves around it (by the arc's radius), are
            // tried at once for all its arcs; every arc takes the best that lowers its energy.
            for class in &arc_classes {
                let shapes_of = |a: usize| -> Vec<(f64, f64)> {
                    let r = arc_radius[a];
                    if !shaping || r < 1. / 128. { vec![(0., 0.)] } else { vec![(0., 0.), (r, 0.), (-r, 0.), (0., r), (0., -r)] }
                };
                let candidates: Vec<(usize, Vec<Option<Vec<Point>>>)> = {
                    let lengths = state.cut.arc_vertices.iter().map(|v| state.cut.length(v)).collect();
                    let context = Context { mesh, cut: &state.cut, layout, lengths, features: options.features.as_ref().map(|(f, _)| &**f) };
                    class.par_iter().map(|&a| (a, context.move_arc(a, arc_patches[a], &shapes_of(a)))).collect()
                };
                let mut best: Map<usize, (f64, Move)> = Map::default();
                for k in 0..6 {
                    let moves: Vec<Move> = candidates.iter().filter_map(|(a, c)| c.get(k).cloned().flatten().map(|points| Move { item: *a, corners: vec![], arcs: vec![(*a, points)], patches: arc_patch_lists[*a].clone() })).collect();
                    if moves.is_empty() {
                        continue;
                    }
                    let energies = state.trial(layout, &moves);
                    for (m, e) in moves.into_iter().zip(energies) {
                        let Some(e) = e else { continue };
                        let old: f64 = m.patches.iter().map(|&p| state.energy[p]).sum();
                        if e < old * (1. - 1e-9) && best.get(&m.item).is_none_or(|(b, _)| e < *b) {
                            best.insert(m.item, (e, m));
                        }
                    }
                }
                let kept = state.apply(layout, best.into_values().map(|(_, m)| m).collect());
                for &a in class {
                    if kept.contains(&a) {
                        if shaping {
                            arc_radius[a] = (arc_radius[a] * 1.5).min(0.5);
                        }
                        moved_arcs += 1;
                    } else {
                        if shaping {
                            arc_radius[a] /= 2.;
                        }
                        failed += 1;
                    }
                }
            }
        }
        let e = energy::evaluate(&state.cut, layout, options.weights)?;
        if options.verbose {
            println!("iteration {iteration}: energy {:.6} (stretch {:.4}, flipped {} = {:.2e} of the area), moved {moved_corners} corners and {moved_arcs} arcs, {failed} rejected, {:.3} s", e.total, e.stretch, e.flipped, e.flipped_area, timer.elapsed().as_secs_f64());
            println!("  {}", state.breakdown(layout));
        }
        let total = e.total;
        history.push(Iteration { energy: e, seconds: timer.elapsed().as_secs_f64(), moved_corners, moved_arcs, failed });
        // (Stop after three iterations without progress.)
        if total > previous_total * (1. - options.tolerance) {
            stalled += 1;
        } else {
            stalled = 0;
        }
        // (First corners and straight arcs; once they stall, arcs may also bend.)
        if stalled >= 3 || moved_corners + moved_arcs == 0 {
            if shaping {
                break;
            }
            shaping = true;
            stalled = 0;
            if options.verbose {
                println!("  arcs may bend from now on");
            }
        }
        previous_total = total;
    }
    Ok(history)
}
