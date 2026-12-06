//! Finding new loops on the mesh, along the flow graphs of `flow`, and placing them between existing ones.
//!
//! The points of loops on a mesh edge are ordered along it (see `EdgeOrder`), and a new loop may pass through any *gap*
//! between them.
//! Loops are found by A* search over (flow-graph half-edge, gap) pairs (see `LoopSampler::search_loop`). A move inside
//! a face crosses exactly the loops separating its two gaps: never one of the same direction. Existing loops thus never
//! block a new loop. Valid loops follow a cycle of regions that keeps the dual structure valid (see `StitchedDomain`
//! and `crate::fixing`), so they are valid by construction.

use crate::dual::{Dual, LoopRegionID, Tabu};
use crate::loops::{EdgeOrder, Loop, LoopID, edge_point};
use crate::prelude::PropertyViolationError;
use crate::prelude::*;
use orx_parallel::{IterIntoParIter, ParIter};
use rand::{
    rng,
    seq::{IndexedRandom, IteratorRandom},
};
use slotmap::SlotMap;
use std::sync::OnceLock;

pub use crate::flow::FlowGraph;

// The sign of the flow along a new loop relative to its labels: the side of the new loop that gets the positive label
// lies further back along the axis (see `LoopSampler::sample_new_loops`).
const ORIENTATION: f64 = -1.;

// The temperature new loops are sampled with, relative to the estimated cost of the cheapest (see
// `LoopSampler::sample_new_loops`).
const TEMPERATURE: f64 = 0.3;

/// A node of the gap graph: a half-edge and a gap along it. Gap `i` lies between the `i-1`th and `i`th loop
/// point on the half-edge, counted from its root.
pub type GapNode = (EdgeID, usize);

/// A loop found by search: its edges, its cost, and its gaps (`(exit index, gap)` pairs).
pub type LoopCandidate = (Vec<EdgeID>, f64, Vec<(usize, usize)>);

// A path of half-edges and its cost.
type Path = (Vec<EdgeID>, f64);

// Cost of crossing a loop of the same direction when inserting a loop into the existing loop orders.
const SAME_DIRECTION_CROSSING_COST: f64 = 1e6;
// Sampled loops must separate at least this fraction of the surface area from the rest.
const MIN_SEPARATED_AREA: f64 = 0.02;

// A position on a face boundary: side (half-edge index) and position along it (root to tip), ordered cyclically.
fn boundary_coord(side: usize, sub: usize) -> u64 {
    ((side as u64) << 32) | sub as u64
}

// Boundary coordinate of the corner of a face at the start of side `side`: after everything on the side before it.
fn corner_coord(side: usize) -> u64 {
    boundary_coord((side + 2) % 3, u32::MAX as usize)
}

// Whether `x` lies strictly between `p` and `q`, when walking along the (cyclic) boundary from `p` to `q`.
fn strictly_between(x: u64, p: u64, q: u64) -> bool {
    if p < q { p < x && x < q } else { x > p || x < q }
}

// A gap of a half-edge in its face: its boundary coordinate, and where a new loop passes it (midway between its ends,
// see `LoopSampler::placed`), in the coordinates of the face.
#[derive(Clone, Copy, Debug)]
struct GapPoint {
    coord: u64,
    uv: [f64; 2],
}

// A piece of an existing loop in a face (see `Piece`): the boundary coordinates of its ends, and its points in the
// coordinates of the face (its ends and its bends inside the face, in order).
#[derive(Clone, Debug)]
struct FaceChord {
    loop_id: LoopID,
    direction: Direction,
    ends: [u64; 2],
    path: Vec<[f64; 2]>,
}

impl FaceChord {
    // Whether a chord between the boundary coordinates `p` and `q` has the ends of this piece on different sides.
    fn separates(&self, p: u64, q: u64) -> bool {
        strictly_between(self.ends[0], p, q) != strictly_between(self.ends[1], p, q)
    }

    // How often the move from `p` to `q` crosses this piece: the segments of the piece it crosses. A segment between
    // two points on the boundary is crossed if their boundary coordinates alternate with those of `p` and `q`; another
    // if the ends of each lie on different sides of the other (exactly).
    fn crossings(&self, p: GapPoint, q: GapPoint) -> usize {
        if self.path.len() == 2 {
            return usize::from(self.separates(p.coord, q.coord));
        }
        let orient = |a: [f64; 2], b: [f64; 2], c: [f64; 2]| robust::orient2d(robust::Coord { x: a[0], y: a[1] }, robust::Coord { x: b[0], y: b[1] }, robust::Coord { x: c[0], y: c[1] });
        let cross = |a: [f64; 2], b: [f64; 2], c: [f64; 2], d: [f64; 2]| orient(a, b, c) * orient(a, b, d) < 0. && orient(c, d, a) * orient(c, d, b) < 0.;
        self.path.windows(2).filter(|segment| cross(p.uv, q.uv, segment[0], segment[1])).count()
    }
}

// The pieces crossed by the move from `p` to `q`; `None` if it crosses a piece more than once (a move crosses every
// piece at most once).
fn crossed(chords: &[FaceChord], p: GapPoint, q: GapPoint) -> Option<Vec<&FaceChord>> {
    let mut crossed = vec![];
    for chord in chords {
        match chord.crossings(p, q) {
            0 => {}
            1 => crossed.push(chord),
            _ => return None,
        }
    }
    Some(crossed)
}

// Crossings of the move from `p` to `q` with pieces of the same direction and with pieces of other directions (see
// `crossed`).
fn count_crossings(chords: &[FaceChord], p: GapPoint, q: GapPoint, direction: Direction) -> Option<(usize, usize)> {
    let crossed = crossed(chords, p, q)?;
    let same = crossed.iter().filter(|chord| chord.direction == direction).count();
    Some((same, crossed.len() - same))
}

// Moves within `PROXIMITY_HOPS` faces of a loop cost up to `PROXIMITY_WEIGHT` more per nearby loop.
const PROXIMITY_HOPS: usize = 3;
const PROXIMITY_WEIGHT: f64 = 2.;

pub struct LoopSampler<'a> {
    mesh_ref: &'a Mesh<INPUT>,
    loops: &'a SlotMap<LoopID, Loop>,
    order: &'a EdgeOrder,
    flow_graphs: Option<&'a [FlowGraph; 3]>,
    // See `loop_proximity`; computed once, as the loops do not change.
    proximity: OnceLock<HashMap<FaceID, f64>>,
    // The pieces of the loops per face (see `FaceChord`), computed when first asked for.
    chords: OnceLock<HashMap<FaceID, Vec<FaceChord>>>,
}

impl<'a> LoopSampler<'a> {
    /// A sampler for the loops, with the order of their points along the edges (see `EdgeOrder`).
    #[must_use]
    pub fn new(mesh_ref: &'a Mesh<INPUT>, loops: &'a SlotMap<LoopID, Loop>, order: &'a EdgeOrder, flow_graphs: Option<&'a [FlowGraph; 3]>) -> Self {
        Self { mesh_ref, loops, order, flow_graphs, proximity: OnceLock::new(), chords: OnceLock::new() }
    }

    // The moves of the given loops (from a half-edge to the next one in its triangle), allowed besides those of the
    // flow graph so a loop along them can always be found (e.g., parallel to a loop that is replaced), at a high cost.
    fn moves_of(&self, loop_ids: &[LoopID]) -> HashMap<EdgeID, Vec<EdgeID>> {
        let mut extra: HashMap<EdgeID, Vec<EdgeID>> = HashMap::default();
        for [a, b] in loop_ids.iter().flat_map(|&id| self.loop_pairs(id)).filter(|[a, b]| a != b) {
            extra.entry(a).or_default().push(b);
        }
        extra
    }

    /// Up to `samples` new loops of `axis` for the loop structure without the loops `removed` (if none, a loop added to
    /// the structure as it is; all mutations find their new loops this way): the cycles through the regions left
    /// (merged across the removed loops) that make the structure valid (see `crate::fixing`), through one region (that
    /// of `start` if given, else a broken one if any, else one along the removed loops, else any), sampled with
    /// probability falling with their estimated cost (`exp(-cost / T)`, with `T` = `TEMPERATURE` times the cost of the
    /// cheapest), each searched on the mesh from `start` (else from a random point of that region), never crossing the
    /// half-edges `outside` (e.g., to stay in a part of the surface). The cycles are distinct and not tabu (along
    /// those, no loop was found before); those along which no loop is found become tabu (unless `outside` limits the
    /// search). Cheapest (per length) first, each with its cycle. The removed loops' moves are allowed. The dual
    /// structure must be built from the current loops.
    pub fn sample_new_loops(&self, dual: &Dual, removed: &[LoopID], axis: Direction, start: Option<GapNode>, samples: usize, outside: &HashSet<EdgeID>) -> Vec<(LoopCandidate, Tabu)> {
        let Some(merged) = dual.merged(removed, axis) else {
            return vec![];
        };
        let merged = &*merged;
        let merged_of = |node: GapNode| self.region_of_gap(dual, node).and_then(|region| merged.of_region.get(&region).copied());
        let first = match start {
            Some(start) => merged_of(start),
            None => {
                let broken = (0..merged.regions.len()).filter(|&r| merged.broken[r]).collect_vec();
                let candidates = [broken, merged.along_removed(dual), (0..merged.regions.len()).collect()].into_iter().find(|candidates| !candidates.is_empty()).unwrap_or_default();
                candidates.choose(&mut rng()).copied()
            }
        };
        let Some(first) = first else {
            return vec![];
        };
        let tree = dual.fixing_tree(merged, first);
        if tree.roots.is_empty() {
            return vec![];
        }

        // The estimated cost of a step through a region, from the side entered through to the side left through:
        // their distance, more if the direction leaves the plane of the axis or runs against the flow.
        let axis_vector = Vector3D::from(axis);
        let side_point = |region: usize, side: usize| {
            let segments = &merged.regions[region][side].segments;
            let sum: Vector3D = segments.iter().flat_map(|&segment| <[_; 2]>::from(dual.segment_to_endpoints(segment))).map(|id| dual.intersection(id).position).sum();
            sum / (2 * segments.len()) as f64
        };
        let step_cost = |region: usize, entry: usize, exit: usize| {
            let p = side_point(region, entry);
            let q = side_point(region, exit);
            let d = q - p;
            let length = d.norm();
            if length < 1e-12 {
                return 0.;
            }
            let along = (d.dot(&axis_vector) / length).abs().min(0.999);
            let tan2 = along * along / (1. - along * along);
            // The new segment gets the positive label on the side from `exit` to `entry` (see `Merged::passes`):
            // that side should lie further along the axis than the other.
            let sides = merged.regions[region].len();
            let mean_along = |from: usize, to: usize| {
                let along = (1..).map(|k| (from + k) % sides).take_while(|&i| i != to).map(|i| side_point(region, i).dot(&axis_vector)).collect_vec();
                (!along.is_empty()).then(|| along.iter().sum::<f64>() / along.len() as f64)
            };
            let against = match (mean_along(exit, entry), mean_along(entry, exit)) {
                (Some(positive), Some(negative)) if ORIENTATION * (positive - negative) < 0. => 10.,
                _ => 1.,
            };
            length * (1. + 10. * tan2) * against
        };

        // The cheapest cost and the log of the sum of weights from every node to the end (children come later).
        let n = tree.nodes.len();
        let step_costs: Vec<Vec<f64>> = (0..n)
            .map(|node| {
                let (region, entry) = tree.nodes[node];
                tree.steps[node].iter().map(|&(exit, _)| step_cost(region, entry, exit)).collect()
            })
            .collect();
        let mut best = vec![f64::INFINITY; n];
        for node in (0..n).rev() {
            best[node] = tree.steps[node].iter().zip(&step_costs[node]).map(|(&(_, child), &c)| c + child.map_or(0., |child| best[child])).fold(f64::INFINITY, f64::min);
        }
        let cheapest = tree.roots.iter().map(|&root| best[root]).fold(f64::INFINITY, f64::min);
        let t = (TEMPERATURE * cheapest).max(1e-12);
        // The log weights of the steps of a node (`exp(-cost / t)` times the weight of their rest).
        let terms = |log_z: &[f64], node: usize| tree.steps[node].iter().zip(&step_costs[node]).map(|(&(_, child), &c)| -c / t + child.map_or(0., |child| log_z[child])).collect_vec();
        let mut log_z = vec![f64::NEG_INFINITY; n];
        for node in (0..n).rev() {
            let terms = terms(&log_z, node);
            let max = terms.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            log_z[node] = if max == f64::NEG_INFINITY { max } else { max + terms.iter().map(|v| (v - max).exp()).sum::<f64>().ln() };
        }
        let pick = |weights: &[f64]| {
            let max = weights.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let w = weights.iter().map(|v| (v - max).exp()).collect_vec();
            (0..w.len()).collect_vec().choose_weighted(&mut rng(), |&i| w[i]).ok().copied()
        };

        // A route as a cycle of the loop structure (see `Tabu::Cycle`).
        let mut sorted = removed.to_vec();
        sorted.sort();
        let cycle = |route: &[(usize, usize, usize)]| {
            let side = |region: usize, side: usize| merged.regions[region][side].segments[0];
            let mut steps = route.iter().map(|&(region, entry, exit)| (side(region, entry), side(region, exit))).collect_vec();
            let first = steps.iter().position_min().unwrap_or(0);
            steps.rotate_left(first);
            Tabu::Cycle(axis, sorted.clone(), steps)
        };

        // Sample routes (distinct, and not tabu: along those, no valid loop was found before), and search each on
        // the mesh; the routes along which none is found become tabu.
        let mut seen = HashSet::default();
        let mut loops = vec![];
        let mut searched = 0;
        for _ in 0..2 * samples {
            if searched == samples {
                break;
            }
            let roots = tree.roots.iter().map(|&root| log_z[root]).collect_vec();
            let Some(r) = pick(&roots) else {
                break;
            };
            let mut node = tree.roots[r];
            let mut route = vec![];
            loop {
                let (region, entry) = tree.nodes[node];
                let Some(i) = pick(&terms(&log_z, node)) else {
                    break;
                };
                let (exit, child) = tree.steps[node][i];
                route.push((region, entry, exit));
                match child {
                    Some(child) => node = child,
                    None => break,
                }
            }
            let tabu = cycle(&route);
            if !seen.insert(route.clone()) || dual.tabu().contains(&tabu) {
                continue;
            }
            searched += 1;
            let Some(from) = start.or_else(|| self.start_in(first, axis, &merged_of)) else {
                continue;
            };
            match self.search_route(merged, &route, from, outside, &merged_of) {
                Some(candidate) => loops.push((candidate, tabu)),
                // (No loop along the route at all: not to be tried again. Only within a part, there may be one
                // elsewhere.)
                None if outside.is_empty() => dual.tabu().insert(tabu),
                None => {}
            }
        }
        loops.sort_by_key(|(candidate, _)| OrderedFloat(self.cost_per_length(candidate)));
        loops
    }

    /// A new loop of `axis` from gap node `start`, as in the paper ([Snoep et al.
    /// 2025](https://doi.org/10.1111/cgf.70195), section 4.1): for every other region, the valid cycle from the region
    /// of `start` through it that visits the fewest regions; one of these at random, and the cheapest loop along it.
    /// The dual structure must be built from the current loops.
    #[must_use]
    pub fn sample_fewest_regions_loop(&self, dual: &Dual, axis: Direction, start: GapNode) -> Option<LoopCandidate> {
        let merged = dual.merged(&[], axis)?;
        let merged = &*merged;
        let merged_of = |node: GapNode| self.region_of_gap(dual, node).and_then(|region| merged.of_region.get(&region).copied());
        let first = merged_of(start)?;
        let tree = dual.fixing_tree(merged, first);
        let n = tree.nodes.len();
        // Per node: the step that led to it, its depth (children come later), and the fewest steps to the end with the
        // step that starts them.
        let (mut parent, mut depth, mut rest) = (vec![None; n], vec![0; n], vec![(usize::MAX, 0); n]);
        for node in 0..n {
            for (i, child) in tree.steps[node].iter().enumerate().filter_map(|(i, &(_, child))| Some((i, child?))) {
                parent[child] = Some((node, i));
                depth[child] = depth[node] + 1;
            }
        }
        for node in (0..n).rev() {
            for (i, &(_, child)) in tree.steps[node].iter().enumerate() {
                let steps = child.map_or(0, |child| rest[child].0).saturating_add(1);
                if steps < rest[node].0 {
                    rest[node] = (steps, i);
                }
            }
        }
        let length = |node: usize| depth[node] + rest[node].0;
        let mut through: HashMap<usize, usize> = HashMap::default();
        for node in (0..n).filter(|&node| rest[node].0 != usize::MAX && tree.nodes[node].0 != first) {
            let best = through.entry(tree.nodes[node].0).or_insert(node);
            if length(node) < length(*best) {
                *best = node;
            }
        }
        let end = *through.into_values().collect_vec().choose(&mut rng())?;
        // The route: the steps down to the node, and on along the fewest steps.
        let mut steps = vec![];
        let mut at = end;
        while let Some((node, i)) = parent[at] {
            steps.push((node, i));
            at = node;
        }
        steps.reverse();
        let mut next = Some(end);
        while let Some(node) = next {
            steps.push((node, rest[node].1));
            next = tree.steps[node][rest[node].1].1;
        }
        let route = steps.into_iter().map(|(node, i)| (tree.nodes[node].0, tree.nodes[node].1, tree.steps[node][i].0)).collect_vec();
        self.search_route(merged, &route, start, &HashSet::default(), &merged_of)
    }

    // A random start (a gap node of the flow graph) in merged region `region`: in one of a few random faces, else in
    // the first face that has one from a random face on (a region can be a small part of the surface, e.g., a sliver
    // between two loops, which random faces rarely hit). `None` only if the region has none.
    fn start_in(&self, region: usize, axis: Direction, merged_of: &impl Fn(GapNode) -> Option<usize>) -> Option<GapNode> {
        const RANDOM_FACES: usize = 64;
        let graph = self.flow_graph(axis)?;
        let mesh = self.mesh_ref;
        let faces = mesh.face_ids();
        if faces.is_empty() {
            return None;
        }
        let in_face = |face: FaceID| mesh.edges(face).filter(|&edge| graph.moves.contains_node(edge)).find_map(|edge| (0..=self.crossing_count(edge)).filter(|&gap| merged_of((edge, gap)) == Some(region)).choose(&mut rng()).map(|gap| (edge, gap)));
        let offset = rand::random_range(0..faces.len());
        (0..RANDOM_FACES).find_map(|_| faces.choose(&mut rng()).and_then(|&face| in_face(face))).or_else(|| (0..faces.len()).find_map(|i| in_face(faces[(offset + i) % faces.len()])))
    }

    // A loop along a route through merged regions (see `sample_new_loops`) from gap node `start` in its first region:
    // it crosses the side every region is left through into the next region, in order (and the removed loops anywhere
    // within a region), back to `start`; never the half-edges `outside`.
    fn search_route(&self, merged: &crate::fixing::Merged, route: &[(usize, usize, usize)], start: GapNode, outside: &HashSet<EdgeID>, merged_of: &impl Fn(GapNode) -> Option<usize>) -> Option<LoopCandidate> {
        let n = route.len();
        if n < 2 {
            return None;
        }
        let extra = self.moves_of(&merged.removed);
        let mut cache: HashMap<GapNode, Option<usize>> = HashMap::default();
        self.retry_blocked(|revisited| {
            let blocked = outside.union(revisited).copied().collect::<HashSet<_>>();
            // Progress: the number of regions left so far (in region `route[progress % n]`).
            self.search_loop(merged.axis, &[(start, 0)], ((start.0, Some(start.1)), n), &blocked, &extra, |progress, _, _| progress, |progress, chord, target| {
                let Some(region) = *cache.entry(target).or_insert_with(|| merged_of(target)) else {
                    return vec![];
                };
                let (current, _, exit) = route[progress % n];
                let next = if merged.removed.contains(&chord.loop_id) { (region == current).then_some(progress) } else { (progress < n && chord.loop_id == merged.regions[current][exit].loop_id && region == route[(progress + 1) % n].0).then_some(progress + 1) };
                next.into_iter().collect()
            })
        })
    }

    /// The positions of the points of loop `l` (in order).
    pub fn loop_positions(&self, l: LoopID) -> Vec<Vector3D> {
        self.loops[l].positions(self.mesh_ref)
    }

    /// The half-edges through which a loop enters and leaves every face it passes through edges (see `Loop::pieces`;
    /// not the faces it enters or leaves through an input vertex).
    pub fn loop_pairs(&self, loop_id: LoopID) -> Vec<[EdgeID; 2]> {
        let points = &self.loops[loop_id].points;
        self.loops[loop_id].pieces(self.mesh_ref).into_iter().filter_map(|piece| Some([points[piece.from].half_edge_in(self.mesh_ref, piece.face)?, points[piece.to].half_edge_in(self.mesh_ref, piece.face)?])).collect()
    }

    /// The loops with points on the given half-edge, ordered along the half-edge (from root to tip).
    pub fn loops_on_edge(&self, edge: EdgeID) -> Vec<LoopID> {
        self.order.on(self.mesh_ref, edge).into_iter().map(|p| p.loop_id).collect()
    }

    /// The number of loop points on the given half-edge.
    pub fn crossing_count(&self, edge: EdgeID) -> usize {
        self.order.count(self.mesh_ref, edge)
    }

    // Index of the half-edge in its face.
    fn side_in_face(&self, edge: EdgeID) -> usize {
        self.mesh_ref.edges(self.mesh_ref.face(edge)).position(|e| e == edge).unwrap()
    }

    // Boundary coordinate (in the face of `edge`) of gap `gap` along `edge`.
    fn gap_coord(&self, edge: EdgeID, gap: usize) -> u64 {
        boundary_coord(self.side_in_face(edge), 2 * gap)
    }

    // Gap `gap` along `edge` in the face of `edge` (see `GapPoint`).
    fn gap_point(&self, edge: EdgeID, gap: usize) -> GapPoint {
        GapPoint { coord: self.gap_coord(edge, gap), uv: geom::triangle_side_point(self.side_in_face(edge), self.gap_middle(edge, gap)) }
    }

    // The pieces of the existing loops in the face (see `FaceChord`).
    fn face_chords(&self, face: FaceID) -> &[FaceChord] {
        let chords = self.chords.get_or_init(|| {
            let mut chords: HashMap<FaceID, Vec<FaceChord>> = HashMap::default();
            for (loop_id, l) in self.loops {
                for piece in l.pieces(self.mesh_ref) {
                    let face = piece.face;
                    let ends = [piece.from, piece.to].map(|index| {
                        // (At a corner: after every gap of the side before it, before the first gap of its own side.)
                        if let Some(corner) = l.points[index].corner_in(self.mesh_ref, face) {
                            return corner_coord(corner);
                        }
                        let edge = l.points[index].half_edge_in(self.mesh_ref, face).expect("a point on a side of the face");
                        let rank = self.order.rank(self.mesh_ref, edge, loop_id, index).expect("a point in the order");
                        boundary_coord(self.side_in_face(edge), 2 * rank + 1)
                    });
                    let n = l.points.len();
                    let path = (0..=(piece.to + n - piece.from) % n).map(|k| l.points[(piece.from + k) % n].uv(self.mesh_ref, face)).collect();
                    chords.entry(face).or_default().push(FaceChord { loop_id, direction: l.direction, ends, path });
                }
            }
            chords
        });
        chords.get(&face).map_or(&[], Vec::as_slice)
    }

    // The gap along `edges[i]` for every crossing `i` (where `edges[i + 1]` is its twin) of a new loop, avoiding
    // loops of the same direction and minimizing other crossings (exactly, by dynamic programming over the cycle).
    fn assign_gaps(&self, edges: &[EdgeID], direction: Direction) -> Vec<(usize, usize)> {
        let len = edges.len();
        let exits = loop_exits(self.mesh_ref, edges);
        let m = exits.len();
        if m == 0 {
            return vec![];
        }
        let counts = exits.iter().map(|&i| self.crossing_count(edges[i])).collect_vec();

        // For the face between crossing `k` and crossing `k + 1`: the cost of every combination of gaps.
        let transitions = (0..m)
            .map(|k| {
                let k1 = (k + 1) % m;
                let entry = edges[(exits[k] + 1) % len];
                let exit = edges[exits[k1]];
                let (nk, nk1) = (counts[k], counts[k1]);
                let face = self.mesh_ref.face(entry);
                if face != self.mesh_ref.face(exit) {
                    return vec![vec![0.; nk1 + 1]; nk + 1];
                }
                let chords = self.face_chords(face);
                (0..=nk)
                    .map(|gk| {
                        let p = self.gap_point(entry, nk - gk);
                        (0..=nk1)
                            .map(|gk1| {
                                let q = self.gap_point(exit, gk1);
                                count_crossings(chords, p, q, direction).map_or(f64::INFINITY, |(same, other)| same as f64 * SAME_DIRECTION_CROSSING_COST + other as f64)
                            })
                            .collect_vec()
                    })
                    .collect_vec()
            })
            .collect_vec();

        let mut best: Option<(f64, Vec<usize>)> = None;
        for g0 in 0..=counts[0] {
            let mut dp = vec![f64::INFINITY; counts[0] + 1];
            dp[g0] = 0.;
            let mut back: Vec<Vec<usize>> = Vec::with_capacity(m);
            for k in 0..m - 1 {
                let mut next = vec![f64::INFINITY; counts[k + 1] + 1];
                let mut arg = vec![0; counts[k + 1] + 1];
                for (g, &cost) in dp.iter().enumerate() {
                    if cost.is_infinite() {
                        continue;
                    }
                    for (g1, &step) in transitions[k][g].iter().enumerate() {
                        if cost + step < next[g1] {
                            next[g1] = cost + step;
                            arg[g1] = g;
                        }
                    }
                }
                back.push(arg);
                dp = next;
            }

            let Some((g_last, total)) = dp.iter().enumerate().filter(|(_, cost)| cost.is_finite()).map(|(g, &cost)| (g, cost + transitions[m - 1][g][g0])).min_by_key(|&(_, total)| OrderedFloat(total)) else {
                continue;
            };

            if best.as_ref().is_none_or(|(best_total, _)| total < *best_total) {
                let mut gaps = vec![0; m];
                gaps[m - 1] = g_last;
                for k in (0..m - 1).rev() {
                    gaps[k] = back[k][gaps[k + 1]];
                }
                best = Some((total, gaps));
            }
        }

        let (total, gaps) = best.unwrap_or_else(|| (f64::INFINITY, vec![0; m]));
        if total >= SAME_DIRECTION_CROSSING_COST {
            debug!("assign_gaps: the loop necessarily crosses a loop of the same direction");
        }

        exits.into_iter().zip(gaps).collect()
    }

    /// A new loop of the given direction along a path (half-edges alternately leaving a face and entering the next, as
    /// found by the searches), through the given gaps (`(exit index, gap)` pairs, e.g., from `sample_new_loops`), or
    /// else through the gaps that avoid loops of the same direction and cross the fewest others (see `assign_gaps`):
    /// every point midway between its neighbors on its edge.
    #[must_use]
    pub fn placed(&self, edges: &[EdgeID], direction: Direction, gaps: Option<Vec<(usize, usize)>>) -> Loop {
        let gaps = gaps.unwrap_or_else(|| self.assign_gaps(edges, direction));
        let points = gaps.into_iter().map(|(exit, gap)| edge_point(self.mesh_ref, edges[exit], self.gap_middle(edges[exit], gap))).collect();
        Loop::new(points, direction)
    }

    /// The positions of a (not yet inserted) loop along a path, as placed by `placed` (for previews).
    pub fn loop_positions_preview(&self, edges: &[EdgeID], direction: Direction) -> Vec<Vector3D> {
        self.placed(edges, direction, None).positions(self.mesh_ref)
    }

    /// The area cut off by a loop: all but the largest part it separates (zero if it does not separate).
    pub fn separated_area(&self, edges: &[EdgeID]) -> f64 {
        let mesh = self.mesh_ref;
        let mut crossed: ids::SecMap<EDGE, INPUT, ()> = ids::SecMap::new();
        for edge in edges {
            crossed.insert(edge, ());
        }
        let mut seen: ids::SecMap<FACE, INPUT, ()> = ids::SecMap::new();
        let mut areas = vec![];
        for start in mesh.face_ids() {
            if seen.contains_key(&start) {
                continue;
            }
            seen.insert(&start, ());
            let mut area = 0.;
            let mut stack = vec![start];
            while let Some(face) = stack.pop() {
                area += mesh.size(face);
                for edge in mesh.edges(face) {
                    if crossed.contains_key(&edge) {
                        continue;
                    }
                    let neighbor = mesh.face(mesh.twin(edge));
                    if !seen.contains_key(&neighbor) {
                        seen.insert(&neighbor, ());
                        stack.push(neighbor);
                    }
                }
            }
            areas.push(area);
        }
        if areas.len() < 2 {
            return 0.;
        }
        let total: f64 = areas.iter().sum();
        let largest = areas.iter().copied().fold(0., f64::max);
        total - largest
    }

    pub fn check_loop(&self, edges: &[EdgeID]) -> Result<(), PropertyViolationError> {
        let mesh = self.mesh_ref;
        // Edges shared with other loops are fine (loops are ordered along shared edges); duplicates are not.
        let mut seen = HashSet::default();
        // A loop alternates between twin pairs and same-face pairs, starting with whichever its first pair is.
        let valid = edges.len() >= 2 && edges.iter().all(|&e| seen.insert(e)) && edges.iter().circular_tuple_windows().enumerate().all(|(i, (&a, &b))| if (i % 2 == 0) == (mesh.twin(edges[0]) == edges[1]) { mesh.twin(a) == b } else { mesh.face(a) == mesh.face(b) });
        if !valid {
            debug!("check_loop: rejected a loop of {} edges", edges.len());
            return Err(PropertyViolationError::UnknownError);
        }
        Ok(())
    }

    // The position (from root to tip) midway between the points bounding gap `gap` along the half-edge (0 and 1 at its
    // ends).
    fn gap_middle(&self, edge: EdgeID, gap: usize) -> f64 {
        let at = |rank: Option<usize>, end: f64| rank.and_then(|rank| self.order.nth(self.mesh_ref, edge, rank)).map_or(end, |p| p.along);
        (at(gap.checked_sub(1), 0.) + at(Some(gap), 1.)) / 2.
    }

    // The loop region (of the given dual structure, which must be built from the current loops) of a gap node.
    fn region_of_gap(&self, dual: &Dual, (edge, gap): GapNode) -> Option<LoopRegionID> {
        dual.region_on_edge(edge, self.gap_middle(edge, gap))
    }

    /// A loop of `axis` through gap nodes `a` and `b`: from `a` to `b` it crosses exactly the loops `halves[0]` in
    /// order, and from `b` back to `a` exactly `halves[1]` (e.g., to initialize a loop structure with long loops, see
    /// `search_loop`). Returns the edges, the cost, and the gaps (`(exit index, gap)` pairs).
    pub fn find_crossing_loop_through(&self, axis: Direction, a: GapNode, b: GapNode, halves: [&[LoopID]; 2]) -> Option<LoopCandidate> {
        let half = |from: GapNode, to: GapNode, crossing_loops: &[LoopID]| {
            let k = crossing_loops.len();
            self.retry_blocked(|blocked| {
                // Progress: the number of crossings so far.
                self.search_loop(axis, &[(from, 0)], ((to.0, Some(to.1)), k), blocked, &HashMap::default(), |index, _, _| index, |index, chord, _| if index < k && chord.loop_id == crossing_loops[index] { vec![index + 1] } else { vec![] })
            })
        };
        let (mut edges, cost, mut gaps) = half(a, b, halves[0])?;
        let (rest, rest_cost, rest_gaps) = half(b, a, halves[1])?;
        let offset = edges.len();
        gaps.extend(rest_gaps.into_iter().map(|(exit, gap)| (exit + offset, gap)));
        edges.extend(rest);
        self.check_loop(&edges).ok()?;
        Some((edges, cost + rest_cost, gaps))
    }

    /// A loop of `axis` through gap nodes `a` and `b`, of two halves (`a` to `b` and back), as `find_chained_loop`.
    pub fn find_bridged_loop(&self, axis: Direction, a: GapNode, b: GapNode, halves: [&[LoopID]; 2], free: &[LoopID]) -> Option<LoopCandidate> {
        self.find_chained_loop(axis, &[(a, halves[0]), (b, halves[1])], free)
    }

    /// A loop of `axis` through the gap nodes of `pieces` in order (and back to the first): from every one it first
    /// crosses exactly the loops of that piece in order (e.g., an arc of a loop that is split, or the rest of a loop
    /// that is cut), then (a bridge) only loops of other axes and the loops `free` (e.g., the loops replaced), any
    /// number of times, to the gap node of the next piece. The moves of the loops `free` are allowed (see
    /// `moves_of`). Returns the edges, the cost, and the gaps (`(exit index, gap)` pairs).
    pub fn find_chained_loop(&self, axis: Direction, pieces: &[(GapNode, &[LoopID])], free: &[LoopID]) -> Option<LoopCandidate> {
        let extra = self.moves_of(free);
        let (mut edges, mut cost, mut gaps) = (vec![], 0., vec![]);
        for (i, &(from, along)) in pieces.iter().enumerate() {
            let to = pieces[(i + 1) % pieces.len()].0;
            let k = along.len();
            let (piece, piece_cost, piece_gaps) = self.retry_blocked(|blocked| {
                self.search_loop(axis, &[(from, 0)], ((to.0, Some(to.1)), k), blocked, &extra, |index, _, _| index, |index, chord, _| {
                    if index < k && chord.loop_id == along[index] {
                        vec![index + 1]
                    } else if index == k && (chord.direction != axis || free.contains(&chord.loop_id)) {
                        vec![k]
                    } else {
                        vec![]
                    }
                })
            })?;
            let offset = edges.len();
            gaps.extend(piece_gaps.into_iter().map(|(exit, gap)| (exit + offset, gap)));
            edges.extend(piece);
            cost += piece_cost;
        }
        self.check_loop(&edges).ok()?;
        Some((edges, cost, gaps))
    }

    /// Up to `limit` gap nodes inside a loop region (of the given dual structure, which must be built from the current
    /// loops), on the sides of the input faces of the region.
    #[must_use]
    pub fn gaps_in_region(&self, dual: &Dual, region: LoopRegionID, limit: usize) -> Vec<GapNode> {
        let mut found = vec![];
        let mut seen = HashSet::default();
        for (_, face, _) in dual.region_to_points(region) {
            for edge in self.mesh_ref.edges(face) {
                for gap in 0..=self.crossing_count(edge) {
                    if found.len() < limit && seen.insert((edge, gap)) && self.region_of_gap(dual, (edge, gap)) == Some(region) {
                        found.push((edge, gap));
                    }
                }
            }
        }
        found
    }

    /// The gap node on the side of the loop `loop_id` at its root (its right, see `loop_exits`), or at its tip, on a
    /// half-edge it crosses.
    #[must_use]
    pub fn beside(&self, loop_id: LoopID, edge: EdgeID, at_tip: bool) -> Option<GapNode> {
        let i = self.order.on(self.mesh_ref, edge).iter().position(|p| p.loop_id == loop_id)?;
        Some((edge, if at_tip { i + 1 } else { i }))
    }

    // Rerun a search (given its blocked half-edges) with the revisited edges blocked, while its result crosses a mesh
    // edge twice; up to three times.
    fn retry_blocked<T>(&self, mut search: impl FnMut(&HashSet<EdgeID>) -> Result<T, Option<Vec<EdgeID>>>) -> Option<T> {
        let mut blocked = HashSet::default();
        for _ in 0..3 {
            match search(&blocked) {
                Ok(found) => return Some(found),
                Err(Some(revisited)) => {
                    let mesh = self.mesh_ref;
                    let before = blocked.len();
                    blocked.extend(revisited.iter().flat_map(|&e| [e, mesh.twin(e)]));
                    if blocked.len() == before {
                        return None;
                    }
                }
                Err(None) => return None,
            }
        }
        None
    }

    // Cost per length, to compare loops of different lengths.
    pub fn cost_per_length(&self, (edges, cost, _): &LoopCandidate) -> f64 {
        let length = edges.iter().circular_tuple_windows().map(|(&a, &b)| (self.mesh_ref.position(b) - self.mesh_ref.position(a)).norm()).sum::<f64>();
        cost / length.max(1e-12)
    }

    // Per face, the summed closeness of loops within `PROXIMITY_HOPS` faces (1 on a loop, falling linearly to 0).
    fn loop_proximity(&self) -> HashMap<FaceID, f64> {
        let mesh = self.mesh_ref;
        let mut proximity: HashMap<FaceID, f64> = HashMap::default();
        for loop_ in self.loops.values() {
            let mut hops: HashMap<FaceID, usize> = HashMap::default();
            let mut frontier = loop_.segment_faces(mesh).unwrap_or_default();
            for &face in &frontier {
                hops.insert(face, 0);
            }
            for hop in 1..=PROXIMITY_HOPS {
                let mut next = vec![];
                for face in frontier {
                    for edge in mesh.edges(face) {
                        let neighbor = mesh.face(mesh.twin(edge));
                        hops.entry(neighbor).or_insert_with(|| {
                            next.push(neighbor);
                            hop
                        });
                    }
                }
                frontier = next;
            }
            for (face, hop) in hops {
                *proximity.entry(face).or_default() += (PROXIMITY_HOPS + 1 - hop) as f64 / (PROXIMITY_HOPS + 1) as f64;
            }
        }
        proximity
    }

    // A* over (gap node, progress) states: the cheapest path from one of the states `from` to state `to` (at any gap of
    // its half-edge if its gap is `None`; a loop if it ends where it starts). `pass` gives the progress after a move
    // (its entry and exit half-edges), then `transition` the allowed progress after each loop it crosses. Blocked
    // half-edges are never crossed. Moves near loops cost more (see `PROXIMITY_WEIGHT`), never less than their flow
    // weight, so the heuristic stays admissible. Fails with the revisited edges, if any.
    fn search_loop<P: Copy + Eq + std::hash::Hash>(&self, axis: Direction, from: &[(GapNode, P)], to: ((EdgeID, Option<usize>), P), blocked: &HashSet<EdgeID>, extra_moves: &HashMap<EdgeID, Vec<EdgeID>>, pass: impl Fn(P, EdgeID, EdgeID) -> P, mut transition: impl FnMut(P, &FaceChord, GapNode) -> Vec<P>) -> Result<LoopCandidate, Option<Vec<EdgeID>>> {
        const MAX_EXPANSIONS: usize = 1_000_000;
        let mesh = self.mesh_ref;
        let graph = self.flow_graph(axis).ok_or(None)?;
        let proximity = (graph.cost == LoopCost::Flow).then(|| self.proximity.get_or_init(|| self.loop_proximity()));
        let from = from.iter().filter(|((edge, _), _)| graph.moves.contains_node(*edge) || extra_moves.contains_key(edge)).map(|&state| (state, 0.)).collect_vec();
        if from.is_empty() {
            return Err(None);
        }
        // The extra moves cost as much as the most expensive moves along the flow.
        let extra_cost = |a: EdgeID, b: EdgeID| (mesh.position(b) - mesh.position(a)).norm() * graph.cost_per_distance * 10.;

        // (The landmark bound holds for the moves of the flow graph only.)
        let heuristic = self.flow_graph_heuristic(graph, to.0.0, extra_moves.is_empty());

        let mut search = fastar::Search::new().limit(MAX_EXPANSIONS, usize::MAX);
        let found = search.run(
            from,
            |&(node, progress): &(GapNode, P), _, out| {
                let (edge, gap) = node;
                let face = mesh.face(edge);
                let chords = self.face_chords(face);
                let p = self.gap_point(edge, gap);
                let crowding = 1. + PROXIMITY_WEIGHT * proximity.and_then(|proximity| proximity.get(&face)).copied().unwrap_or(0.);
                let extra = extra_moves.get(&edge).into_iter().flatten().map(|&next| (next, extra_cost(edge, next)));
                for (next, weight) in graph.outgoing(edge).chain(extra) {
                    if next == mesh.twin(edge) || mesh.face(next) != face || blocked.contains(&next) {
                        continue;
                    }
                    let step = weight * crowding;
                    let progress = pass(progress, edge, next);
                    let n_next = self.crossing_count(next);
                    for next_gap in 0..=n_next {
                        let q = self.gap_point(next, next_gap);
                        let Some(crossed) = crossed(chords, p, q) else {
                            continue;
                        };
                        let target = (mesh.twin(next), n_next - next_gap);
                        let next_progress = match crossed.len() {
                            0 => vec![progress],
                            1 => transition(progress, crossed[0], target),
                            _ => self.cross_in_order(face, p.coord, &crossed, progress, target, &mut transition),
                        };
                        out.extend(next_progress.into_iter().map(|next_progress| ((target, next_progress), step, ())));
                    }
                }
            },
            |&(node, _)| heuristic(node.0),
            |&((edge, gap), progress)| edge == to.0.0 && to.0.1.is_none_or(|g| g == gap) && progress == to.1,
        );
        let (states, cost) = match found {
            Ok(path) => (path.nodes, path.cost),
            Err(_) => {
                debug!("search_loop: no path, axis={axis:?} expansions={}", search.expanded());
                return Err(None);
            }
        };
        // Every transition is a move inside a face (entry to exit half-edge) followed by crossing the exit half-edge.
        let mut edges = vec![];
        let mut gaps = vec![];
        for w in states.windows(2) {
            let ((entry, _), _) = w[0];
            let ((target_edge, target_gap), _) = w[1];
            let exit = mesh.twin(target_edge);
            let exit_gap = self.crossing_count(exit) - target_gap;
            edges.push(entry);
            gaps.push((edges.len(), exit_gap));
            edges.push(exit);
        }
        // An open path is only checked for revisits; the rest is checked with its loop.
        let invalid = if states.first().map(|(node, _)| node) == states.last().map(|(node, _)| node) { self.check_loop(&edges).is_err() } else { edges.iter().duplicates().next().is_some() };
        if invalid {
            let revisited = edges.iter().duplicates().copied().collect_vec();
            debug!("search_loop: rejected, revisits {} edges, axis={axis:?}", revisited.len());
            return Err((!revisited.is_empty()).then_some(revisited));
        }
        Ok((edges, cost, gaps))
    }

    // The progress after a move from `p` (on the boundary of `face`) to `target` that crosses several loops (`crossed`)
    // in the triangle: their transitions one after the other, in every order the triangle allows (a loop is crossed
    // next if some point on the triangle's boundary lies across exactly the loops crossed so far and it; that point
    // gives the region in between).
    fn cross_in_order<P: Copy + Eq + std::hash::Hash>(&self, face: FaceID, p: u64, crossed: &[&FaceChord], progress: P, target: GapNode, transition: &mut impl FnMut(P, &FaceChord, GapNode) -> Vec<P>) -> Vec<P> {
        // Only loops that do not cross each other in the triangle: then the order along the move is fixed (else it
        // depends on where exactly they cross, which the boundary does not tell).
        let tangled = crossed.iter().array_combinations().any(|[a, b]| a.separates(b.ends[0], b.ends[1]));
        if tangled {
            return vec![];
        }
        let positions = self.mesh_ref.edges(face).flat_map(|edge| (0..=self.crossing_count(edge)).map(move |gap| (edge, gap))).map(|(edge, gap)| ((edge, gap), self.gap_coord(edge, gap))).collect_vec();
        let mut out: HashSet<P> = HashSet::default();
        let mut stack = vec![(vec![false; crossed.len()], progress)];
        while let Some((done, progress)) = stack.pop() {
            let left = done.iter().filter(|&&d| !d).count();
            for i in (0..crossed.len()).filter(|&i| !done[i]) {
                if left == 1 {
                    out.extend(transition(progress, crossed[i], target));
                    continue;
                }
                let mut want = done.clone();
                want[i] = true;
                let Some(&(node, _)) = positions.iter().find(|&&(_, x)| crossed.iter().zip(&want).all(|(chord, &w)| chord.separates(p, x) == w)) else {
                    continue;
                };
                // The intermediate node is a point of the region in between; on the side of the triangle, as seen
                // from across its edge (as the targets of moves are).
                let (edge, gap) = node;
                let across = (self.mesh_ref.twin(edge), self.crossing_count(edge) - gap);
                for next in transition(progress, crossed[i], across) {
                    stack.push((want.clone(), next));
                }
            }
        }
        out.into_iter().collect()
    }

    /// Admissible, consistent A* bound towards `goal`: the larger of the midpoint distance times the least cost per
    /// distance of `graph` (twins share a midpoint; by the triangle inequality) and, with `landmarks`, its landmark
    /// bound (see `FlowGraph::bound_towards`). Search costs are at least the flow weights, so both stay valid in gap
    /// graphs.
    fn flow_graph_heuristic<'s>(&'s self, graph: &'s FlowGraph, goal: EdgeID, landmarks: bool) -> impl Fn(EdgeID) -> f64 + 's {
        let mesh = self.mesh_ref;
        let midpoint = move |edge: EdgeID| (mesh.position(mesh.root(edge)) + mesh.position(mesh.toor(edge))) * 0.5;
        let goal_midpoint = midpoint(goal);
        let scale = graph.cost_per_distance;
        let bound = landmarks.then(|| graph.bound_towards(goal));
        move |node: EdgeID| {
            let distance = scale * (midpoint(node) - goal_midpoint).norm();
            bound.as_ref().map_or(distance, |bound| distance.max(bound(node)))
        }
    }

    fn orient_anchor_pair([e1, e2]: [EdgeID; 2], graph: &FlowGraph) -> Option<[EdgeID; 2]> {
        let weight = |a, b| graph.moves.edge_weight(a, b).copied().map(OrderedFloat);
        match (weight(e1, e2), weight(e2, e1)) {
            (Some(forward), Some(backward)) if forward > backward => Some([e2, e1]),
            (Some(_), _) => Some([e1, e2]),
            (None, Some(_)) => Some([e2, e1]),
            (None, None) => None,
        }
    }

    fn flow_graph(&self, direction: Direction) -> Option<&'a FlowGraph> {
        self.flow_graphs.map(|flow_graphs| &flow_graphs[direction as usize])
    }

    /// The cheapest loop of `direction` through all the anchors (moves inside a face, each in its cheaper orientation),
    /// in order, crossing loops of other directions only: from across the first anchor (at any gap) through the others
    /// (progress: the anchors passed) to the first again.
    pub fn find_anchored_loop(&self, anchors: &[[EdgeID; 2]], direction: Direction) -> Option<Path> {
        let graph = self.flow_graph(direction)?;
        let anchors = anchors.iter().map(|&anchor| Self::orient_anchor_pair(anchor, graph)).collect::<Option<Vec<_>>>()?;
        let [entry, exit] = *anchors.first()?;
        let k = anchors.len();
        let start = self.mesh_ref.twin(exit);
        let starts = (0..=self.crossing_count(start)).map(|gap| ((start, gap), 1)).collect_vec();
        let pass = |passed: usize, from: EdgeID, to: EdgeID| if passed < k && anchors[passed] == [from, to] { passed + 1 } else { passed };
        let (mut edges, cost, _) = self.retry_blocked(|blocked| self.search_loop(direction, &starts, ((entry, None), k), blocked, &HashMap::default(), pass, |passed, chord, _| if chord.direction == direction { vec![] } else { vec![passed] }))?;
        edges.extend([entry, exit]);
        if self.check_loop(&edges).is_err() {
            debug!("find_anchored_loop: invalid loop");
            return None;
        }
        Some((edges, cost + graph.moves.edge_weight(entry, exit).copied()?))
    }

    pub fn sample_loops(&self, n: usize, axis: Direction, score: impl Fn((&[EdgeID], f64)) -> f64 + Sync + Send) -> Vec<Vec<EdgeID>> {
        if n == 0 {
            return vec![];
        }
        let Some(flow_graph) = self.flow_graph(axis) else {
            debug!("sample_loops: no flow graph for {axis:?}");
            return vec![vec![]; n];
        };

        // Number of bands along the axis (see below), each contributing up to two anchors.
        let selected_target = (3 * n).min(n * n).max(1);
        let candidate_pool = 50 * selected_target;

        // Random anchors (moves inside a face), ranked by alignment: cost per length (not cost, which would favor
        // small faces). Moves against the flow may not exist in the flow graph.
        let edges = self.mesh_ref.edge_ids();
        let axis_vector = Vector3D::from(axis);
        let ranked = (0..candidate_pool)
            .filter_map(|_| {
                let e1 = *edges.iter().choose(&mut rng())?;
                let e2 = self.mesh_ref.next(e1);
                let weight = [(e1, e2), (e2, e1)].into_iter().filter_map(|(a, b)| flow_graph.moves.edge_weight(a, b).copied()).reduce(f64::min)?;
                let length = (self.mesh_ref.position(e2) - self.mesh_ref.position(e1)).norm();
                Some(([e1, e2], weight / length.max(1e-12)))
            })
            .collect_vec();

        // Spread the anchors over bands along the axis (loops of an axis are roughly its level sets).
        let coordinate = |edge: EdgeID| self.mesh_ref.position(edge).dot(&axis_vector);
        let (lo, hi) = edges.iter().map(|&e| coordinate(e)).fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), c| (lo.min(c), hi.max(c)));
        let band = |edge: EdgeID| (((coordinate(edge) - lo) / (hi - lo).max(1e-12) * selected_target as f64) as usize).min(selected_target - 1);
        // In every band: the best aligned anchor, and a random anchor among the better aligned half (for variety:
        // the best aligned anchor may lie on a feature that only permits a local loop).
        let mut per_band: HashMap<usize, Vec<([EdgeID; 2], f64)>> = HashMap::default();
        for &(anchor, rank) in &ranked {
            per_band.entry(band(anchor[0])).or_default().push((anchor, rank));
        }
        let mut selected = vec![];
        for mut anchors in per_band.into_values() {
            anchors.sort_by_key(|&(_, rank)| OrderedFloat(rank));
            selected.push(anchors[0].0);
            if anchors.len() > 2 {
                let half = anchors.len().div_ceil(2);
                if let Some(&(anchor, _)) = anchors[1..half].iter().choose(&mut rng()) {
                    selected.push(anchor);
                }
            }
        }
        let selected_target = selected_target.max(selected.len());
        // The other anchors, best aligned first: to fill up the bands without anchors, and to try
        // further if the loops of the selected anchors are dropped (below).
        let mut others = ranked.into_iter().sorted_by_key(|&(_, rank)| OrderedFloat(rank)).map(|(anchor, _)| anchor).filter(|anchor| !selected.contains(anchor)).unique().collect_vec().into_iter();
        selected.extend(others.by_ref().take(selected_target.saturating_sub(selected.len())));

        // Drop loops that cut off a tiny part (e.g., around a flow singularity); non-separating loops never do.
        let total_area: f64 = self.mesh_ref.face_ids().into_iter().map(|f| self.mesh_ref.size(f)).sum();
        let loops_through = |anchors: Vec<[EdgeID; 2]>| {
            anchors
                .into_iter()
                .iter_into_par()
                .with_pool(pool())
                .filter_map(|anchor| self.find_anchored_loop(&[anchor], axis))
                .filter(|(path, _)| {
                    let separated = self.separated_area(path);
                    !(separated > 0. && separated < MIN_SEPARATED_AREA * total_area)
                })
                .collect::<Vec<_>>()
        };
        // Different anchors can lead to the same loop.
        let distinct = |loops: Vec<(Vec<EdgeID>, f64)>| loops.into_iter().unique_by(|(path, _)| path.iter().copied().sorted_by_key(|e| e.raw()).collect_vec()).collect_vec();
        let mut constructed = distinct(loops_through(selected));
        // Too few loops (all through some anchors cut off a tiny part): try the other anchors.
        while constructed.len() < n {
            let more = others.by_ref().take(selected_target).collect_vec();
            if more.is_empty() {
                break;
            }
            constructed.extend(loops_through(more));
            constructed = distinct(constructed);
        }

        let result = constructed.into_iter().sorted_by_key(|(path, s)| OrderedFloat(score((path, *s)))).take(n).map(|(x, _)| x).collect_vec();
        debug!("sample_loops: axis={axis:?} requested={n} returned={}", result.len());
        result
    }
}
