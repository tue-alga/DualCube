//! Protrusions (legs, arms, fingers, ears, toes, tails) and loops that capture and separate them.
//!
//! The protrusions are the branches of the merge tree of the average geodesic distance
//! ([Hilaga et al. 2001](https://doi.org/10.1145/383259.383282)): sweeping it from high to low, every local maximum (a
//! tip) starts a piece of the surface, and where two pieces meet (a saddle) the one with the lower tip ends there: a
//! protrusion, the part of the surface above that saddle, joined to the rest at it (its base). Where two or more real
//! pieces meet (rising more than an edge of the mesh, its mean length, above the saddle: less is noise, absorbed), all of
//! them end there (two legs, where they meet), and the joined piece goes on; so the protrusions nest: a finger ends
//! where it joins the hand, the arm (with the fingers) where it joins the body. This is the merge tree of
//! [persistence](https://doi.org/10.1007/s00454-002-2885-2) (Edelsbrunner et al. 2002), without its elder rule, as in
//! persistence-based segmentation ([Skraba et al. 2010](https://doi.org/10.1109/CVPRW.2010.5543285)). There are no
//! parameters: every branch is a protrusion (a part of at least half of the surface is the rest, not a protrusion of
//! it), weighted by how far its tip rises above its base relative to the largest one. The axis of a protrusion is the
//! largest component of the direction from its base to its tip.
//!
//! A protrusion is captured by support loops of the other two axes over its tip, then a loop of its own axis around
//! it; every two protrusions (not one in the other) are to be separated by a loop. The quality rewards both, weighted
//! (`QualityWeights::features`, see `Solution::unseparated_features`).

use crate::prelude::*;
use std::sync::{Arc, Mutex, MutexGuard, Weak};

// Capturing a protrusion (a mutation, so cheap): vertices tried as anchors, and candidate loops per anchor.
const CAPTURE_ANCHORS: usize = 2;
const CAPTURE_CYCLES: usize = 4;

/// A protrusion of the surface along an axis.
#[derive(Clone, Debug)]
pub struct Protrusion {
    pub axis: Direction,
    /// The direction along the axis in which it sticks out (±1).
    pub sign: f64,
    pub tip: VertID,
    /// Heights (along the axis, times `sign`) of the tip and of the saddle where it joins the rest.
    pub tip_height: f64,
    pub saddle_height: f64,
    /// Its vertices (above the saddle) and its area.
    pub vertices: HashSet<VertID>,
    pub area: f64,
    /// How far its tip rises above its base (in the average geodesic distance), relative to the largest protrusion: in
    /// (0, 1].
    pub weight: f64,
}

impl Protrusion {
    /// Its height above the saddle.
    #[must_use]
    pub fn height(&self) -> f64 {
        self.tip_height - self.saddle_height
    }
}

/// The protrusions of a mesh (see the module docs), the largest first.
#[must_use]
pub fn protrusions(mesh: &Mesh<INPUT>) -> Vec<Protrusion> {
    // (Its sources: well spread over the surface, by farthest point sampling.)
    const GEODESIC_SOURCES: usize = 16;
    let surface = Surface::of(mesh);
    let n = surface.positions.len();
    let f = geodesic::average_geodesic_distance(&surface.positions, &surface.neighbors, GEODESIC_SOURCES);
    let noise = surface.mean_edge_length();
    // The sweep from high to low: pieces as their tip, members and area.
    let mut order = (0..n).collect_vec();
    order.sort_by(|&a, &b| f[b].total_cmp(&f[a]));
    let mut piece_of = vec![usize::MAX; n];
    let mut pieces: Vec<(usize, Vec<usize>, f64)> = vec![];
    let mut branches: Vec<(usize, usize, Vec<usize>)> = vec![];
    for &v in &order {
        let mut met = surface.neighbors[v].iter().map(|&w| piece_of[w]).filter(|&p| p != usize::MAX).collect_vec();
        met.sort_unstable();
        met.dedup();
        // Where two or more real pieces (rising more than an edge above this vertex) meet, all of them end here: branches,
        // with this vertex as their saddle (two legs end where they meet). The pieces join into one, which goes on
        // (with the highest tip).
        let Some(&rest) = met.first() else {
            piece_of[v] = pieces.len();
            pieces.push((v, vec![v], surface.areas[v]));
            continue;
        };
        if met.iter().filter(|&&p| f[pieces[p].0] - f[v] > noise).count() >= 2 {
            branches.extend(met.iter().filter(|&&p| f[pieces[p].0] - f[v] > noise).map(|&p| (pieces[p].0, v, pieces[p].1.clone())));
        }
        for &other in &met[1..] {
            let (tip, members, area) = std::mem::take(&mut pieces[other]);
            for &m in &members {
                piece_of[m] = rest;
            }
            if f[tip] > f[pieces[rest].0] {
                pieces[rest].0 = tip;
            }
            pieces[rest].1.extend(members);
            pieces[rest].2 += area;
        }
        piece_of[v] = rest;
        pieces[rest].1.push(v);
        pieces[rest].2 += surface.areas[v];
    }
    let rise = |(tip, saddle, _): &(usize, usize, Vec<usize>)| f[*tip] - f[*saddle];
    // (A part of at least half of the surface is the rest, not a protrusion of it.)
    let branches = branches.into_iter().filter(|b| 2. * b.2.iter().map(|&m| surface.areas[m]).sum::<f64>() < surface.total_area).collect_vec();
    let largest = branches.iter().map(rise).fold(0., f64::max);
    let mut found = branches
        .iter()
        .map(|branch| {
            let (tip, _, members) = branch;
            let base = surface.base(*tip, members);
            let d = surface.positions[*tip] - base;
            let axis = DIRECTIONS.into_iter().max_by(|&a, &b| d[a as usize].abs().total_cmp(&d[b as usize].abs())).unwrap_or_default();
            let sign = if d[axis as usize] >= 0. { 1. } else { -1. };
            let area = members.iter().map(|&m| surface.areas[m]).sum();
            Protrusion { axis, sign, tip: surface.verts[*tip], tip_height: sign * surface.positions[*tip][axis as usize], saddle_height: sign * base[axis as usize], vertices: members.iter().map(|&m| surface.verts[m]).collect(), area, weight: rise(branch) / largest }
        })
        .collect_vec();
    found.sort_by(|a, b| b.weight.total_cmp(&a.weight));
    found
}

// A mesh as arrays over its vertices.
struct Surface {
    verts: Vec<VertID>,
    positions: Vec<Vector3D>,
    neighbors: Vec<Vec<usize>>,
    areas: Vec<f64>,
    total_area: f64,
}

impl Surface {
    fn of(mesh: &Mesh<INPUT>) -> Self {
        let verts = mesh.vert_ids();
        let index = ids::DenseIndex::of(&verts);
        let positions = verts.iter().map(|&v| mesh.position(v)).collect::<Vec<_>>();
        let neighbors = verts.iter().map(|&v| mesh.neighbors(v).filter_map(|n| index.get(&n)).collect()).collect();
        let areas = verts.iter().map(|&v| mesh.faces(v).map(|f| mesh.size(f)).sum::<f64>() / 3.).collect::<Vec<_>>();
        let total_area = areas.iter().sum();
        Self { verts, positions, neighbors, areas, total_area }
    }

    // The mean length of an edge.
    fn mean_edge_length(&self) -> f64 {
        let (sum, count) = self.neighbors.iter().enumerate().flat_map(|(v, ns)| ns.iter().map(move |&w| (v, w))).fold((0., 0usize), |(sum, count), (v, w)| (sum + (self.positions[w] - self.positions[v]).norm(), count + 1));
        sum / count.max(1) as f64
    }

    // The middle of the base of a piece: of its vertices next to the rest of the surface.
    fn base(&self, tip: usize, members: &[usize]) -> Vector3D {
        let inside: HashSet<usize> = members.iter().copied().collect();
        let base = members.iter().filter(|&&m| self.neighbors[m].iter().any(|n| !inside.contains(n))).map(|&m| self.positions[m]).collect::<Vec<_>>();
        if base.is_empty() {
            return self.positions[tip];
        }
        base.iter().sum::<Vector3D>() / base.len() as f64
    }
}

/// The protrusions of a mesh, per vertex the protrusions it is in, and the pairs of protrusions that do not overlap
/// (each pair must be separated by a loop, see `Solution::unseparated_features`).
#[derive(Debug, Default)]
pub(crate) struct FeatureIndex {
    pub(crate) protrusions: Vec<Protrusion>,
    of_vertex: HashMap<VertID, Vec<usize>>,
    pub(crate) pairs: Vec<[usize; 2]>,
}

// The shortest path over the mesh edges from a protrusion to another (its vertices; from all of the first).
fn path_between(mesh: &Mesh<INPUT>, from: &Protrusion, to: &Protrusion) -> Vec<VertID> {
    // (The vertices by their slots.)
    let n = mesh.vert_ids().iter().map(|v| v.index() + 1).max().unwrap_or(0);
    let vert = |i: usize| VertID::new(i as u32);
    let paths = shortest_paths(n, from.vertices.iter().map(|v| v.index()), |i| mesh.neighbors(vert(i)).map(move |w| (w.index(), (mesh.position(w) - mesh.position(vert(i))).norm())), |i| to.vertices.contains(&vert(i)));
    paths.stopped_at.map_or_else(Vec::new, |i| paths.path_to(i).into_iter().map(vert).collect())
}

// The protrusions per mesh (dropped with their mesh), and the cache locked, with the entry of a mesh if computed.
static FEATURE_CACHE: Mutex<Vec<(Weak<Mesh<INPUT>>, Arc<FeatureIndex>)>> = Mutex::new(Vec::new());
type FeatureCache = MutexGuard<'static, Vec<(Weak<Mesh<INPUT>>, Arc<FeatureIndex>)>>;
fn cached_feature_index(mesh: &Arc<Mesh<INPUT>>) -> (FeatureCache, Option<Arc<FeatureIndex>>) {
    let mut cache = FEATURE_CACHE.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    cache.retain(|(mesh, _)| mesh.strong_count() > 0);
    let index = cache.iter().find(|(m, _)| std::ptr::eq(m.as_ptr(), Arc::as_ptr(mesh))).map(|(_, index)| index.clone());
    (cache, index)
}

/// The protrusions of a mesh (see `protrusions`), cached per mesh.
pub(crate) fn feature_index(mesh: &Arc<Mesh<INPUT>>) -> Arc<FeatureIndex> {
    let (mut cache, index) = cached_feature_index(mesh);
    if let Some(index) = index {
        return index;
    }
    let protrusions = protrusions(mesh);
    let mut of_vertex: HashMap<VertID, Vec<usize>> = HashMap::default();
    for (i, p) in protrusions.iter().enumerate() {
        for &v in &p.vertices {
            of_vertex.entry(v).or_default().push(i);
        }
    }
    let n = protrusions.len();
    let pairs = (0..n).flat_map(|i| (i + 1..n).map(move |j| [i, j])).filter(|&[i, j]| protrusions[i].vertices.is_disjoint(&protrusions[j].vertices)).collect_vec();
    let index = Arc::new(FeatureIndex { protrusions, of_vertex, pairs });
    cache.push((Arc::downgrade(mesh), index.clone()));
    index
}

impl Solution {
    /// How far the loops are from capturing and separating every protrusion, weighted (see `Protrusion::weight`): per
    /// protrusion, its weight times the fraction of axes without a loop crossing it (a loop of its own axis has to go
    /// around it, see `captures`), summed; plus a third of the summed weights times the weighted share of the pairs of
    /// protrusions that no loop separates (see `unseparated_pairs`; a pair weighs as its smaller protrusion).
    #[must_use]
    pub fn unseparated_features(&self) -> f64 {
        let index = feature_index(&self.mesh_ref);
        if index.protrusions.is_empty() {
            return 0.;
        }
        let mesh = &self.mesh_ref;
        let mut crossed = vec![[false; 3]; index.protrusions.len()];
        for l in self.loops.values() {
            // Per protrusion, the edges of the loop in it.
            let mut inside = vec![0; index.protrusions.len()];
            let edges = l.half_edges(mesh);
            for &e in &edges {
                let (Some(a), Some(b)) = (index.of_vertex.get(&mesh.root(e)), index.of_vertex.get(&mesh.toor(e))) else {
                    continue;
                };
                for &i in a.iter().filter(|i| b.contains(i)) {
                    inside[i] += 1;
                }
            }
            for (i, &count) in inside.iter().enumerate() {
                let own = index.protrusions[i].axis == l.direction;
                if count > 0 && (!own || around(mesh, &index.protrusions[i], &edges)) {
                    crossed[i][l.direction as usize] = true;
                }
            }
        }
        let weight = |i: usize| index.protrusions[i].weight;
        let pair_weight = |&[i, j]: &[usize; 2]| weight(i).min(weight(j));
        let all_pairs = index.pairs.iter().map(pair_weight).sum::<f64>();
        let unseparated = self.unseparated_pairs(&index).iter().map(pair_weight).sum::<f64>();
        let total = (0..index.protrusions.len()).map(weight).sum::<f64>();
        let uncaptured = crossed.iter().enumerate().map(|(i, c)| weight(i) * c.iter().filter(|&&x| !x).count() as f64 / 3.).sum::<f64>();
        uncaptured + if all_pairs > 0. { total / 3. * unseparated / all_pairs } else { 0. }
    }

    // The pairs of protrusions that no loop separates: none has them on different sides (in different parts of the
    // surface cut open along it) without going around one of them (the loops that capture them do not count). (On a
    // surface of genus 0 every loop has two sides; one that does not cut the surface apart separates nothing.)
    fn unseparated_pairs(&self, index: &FeatureIndex) -> Vec<[usize; 2]> {
        let mesh = &self.mesh_ref;
        let tips = index.protrusions.iter().map(|p| mesh.faces(p.tip).next()).collect_vec();
        // Per loop: the part of the surface every tip lies in, and the protrusions it goes around.
        let sides = self
            .loops
            .values()
            .map(|l| {
                let edges = l.half_edges(mesh);
                let crossed: HashSet<EdgeID> = edges.iter().copied().collect();
                let mut part: HashMap<FaceID, usize> = HashMap::default();
                let parts = tips.iter().map(|&tip| {
                    let tip = tip?;
                    if let Some(&k) = part.get(&tip) {
                        return Some(k);
                    }
                    let k = part.len();
                    let mut stack = vec![tip];
                    part.insert(tip, k);
                    while let Some(face) = stack.pop() {
                        for edge in mesh.edges(face) {
                            let next = mesh.face(mesh.twin(edge));
                            if !crossed.contains(&edge) && !part.contains_key(&next) {
                                part.insert(next, k);
                                stack.push(next);
                            }
                        }
                    }
                    Some(k)
                });
                let parts = parts.collect_vec();
                let around_of = index.protrusions.iter().map(|p| around(mesh, p, &edges)).collect_vec();
                (parts, around_of)
            })
            .collect_vec();
        index.pairs.iter().copied().filter(|&[i, j]| !sides.iter().any(|(parts, around_of)| !around_of[i] && !around_of[j] && parts[i].is_some() && parts[i] != parts[j])).collect()
    }

    /// The pairs of protrusions that no loop separates (see `unseparated_features`), each as the shortest path between
    /// them (its vertices).
    #[must_use]
    pub fn unseparated_protrusions(&self) -> Vec<Vec<VertID>> {
        self.unseparated_paths().into_iter().map(|(_, path)| path).collect()
    }

    /// The pairs of protrusions that no loop separates, with the middle vertex of the shortest path between them.
    pub(crate) fn unseparated_with_middles(&self) -> Vec<([usize; 2], VertID)> {
        self.unseparated_paths().into_iter().filter_map(|(pair, path)| Some((pair, *path.get(path.len() / 2)?))).collect()
    }

    // The pairs of protrusions that no loop separates, with the shortest path between them.
    fn unseparated_paths(&self) -> Vec<([usize; 2], Vec<VertID>)> {
        let index = feature_index(&self.mesh_ref);
        self.unseparated_pairs(&index).into_iter().map(|[i, j]| ([i, j], path_between(&self.mesh_ref, &index.protrusions[i], &index.protrusions[j]))).collect()
    }

    // Whether a loop of the given axis crosses an edge inside the protrusion.
    fn crosses_protrusion(&self, protrusion: &Protrusion, axis: Direction) -> bool {
        let mesh = &self.mesh_ref;
        self.loops.values().filter(|l| l.direction == axis).any(|l| l.half_edges(mesh).into_iter().any(|e| inside(mesh, protrusion, e)))
    }

    /// The protrusions of the mesh (see `protrusions`; cached per mesh).
    #[must_use]
    pub fn protrusions(&self) -> Vec<Protrusion> {
        feature_index(&self.mesh_ref).protrusions.clone()
    }

    /// Whether the loops capture the protrusion: loops of all three axes go through it, the one of its own axis
    /// around it (lying inside it and cutting its tip off from the rest, see `around`).
    #[must_use]
    pub fn captures(&self, protrusion: &Protrusion) -> bool {
        let mesh = &self.mesh_ref;
        DIRECTIONS.into_iter().all(|axis| if axis == protrusion.axis { self.loops.values().filter(|l| l.direction == axis).any(|l| around(mesh, protrusion, &l.half_edges(mesh))) } else { self.crosses_protrusion(protrusion, axis) })
    }

    /// Capture a protrusion: support loops over its tip, then a loop around it halfway between tip and saddle.
    /// Returns whether the loop around it was placed (the supports may stay without it).
    pub(crate) fn capture_protrusion(&mut self, protrusion: &Protrusion) -> bool {
        let mesh = self.mesh_ref.clone();
        let height = |v: VertID| protrusion.sign * mesh.position(v)[protrusion.axis as usize];
        // Faces near the tip and near the middle, nearest first.
        let middle = (protrusion.tip_height + protrusion.saddle_height) / 2.;
        let mut by_tip = protrusion.vertices.iter().copied().collect::<Vec<_>>();
        by_tip.sort_by(|&a, &b| height(b).total_cmp(&height(a)));
        let mut by_middle = by_tip.clone();
        by_middle.sort_by_key(|&v| OrderedFloat((height(v) - middle).abs()));
        let faces_near = |vertices: &[VertID]| vertices.iter().take(CAPTURE_ANCHORS).flat_map(|&v| mesh.faces(v)).unique().collect_vec();

        for axis in DIRECTIONS.into_iter().filter(|&a| a != protrusion.axis) {
            if !self.crosses_protrusion(protrusion, axis) {
                self.add_loop_from_faces(faces_near(&by_tip), axis);
            }
        }

        // The loop around it: the cheapest valid loop inside it (the cheapest overall may go around more, e.g., a whole
        // head instead of an ear).
        let axis = protrusion.axis;
        let outside = mesh.edge_ids().into_iter().filter(|&e| !inside(&mesh, protrusion, e)).collect::<HashSet<_>>();
        for face in faces_near(&by_middle) {
            let Some([edge, _]) = self.best_anchor_in_face(face, axis).filter(|[edge, _]| !outside.contains(edge)) else {
                continue;
            };
            for ((edges, _, gaps), _) in self.valid_loops_through(axis, edge, CAPTURE_CYCLES, &outside) {
                if self.add_if_valid(&edges, axis, gaps) {
                    return true;
                }
            }
        }
        false
    }
}

// Whether an edge lies inside a protrusion.
fn inside(mesh: &Mesh<INPUT>, protrusion: &Protrusion, e: EdgeID) -> bool {
    protrusion.vertices.contains(&mesh.root(e)) && protrusion.vertices.contains(&mesh.toor(e))
}

// Whether a loop (its edges) goes around a protrusion: it lies inside it and cuts its tip off from the rest of the
// surface (the part of the surface cut open along the loop that holds the tip stays inside the protrusion).
fn around(mesh: &Mesh<INPUT>, protrusion: &Protrusion, edges: &[EdgeID]) -> bool {
    if edges.is_empty() || !edges.iter().all(|&e| inside(mesh, protrusion, e)) {
        return false;
    }
    let Some(start) = mesh.faces(protrusion.tip).next() else {
        return false;
    };
    let crossed: HashSet<EdgeID> = edges.iter().flat_map(|&e| [e, mesh.twin(e)]).collect();
    let mut seen: HashSet<FaceID> = HashSet::from_iter([start]);
    let mut stack = vec![start];
    while let Some(face) = stack.pop() {
        if mesh.vertices(face).any(|v| !protrusion.vertices.contains(&v)) {
            return false;
        }
        for edge in mesh.edges(face) {
            let next = mesh.face(mesh.twin(edge));
            if !crossed.contains(&edge) && seen.insert(next) {
                stack.push(next);
            }
        }
    }
    true
}
