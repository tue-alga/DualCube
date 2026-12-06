//! The layout of a polycube on the input surface: its corners at vertices of the granulated mesh (the input mesh,
//! refined), its edges as non-crossing paths between them, and its faces as the patches those paths bound.

use crate::polycube::Polycube;
use crate::surface::Surface;
use dualcube_dual::intrinsic_loops::input_mesh;
use dualcube_dual::prelude::*;
use orx_parallel::{IntoParIter, ParIter};
use rand::seq::SliceRandom;
use serde::{Deserialize, Serialize};
use std::cell::RefCell;
use std::sync::Arc;
use std::time::Instant;
use thiserror::Error;

/// How the corners of a layout are chosen in their loop regions.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum CornerRule {
    /// Vertices with normals close to the labels of the corner, near the mean coordinates of the zones of the region.
    #[default]
    Normals,
    /// As in the paper ([Snoep et al. 2025](https://doi.org/10.1111/cgf.70195), section 4.2): vertices whose triangle
    /// labels best match those of the corner, near the midpoints of the smallest intervals that hold a candidate of
    /// every region of each zone.
    Labels,
}

/// How the steps of the paths of a layout are weighted.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum PathCost {
    /// By their length, cheaper along ridges between the two polycube faces.
    #[default]
    Ridges,
    /// As in the paper (section 4.2): by their length, times the mean penalty of the triangles on both sides for
    /// deviating from the normals of the polycube faces.
    Alignment,
}

/// How a layout is constructed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LayoutRules {
    pub corners: CornerRule,
    pub paths: PathCost,
}

// Up to this angle between a triangle and a polycube face, a path step has no penalty (`PathCost::Alignment`): about the
// largest angle between a normal and its closest principal direction.
const FREE_ANGLE: f64 = 0.955;

/// The smallest interval that holds a value of every group (`None` if a group is empty, or there is none).
#[doc(hidden)]
#[must_use]
pub fn smallest_interval(groups: &[Vec<f64>]) -> Option<(f64, f64)> {
    let mut values = groups.iter().enumerate().flat_map(|(group, values)| values.iter().map(move |&x| (x, group))).collect_vec();
    values.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut counts = vec![0_usize; groups.len()];
    let (mut covered, mut left, mut best) = (0, 0, None::<(f64, f64)>);
    for &(x, group) in &values {
        counts[group] += 1;
        covered += usize::from(counts[group] == 1);
        // Shrink from the left while every group stays covered, trying each interval.
        while covered == groups.len() && covered > 0 {
            let (lo, first) = values[left];
            if best.is_none_or(|(a, b)| x - lo < b - a) {
                best = Some((lo, x));
            }
            counts[first] -= 1;
            covered -= usize::from(counts[first] == 0);
            left += 1;
        }
    }
    best
}

// A node of the path search: a vertex, or the midpoint of an edge, crossed into the face of the given halfedge (the
// edge is split there; see `Layout::split_along`).
#[derive(Clone, Debug, PartialEq, Eq, Hash, Copy)]
enum Node {
    Vertex(VertID),
    Cross(EdgeID),
}

// A candidate location for a polycube corner.
#[derive(Clone, Copy, Debug)]
enum CornerCandidate {
    Vertex(VertID),
    // A new vertex inside a part of an input face the loops cut out (for loop regions that contain no mesh vertices):
    // its cell (a halfedge of the intrinsic refinement, see `Dual::region_to_points`), its input face, and its centroid
    // (for choosing among the candidates only).
    Point(usize, FaceID, Vector3D),
}

impl CornerCandidate {
    fn position(self, mesh: &Mesh<INPUT>) -> Vector3D {
        match self {
            Self::Vertex(vert) => mesh.position(vert),
            Self::Point(_, _, point) => point,
        }
    }
}

// The connected components of the faces reached from the given start faces by flood fill without crossing the blocked
// half-edges (see `Mesh::face_components`, depth-first), as sets with the faces inserted in the order of the fill.
fn flood_components(mesh: &Surface, starts: impl IntoIterator<Item = FaceID>, blocked: &HashSet<EdgeID>, claim: impl FnMut(FaceID, usize) -> bool) -> Vec<HashSet<FaceID>> {
    let components = mesh.face_components(starts, |edge| blocked.contains(&edge), claim, false);
    // (One by one: collecting would reserve up front, which can change the iteration order of the set.)
    components
        .into_iter()
        .map(|component| {
            let mut faces = HashSet::default();
            for face in component {
                faces.insert(face);
            }
            faces
        })
        .collect()
}

// The half-edges (both orientations) along the given paths, if every step is a mesh edge.
fn path_edges<'a>(mesh: &Surface, paths: impl IntoIterator<Item = &'a Vec<VertID>>) -> Option<HashSet<EdgeID>> {
    let mut edges = HashSet::default();
    for pair in paths.into_iter().flat_map(|path| path.windows(2)) {
        let (a, b) = mesh.edge_between_verts(pair[0], pair[1])?;
        edges.extend([a, b]);
    }
    Some(edges)
}

// Mark the vertices and edges (both orientations) of `path` as occupied.
fn occupy(path: &[VertID], vertices: &mut HashSet<VertID>, edges: &mut HashSet<(VertID, VertID)>) {
    vertices.extend(path.iter().copied());
    for pair in path.windows(2) {
        edges.extend([(pair[0], pair[1]), (pair[1], pair[0])]);
    }
}

// All candidate locations in a loop region: its vertices, or points if there are no vertices.
fn region_candidates(dual: &Dual, region: LoopRegionID) -> Vec<CornerCandidate> {
    let verts = dual.region_to_verts(region);
    if verts.is_empty() { dual.region_to_points(region).into_iter().map(|(cell, face, point)| CornerCandidate::Point(cell, face, point)).collect_vec() } else { verts.into_iter().map(CornerCandidate::Vertex).collect_vec() }
}

/// Loop regions of the granulated mesh (the input refined along the loops, see `Dual::intrinsic_refinement`), kept up to date
/// under splits. Each path stays in the regions of its two corners, crossing only the loop segment between them
/// ([Snoep et al. 2025](https://doi.org/10.1111/cgf.70195)).
#[derive(Clone, Debug, Default)]
pub struct RegionTracking {
    /// The loop region of every face.
    pub(crate) face_region: HashMap<FaceID, LoopRegionID>,
    /// Vertices on a loop (between two regions).
    pub(crate) on_loop: HashSet<VertID>,
}

// The value of `old` (if any) is also that of `new`.
fn copy<T: Copy>(map: &mut HashMap<FaceID, T>, old: FaceID, new: FaceID) {
    if let Some(&value) = map.get(&old) {
        map.insert(new, value);
    }
}

/// While a complete layout is mutated (see `Layout::begin_mutation`): its paths are bounded by its patches instead of
/// the loop regions.
#[derive(Clone, Debug, Default)]
pub struct Mutation {
    /// The patch of every face of the granulated mesh.
    pub(crate) face_patch: HashMap<FaceID, FaceKey<POLYCUBE>>,
}

/// The region of the surface that a polycube face is mapped to.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Patch {
    /// The faces of the granulated mesh in this patch.
    pub faces: HashSet<FaceID>,
}

/// A path step follows a ridge if the normals on its two sides are, summed, within this angle of the normals of the
/// polycube faces on the same sides.
pub(crate) const RIDGE_ANGLE: f64 = std::f64::consts::FRAC_PI_4;
// Along such a ridge, a step costs this fraction of its length (see `Layout::compute_path`).
const RIDGE_COST: f64 = 0.5;

/// Whether an edge between faces with normals `n1` (on its left) and `n2` (on its right) follows a ridge between
/// polycube faces with unit normals `left` and `right` (see `RIDGE_ANGLE`; never for coplanar faces).
pub(crate) fn follows_ridge(n1: Vector3D, n2: Vector3D, left: Vector3D, right: Vector3D) -> bool {
    left != right && n1.angle(&left) + n2.angle(&right) < RIDGE_ANGLE
}

/// The input mesh as a surface (see `Surface`), before anything is inserted.
pub(crate) fn input_surface(mesh: &Arc<Mesh<INPUT>>) -> Surface {
    let input = input_mesh(mesh);
    let face_input = (0..input.edges.len()).map(|h| input.face(h)).collect_vec();
    let t = input.triangulation.clone();
    Surface::new(input, t, &face_input)
}

/// The layout of a polycube on the input surface.
#[derive(Clone, Debug)]
pub struct Layout {
    // (Shared: they do not change while the layout is mutated, and it is cloned for every candidate.)
    pub polycube_ref: Arc<Polycube>,
    pub dual_ref: Arc<Dual>,
    /// How its corners and paths are chosen.
    pub rules: LayoutRules,

    /// The input mesh, refined along the loops and split for corners and paths: an exact intrinsic triangulation of it
    /// (see `Surface`).
    pub granulated_mesh: Surface,
    pub vert_to_corner: BiHashMap<VertKey<POLYCUBE>, VertID>,
    /// The path of every polycube edge (both orientations), from its root to its tip.
    pub edge_to_path: HashMap<EdgeKey<POLYCUBE>, Vec<VertID>>,
    pub face_to_patch: HashMap<FaceKey<POLYCUBE>, Patch>,

    /// The alignment (unit normal . label) of every triangle in a patch.
    pub alignment_per_triangle: ids::SecMap<FACE, INPUT, f64>,
    /// The area-weighted mean of `alignment_per_triangle`.
    pub alignment: Option<f64>,

    pub regions: Option<RegionTracking>,
    /// Per patch: the area and the alignment (normal . label) of each of its triangles (see `compute_quality`), such
    /// that quality terms over the triangles need no geometry, and only changed patches are computed again.
    pub patch_triangles: HashMap<FaceKey<POLYCUBE>, Arc<Vec<(f64, f64)>>>,
    /// While mutating (see `begin_mutation`).
    pub mutation: Option<Mutation>,
    /// The fingerprint of the paths (see `paths_fingerprint`) when they were last smoothed for showing them (see
    /// `Solution::finish_layout`): while they are the same, they need no smoothing again.
    pub smoothed: Option<u64>,
}

#[derive(Debug, Error, Clone, Serialize, Deserialize)]
pub enum LayoutError {
    #[error("no valid path")]
    InvalidPath,
    #[error("no valid patches")]
    InvalidPatches,
    #[error("a loop region has no place for its corner")]
    NoCorner,
}

impl Layout {
    /// An empty layout (no corners, paths or patches) on the input mesh.
    pub fn new(dual_ref: &Dual, polycube_ref: &Polycube) -> Self {
        Self { polycube_ref: Arc::new(polycube_ref.clone()), dual_ref: Arc::new(dual_ref.clone()), rules: LayoutRules::default(), granulated_mesh: input_surface(&dual_ref.mesh_ref), vert_to_corner: BiHashMap::default(), face_to_patch: HashMap::default(), edge_to_path: HashMap::default(), alignment_per_triangle: ids::SecMap::new(), alignment: None, regions: None, patch_triangles: HashMap::default(), mutation: None, smoothed: None }
    }

    /// A fingerprint of the corners and paths (their vertices in the granulated mesh, and its size).
    #[must_use]
    pub fn paths_fingerprint(&self) -> u64 {
        use std::hash::{BuildHasher, Hash, Hasher};
        // (Summed over the paths: independent of their order.)
        let state = std::hash::BuildHasherDefault::<std::collections::hash_map::DefaultHasher>::default();
        let paths = self.edge_to_path.iter().fold(0_u64, |sum, (edge, path)| {
            let mut hasher = state.build_hasher();
            edge.raw().hash(&mut hasher);
            for vert in path {
                vert.raw().hash(&mut hasher);
                self.granulated_mesh.position(*vert).iter().for_each(|x| x.to_bits().hash(&mut hasher));
            }
            sum.wrapping_add(hasher.finish())
        });
        state.hash_one((paths, self.granulated_mesh.face_ids().len()))
    }

    /// Whether the paths are as they were last smoothed for showing them (see `smoothed`).
    #[must_use]
    pub fn is_smoothed(&self) -> bool {
        self.smoothed == Some(self.paths_fingerprint())
    }

    /// Embed the layout with several path insertion orders (in parallel), keeping the shortest total path length to
    /// avoid swirling paths (Born et al. 2021: <https://doi.org/10.1111/cgf.142632>). Instead of their branch-and-bound
    /// over all orders, only shortest-first and random orders are tried (`candidates` in all). Corners of regions with a
    /// target are placed as close to it as possible (see `place_all_corners_near`).
    pub fn embed_near(dual_ref: &Dual, polycube_ref: &Polycube, rules: LayoutRules, candidates: usize, targets: Option<&HashMap<LoopRegionID, Vector3D>>) -> Result<Self, LayoutError> {
        let mut layout = Self::new(dual_ref, polycube_ref);
        layout.rules = rules;
        layout.place_all_corners_near(targets)?;
        layout.place_paths_best(candidates)?;
        Ok(layout)
    }

    /// Place all paths for the current corners as in `embed_near`.
    pub fn place_paths_best(&mut self, candidates: usize) -> Result<(), LayoutError> {
        let timer = Instant::now();
        let layout = &*self;

        // Shortest-first: by the distance between the corners of the polycube edge.
        let polycube = &layout.polycube_ref.structure;
        let corner = |vert| layout.vert_to_corner.get_by_left(&vert).map(|&v| layout.granulated_mesh.position(v));
        let shortest_first = polycube.edge_ids().into_iter().sorted_by_key(|&edge| OrderedFloat(corner(polycube.root(edge)).zip(corner(polycube.toor(edge))).map_or(f64::INFINITY, |(u, v)| (u - v).norm()))).collect_vec();

        let results = (0..candidates.max(1))
            .collect_vec()
            .into_par()
            .with_pool(pool())
            .map(|candidate_index| {
                let mut candidate = layout.clone();
                let mut order = shortest_first.clone();
                if candidate_index > 0 {
                    order.shuffle(&mut rand::rng());
                }
                // (Paths may run through faces, which are split, so there is always room between other paths.)
                candidate.place_all_paths_in_order(&order).and_then(|()| candidate.assign_all_patches()).map(|()| candidate)
            })
            .collect::<Vec<_>>();

        let best = results.into_iter().filter_map(Result::ok).min_by_key(|candidate| OrderedFloat(candidate.total_path_length())).ok_or(LayoutError::InvalidPath)?;
        debug!("place_paths_best: candidates={candidates} best={} elapsed={:.2?}", best.total_path_length(), timer.elapsed());
        *self = best;
        Ok(())
    }

    /// Whether all paths and patches are placed.
    #[must_use]
    pub fn is_complete(&self) -> bool {
        let structure = &self.polycube_ref.structure;
        structure.edge_ids().iter().all(|edge| self.edge_to_path.contains_key(edge)) && structure.face_ids().iter().all(|face| self.face_to_patch.contains_key(face))
    }

    /// The polycube edges in one orientation each (one per path; in the order of the edge ids).
    #[must_use]
    pub fn polycube_edges(&self) -> Vec<EdgeKey<POLYCUBE>> {
        let structure = &self.polycube_ref.structure;
        structure.edge_ids().into_iter().filter(|&edge| edge.raw() < structure.twin(edge).raw()).collect()
    }

    /// The length of the path of a polycube edge (if it has one).
    #[must_use]
    pub fn path_length(&self, edge: EdgeKey<POLYCUBE>) -> Option<f64> {
        let path = self.edge_to_path.get(&edge)?;
        Some(path.windows(2).map(|w| self.granulated_mesh.distance(w[0], w[1])).sum())
    }

    /// Total length of all paths.
    #[must_use]
    pub fn total_path_length(&self) -> f64 {
        self.polycube_edges().into_iter().filter_map(|edge| self.edge_to_path.get(&edge)).flat_map(|path| path.windows(2)).map(|w| self.granulated_mesh.distance(w[0], w[1])).sum()
    }

    // Split an edge of the granulated mesh at its middle (see `Intrinsic::placed`).
    fn split_middle(&mut self, edge: EdgeID) -> VertID {
        let fraction = self.granulated_mesh.triangulation().placed(edge.index(), 0.5);
        self.split_edge(edge, fraction)
    }

    // Split an edge of the granulated mesh at `fraction` of its length from its root (exactly, on an intrinsic
    // surface): the halves of its faces stay in their regions and patches, and a split between two regions is on a
    // loop. (The edge is on no path: paths are placed after the corners, and a new path only splits the edges it
    // crosses.)
    fn split_edge(&mut self, edge: EdgeID, fraction: f64) -> VertID {
        let (vert, faces) = self.granulated_mesh.split_edge(edge, fraction);
        if let Some(regions) = &mut self.regions
            && regions.face_region.get(&faces[0]) != regions.face_region.get(&faces[1])
        {
            regions.on_loop.insert(vert);
        }
        for (old, new) in [(faces[0], faces[2]), (faces[1], faces[3])] {
            if let Some(regions) = &mut self.regions {
                copy(&mut regions.face_region, old, new);
            }
            if let Some(mutation) = &mut self.mutation {
                copy(&mut mutation.face_patch, old, new);
            }
            if let Some(patch) = self.face_to_patch.values_mut().find(|p| p.faces.contains(&old)) {
                patch.faces.insert(new);
            }
        }
        vert
    }

    /// Place every corner in its loop region (and clear the paths and patches): at a vertex (or point) whose normals
    /// best match the labels of its polycube faces, aligned with the other corners of its zones.
    /// # Errors
    /// If a loop region has no vertex and no point for its corner.
    pub fn place_all_corners(&mut self) -> Result<(), LayoutError> {
        self.place_all_corners_near(None)
    }

    /// See `place_all_corners`; a region with a target gets the vertex (or point) closest to it, among all of its own.
    fn place_all_corners_near(&mut self, targets: Option<&HashMap<LoopRegionID, Vector3D>>) -> Result<(), LayoutError> {
        self.vert_to_corner.clear();
        self.edge_to_path.clear();
        self.face_to_patch.clear();
        self.reset_granulated_mesh();
        let candidates = match self.rules.corners {
            CornerRule::Normals => self.corner_candidates(),
            CornerRule::Labels => self.label_candidates(),
        };
        if candidates.values().any(Vec::is_empty) {
            return Err(LayoutError::NoCorner);
        }
        let zone_coordinates = match self.rules.corners {
            CornerRule::Normals => self.zone_coordinates(&candidates),
            CornerRule::Labels => self.zone_midpoints(&candidates),
        };

        // Per region: the candidate closest to its target (by default, the coordinates of its three zones).
        let mesh = &self.dual_ref.mesh_ref;
        let best_candidates = self
            .dual_ref
            .loop_structure
            .face_ids()
            .into_iter()
            .map(|region_id| {
                let (target, candidates) = match targets.and_then(|targets| targets.get(&region_id)) {
                    Some(&target) => (target, region_candidates(&self.dual_ref, region_id)),
                    None => (Vector3D::from(DIRECTIONS.map(|direction| zone_coordinates[&self.dual_ref.region_to_zone(region_id, direction)])), candidates[&region_id].clone()),
                };
                let distance = |c: &CornerCandidate| c.position(mesh).metric_distance(&target);
                (region_id, candidates.into_iter().min_by(|a, b| distance(a).total_cmp(&distance(b))).unwrap())
            })
            .collect_vec();

        // Points inside faces are inserted into the granulated mesh as new vertices.
        for (region_id, best_candidate) in best_candidates {
            let best_vertex = match best_candidate {
                // (The input vertices are the first vertices of the granulated mesh, in the order of `Mesh::vert_ids`.)
                CornerCandidate::Vertex(vert) => self.granulated_mesh.input().vert_index.get(&vert).map_or(vert, |i| VertID::new(i as u32)),
                CornerCandidate::Point(cell, _, _) => self.insert_in_cell(cell),
            };
            let corner = *self.polycube_ref.region_to_vertex.get_by_left(&region_id).unwrap();
            self.vert_to_corner.insert(corner, best_vertex);
        }
        Ok(())
    }

    // Start again from the input mesh refined along the loops (see `RegionTracking`; corners may be inserted as new
    // vertices).
    fn reset_granulated_mesh(&mut self) {
        // (The exact intrinsic triangulation the loops were inserted into, over the input mesh.)
        let refinement = self.dual_ref.intrinsic_refinement();
        let mesh_ref = &self.dual_ref.mesh_ref;
        let surface = Surface::new(input_mesh(mesh_ref), refinement.triangulation, &refinement.face_input);
        let face_region = (0..surface.nr_faces()).map(|f| FaceID::new(f as u32)).filter_map(|f| Some((f, refinement.face_region[surface.face_edge(f)]?))).collect();
        let on_loop = (0..surface.triangulation().vertices()).filter(|&v| refinement.on_loop[v]).map(|v| VertID::new(v as u32)).collect();
        self.regions = Some(RegionTracking { face_region, on_loop });
        self.granulated_mesh = surface;
    }

    // Per region: the vertices (or points, if it has none) whose normals best match the labels of the polycube faces at
    // its corner (all of them for a flat corner).
    fn corner_candidates(&self) -> HashMap<LoopRegionID, Vec<CornerCandidate>> {
        let mesh = &self.dual_ref.mesh_ref;
        let structure = &self.polycube_ref.structure;
        let mut region_to_candidates = HashMap::default();
        for region_id in self.dual_ref.loop_structure.face_ids() {
            let polycube_vert = *self.polycube_ref.region_to_vertex.get_by_left(&region_id).unwrap();
            let face_labels = structure.faces(polycube_vert).map(|f| to_principal_direction(structure.normal(f))).collect::<HashSet<_>>().into_iter().collect_vec();

            let mut candidates = region_candidates(&self.dual_ref, region_id);
            if face_labels.len() > 1 {
                // Score: the product over the labels of the best `(2 - angle)^2` of a nearby normal (below 1 radian).
                let score = |candidate: CornerCandidate| {
                    let normals = match candidate {
                        CornerCandidate::Vertex(vert) => mesh.faces(vert).map(|face| mesh.normal(face)).collect_vec(),
                        CornerCandidate::Point(_, face, _) => vec![mesh.normal(face)],
                    };
                    let best = |label: Vector3D| {
                        normals
                            .iter()
                            // (Skips the arc cosine of the angles of at least 1 radian.)
                            .filter(|normal| normal.normalize().dot(&label) > 1f64.cos())
                            .map(|normal| label.angle(normal))
                            .filter(|&angle| angle < 1.)
                            .fold(0., |best, angle| f64::max(best, (2. - angle).powi(2)))
                    };
                    face_labels.iter().map(|&(direction, sign)| best(to_vector(direction, sign))).product::<f64>()
                };
                // Keep the candidates within 90% of the best score.
                let scores = candidates.iter().map(|&candidate| score(candidate)).collect_vec();
                let max_score = scores.iter().copied().max_by(f64::total_cmp).unwrap();
                candidates = candidates.into_iter().zip(scores).filter(|&(_, score)| score >= max_score * 0.9).map(|(c, _)| c).collect();
            }
            region_to_candidates.insert(region_id, candidates);
        }
        region_to_candidates
    }

    // Per region (`CornerRule::Labels`): the vertices (or points, if it has none) with the highest similarity of the
    // labels of their triangles to the labels of the faces at its corner: the labels they share, minus their others.
    fn label_candidates(&self) -> HashMap<LoopRegionID, Vec<CornerCandidate>> {
        let mesh = &self.dual_ref.mesh_ref;
        let structure = &self.polycube_ref.structure;
        let mut region_to_candidates = HashMap::default();
        for region_id in self.dual_ref.loop_structure.face_ids() {
            let corner = *self.polycube_ref.region_to_vertex.get_by_left(&region_id).unwrap();
            let corner_labels = structure.faces(corner).map(|face| to_principal_direction(structure.normal(face))).collect::<HashSet<_>>();
            let similarity = |candidate: CornerCandidate| {
                let labels: HashSet<_> = match candidate {
                    CornerCandidate::Vertex(vert) => mesh.faces(vert).map(|face| to_principal_direction(mesh.normal(face))).collect(),
                    CornerCandidate::Point(_, face, _) => HashSet::from_iter([to_principal_direction(mesh.normal(face))]),
                };
                let shared = labels.intersection(&corner_labels).count();
                shared as i64 - (labels.len() - shared) as i64
            };
            let candidates = region_candidates(&self.dual_ref, region_id);
            let best = candidates.iter().map(|&candidate| similarity(candidate)).max();
            region_to_candidates.insert(region_id, candidates.into_iter().filter(|&candidate| Some(similarity(candidate)) == best).collect());
        }
        region_to_candidates
    }

    // Per zone: the midpoint of the smallest interval of its coordinate that holds a candidate of each of its regions.
    fn zone_midpoints(&self, candidates: &HashMap<LoopRegionID, Vec<CornerCandidate>>) -> HashMap<ZoneID, f64> {
        let mesh = &self.dual_ref.mesh_ref;
        let midpoint = |zone: &Zone| {
            let groups = zone.regions.iter().map(|region_id| candidates[region_id].iter().map(|c| c.position(mesh)[zone.direction as usize]).collect_vec()).collect_vec();
            smallest_interval(&groups).map_or(0., |(lo, hi)| f64::midpoint(lo, hi))
        };
        self.dual_ref.level_graphs.zones.iter().map(|(zone_id, zone)| (zone_id, midpoint(zone))).collect()
    }

    // Per zone: the mean over its regions of the mean coordinate of their candidates.
    fn zone_coordinates(&self, candidates: &HashMap<LoopRegionID, Vec<CornerCandidate>>) -> HashMap<ZoneID, f64> {
        let mesh = &self.dual_ref.mesh_ref;
        let mean = |values: Vec<f64>| values.iter().sum::<f64>() / values.len() as f64;
        let zone_coordinate = |zone: &Zone| mean(zone.regions.iter().map(|region_id| mean(candidates[region_id].iter().map(|c| c.position(mesh)[zone.direction as usize]).collect())).collect());
        self.dual_ref.level_graphs.zones.iter().map(|(zone_id, zone)| (zone_id, zone_coordinate(zone))).collect()
    }

    // A new vertex inside cell `cell` (a halfedge of the intrinsic refinement the granulated mesh starts from, see
    // `reset_granulated_mesh`): inside the face of that halfedge (or of the piece of it that kept the halfedge), whose
    // side is split at its midpoint, then the edge from there to the opposite corner, so it lies halfway along that
    // median.
    fn insert_in_cell(&mut self, cell: usize) -> VertID {
        let mesh = &self.granulated_mesh;
        let side = mesh.edges(mesh.face(EdgeID::new(cell as u32))).next().expect("a face has sides");
        let opposite = mesh.root(mesh.next(mesh.next(side)));
        let middle = self.split_middle(side);
        let (median, _) = self.granulated_mesh.edge_between_verts(middle, opposite).expect("the split joins the midpoint to the opposite corner");
        self.split_middle(median)
    }

    /// The path of a polycube edge between its corners, avoiding `occupied_vertices` and the vertices of
    /// `occupied_faces` (except its corners), the edges `occupied_edges` (vertex pairs, both orientations) and the
    /// faces `occupied_faces`; while mutating, inside the patches `bounds` (by default its own two). Splits the faces
    /// it crosses.
    fn compute_path(&mut self, edge_id: EdgeKey<POLYCUBE>, bounds: Option<&[FaceKey<POLYCUBE>]>, occupied_vertices: &HashSet<VertID>, occupied_edges: &HashSet<(VertID, VertID)>, occupied_faces: &HashSet<FaceID>) -> Result<Vec<VertID>, LayoutError> {
        let polycube = &self.polycube_ref.structure;
        let granulated_mesh = &self.granulated_mesh;
        let regions = &self.regions;
        let extra_occupied: HashSet<VertID> = occupied_faces.iter().flat_map(|&face| granulated_mesh.vertices(face)).collect();

        let (pu, pv) = (polycube.root(edge_id), polycube.toor(edge_id));
        let (Some(&u), Some(&v)) = (self.vert_to_corner.get_by_left(&pu), self.vert_to_corner.get_by_left(&pv)) else {
            return Err(LayoutError::InvalidPath);
        };
        // With region tracking: the path stays inside the loop regions of its two corners (and thus crosses only the
        // loop segment between them), and never touches a loop otherwise.
        let allowed_regions = regions.as_ref().and_then(|_| Some([*self.polycube_ref.region_to_vertex.get_by_right(&pu)?, *self.polycube_ref.region_to_vertex.get_by_right(&pv)?]));
        // While mutating: the path stays inside its two patches (or those given for it, e.g., all around a moving
        // corner), and may cross loops anywhere (the loops follow the layout afterwards).
        let mutation = &self.mutation;
        let own = [polycube.face(edge_id), polycube.face(polycube.twin(edge_id))];
        let bounds = mutation.as_ref().map(|_| bounds.unwrap_or(&own));
        let face_allowed = |face: FaceID| match (&bounds, regions.as_ref(), allowed_regions) {
            (Some(patches), ..) => mutation.as_ref().and_then(|m| m.face_patch.get(&face)).is_some_and(|patch| patches.contains(patch)),
            (None, Some(tracking), Some(allowed)) => tracking.face_region.get(&face).is_some_and(|r| allowed.contains(r)),
            _ => true,
        };
        let vertex_allowed = |vert: VertID| {
            vert == u
                || vert == v
                || if bounds.is_some() {
                    // A vertex between patches lies on a path (occupied), so one of its faces tells its patch.
                    face_allowed(granulated_mesh.face(granulated_mesh.vrep(vert)))
                } else {
                    regions.as_ref().is_none_or(|tracking| !tracking.on_loop.contains(&vert))
                }
        };

        // Lengths: exact on an intrinsic surface.
        let length = |edge: EdgeID| granulated_mesh.size(edge);
        // In the face of `side`: the length of the median from the opposite corner to the midpoint of `side`.
        let median = |side: EdgeID| {
            let next = granulated_mesh.next(side);
            let (ab, b_o, o_a) = (length(side), length(next), length(granulated_mesh.next(next)));
            // (Without cancellation: from the offset of the opposite corner along the side and its height.)
            let along = (o_a - b_o) * (o_a + b_o) / (2. * ab);
            let height = 2. * mehsh::intrinsic::triangle_area(ab, b_o, o_a) / ab;
            along.hypot(height)
        };
        // Positions (for the heuristic only): a midpoint is the mean of its ends.
        let position = |node: Node| match node {
            Node::Cross(edge) => granulated_mesh.position(edge),
            Node::Vertex(vert) => granulated_mesh.position(vert),
        };
        let left = polycube.normal(polycube.face(edge_id)).normalize();
        let right = polycube.normal(polycube.face(polycube.twin(edge_id))).normalize();
        // A step along mesh edge `edge` follows a ridge between the two polycube faces (see `follows_ridge`). (A step
        // through a face has one normal, so it never follows a ridge between two polycube faces at right angles.)
        let ridge = |edge: EdgeID| {
            let twin = granulated_mesh.twin(edge);
            follows_ridge(granulated_mesh.normal(granulated_mesh.face(edge)), granulated_mesh.normal(granulated_mesh.face(twin)), left, right)
        };
        // The penalties of `PathCost::Alignment`: of a triangle against the normal of a polycube face; of a step along
        // mesh edge `edge`, by the triangles on both sides; and of a step inside a triangle (on both sides of it).
        let aligned = self.rules.paths == PathCost::Alignment;
        let penalty = |face: FaceID, normal: Vector3D| {
            let angle = granulated_mesh.normal(face).angle(&normal);
            if angle <= FREE_ANGLE { 1. } else { (1. + angle - FREE_ANGLE).powi(2) }
        };
        let along = |edge: EdgeID| (penalty(granulated_mesh.face(edge), left) + penalty(granulated_mesh.face(granulated_mesh.twin(edge)), right)) / 2.;
        let inside = |face: FaceID| if aligned { (penalty(face, left) + penalty(face, right)) / 2. } else { 1. };
        // Whether a path may cross the side `edge` of a face into the face on its other side: the side is on no path,
        // that face is allowed, and (with region tracking) the step does not go back from the second region into the
        // first (the path crosses the loop between them once).
        let crossable = |edge: EdgeID| {
            let beyond = granulated_mesh.face(granulated_mesh.twin(edge));
            let crosses_back = bounds.is_none()
                && matches!((regions.as_ref(), allowed_regions), (Some(tracking), Some([first, second]))
                    if tracking.face_region.get(&granulated_mesh.face(edge)) == Some(&second) && tracking.face_region.get(&beyond) == Some(&first));
            !occupied_edges.contains(&(granulated_mesh.root(edge), granulated_mesh.toor(edge))) && !occupied_faces.contains(&beyond) && !crosses_back && face_allowed(beyond)
        };
        let blocked = |vert: VertID| (occupied_vertices.contains(&vert) || extra_occupied.contains(&vert)) && vert != u && vert != v;

        // Search over vertices and edge midpoints (a path through a face crosses its sides at their midpoints, where
        // they are split): every step with its exact length.
        let successors = |node: Node, out: &mut Vec<(Node, f64, ())>| match node {
            Node::Vertex(vert) if blocked(vert) => {}
            Node::Vertex(vert) => {
                for edge in granulated_mesh.edges(vert) {
                    let w = granulated_mesh.toor(edge);
                    if vertex_allowed(w) {
                        let factor = if aligned {
                            along(edge)
                        } else if ridge(edge) {
                            RIDGE_COST
                        } else {
                            1.
                        };
                        out.push((Node::Vertex(w), factor * length(edge), ()));
                    }
                }
                // Into a face of the vertex, out through its opposite side.
                for face in granulated_mesh.faces(vert) {
                    if occupied_faces.contains(&face) || !face_allowed(face) {
                        continue;
                    }
                    let side = granulated_mesh.edges(face).find(|&e| granulated_mesh.root(e) != vert && granulated_mesh.toor(e) != vert).expect("a triangle");
                    if crossable(side) {
                        out.push((Node::Cross(granulated_mesh.twin(side)), inside(face) * median(side), ()));
                    }
                }
            }
            Node::Cross(edge) => {
                // At the midpoint of `edge`, in the face of `edge`.
                let (a, b) = (granulated_mesh.root(edge), granulated_mesh.toor(edge));
                let next = granulated_mesh.next(edge);
                let opposite = granulated_mesh.toor(next);
                let factor = inside(granulated_mesh.face(edge));
                for w in [a, b] {
                    if vertex_allowed(w) {
                        out.push((Node::Vertex(w), factor * length(edge) / 2., ()));
                    }
                }
                if vertex_allowed(opposite) {
                    out.push((Node::Vertex(opposite), factor * median(edge), ()));
                }
                // Out through another side, to its midpoint: half the third side away.
                let previous = granulated_mesh.next(next);
                for (side, third) in [(next, previous), (previous, next)] {
                    if crossable(side) {
                        out.push((Node::Cross(granulated_mesh.twin(side)), factor * length(third) / 2., ()));
                    }
                }
            }
        };
        // Admissible heuristic: weights are at least `heuristic_scale` times the Euclidean distance (between coplanar
        // faces there are no ridges, and the penalties are at least 1).
        let heuristic_scale = if left == right || aligned { 1. } else { RIDGE_COST };

        // A* ([Hart et al. 1968](https://doi.org/10.1109/TSSC.1968.300136)), with buffers kept per thread.
        thread_local! {
            static SEARCH: RefCell<fastar::Search<Node, f64>> = RefCell::new(fastar::Search::new());
        }
        let goal = position(Node::Vertex(v));
        let Ok(path) = SEARCH.with_borrow_mut(|search| search.run([(Node::Vertex(u), 0.)], |&a, _, out| successors(a, out), |&a| heuristic_scale * position(a).metric_distance(&goal), |&a| a == Node::Vertex(v))) else {
            return Err(LayoutError::InvalidPath);
        };

        let nodes = once_per_face(granulated_mesh, &path.nodes);
        self.split_along(&nodes).filter(|path| !path.is_empty()).ok_or(LayoutError::InvalidPath)
    }

    // The vertex path through the given nodes: every crossed edge is split at its midpoint (consecutive midpoints, and
    // a midpoint and the vertices of its face, are then neighbors). `None` if a step is not an edge.
    fn split_along(&mut self, nodes: &[Node]) -> Option<Vec<VertID>> {
        let mut path: Vec<VertID> = vec![];
        for &node in nodes {
            match node {
                Node::Vertex(vert) => path.push(vert),
                Node::Cross(edge) => {
                    let (a, b) = (self.granulated_mesh.root(edge), self.granulated_mesh.toor(edge));
                    let middle = self.split_middle(edge);
                    // (A path does not cross itself, but keep it whole if it ran along the edge.)
                    if let Some(i) = path.windows(2).position(|w| (w[0], w[1]) == (a, b) || (w[0], w[1]) == (b, a)) {
                        path.insert(i + 1, middle);
                    }
                    path.push(middle);
                }
            }
        }
        let mesh = &self.granulated_mesh;
        if path.windows(2).any(|w| mesh.edge_between_verts(w[0], w[1]).is_none()) {
            warn!("compute_path: a step of the path is not an edge");
            return None;
        }
        Some(path)
    }

    // Set the path of a polycube edge (and the reversed path of its twin).
    fn set_path(&mut self, edge: EdgeKey<POLYCUBE>, path: Vec<VertID>) {
        let reversed = path.iter().rev().copied().collect_vec();
        self.edge_to_path.insert(edge, path);
        self.edge_to_path.insert(self.polycube_ref.structure.twin(edge), reversed);
    }

    // Place the path of a polycube edge around the current other paths (see `compute_path`). Sequential: it runs inside
    // the parallel mutations.
    fn place_path(&mut self, edge_id: EdgeKey<POLYCUBE>, bounds: Option<&[FaceKey<POLYCUBE>]>) -> Result<(), LayoutError> {
        let (mut occupied_vertices, mut occupied_edges) = (HashSet::default(), HashSet::default());
        for path in self.edge_to_path.values() {
            occupy(path, &mut occupied_vertices, &mut occupied_edges);
        }
        let path = self.compute_path(edge_id, bounds, &occupied_vertices, &occupied_edges, &HashSet::default())?;
        self.set_path(edge_id, path);
        Ok(())
    }

    /// Place all paths, in the given insertion order. (Every path stays inside the loop regions of its corners, so
    /// paths cannot enclose corners they should not.)
    fn place_all_paths_in_order(&mut self, order: &[EdgeKey<POLYCUBE>]) -> Result<(), LayoutError> {
        let timer = Instant::now();
        self.edge_to_path.clear();
        let primal = self.polycube_ref.structure.clone();
        let mut occupied_vertices = HashSet::default();
        let mut occupied_edges: HashSet<(VertID, VertID)> = HashSet::default();
        for &edge_id in order {
            if self.edge_to_path.contains_key(&edge_id) {
                continue;
            }

            let (pu, pv) = (primal.root(edge_id), primal.toor(edge_id));
            let corner = |vert| *self.vert_to_corner.get_by_left(&vert).expect("every polycube corner is placed");
            let (u, v) = (corner(pu), corner(pv));

            // Around both corners, the new path must run between the paths already placed there (in their order).
            let mut occupied_faces = HashSet::default();
            occupied_faces.extend(self.faces_outside_sector(pu, u, edge_id)?);
            occupied_faces.extend(self.faces_outside_sector(pv, v, primal.twin(edge_id))?);

            let path = self.compute_path(edge_id, None, &occupied_vertices, &occupied_edges, &occupied_faces).inspect_err(|_| {
                debug!("place_all_paths: no path for a polycube edge (placed {} of {}; constrained sectors: {}; regions: {})", self.edge_to_path.len() / 2, primal.nr_edges() / 2, !occupied_faces.is_empty(), self.regions.is_some());
            })?;
            occupy(&path, &mut occupied_vertices, &mut occupied_edges);
            self.set_path(edge_id, path);
        }
        debug!("place_all_paths: polycube_edges={} stored_paths={} elapsed={:.2?}", primal.nr_edges(), self.edge_to_path.len(), timer.elapsed());
        Ok(())
    }

    // The faces around `vert` (the vertex of polycube corner `corner`) outside the sector between the paths before and
    // after the path of `edge` (an edge of the corner) around the corner, if at least two other paths of the corner are
    // placed: the path of `edge` must run inside that sector.
    fn faces_outside_sector(&self, corner: VertKey<POLYCUBE>, vert: VertID, edge: EdgeKey<POLYCUBE>) -> Result<Vec<FaceID>, LayoutError> {
        let edges_done = self.polycube_ref.structure.edges(corner).filter(|&e| self.edge_to_path.contains_key(&e) || e == edge).collect_vec();
        let n = edges_done.len();
        if n < 3 {
            return Ok(vec![]);
        }
        let position = edges_done.iter().position(|&e| e == edge).unwrap();
        let mesh = &self.granulated_mesh;
        // The first edge (in the granulated mesh) of the path of the edge at the given offset from `edge`.
        let first_edge = |offset: usize| -> Result<EdgeID, LayoutError> {
            let path = self.edge_to_path.get(&edges_done[(position + offset) % n]).ok_or(LayoutError::InvalidPath)?;
            if path[0] != vert {
                debug!("place_all_paths: a neighboring path does not start at the corner");
                return Err(LayoutError::InvalidPath);
            }
            Ok(mesh.edge_between_verts(path[0], path[1]).ok_or(LayoutError::InvalidPath)?.0)
        };
        let above = first_edge(1)?;
        let below = first_edge(n - 1)?;
        // The faces from the path below up to the path above.
        let allowed_faces = mesh.edges(vert).flat_map(|e| [e, mesh.twin(e)]).collect_vec().into_iter().cycle().skip_while(|&e| e != below).skip(1).take_while(|&e| e != above).map(|e| mesh.face(e)).collect_vec();
        if allowed_faces.is_empty() {
            debug!("place_all_paths: no faces between the neighboring paths at a corner");
            return Err(LayoutError::InvalidPath);
        }
        Ok(mesh.faces(vert).filter(|face| !allowed_faces.contains(face)).collect())
    }

    /// Assign every polycube face its patch: the component of mesh faces bounded by its paths.
    pub fn assign_all_patches(&mut self) -> Result<(), LayoutError> {
        let timer = Instant::now();

        // The half-edges on the paths (both orientations): the patches are separated there.
        let mesh = &self.granulated_mesh;
        let Some(blocked) = path_edges(mesh, self.edge_to_path.values()) else {
            debug!("assign_all_patches: a path step is not a mesh edge");
            return Err(LayoutError::InvalidPath);
        };

        // The patches: the connected components of the faces without crossing the paths (flood fill), and the
        // component of every face.
        let mut component: ids::SecMap<FACE, INPUT, usize> = ids::SecMap::new();
        let patches = flood_components(mesh, mesh.face_ids(), &blocked, |face, id| {
            if component.contains_key(&face) {
                return false;
            }
            component.insert(&face, id);
            true
        });

        if patches.len() != self.polycube_ref.structure.face_ids().len() {
            debug!("assign_all_patches: {} components for {} patches", patches.len(), self.polycube_ref.structure.face_ids().len());
            return Err(LayoutError::InvalidPatches);
        }

        // Every path separates two different components (checked at its first edge).
        let mut path_to_ccs: HashMap<EdgeKey<POLYCUBE>, [usize; 2]> = HashMap::default();
        for (path_id, path) in &self.edge_to_path {
            let (edge, twin) = mesh.edge_between_verts(path[0], path[1]).unwrap();
            match (component.get(&mesh.face(edge)), component.get(&mesh.face(twin))) {
                (Some(&cc1), Some(&cc2)) if cc1 != cc2 => _ = path_to_ccs.insert(*path_id, [cc1, cc2]),
                _ => {
                    debug!("assign_all_patches: a path has the same component on both sides");
                    return Err(LayoutError::InvalidPatches);
                }
            }
        }

        // Every patch is the one component shared by all its paths.
        let structure = &self.polycube_ref.structure;
        for face_id in structure.face_ids() {
            let [cc1, cc2] = path_to_ccs[&structure.edges(face_id).next().unwrap()];
            let shared = |cc: usize| structure.edges(face_id).all(|path| path_to_ccs[&path].contains(&cc));
            let (cc1_shared, cc2_shared) = (shared(cc1), shared(cc2));
            if cc1_shared == cc2_shared {
                debug!("assign_all_patches: no single component shared by the paths of a patch");
                return Err(LayoutError::InvalidPatches);
            }
            let faces = patches[if cc1_shared { cc1 } else { cc2 }].clone();
            self.face_to_patch.insert(face_id, Patch { faces });
        }

        self.compute_quality();
        debug!("assign_all_patches: paths={} patches={} elapsed={:.2?}", self.edge_to_path.len(), patches.len(), timer.elapsed());

        Ok(())
    }

    /// Move a corner to `new_vert`, and place its paths and patches again.
    pub fn move_corner(&mut self, vert: VertKey<POLYCUBE>, new_vert: VertID) -> Result<(), LayoutError> {
        let structure = &self.polycube_ref.structure;
        let edges = structure.edges(vert).collect_vec();
        let star = structure.faces(vert).collect_vec();
        for &edge in &edges {
            self.edge_to_path.remove(&edge);
            self.edge_to_path.remove(&structure.twin(edge));
        }
        self.vert_to_corner.insert(vert, new_vert);
        // Place its paths again (while mutating: anywhere inside the patches around the corner).
        for &edge in &edges {
            self.place_path(edge, Some(&star))?;
        }

        self.assign_patches_around(&edges, None)?;
        self.relabel_patches(&star);
        Ok(())
    }

    /// Move a corner by a geodesic step: from its vertex, at `turn` (a fraction of the full turn around it,
    /// counter-clockwise from its first edge, in (0, 1]) for `length`, then place its paths again (see `move_corner`).
    /// The step may not cross the paths of other corners, so the corner stays in its patches.
    pub fn step_corner(&mut self, corner: VertKey<POLYCUBE>, turn: f64, length: f64) -> Result<(), LayoutError> {
        let blocked = self.step_blocked(corner);
        self.step_corner_blocked(corner, turn, length, &blocked)
    }

    /// The edges of the surface a step of `corner` may not cross (see `step_corner`): those on the paths of the other
    /// corners. (To step a corner of one layout in several ways.)
    #[must_use]
    pub fn step_blocked(&self, corner: VertKey<POLYCUBE>) -> HashSet<usize> {
        let own = self.own_paths(corner);
        let t = self.granulated_mesh.triangulation();
        self.edge_to_path.iter().filter(|(edge, _)| !own.contains(edge)).flat_map(|(_, path)| path.windows(2)).filter_map(|w| t.halfedge(w[0].index(), w[1].index())).map(|h| t.edge(h)).collect()
    }

    // The polycube edges of a corner, both ways.
    fn own_paths(&self, corner: VertKey<POLYCUBE>) -> HashSet<EdgeKey<POLYCUBE>> {
        let structure = &self.polycube_ref.structure;
        structure.edges(corner).flat_map(|edge| [edge, structure.twin(edge)]).collect()
    }

    /// `step_corner`, with the edges it may not cross (see `step_blocked`).
    pub fn step_corner_blocked(&mut self, corner: VertKey<POLYCUBE>, turn: f64, length: f64, blocked: &HashSet<usize>) -> Result<(), LayoutError> {
        for edge in &self.own_paths(corner) {
            self.edge_to_path.remove(edge);
        }
        let &vert = self.vert_to_corner.get_by_left(&corner).ok_or(LayoutError::InvalidPath)?;
        let t = self.granulated_mesh.triangulation();
        let v = vert.index();
        let (h, weights) = t.trace_geodesic(v, turn * t.angle_sum(v), length, |edge| blocked.contains(&edge)).ok_or(LayoutError::InvalidPath)?;
        let target = self.insert_at(h, weights, &blocked).ok_or(LayoutError::InvalidPath)?;
        self.move_corner(corner, target)
    }

    // The edges of the triangulation of the surface on the paths.
    pub(crate) fn on_paths(&self) -> HashSet<usize> {
        let t = self.granulated_mesh.triangulation();
        self.edge_to_path.values().flat_map(|path| path.windows(2)).filter_map(|w| t.halfedge(w[0].index(), w[1].index())).map(|h| t.edge(h)).collect()
    }

    // A vertex at (or near, see `Intrinsic::placed`) a point of the face of halfedge `h` (barycentric `weights` for the
    // roots of `h`, of the next and of the previous halfedge): the ray from a corner through the point is split where it
    // meets the opposite side, then at the point. (From the corner with the least weight whose opposite side is on no
    // path, `blocked`.)
    fn insert_at(&mut self, h: usize, weights: [f64; 3], blocked: &HashSet<usize>) -> Option<VertID> {
        let t = self.granulated_mesh.triangulation();
        let corners = [h, t.next(h), t.prev(h)];
        let k = (0..3).filter(|&k| !blocked.contains(&t.edge(t.next(corners[k])))).min_by(|&i, &j| weights[i].total_cmp(&weights[j]))?;
        let corner = corners[k];
        let (wa, wb, wc) = (weights[k], weights[(k + 1) % 3], weights[(k + 2) % 3]);
        let a = VertID::new(t.root(corner) as u32);
        let side = EdgeID::new(t.next(corner) as u32);
        let fraction = t.placed(side.index(), wc / (wb + wc));
        let q = self.split_edge(side, fraction);
        let (ray, _) = self.granulated_mesh.edge_between_verts(a, q)?;
        let fraction = self.granulated_mesh.triangulation().placed(ray.index(), 1. - wa);
        Some(self.split_edge(ray, fraction))
    }

    /// Start mutating this complete layout: corners and paths are bounded by the patches instead of the loop regions,
    /// so it stays valid but may leave its loops. No-op for an incomplete layout.
    pub fn begin_mutation(&mut self) {
        if !self.is_complete() {
            return;
        }
        self.mutation = Some(Mutation::default());
        let all = self.polycube_ref.structure.face_ids();
        self.relabel_patches(&all);
    }

    /// See `begin_mutation`: back to paths bounded by the loop regions.
    pub fn end_mutation(&mut self) {
        self.mutation = None;
    }

    // While mutating: the labels of the faces of the given patches (after they changed).
    pub(crate) fn relabel_patches(&mut self, patches: &[FaceKey<POLYCUBE>]) {
        let Some(m) = self.mutation.as_mut() else {
            return;
        };
        for patch in patches {
            for &face in self.face_to_patch.get(patch).into_iter().flat_map(|patch| &patch.faces) {
                m.face_patch.insert(face, *patch);
            }
        }
    }

    /// Place the path of a polycube edge again (around the current other paths) and re-assign its patches.
    pub fn reroute_path(&mut self, edge: EdgeKey<POLYCUBE>) -> Result<(), LayoutError> {
        let structure = &self.polycube_ref.structure;
        let sides = [structure.face(edge), structure.face(structure.twin(edge))];
        self.edge_to_path.remove(&edge);
        self.edge_to_path.remove(&structure.twin(edge));
        self.place_path(edge, None)?;
        self.assign_patches_around(&[edge], None)?;
        self.relabel_patches(&sides);
        Ok(())
    }

    /// Re-assign only the patches on both sides of the changed paths: their old area plus faces created since (the
    /// given ones, e.g. from `Mesh::replace_faces`, or else those without an alignment). Falls back to
    /// `assign_all_patches`.
    pub(crate) fn assign_patches_around(&mut self, changed: &[EdgeKey<POLYCUBE>], new_faces: Option<&[FaceID]>) -> Result<(), LayoutError> {
        if self.face_to_patch.len() == self.polycube_ref.structure.face_ids().len() && !self.patch_triangles.is_empty() && self.assign_patches_around_inner(changed, new_faces).is_some() {
            return Ok(());
        }
        self.assign_all_patches()
    }

    fn assign_patches_around_inner(&mut self, changed: &[EdgeKey<POLYCUBE>], new_faces: Option<&[FaceID]>) -> Option<()> {
        let structure = &self.polycube_ref.structure;
        let affected = changed.iter().flat_map(|&edge| [structure.face(edge), structure.face(structure.twin(edge))]).unique().collect_vec();
        let mesh = &self.granulated_mesh;
        // The area of the affected patches: their (remaining) faces, and the faces in no patch (created since).
        let mut area: HashSet<FaceID> = HashSet::default();
        for patch in &affected {
            area.extend(self.face_to_patch.get(patch)?.faces.iter().copied().filter(|&face| mesh.contains_face(face)));
        }
        match new_faces {
            Some(faces) => area.extend(faces.iter().copied()),
            None => {
                for face in mesh.face_ids() {
                    if !self.alignment_per_triangle.contains_key(&face) {
                        area.insert(face);
                    }
                }
            }
        }
        // The path edges (both orientations) separate the patches: those around the affected patches (the other paths
        // do not run through their area).
        let paths = affected.iter().flat_map(|&patch| structure.edges(patch)).map(|edge| self.edge_to_path.get(&edge)).collect::<Option<Vec<_>>>()?;
        let blocked = path_edges(mesh, paths)?;
        // The components of the area (flood fill without crossing paths).
        let mut component: HashMap<FaceID, usize> = HashMap::default();
        let mut components = flood_components(mesh, area.iter().copied(), &blocked, |face, id| {
            if !area.contains(&face) || component.contains_key(&face) {
                return false;
            }
            component.insert(face, id);
            true
        });
        if components.len() != affected.len() {
            return None;
        }
        // Every affected patch is the component on its side of all its paths.
        let mut assigned = HashSet::default();
        let mut patches = vec![];
        for &patch in &affected {
            // The side of the patch along each of its paths: the face of the half-edge that runs along the path (as the
            // polycube edge runs along its face), or of its twin; both are allowed (the orientation is checked by
            // uniqueness).
            let sides = structure.edges(patch).map(|edge| {
                let path = self.edge_to_path.get(&edge)?;
                let (e, twin) = mesh.edge_between_verts(path[0], path[1])?;
                Some([mesh.face(e), mesh.face(twin)].into_iter().filter_map(|face| component.get(&face).copied()).collect::<HashSet<_>>())
            });
            let candidates = sides.collect::<Option<Vec<_>>>()?.into_iter().reduce(|a, b| a.intersection(&b).copied().collect())?;
            let id = candidates.into_iter().exactly_one().ok()?;
            if !assigned.insert(id) {
                return None;
            }
            patches.push((patch, id));
        }
        for (patch, id) in patches {
            self.face_to_patch.insert(patch, Patch { faces: std::mem::take(&mut components[id]) });
        }
        self.compute_quality_of(&affected);
        Some(())
    }

    fn compute_quality(&mut self) {
        self.alignment_per_triangle.clear();
        self.patch_triangles.clear();
        let patches = self.polycube_ref.structure.face_ids();
        self.compute_quality_of(&patches);
    }

    // The alignment of every triangle of the given patches, and the area-weighted mean alignment of all patches.
    fn compute_quality_of(&mut self, patches: &[FaceKey<POLYCUBE>]) {
        let polycube = &self.polycube_ref;
        let mesh = &self.granulated_mesh;
        for &patch in patches {
            let target_normal = polycube.structure.normal(patch).normalize();
            let mut triangles = Vec::with_capacity(self.face_to_patch[&patch].faces.len());
            for &triangle in &self.face_to_patch[&patch].faces {
                // (Exact on an intrinsic surface: its area, and the normal of the input face it lies in.)
                let alignment = mesh.normal(triangle).dot(&target_normal);
                triangles.push((mesh.size(triangle), alignment));
                self.alignment_per_triangle.insert(&triangle, alignment);
            }
            self.patch_triangles.insert(patch, Arc::new(triangles));
        }
        let (mut weighted, mut total_area) = (0., 0.);
        for triangles in self.patch_triangles.values() {
            for &(area, alignment) in triangles.iter() {
                weighted += alignment * area;
                total_area += area;
            }
        }
        self.alignment = (total_area > 0.).then(|| weighted / total_area);
    }
}

// The nodes of a path through the inside of every face at most once: where it comes back into a face it went through
// before, the part between is cut out (a step straight through the face: shorter, and its splits stay neighbors, see
// `Layout::split_along`). (The search may come back, e.g. to a corner of a face it crossed and on through the face.)
fn once_per_face(mesh: &Surface, nodes: &[Node]) -> Vec<Node> {
    // The face whose inside a step goes through (`None` along an edge), and where a node lies (the middle of an edge is
    // the same point from both of its sides).
    let face_of = |a: Node, b: Node| match (a, b) {
        (Node::Vertex(_), Node::Vertex(_)) => None,
        (Node::Vertex(_), Node::Cross(h)) => Some(mesh.face(mesh.twin(h))),
        (Node::Cross(h), _) => Some(mesh.face(h)),
    };
    let point = |node: Node| match node {
        Node::Vertex(vert) => (false, vert.index()),
        Node::Cross(edge) => (true, edge.index().min(mesh.twin(edge).index())),
    };
    let mut out: Vec<Node> = vec![];
    for &node in nodes {
        // (The first step through a face it goes through again starts at `i`: the path goes on from there.)
        let again = out.last().and_then(|&last| face_of(last, node)).and_then(|face| (0..out.len().saturating_sub(1)).find(|&i| face_of(out[i], out[i + 1]) == Some(face)));
        if let Some(i) = again {
            out.truncate(i + 1);
        }
        // (At a point it was at before: from there.)
        if let Some(i) = out.iter().position(|&other| point(other) == point(node)) {
            out.truncate(i);
        }
        out.push(node);
    }
    out
}
