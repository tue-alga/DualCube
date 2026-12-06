//! The dual loop structure of a set of loops: a graph of loop intersections, segments and regions, with per-axis
//! zones and level graphs. A valid structure is a polycube loop structure (Definition 3.2 of
//! [Snoep et al. 2025](https://doi.org/10.1137/1.9781611978575.7)), the dual of a polycube segmentation.

use crate::arrangement::Components;
use crate::fixing::{FixingTree, Merged};
use crate::intrinsic_loops::IntrinsicCells;
use crate::loops::{Loop, LoopID};
use crate::prelude::*;
use petgraph::Direction::{Incoming, Outgoing};
use serde::{Deserialize, Serialize};
use slotmap::SlotMap;
use std::sync::Arc;
use thiserror::Error;

slotmap::new_key_type! {
    pub struct ZoneID;
}

pub type LoopIntersectionID = VertKey<LOOPSTRUCTURE>;
pub type LoopSegmentID = EdgeKey<LOOPSTRUCTURE>;
pub type LoopRegionID = FaceKey<LOOPSTRUCTURE>;

#[derive(Default, Copy, Clone, Debug, Serialize, Deserialize)]
pub struct LoopSegment {
    pub loop_id: LoopID,
    // Positive if the segment follows its loop's direction.
    pub orientation: Sign,
    // Which segment of its loop it is: the number of the crossing it starts from along the loop (in the loop's direction,
    // counted from the loop's first point); its twin has the same.
    pub rank: usize,
}

/// A segment of the loop structure by what it is on the loops (see `Dual::segment_key`): its loop, which segment of the
/// loop (from its first point), and whether it follows the loop's direction. The same for the same loops, however the
/// structure is built.
pub type SegmentKey = (LoopID, usize, Sign);

#[derive(Default, Clone, Debug, Serialize, Deserialize)]
pub struct LoopRegion {
    // The mesh vertices inside the region.
    pub verts: HashSet<VertID>,
    // Every part of an input face the loops cut out in the region (a region need not contain mesh vertices): its
    // cell (a halfedge of a triangle of it in the intrinsic refinement, see `Dual::intrinsic_refinement`), its input
    // face, and its centroid.
    #[serde(default)]
    pub points: Vec<(usize, FaceID, Vector3D)>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LoopIntersection {
    pub loops: [LoopID; 2],
    pub face: FaceID,
    pub position: Vector3D,
}

/// Connected loop regions not separated by loops of `direction`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Zone {
    pub direction: Direction,
    pub regions: HashSet<LoopRegionID>,
}

#[derive(Default, Clone, Debug, Serialize, Deserialize)]
pub struct LevelGraphs {
    pub zones: SlotMap<ZoneID, Zone>,
    // Per axis: zones joined by the loops between them (not saved, see `build_level_graphs`).
    #[serde(skip)]
    pub graphs: [DiGraphMap<ZoneID, Vec<LoopID>>; 3],
    pub region_to_zones: [HashMap<LoopRegionID, ZoneID>; 3],
    pub levels: [Vec<HashSet<ZoneID>>; 3],
}

#[derive(Default, Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct LOOPSTRUCTURE;

pub type LoopStructure = Mesh<LOOPSTRUCTURE>;

/// The dual loop structure of a set of loops, built only if it is a polycube loop structure.
#[derive(Debug, Clone)]
pub struct Dual {
    pub mesh_ref: Arc<Mesh<INPUT>>,
    pub loops_ref: SlotMap<LoopID, Loop>,

    pub loop_structure: LoopStructure,

    pub level_graphs: LevelGraphs,

    pub(crate) intersections: HashMap<LoopIntersectionID, LoopIntersection>,

    // Locates the loop region of points on the mesh.
    locator: Option<Arc<RegionLocator>>,
    loop_segments: HashMap<LoopSegmentID, LoopSegment>,
    loop_regions: HashMap<LoopRegionID, LoopRegion>,

    // What failed on this loop structure, shared by all clones of the dual structure.
    tabu: TabuList,
    // The merged regions and cycle trees of new loops built so far (see `Dual::merged`, `Dual::fixing_tree`), shared by
    // all clones of the dual structure.
    new_loops: NewLoopCache,
}

// See `Dual::merged` and `Dual::fixing_tree`.
type MergedKey = (Direction, Vec<LoopID>);
#[derive(Clone, Debug, Default)]
struct NewLoopCache(Arc<std::sync::Mutex<(HashMap<MergedKey, Option<Arc<Merged>>>, HashMap<(MergedKey, usize), Arc<FixingTree>>)>>);

/// What failed on a loop structure (see `Tabu`), shared by all clones of its dual structure (see `Dual::tabu`).
#[derive(Clone, Debug, Default)]
pub struct TabuList(Arc<std::sync::Mutex<HashSet<Tabu>>>);

impl TabuList {
    /// Whether this failed before.
    pub fn contains(&self, tabu: &Tabu) -> bool {
        self.0.lock().unwrap().contains(tabu)
    }

    /// Remember that this failed.
    pub fn insert(&self, tabu: Tabu) {
        self.0.lock().unwrap().insert(tabu);
    }
}

/// Something that failed on a loop structure, so that later mutations of it do not try it again (see `Dual::tabu`).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Tabu {
    /// A cycle of a new loop of an axis through the regions left after removing some loops (sorted), along which no
    /// valid loop was found: per step, the first segments of the sides it enters and leaves through, starting at the
    /// smallest.
    Cycle(Direction, Vec<LoopID>, Vec<(LoopSegmentID, LoopSegmentID)>),
    /// Replacing these loops (sorted) by one: no fixing cycle of their removal gave a valid structure.
    Replacement(Vec<LoopID>),
}

#[derive(Error, Default, Debug, Clone, Serialize, Deserialize)]
pub enum PropertyViolationError {
    #[default]
    #[error("unknown error")]
    UnknownError,
    #[error("invalid surface curve: {0}")]
    InvalidSurfaceCurve(SurfaceCurveError),
    #[error("a face has degree less than three")]
    FaceWithDegreeLessThanThree,
    #[error("a face has degree more than six")]
    FaceWithDegreeMoreThanSix,
    #[error("invalid face boundary")]
    InvalidFaceBoundary,
    #[error("cyclic dependency")]
    CyclicDependency,
    #[error("the path is empty")]
    PathEmpty,
    #[error("a loop has too few intersections")]
    LoopHasTooFewIntersections,
    #[error("a loop region is not a disk")]
    RegionNotDisk,
    // New variants go last so the serialized indices of the others stay stable.
    #[error("two loops cross twice in a row (a loop region with two sides)")]
    LoopsCrossTwiceInARow,
    #[error("a loop cannot be inserted into the intrinsic triangulation")]
    LoopNotInserted,
}

// A neighbor of a crossing: the next crossing along one of its loops, forward (positive) or backward.
#[derive(Clone, Copy)]
struct Neighbor {
    loop_id: LoopID,
    crossing: usize,
    orientation: Sign,
    // The rank of the segment to it (see `LoopSegment::rank`).
    rank: usize,
}

/// Euler characteristic (V - E + F) of a closed mesh in half-edge representation.
fn euler_characteristic<T: Tag>(mesh: &Mesh<T>) -> i64 {
    mesh.nr_verts() as i64 - (mesh.nr_edges() / 2) as i64 + mesh.nr_faces() as i64
}

/// The input mesh refined along the loops as an exact intrinsic triangulation (the loops inserted as its edges; see
/// `Dual::intrinsic_refinement`), per halfedge the loop region and the input face of its face, and per vertex whether
/// it lies on a loop (or between two regions).
#[derive(Clone, Debug)]
pub struct IntrinsicRefinement {
    pub triangulation: mehsh::intrinsic::Intrinsic,
    pub face_region: Vec<Option<LoopRegionID>>,
    pub face_input: Vec<FaceID>,
    pub on_loop: Vec<bool>,
}

// The cells of the loops on the mesh, with the loop region of every cell.
struct RegionLocator {
    cells: IntrinsicCells,
    cell_regions: Vec<Option<LoopRegionID>>,
}

impl std::fmt::Debug for RegionLocator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RegionLocator").field("cells", &self.cell_regions.len()).finish_non_exhaustive()
    }
}

thread_local! {
    // The crossings around the face of degree above 6 of the last failed `Dual::from` on this thread.
    static LAST_OVERSIZED: std::cell::RefCell<Vec<Vector3D>> = const { std::cell::RefCell::new(vec![]) };
}

impl Dual {
    /// Where the crossings around the face of degree above 6 lie, of the last `Dual::from` on this thread that failed
    /// with `FaceWithDegreeMoreThanSix` (e.g., to add a loop through it).
    #[must_use]
    pub fn last_oversized_face() -> Vec<Vector3D> {
        LAST_OVERSIZED.with(|last| last.borrow().clone())
    }

    /// The dual structure of the loops, from the cells they cut the mesh into: the faces of an exact intrinsic
    /// triangulation of the mesh with the loops inserted as its edges (see `IntrinsicCells`).
    pub fn from(mesh_ref: Arc<Mesh<INPUT>>, loops_ref: &SlotMap<LoopID, Loop>) -> Result<Self, PropertyViolationError> {
        let cells = IntrinsicCells::new(&mesh_ref, loops_ref).ok_or(PropertyViolationError::LoopNotInserted)?;
        let mut dual = Self { mesh_ref, loops_ref: loops_ref.clone(), loop_structure: Mesh::default(), level_graphs: LevelGraphs::default(), intersections: HashMap::default(), locator: None, tabu: TabuList::default(), new_loops: NewLoopCache::default(), loop_segments: HashMap::default(), loop_regions: HashMap::default() };
        let crossing_to_intersection = dual.assign_loop_structure(&cells)?;
        let cell_regions = dual.assign_subsurfaces(&cells, &crossing_to_intersection)?;
        dual.locator = Some(Arc::new(RegionLocator { cells, cell_regions }));
        dual.assign_level_graphs();
        dual.verify_properties()?;
        dual.assign_levels();
        Ok(dual)
    }

    /// The loops that cross the others fewer than 4 times (for which `from` fails; e.g., to remove them after other
    /// loops were replaced); `None` if the loops cannot be inserted.
    #[must_use]
    pub fn sparse_loops(mesh_ref: &Arc<Mesh<INPUT>>, loops_ref: &SlotMap<LoopID, Loop>) -> Option<Vec<LoopID>> {
        let cells = IntrinsicCells::new(mesh_ref, loops_ref)?;
        Some(loops_ref.keys().filter(|id| cells.loop_crossings.get(id).is_none_or(|crossings| crossings.len() < 4)).collect())
    }

    #[must_use]
    pub fn intersection(&self, intersection: LoopIntersectionID) -> &LoopIntersection {
        &self.intersections[&intersection]
    }

    /// The key of a segment (see `SegmentKey`).
    #[must_use]
    pub fn segment_key(&self, segment: LoopSegmentID) -> SegmentKey {
        let s = &self.loop_segments[&segment];
        (s.loop_id, s.rank, s.orientation)
    }

    /// The segment with a key (see `SegmentKey`), if any.
    #[must_use]
    pub fn segment_with_key(&self, key: SegmentKey) -> Option<LoopSegmentID> {
        self.loop_structure.edge_ids().into_iter().find(|&segment| self.segment_key(segment) == key)
    }

    #[must_use]
    pub fn segment_to_loop(&self, segment: LoopSegmentID) -> LoopID {
        self.loop_segments[&segment].loop_id
    }

    #[must_use]
    pub fn segment_to_orientation(&self, segment: LoopSegmentID) -> Sign {
        self.loop_segments[&segment].orientation
    }

    #[must_use]
    pub fn segment_to_endpoints(&self, segment: LoopSegmentID) -> (LoopIntersectionID, LoopIntersectionID) {
        let Some([start, end]) = self.loop_structure.vertices(segment).collect_array::<2>() else {
            panic!("Expecting segment {segment:?} to have exactly two endpoints");
        };
        (start, end)
    }

    #[must_use]
    pub fn region_to_verts(&self, region: LoopRegionID) -> HashSet<VertID> {
        self.loop_regions[&region].verts.clone()
    }

    #[must_use]
    pub fn region_to_points(&self, region: LoopRegionID) -> Vec<(usize, FaceID, Vector3D)> {
        self.loop_regions[&region].points.clone()
    }

    #[must_use]
    pub fn region_to_zone(&self, region: LoopRegionID, direction: Direction) -> ZoneID {
        self.level_graphs.region_to_zones[direction as usize][&region]
    }

    #[must_use]
    pub fn segment_to_direction(&self, segment: LoopSegmentID) -> Direction {
        let loop_id = self.segment_to_loop(segment);
        self.loops_ref[loop_id].direction
    }

    // The loop structure of the crossings of the loops; returns the intersection of every crossing.
    // Fails if a loop has fewer than 4 intersections, a face has degree above 6, or an intersection is invalid.
    fn assign_loop_structure(&mut self, cells: &IntrinsicCells) -> Result<Vec<LoopIntersectionID>, PropertyViolationError> {
        // Loops are ordered along shared edges, so no three loops intersect at a single point.
        let count = cells.crossings.len();

        if cells.loop_crossings.values().any(|x| x.len() < 4) {
            return Err(PropertyViolationError::LoopHasTooFewIntersections);
        }

        // The 4 neighbors of every crossing along both loops, counterclockwise.
        let mut adjacency: Vec<[Neighbor; 4]> = Vec::with_capacity(count);
        let mut intersections = Vec::with_capacity(count);
        for crossing_id in 0..count {
            let c = &cells.crossings[crossing_id];
            let ([a, b], positive, face, position) = (c.loops, c.positive, c.face, c.position);
            let along = |loop_id: LoopID| {
                let list = &cells.loop_crossings[&loop_id];
                let pos = list.iter().position(|&c| c == crossing_id).unwrap();
                let previous = (pos + list.len() - 1) % list.len();
                let neighbor = |crossing, orientation, rank| Neighbor { loop_id, crossing, orientation, rank };
                (neighbor(list[(pos + 1) % list.len()], Sign::Positive, pos), neighbor(list[previous], Sign::Negative, previous))
            };
            let ((a_next, a_prev), (b_next, b_prev)) = (along(a), along(b));
            let (b_first, b_last) = if positive { (b_next, b_prev) } else { (b_prev, b_next) };
            adjacency.push([a_next, b_first, a_prev, b_last]);
            intersections.push(LoopIntersection { loops: [a, b], face, position });
        }
        if adjacency.iter().any(|neighbors| !neighbors.iter().map(|n| n.crossing).all_unique()) {
            return Err(PropertyViolationError::LoopsCrossTwiceInARow);
        }

        // Trace the faces (loop regions) of the DCEL.
        let mut edges = adjacency.iter().enumerate().flat_map(|(this, neighbors)| neighbors.iter().map(move |next| (this, next.crossing))).collect_vec();
        let mut remaining = edges.iter().copied().collect::<HashSet<_>>();

        let mut faces = vec![];
        while let Some(start) = edges.pop() {
            if !remaining.remove(&start) {
                continue;
            }
            let mut face = vec![start.0, start.1];
            loop {
                let u = face[face.len() - 2];
                let v = face[face.len() - 1];
                let neighbors = &adjacency[v];
                let u_index = neighbors.iter().position(|n| n.crossing == u).unwrap();
                let w = neighbors[(u_index + 3) % 4].crossing;
                remaining.remove(&(v, w));
                if w == face[0] {
                    break;
                }
                if face.len() > 7 {
                    // Where the face lies (the crossings around it; see `Dual::last_oversized_face`).
                    let mut walk = face.clone();
                    for _ in 0..64 {
                        let (u, v) = (walk[walk.len() - 2], walk[walk.len() - 1]);
                        let u_index = adjacency[v].iter().position(|n| n.crossing == u).unwrap();
                        let w = adjacency[v][(u_index + 3) % 4].crossing;
                        if w == walk[0] {
                            break;
                        }
                        walk.push(w);
                    }
                    LAST_OVERSIZED.with(|last| *last.borrow_mut() = walk.iter().map(|&c| intersections[c].position).collect());
                    return Err(PropertyViolationError::FaceWithDegreeMoreThanSix);
                }
                face.push(w);
            }
            faces.push(face);
        }

        let Ok((structure, vmap, _)) = LoopStructure::from(&faces, &vec![Vector3D::zeros(); adjacency.len()]) else {
            warn!("assign_loop_structure: the loop structure could not be built from its faces");
            return Err(PropertyViolationError::UnknownError);
        };
        assert!(4 * structure.vert_ids().len() == structure.edge_ids().len());

        let mut crossing_to_intersection = vec![LoopIntersectionID::default(); adjacency.len()];
        for vertex_id in structure.vert_ids() {
            let crossing_id = *vmap.id(&vertex_id).unwrap();
            crossing_to_intersection[crossing_id] = vertex_id;
            self.intersections.insert(vertex_id, intersections[crossing_id].clone());
        }
        for edge_id in structure.edge_ids() {
            let Some([this, next]) = structure.vertices(edge_id).collect_array::<2>() else {
                panic!("Expecting edge {edge_id:?} to have exactly two vertices");
            };
            let (this, next) = (*vmap.id(&this).unwrap(), *vmap.id(&next).unwrap());
            let neighbor = adjacency[this].iter().find(|n| n.crossing == next).unwrap();
            self.loop_segments.insert(edge_id, LoopSegment { loop_id: neighbor.loop_id, orientation: neighbor.orientation, rank: neighbor.rank });
        }
        self.loop_structure = structure;
        Ok(crossing_to_intersection)
    }

    // The loop region of every cell.
    fn assign_subsurfaces(&mut self, cells: &IntrinsicCells, crossing_to_intersection: &[LoopIntersectionID]) -> Result<Vec<Option<LoopRegionID>>, PropertyViolationError> {
        // Connected components of cells are the loop regions.
        let Components { cells: cell_components, count, vertices: vert_components } = cells.components();
        if count != self.loop_structure.face_ids().len() {
            return Err(PropertyViolationError::UnknownError);
        }

        let intersection_to_crossing: HashMap<LoopIntersectionID, usize> = crossing_to_intersection.iter().enumerate().map(|(crossing, &intersection)| (intersection, crossing)).collect();

        // The components on both sides of every segment, read at its first piece.
        let mut segment_to_components: HashMap<LoopSegmentID, [usize; 2]> = HashMap::default();
        for &segment_id in &self.loop_structure.edge_ids() {
            let (start, end) = self.segment_to_endpoints(segment_id);
            let first = if self.segment_to_orientation(segment_id) == Sign::Positive { start } else { end };
            let after = cells.cells_after_crossing(self.segment_to_loop(segment_id), intersection_to_crossing[&first]).ok_or(PropertyViolationError::UnknownError)?;
            segment_to_components.insert(segment_id, after.map(|cell| cell_components[cell]));
        }

        let mut component_to_verts: HashMap<usize, HashSet<VertID>> = HashMap::default();
        for (vert, component) in vert_components {
            component_to_verts.entry(component).or_default().insert(vert);
        }
        let mut component_to_points: HashMap<usize, Vec<(usize, FaceID, Vector3D)>> = HashMap::default();
        for (cell, face, point) in cells.cell_centroids() {
            component_to_points.entry(cell_components[cell]).or_default().push((cell, face, point));
        }

        // A region's component is the one shared by all its segments.
        let mut component_to_region = HashMap::default();
        for &face_id in &self.loop_structure.face_ids() {
            let mut segments = self.loop_structure.edges(face_id);
            let [component1, component2] = segment_to_components[&self.loop_structure.edges(face_id).next().unwrap()];
            let component = if segments.all(|segment| segment_to_components[&segment].contains(&component1)) { component1 } else { component2 };

            component_to_region.insert(component, face_id);
            self.loop_regions.insert(face_id, LoopRegion { verts: component_to_verts.remove(&component).unwrap_or_default(), points: component_to_points.remove(&component).unwrap_or_default() });
        }

        Ok(cell_components.iter().map(|component| component_to_region.get(component).copied()).collect())
    }

    fn assign_level_graphs(&mut self) {
        self.level_graphs.zones = SlotMap::with_key();
        for direction in DIRECTIONS {
            // Zones: components of regions connected across segments of other directions.
            let structure = &self.loop_structure;
            let neighbors = |&region: &LoopRegionID| {
                structure
                    .neighbors(region)
                    .filter(|&neighbor| {
                        let segment = structure.edge_between_faces(region, neighbor).unwrap().0;
                        self.segment_to_direction(segment) != direction
                    })
                    .collect_vec()
            };
            let mut zoned = HashSet::default();
            let mut zones = vec![];
            for region in structure.face_ids() {
                if !zoned.contains(&region) {
                    let zone: HashSet<_> = pathfinding::prelude::bfs_reach(region, neighbors).collect();
                    zoned.extend(zone.iter().copied());
                    zones.push(zone);
                }
            }
            for regions in zones {
                self.level_graphs.zones.insert(Zone { direction, regions });
            }
        }
        self.build_level_graphs();
    }

    /// The level graphs (and zones per region) of the zones. The graphs are not saved: rebuild them after loading.
    pub fn build_level_graphs(&mut self) {
        for direction in DIRECTIONS {
            let zone_ids = self.level_graphs.zones.iter().filter(|(_, zone)| zone.direction == direction).map(|(zone_id, _)| zone_id).collect_vec();
            self.level_graphs.region_to_zones[direction as usize] = zone_ids.iter().flat_map(|&zone| self.level_graphs.zones[zone].regions.iter().map(move |&region| (region, zone))).collect();

            // Positive boundary segments of this direction lead to the adjacent zones.
            let mut edges: Vec<(ZoneID, ZoneID, Vec<LoopID>)> = vec![];
            let mut edge_index = HashMap::default();
            for &zone in &zone_ids {
                for &region in &self.level_graphs.zones[zone].regions {
                    for segment in self.loop_structure.edges(region) {
                        if self.segment_to_direction(segment) != direction || self.segment_to_orientation(segment) != Sign::Positive {
                            continue;
                        }
                        let twin_region = self.loop_structure.face(self.loop_structure.twin(segment));
                        let adjacent = self.region_to_zone(twin_region, direction);
                        let index = *edge_index.entry((zone, adjacent)).or_insert_with(|| {
                            edges.push((zone, adjacent, vec![]));
                            edges.len() - 1
                        });
                        edges[index].2.push(self.segment_to_loop(segment));
                    }
                }
            }
            self.level_graphs.graphs[direction as usize] = digraph_map(&zone_ids, &edges);
        }
    }

    fn assign_levels(&mut self) {
        for direction in DIRECTIONS {
            let levels = zone_levels(&self.level_graphs.graphs[direction as usize]);
            let mut zones = vec![HashSet::default(); levels.values().max().map_or(0, |&l| l + 1)];
            for (zone_id, level) in levels {
                zones[level].insert(zone_id);
            }
            self.level_graphs.levels[direction as usize] = zones;
        }
    }

    /// Whether removing the loop keeps a valid polycube loop structure, checked locally on the merged regions (see
    /// `Merged::new`) and one level graph ([Snoep et al. 2025](https://doi.org/10.1137/1.9781611978575.7), Section
    /// 4.2), without a rebuild.
    pub fn check_removal(&self, loop_id: LoopID) -> Result<(), PropertyViolationError> {
        if !self.loop_segments.values().any(|segment| segment.loop_id == loop_id) {
            return Err(PropertyViolationError::UnknownError);
        }
        // Condition 4, and conditions 2 and 3 on the merged regions; every other loop keeps at least 4 intersections.
        let direction = self.loops_ref[loop_id].direction;
        let merged = Merged::new(self, &[loop_id], direction).ok_or(PropertyViolationError::RegionNotDisk)?;
        if merged.kept.values().any(|&count| count < 4) {
            return Err(PropertyViolationError::LoopHasTooFewIntersections);
        }
        if let Some(region) = (0..merged.regions.len()).find(|&r| merged.broken[r]) {
            return Err(if merged.regions[region].len() < 3 { PropertyViolationError::FaceWithDegreeLessThanThree } else { PropertyViolationError::InvalidFaceBoundary });
        }

        // Condition 5. Only the zones of the axis of the loop change: the zones on both sides of the loop merge, i.e.,
        // the edge(s) of the loop in the level graph are contracted. This creates a cycle if and only if there is
        // another path between the two zones (the graph is acyclic, so only from the negative to the positive side).
        let graph = &self.level_graphs.graphs[direction as usize];
        let Some((from, to, _)) = graph.all_edges().find(|(_, _, loops)| loops.contains(&loop_id)) else {
            return Err(PropertyViolationError::UnknownError);
        };
        let mut stack = vec![from];
        let mut reached = HashSet::from_iter([from]);
        while let Some(zone) = stack.pop() {
            for (_, next, loops) in graph.edges(zone) {
                if loops.iter().all(|&l| l == loop_id) {
                    continue;
                }
                if next == to {
                    return Err(PropertyViolationError::CyclicDependency);
                }
                if reached.insert(next) {
                    stack.push(next);
                }
            }
        }

        Ok(())
    }

    /// The loop region containing the point at parameter `t` (from root to tip) along the half-edge, on the side of
    /// its face. The point must not lie on a loop.
    #[must_use]
    pub(crate) fn region_on_edge(&self, edge: EdgeID, t: f64) -> Option<LoopRegionID> {
        let locator = self.locator.as_ref()?;
        let cell = locator.cells.locate_on_edge(edge, t)?;
        locator.cell_regions.get(cell).copied().flatten()
    }

    /// The input mesh refined along the loops, as the exact intrinsic triangulation the loops were inserted into (see
    /// `IntrinsicRefinement`).
    #[must_use]
    pub fn intrinsic_refinement(&self) -> IntrinsicRefinement {
        let locator = self.locator.as_ref().expect("a dual structure has its loop regions");
        let cells = &locator.cells;
        let triangulation = cells.triangulation().clone();
        let face_region = (0..triangulation.halfedges()).map(|h| locator.cell_regions.get(h).copied().flatten()).collect_vec();
        let (face_input, mut on_loop) = cells.faces_and_loops();
        // (A vertex between two regions is on a loop: otherwise a path steps through it into a third region.)
        for v in 0..triangulation.vertices() {
            let mut regions = triangulation.around(v).into_iter().map(|h| face_region[h]);
            if let Some(first) = regions.next()
                && regions.any(|region| region != first)
            {
                on_loop[v] = true;
            }
        }
        IntrinsicRefinement { triangulation, face_region, face_input, on_loop }
    }

    /// What failed on this loop structure (in any clone of it).
    pub fn tabu(&self) -> &TabuList {
        &self.tabu
    }

    /// The merged regions for a new loop of `axis` after removing `removed` (see `Merged::new`), built when first asked
    /// for and shared by all clones of the dual structure.
    pub(crate) fn merged(&self, removed: &[LoopID], axis: Direction) -> Option<Arc<Merged>> {
        let mut key = (axis, removed.to_vec());
        key.1.sort();
        let mut cache = self.new_loops.0.lock().unwrap();
        cache.0.entry(key).or_insert_with(|| Merged::new(self, removed, axis).map(Arc::new)).clone()
    }

    /// The fixing cycles of `merged` through its region `start` (see `Merged::fixing_tree`), built when first asked
    /// for and shared by all clones of the dual structure.
    pub(crate) fn fixing_tree(&self, merged: &Merged, start: usize) -> Arc<FixingTree> {
        let mut removed = merged.removed.clone();
        removed.sort();
        let key = ((merged.axis, removed), start);
        if let Some(tree) = self.new_loops.0.lock().unwrap().1.get(&key) {
            return tree.clone();
        }
        let tree = Arc::new(merged.fixing_tree(self, start));
        self.new_loops.0.lock().unwrap().1.insert(key, tree.clone());
        tree
    }

    /// All loops that can be removed (see `check_removal`).
    #[must_use]
    pub fn removable_loops(&self) -> Vec<LoopID> {
        self.loops_ref.keys().filter(|&loop_id| self.check_removal(loop_id).is_ok()).collect()
    }

    fn verify_properties(&self) -> Result<(), PropertyViolationError> {
        // Definition 3.2 of [Snoep et al. 2025](https://doi.org/10.1137/1.9781611978575.7). L is a polycube loop
        // structure if:
        // 1. No three loops intersect at a single point.
        // 2. Each loop region is bounded by at least three loop segments.
        // 3. Within each loop region boundary, no two loop segments have the same axis label and side label.
        // 4. Each loop region has the topology of a disk.
        // 5. The level graphs are acyclic.

        // 1. holds by construction of the loop structure.

        for face_id in self.loop_structure.face_ids() {
            // Verify 2.
            if self.loop_structure.edges(face_id).count() < 3 {
                return Err(PropertyViolationError::FaceWithDegreeLessThanThree);
            }

            // Verify 3.
            let mut seen = HashSet::default();
            if self.loop_structure.edges(face_id).any(|segment| !seen.insert((self.segment_to_direction(segment), self.segment_to_orientation(segment)))) {
                return Err(PropertyViolationError::InvalidFaceBoundary);
            }
        }

        // Verify 4.
        // The loops form a graph embedded on the surface (intersections and segments) that cuts the surface into the
        // loop regions. By additivity of the Euler characteristic, chi(M) = V - E + sum of chi(R) over all regions R.
        // Every region (a connected surface with at least one boundary curve) has chi(R) <= 1, with equality if and
        // only if it is a disk. So all regions are disks if and only if V - E + F = chi(M). Every loop is part of the
        // graph, as loops with too few intersections were already rejected.
        if euler_characteristic(&self.loop_structure) != euler_characteristic(&self.mesh_ref) {
            return Err(PropertyViolationError::RegionNotDisk);
        }

        // Verify 5.
        for graph in &self.level_graphs.graphs {
            if petgraph::algo::toposort(graph, None).is_err() {
                return Err(PropertyViolationError::CyclicDependency);
            }
        }

        Ok(())
    }
}

/// The level of every zone of a (connected, acyclic) level graph: every edge goes up at least one level, and the
/// lowest level is 0. From the first zone, each leveled zone pushes the zones after it up and the zones before it down,
/// swept in topological order and back until no level changes. Pushes up travel only forward along the edges and
/// pushes down only backward, so neither restarts the other and the sweeps end, with every zone leveled.
fn zone_levels(graph: &DiGraphMap<ZoneID, Vec<LoopID>>) -> HashMap<ZoneID, usize> {
    let order = petgraph::algo::toposort(graph, None).expect("a level graph is acyclic");
    let mut levels = HashMap::default();
    if let Some(&first) = order.first() {
        levels.insert(first, 0i64);
    }
    let mut changed = true;
    while changed {
        changed = false;
        for &node in order.iter().chain(order.iter().rev()) {
            let Some(&level) = levels.get(&node) else {
                continue;
            };
            // (Acyclic: no two zones are joined both ways.)
            let above = graph.neighbors_directed(node, Outgoing).map(|n| (n, level + 1, i64::max as fn(i64, i64) -> i64));
            let below = graph.neighbors_directed(node, Incoming).map(|n| (n, level - 1, i64::min as fn(i64, i64) -> i64));
            for (neighbor, wanted, keep) in above.chain(below).collect::<Vec<_>>() {
                let new = levels.get(&neighbor).map_or(wanted, |&old| keep(old, wanted));
                changed |= levels.insert(neighbor, new) != Some(new);
            }
        }
    }
    let minimum = levels.values().copied().min().unwrap_or(0);
    levels.into_iter().map(|(zone, level)| (zone, (level - minimum) as usize)).collect()
}

#[cfg(test)]
mod tests;
