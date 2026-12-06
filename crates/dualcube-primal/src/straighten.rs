//! Straightening of layout paths by intrinsic edge flips
//! ([Sharp and Crane 2020](https://doi.org/10.1145/3414685.3417839), in the `intrinsic` crate) on the network of layout
//! paths. Paths never cross or touch, so the patches keep their topology, while their boundaries become locally
//! geodesic.
//!
//! The paths are chains of edges of the intrinsic triangulation of the layout (`Exact`). Flips track exactly which
//! input edges every edge crosses, so the straightened paths are traced over the input mesh (`PathsOnInput`) and
//! inserted into a new intrinsic triangulation of it as curves (`Layout::set_paths_on_input`, as the loops are): the
//! layout's new surface. Layouts are stored the same way, as their paths on the input mesh.

use crate::layout::{Layout, LayoutError, follows_ridge};
use crate::surface::Surface;
use dualcube_dual::intrinsic_loops::input_mesh;
use dualcube_dual::prelude::*;
use mehsh::intrinsic::{Curves, InputMesh, Intrinsic, Location, Network, trace_paths};
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use std::time::Instant;

// A straightening failed: an invariant was broken (the traced paths always cut the base mesh).
pub(crate) struct Failure;

fn failure(reason: &str) -> Failure {
    warn!("straighten_paths: {reason}");
    Failure
}

// Paths that could not be inserted (see `Layout::insert_paths`): those at fault (by their index, as far as known), and why.
struct Rejected {
    paths: HashSet<usize>,
    reason: String,
}

/// Statistics of a path straightening.
#[derive(Clone, Copy, Debug, Default)]
pub struct StraightenReport {
    pub length_before: f64,
    pub length_after: f64,
}

/// The paths of a straightened layout as chains of edges of an intrinsic triangulation of the base mesh (see the
/// module docs). Valid while the paths of the layout are the ones it produced (`fingerprint`).
#[derive(Clone)]
pub struct Exact {
    pub(crate) intrinsic: Arc<InputMesh<INPUT>>,
    pub(crate) triangulation: Intrinsic,
    // The halfedges of the path of every polycube edge (in the order of `Layout::polycube_edges`, from its root).
    pub(crate) paths: Vec<Vec<usize>>,
    // The vertex of every corner.
    pub(crate) corners: HashMap<VertKey<POLYCUBE>, usize>,
}

impl std::fmt::Debug for Exact {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Exact").field("paths", &self.paths.len()).finish_non_exhaustive()
    }
}

impl Layout {
    /// Straighten all paths to locally shortest ones (keeping the patch topology), on a new surface with the paths as
    /// its edges. The layout is unchanged on failure.
    pub fn straighten_paths(&mut self) -> Result<StraightenReport, LayoutError> {
        let timer = Instant::now();
        let backup = self.clone();
        let result = self.straighten_paths_inner().map_err(|Failure| LayoutError::InvalidPath);
        if result.is_err() {
            *self = backup;
        }
        debug!("straighten: result={result:?} elapsed={:.2?}", timer.elapsed());
        result
    }

    // See `straighten_paths`. Straightened paths can come too close to be inserted faithfully (FlipOut keeps them
    // apart, but their crossings of the input edges are rounded to floats: very close paths then touch, cross or
    // overlap on the new surface). Those paths are kept as they are (pinned) and the others straightened again, until
    // all are inserted faithfully.
    fn straighten_paths_inner(&mut self) -> Result<StraightenReport, Failure> {
        let polycube_edges = self.polycube_edges();
        let exact = self.current_exact(&polycube_edges)?;
        let length_before = exact.paths.iter().flatten().map(|&h| exact.triangulation.length(h)).sum();
        // The corners and the edges where the paths meet are pinned. (Typically, the number of flips grows like m^1.5
        // for paths of m edges (Sharp and Crane), so this is generous.)
        let ridges = self.pinned_edges(&exact, &polycube_edges);
        let budget = 1_000_000.max(200 * exact.paths.iter().map(Vec::len).sum::<usize>());
        let mut kept: HashSet<usize> = HashSet::default();
        loop {
            let mut pinned = ridges.clone();
            pinned.extend(kept.iter().flat_map(|&p| exact.paths[p].iter().map(|&h| exact.triangulation.edge(h))));
            let mut network = Network::new(exact.triangulation.clone(), exact.paths.clone(), pinned);
            network.straighten(100, budget);
            let length_after = network.length();
            let input = &exact.intrinsic.triangulation;
            let t = network.triangulation();
            // (Together: their crossings of every input edge in their exact order, see `trace_paths`.)
            let traced = trace_paths(input, t, network.paths()).ok_or_else(|| failure("a path cannot be traced over the input mesh"))?;
            let paths = polycube_edges.iter().copied().zip(traced).collect_vec();
            let corners = exact.corners.iter().map(|(&corner, &v)| (corner, t.location(v))).collect();
            let rejected = match self.insert_paths(&PathsOnInput { corners, paths }, true) {
                Ok(()) => {
                    if kept.len() == exact.paths.len() {
                        info!("straighten_paths: no path straightened (straightened, every path would touch, cross or overlap another)");
                    } else if !kept.is_empty() {
                        info!("straighten_paths: {} of {} paths kept as they were (straightened, they would touch, cross or overlap another)", kept.len(), exact.paths.len());
                    }
                    return Ok(StraightenReport { length_before, length_after });
                }
                Err(rejected) => rejected,
            };
            // If no path at fault is known that is not kept yet: the paths at the corners of those at fault, else all.
            let mut at_fault = rejected.paths.difference(&kept).copied().collect_vec();
            if at_fault.is_empty() {
                let polycube = &self.polycube_ref.structure;
                let ends = |p: usize| [polycube.root(polycube_edges[p]), polycube.toor(polycube_edges[p])];
                let corners: HashSet<VertKey<POLYCUBE>> = rejected.paths.iter().flat_map(|&p| ends(p)).collect();
                at_fault = (0..polycube_edges.len()).filter(|p| !kept.contains(p) && ends(*p).iter().any(|c| corners.contains(c))).collect();
            }
            if at_fault.is_empty() {
                at_fault = (0..polycube_edges.len()).filter(|p| !kept.contains(p)).collect();
            }
            if at_fault.is_empty() {
                return Err(failure(&rejected.reason));
            }
            debug!("straighten_paths: {} more paths kept as they were ({})", at_fault.len(), rejected.reason);
            kept.extend(at_fault);
        }
    }

    // The exact state of the layout: the triangulation of its surface, with the paths and corners on it, over the input
    // mesh.
    pub(crate) fn current_exact(&self, polycube_edges: &[EdgeKey<POLYCUBE>]) -> Result<Exact, Failure> {
        let surface = &self.granulated_mesh;
        let t = surface.triangulation();
        let paths = polycube_edges
            .iter()
            .map(|e| {
                let path = self.edge_to_path.get(e).filter(|path| path.len() >= 2)?;
                path.windows(2).map(|w| t.halfedge(w[0].index(), w[1].index())).collect::<Option<Vec<_>>>()
            })
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| failure("a path does not follow edges of the surface"))?;
        let corners = self.vert_to_corner.iter().map(|(&corner, vert)| (corner, vert.index())).collect();
        Ok(Exact { intrinsic: surface.input().clone(), triangulation: t.clone(), paths, corners })
    }

    // The path edges that stay: those along a ridge like their polycube edge (see
    // `follows_ridge`; edges along a base edge only).
    fn pinned_edges(&self, exact: &Exact, polycube_edges: &[EdgeKey<POLYCUBE>]) -> HashSet<usize> {
        let (t, base) = (&exact.triangulation, &self.dual_ref.mesh_ref);
        let polycube = &self.polycube_ref.structure;
        let mut pinned = HashSet::default();
        for (p, path) in exact.paths.iter().enumerate() {
            let edge = polycube_edges[p];
            let left = polycube.normal(polycube.face(edge)).normalize();
            let right = polycube.normal(polycube.face(polycube.twin(edge))).normalize();
            for &h in path {
                // (Along a base edge, or a part of it: the base edge decides.)
                if let Some((a, b)) = exact.intrinsic.edge_along(t, h)
                    && let Some((e, twin)) = base.edge_between_verts(a, b)
                    && follows_ridge(base.normal(base.face(e)), base.normal(base.face(twin)), left, right)
                {
                    pinned.insert(t.edge(h));
                }
            }
        }
        pinned
    }

    /// This layout without the vertices of its surface that were added by splits (for paths placed before, see
    /// `IntrinsicSurface::remove_vertices`) and that its corners do not use: off the paths, and on them inside input
    /// faces, where a path then runs straight from the vertex before to the one after (where the triangles beside stay
    /// proper). So mutations do not refine the surface, nor the paths, ever further. With its patches assigned again;
    /// the layout is invalid on failure.
    pub fn compact(&mut self) -> Result<(), LayoutError> {
        let corners: HashSet<VertID> = self.vert_to_corner.right_values().copied().collect();
        let on_path = self.on_paths();
        let new = self.granulated_mesh.remove_vertices(|v| !corners.contains(&v), |edge| on_path.contains(&edge.index()));
        for path in self.edge_to_path.values_mut() {
            *path = path.iter().filter_map(|v| new[v.index()]).collect();
        }
        let renumber = |v: VertID| new[v.index()].expect("a corner is kept");
        self.vert_to_corner = self.vert_to_corner.iter().map(|(&corner, &v)| (corner, renumber(v))).collect();
        // (The faces are numbered anew: not tracked by loop region.)
        self.regions = None;
        self.assign_all_patches()
    }

    /// The paths and corners as points of the input mesh (see `PathsOnInput`).
    #[must_use]
    pub fn paths_on_input(&self) -> PathsOnInput {
        let t = self.granulated_mesh.triangulation();
        let at = |v: &VertID| t.location(v.index());
        let corners = self.vert_to_corner.iter().map(|(&corner, v)| (corner, at(v))).collect();
        let paths = self.polycube_edges().into_iter().filter_map(|edge| Some((edge, self.edge_to_path.get(&edge)?.iter().map(at).collect()))).collect();
        PathsOnInput { corners, paths }
    }

    /// The layout with the given paths and corners: on a new surface (the input mesh with the paths inserted, see
    /// `Curves::insert_polylines`), with its patches. The layout is invalid on failure.
    pub fn set_paths_on_input(&mut self, stored: &PathsOnInput) -> Result<(), LayoutError> {
        self.set_paths_on_input_inner(stored).map_err(|Failure| LayoutError::InvalidPath)
    }

    fn set_paths_on_input_inner(&mut self, stored: &PathsOnInput) -> Result<(), Failure> {
        // (As stored first, so that a saved layout loads with the paths it was saved with.)
        self.insert_paths(stored, false).map_err(|rejected| failure(&rejected.reason))
    }

    // The layout with the given paths and corners (see `set_paths_on_input`), tried in two ways: as they are, and
    // straight across the input faces (see `to_insert`); `straight_first`: in that order the other way round. Rounded
    // (fresh from straightening), the points of a path inside a face can zigzag, so that straight across goes first
    // there; but some paths go round a corner of another path inside a face, and only insert as they are. If neither
    // inserts, or the patches are invalid: the paths at fault of the first try, as far as known (the path that cannot
    // be inserted, and the paths that meet another away from the corners they share).
    fn insert_paths(&mut self, stored: &PathsOnInput, straight_first: bool) -> Result<(), Rejected> {
        let backup = self.clone();
        let rejected = match self.insert_paths_as(stored, straight_first) {
            Ok(()) => return Ok(()),
            Err(rejected) => rejected,
        };
        *self = backup;
        self.insert_paths_as(stored, !straight_first).map_err(|_| rejected)
    }

    // See `insert_paths`; `straight`: straight across the input faces (see `to_insert`).
    fn insert_paths_as(&mut self, stored: &PathsOnInput, straight: bool) -> Result<(), Rejected> {
        let input = input_mesh(&self.dual_ref.mesh_ref);
        let mut curves = Curves::new(input.clone());
        let polylines = stored.paths.iter().map(|(_, points)| if straight { to_insert(points) } else { without_retraces(points) }).collect_vec();
        let inserted = curves.insert_polylines(&polylines);
        let ends = |c: usize| [curves.chain(c).first().copied(), curves.chain(c).last().copied()];
        let mut at_fault: HashSet<usize> = curves.intersections.iter().filter(|&&(a, b, v)| !(ends(a).contains(&Some(v)) && ends(b).contains(&Some(v)))).flat_map(|&(a, b, _)| [a, b]).collect();
        let Some(chains) = inserted else {
            // (Also the path being inserted.)
            at_fault.insert(curves.curves() - 1);
            return Err(Rejected { paths: at_fault, reason: curves.failure.unwrap_or("a path cannot be inserted").to_owned() });
        };
        let key = |v: usize| VertID::new(v as u32);
        let mut corners = BiHashMap::default();
        for &(corner, location) in &stored.corners {
            let v = curves.vertex_of(location).ok_or_else(|| Rejected { paths: HashSet::default(), reason: "a corner cannot be found".to_owned() })?;
            corners.insert(corner, key(v));
        }
        let face_input = (0..curves.t.halfedges()).map(|h| curves.face(h)).collect_vec();
        self.granulated_mesh = Surface::new(input, curves.t.clone(), &face_input);
        // The faces of the new surface are not tracked (by loop region); later path computations are unrestricted.
        self.regions = None;
        self.edge_to_path = HashMap::default();
        let polycube = &self.polycube_ref.structure;
        for ((edge, _), &chain) in stored.paths.iter().zip(&chains) {
            let path = curves.chain(chain).iter().map(|&v| key(v)).collect_vec();
            self.edge_to_path.insert(polycube.twin(*edge), path.iter().rev().copied().collect_vec());
            self.edge_to_path.insert(*edge, path);
        }
        self.vert_to_corner = corners;
        let result = self.assign_all_patches();
        result.map_err(|err| Rejected { paths: at_fault, reason: format!("the patches of the new surface are invalid ({err:?})") })
    }
}

// The points of a path to insert: without its retraces (see `without_retraces`), and straight across every input face
// (its points inside a face dropped, but for its ends and where it leaves a face by the edge it entered it by). The
// same path up to moving it inside the faces; its points inside a face, rounded, can zigzag, so that it would cross
// itself or a path beside it.
fn to_insert(points: &[Location]) -> Vec<Location> {
    let points = without_retraces(points);
    let n = points.len();
    let mut kept: Vec<Location> = Vec::with_capacity(n);
    for (i, &point) in points.iter().enumerate() {
        if i > 0 && i + 1 < n && matches!(point, Location::Face(..)) {
            let next = points[i + 1..].iter().find(|p| !matches!(p, Location::Face(..)) ).copied();
            let u_turn = matches!((kept.last(), next), (Some(&Location::Edge(e, _)), Some(Location::Edge(f, _))) if e == f);
            if !u_turn && next.is_some() {
                continue;
            }
        }
        kept.push(point);
    }
    without_retraces(&kept)
}

// The points of a path without its retraces: points equal to the one before, and the two points of every step back to
// the point before (distinct vertices of a surface can be rounded to the same point, see `PathsOnInput`; inserted, the
// path would retrace itself).
fn without_retraces(points: &[Location]) -> Vec<Location> {
    let mut kept: Vec<Location> = Vec::with_capacity(points.len());
    for &point in points {
        if kept.last() == Some(&point) {
            continue;
        }
        if kept.len() >= 2 && kept[kept.len() - 2] == point {
            kept.pop();
            continue;
        }
        kept.push(point);
    }
    kept
}

/// The paths and corners of a layout as points of the input mesh: every path (of one orientation of every polycube
/// edge) as its vertices and its crossings of input edges, in order; consecutive points lie in a common input face. The
/// form in which layouts are straightened and stored (see `Layout::set_paths_on_input`).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct PathsOnInput {
    pub corners: Vec<(VertKey<POLYCUBE>, Location)>,
    pub paths: Vec<(EdgeKey<POLYCUBE>, Vec<Location>)>,
}
