//! The layout on the input surface for relayout, and back. The layout's paths are taken exactly as they lie on the input
//! mesh (`Layout::paths_on_input`: vertices, crossings of input edges, and points inside input faces), one to one as
//! points of a relayout mesh numbered like the input triangulation; the layout optimized by relayout (distortion, the
//! polycube labels and the creases) comes back the same way (`Layout::set_paths_on_input`).

use dualcube_dual::prelude::*;
use dualcube_primal::prelude::*;
use mehsh::intrinsic::{Intrinsic, Location};
use relayout::Triangles;
use std::sync::Arc;

/// The input mesh as a relayout mesh, numbered like its input triangulation: vertex `v` is input vertex `v`, and face
/// `f` the face of halfedge `reps[f]`, its corners the roots of that halfedge, the next and the previous one.
pub struct InputFaces {
    pub mesh: relayout::Mesh,
    reps: Vec<usize>,
    face_of: Vec<usize>,
    edge_of: HashMap<[usize; 2], relayout::mesh::Edge>,
}

impl InputFaces {
    fn new(t: &Intrinsic, positions: &[[f64; 3]]) -> Result<Self, String> {
        let mut face_of = vec![usize::MAX; t.halfedges()];
        let (mut reps, mut faces) = (vec![], vec![]);
        for h in 0..t.halfedges() {
            if face_of[h] != usize::MAX {
                continue;
            }
            let face = t.face(h);
            for &g in &face {
                face_of[g] = reps.len();
            }
            reps.push(h);
            faces.push(face.map(|g| t.root(g)));
        }
        let positions: Vec<relayout::V3> = positions.iter().map(|p| relayout::V3::new(p[0], p[1], p[2])).collect();
        let mesh = relayout::mesh::new(&positions, &faces)?;
        let edge_of = mesh
            .edge_list()
            .into_iter()
            .map(|e| {
                let [a, b] = mesh.ends(e).map(|v| v.index());
                ([a.min(b), a.max(b)], e)
            })
            .collect();
        Ok(Self { mesh, reps, face_of, edge_of })
    }

    /// A point of the input triangulation as a point of the relayout mesh (whose vertex `v` and face `f` have the
    /// keys with indices `v` and `f`).
    fn point(&self, t: &Intrinsic, location: Location) -> Result<relayout::Point, String> {
        Ok(match location {
            Location::Vertex(v) => relayout::Point::Vertex(relayout::mesh::Vert::new(v as u32)),
            Location::Edge(h, s) => {
                let (a, b) = (t.root(h), t.tip(h));
                let e = *self.edge_of.get(&[a.min(b), a.max(b)]).ok_or("an input edge is missing")?;
                relayout::Point::Edge(e, if self.mesh.root(e).index() == a { s } else { 1. - s })
            }
            Location::Face(h, weights) => {
                let f = relayout::mesh::Face::new(self.face_of[h] as u32);
                let corners = self.mesh.corners(f);
                let mut bary = [0.; 3];
                for (k, g) in t.face(h).into_iter().enumerate() {
                    let i = corners.iter().position(|&c| c.index() == t.root(g)).ok_or("an input face is missing")?;
                    bary[i] = weights[k];
                }
                relayout::Point::Face(f, bary)
            }
        })
    }

    /// A point of the relayout mesh as a point of the input triangulation.
    fn location(&self, t: &Intrinsic, point: relayout::Point) -> Result<Location, String> {
        Ok(match point {
            relayout::Point::Vertex(v) => Location::Vertex(v.index()),
            relayout::Point::Edge(e, s) => {
                let [a, b] = self.mesh.ends(e).map(|v| v.index());
                let h = t.halfedge(a, b).ok_or("an input edge is missing")?;
                // (By its smallest halfedge.)
                let h = h.min(t.twin(h));
                Location::Edge(h, if t.root(h) == a { s } else { 1. - s })
            }
            relayout::Point::Face(f, bary) => {
                let h = self.reps[f.index()];
                let corners = self.mesh.corners(f);
                let mut weights = [0.; 3];
                for (k, g) in t.face(h).into_iter().enumerate() {
                    let i = corners.iter().position(|&c| c.index() == t.root(g)).ok_or("an input face is missing")?;
                    weights[k] = bary[i];
                }
                Location::Face(h, weights)
            }
        })
    }
}

/// The layout as a relayout layout on the input mesh: per patch its polycube face (its sides are the edges of the face,
/// in order), per corner and per arc its polycube vertex and edge.
pub struct SurfaceLayout {
    pub(crate) inputs: InputFaces,
    pub layout: relayout::Layout,
    pub faces: Vec<FaceKey<POLYCUBE>>,
    corners: Vec<VertKey<POLYCUBE>>,
    arcs: Vec<EdgeKey<POLYCUBE>>,
}

/// The layout exactly on the input surface (the faces of `polycube` must be counterclockwise seen from outside).
pub fn surface_layout(layout: &Layout, polycube: &Mesh<POLYCUBE>) -> Result<SurfaceLayout, String> {
    let input = layout.granulated_mesh.input();
    let t = &input.triangulation;
    let inputs = InputFaces::new(t, &input.positions)?;
    let stored = layout.paths_on_input();
    let corner_index: HashMap<VertKey<POLYCUBE>, usize> = stored.corners.iter().enumerate().map(|(i, &(v, _))| (v, i)).collect();
    let corners = stored.corners.iter().map(|&(_, location)| inputs.point(t, location)).collect::<Result<Vec<_>, _>>()?;
    let mut arcs = vec![];
    let mut side_of: HashMap<EdgeKey<POLYCUBE>, relayout::layout::Side> = HashMap::default();
    for (a, (edge, path)) in stored.paths.iter().enumerate() {
        let ends = [polycube.root(*edge), polycube.toor(*edge)].map(|v| corner_index.get(&v).copied());
        let [Some(start), Some(end)] = ends else {
            return Err("a path does not end at corners".into());
        };
        let points = path.iter().map(|&location| inputs.point(t, location)).collect::<Result<Vec<_>, _>>()?;
        arcs.push(relayout::layout::Arc { ends: [start, end], points: without_spikes(&inputs.mesh, points) });
        side_of.insert(*edge, relayout::layout::Side { arc: a, forward: true });
        side_of.insert(polycube.twin(*edge), relayout::layout::Side { arc: a, forward: false });
    }
    let faces = polycube.face_ids();
    let patches = faces
        .iter()
        .map(|&face| {
            let sides = polycube.edges(face).map(|edge| side_of.get(&edge).copied()).collect::<Option<Vec<_>>>().ok_or("an edge of the polycube has no path")?;
            <[relayout::layout::Side; 4]>::try_from(sides).map_err(|_| "a face of the polycube is not a quadrilateral".to_owned())
        })
        .collect::<Result<Vec<_>, String>>()?;
    let surface = relayout::Layout { corners, arcs, patches };
    // (The patches of relayout lie to the left of their sides.)
    let reversed = faces
        .iter()
        .enumerate()
        .filter(|&(p, &face)| {
            let at = |c: usize| surface.corners[c].position(&inputs.mesh);
            let ring: Vec<relayout::V3> = surface.patches[p].iter().map(|side| at(side.start(&surface))).collect();
            let newell = (0..4).fold(relayout::V3::zeros(), |n, k| n + ring[k].cross(&ring[(k + 1) % 4]));
            let normal = polycube.normal(face);
            newell.dot(&relayout::V3::new(normal.x, normal.y, normal.z)) < 0.
        })
        .count();
    if 2 * reversed > faces.len() {
        return Err("the faces of the polycube are clockwise".into());
    }
    Ok(SurfaceLayout { inputs, layout: surface, faces, corners: stored.corners.iter().map(|&(v, _)| v).collect(), arcs: stored.paths.iter().map(|&(edge, _)| edge).collect() })
}

/// An arc without repeated points and spikes (where it goes out and comes back to a point), as the intrinsic paths
/// have at coincident intrinsic vertices: points within a millionth of the mean edge length are the same. Only where
/// the arc still runs through faces.
fn without_spikes(mesh: &relayout::Mesh, points: Vec<relayout::Point>) -> Vec<relayout::Point> {
    let eps = 1e-6 * mesh.mean_edge_length();
    let at = |p: &relayout::Point| p.position(mesh);
    let mut kept: Vec<relayout::Point> = vec![];
    for (k, &p) in points.iter().enumerate() {
        let last = k + 1 == points.len();
        let q = at(&p);
        // (Back at a point kept before: the loop since is removed; the ends stay.)
        if let Some(i) = kept.iter().rposition(|x| (at(x) - q).norm() <= eps) {
            kept.truncate(i + 1);
            if last {
                kept.pop();
                kept.push(p);
            }
            continue;
        }
        kept.push(p);
    }
    let joined = kept.windows(2).all(|w| {
        let f = w[0].faces(mesh);
        w[1].faces(mesh).iter().any(|g| f.contains(g))
    });
    if joined && kept.len() >= 2 { kept } else { points }
}

/// The weight of the polycube labels in relayout's energy for the layout, where its optimum must keep DualCube's fidelity
/// (large enough that the optimum keeps about the score of hill climbing; at much smaller weights, such as 8, it drops).
pub const LAYOUT_LABEL_WEIGHT: f64 = 128.;

impl SurfaceLayout {
    /// Optimize the embedding by relayout: distortion, the directions of the polycube faces (`polycube`) as labels
    /// (with `label_weight`), and the creases of the surface.
    pub fn relocate(&mut self, polycube: &Mesh<POLYCUBE>, label_weight: f64) -> Result<(), String> {
        let labels = self.faces.iter().map(|&face| polycube.normal(face)).map(|n| relayout::V3::new(n.x, n.y, n.z)).collect();
        let creases = Arc::new(relayout::features::Features::new(&self.inputs.mesh, 60., 0.2));
        let options = relayout::relocate::Options { labels: Some((labels, label_weight)), features: Some((creases, 1.)), verbose: false, ..Default::default() };
        relayout::relocate::optimize(&self.inputs.mesh, &mut self.layout, &options).map(|_| ())
    }

    /// The layout back as paths and corners on the input (for `Layout::set_paths_on_input` of the layout it was made of).
    pub fn paths_on_input(&self, layout: &Layout) -> Result<PathsOnInput, String> {
        let t = &layout.granulated_mesh.input().triangulation;
        let corners = self.corners.iter().zip(&self.layout.corners).map(|(&v, &point)| Ok((v, self.inputs.location(t, point)?))).collect::<Result<Vec<_>, String>>()?;
        let paths = self.arcs.iter().zip(&self.layout.arcs).map(|(&edge, arc)| Ok((edge, arc.points.iter().map(|&point| self.inputs.location(t, point)).collect::<Result<Vec<_>, String>>()?))).collect::<Result<Vec<_>, String>>()?;
        Ok(PathsOnInput { corners, paths })
    }
}

/// The layout with its embedding optimized by relayout (see `SurfaceLayout::relocate`), on a new surface.
pub fn relocated_layout(layout: &Layout) -> Result<Layout, String> {
    let polycube = &layout.polycube_ref.structure;
    let mut surface = surface_layout(layout, polycube)?;
    surface.relocate(polycube, LAYOUT_LABEL_WEIGHT)?;
    let stored = surface.paths_on_input(layout)?;
    let mut relocated = layout.clone();
    relocated.set_paths_on_input(&stored).map_err(|e| format!("the relocated layout cannot be inserted ({e:?})"))?;
    Ok(relocated)
}
