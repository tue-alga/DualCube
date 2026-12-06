//! The quad mesh of a layout (for the NLR export): a grid on every polycube face, placed on the input surface through the
//! polycube map on the intrinsic triangulation of the layout (`Layout::intrinsic_polycube_map`,
//! `IntrinsicMap::grids_on_surface`). And the layout's embedding optimized by relayout (`surface`, `relocated_layout`).

mod surface;
pub use surface::{SurfaceLayout, relocated_layout, surface_layout};

use dualcube_dual::prelude::*;
use dualcube_primal::prelude::*;
use petgraph::unionfind::UnionFind;

#[derive(Default, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct QUAD;

/// The quad mesh of a layout, on the polycube map and on the input surface, with the grid of every polycube face and
/// the vertices along every polycube edge.
#[derive(Clone, Debug, Default)]
pub struct Quad {
    pub triangle_mesh_polycube: Mesh<INPUT>,
    pub quad_mesh_polycube: Mesh<QUAD>,
    pub quad_mesh: Mesh<QUAD>,
    pub face_to_verts: HashMap<FaceKey<POLYCUBE>, Vec<Vec<VertKey<QUAD>>>>,
    pub edge_to_verts: HashMap<EdgeKey<POLYCUBE>, Vec<VertKey<QUAD>>>,
}

/// The density of a quad mesh.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum QuadDensity {
    /// Quads with edges of about this factor times the mean edge length of the input mesh: the density follows the
    /// resolution of the input mesh (quads much smaller than its triangles add nothing).
    Auto(f64),
    /// This many quads along a polycube edge of average length (and proportionally more or fewer along the others).
    Fixed(usize),
}

/// The default factor of `QuadDensity::Auto`.
pub const DEFAULT_QUAD_FACTOR: f64 = 1.5;

impl Default for QuadDensity {
    fn default() -> Self {
        Self::Auto(DEFAULT_QUAD_FACTOR)
    }
}

// The number of quads along every polycube edge, proportional to the length of its path. Twins and opposite edges of a
// face get the same count (that of their mean length), so the grids of neighboring faces match.
fn edge_resolutions(polycube: &Mesh<POLYCUBE>, layout: &Layout, density: QuadDensity) -> Option<HashMap<EdgeKey<POLYCUBE>, usize>> {
    let edges = polycube.edge_ids();
    let lengths = edges.iter().map(|&edge| layout.path_length(edge)).collect::<Option<Vec<_>>>()?;
    let total = lengths.iter().sum::<f64>();
    if total.is_nan() || total <= 0. {
        return None;
    }
    let input = &layout.dual_ref.mesh_ref;
    let input_edges = input.edge_ids();
    let input_mean = input_edges.iter().map(|&e| input.size(e)).sum::<f64>() / input_edges.len().max(1) as f64;
    let cells = |length: f64| match density {
        QuadDensity::Fixed(omega) => length / (total / edges.len() as f64) * omega.max(1) as f64,
        QuadDensity::Auto(factor) => length / (factor * input_mean).max(f64::MIN_POSITIVE),
    };

    let index = ids::DenseIndex::of(&edges);
    let mut classes = UnionFind::new(edges.len());
    for &edge in &edges {
        classes.union(index[&edge], index[&polycube.twin(edge)]);
    }
    for face in polycube.face_ids() {
        let [e1, e2, e3, e4] = polycube.edges(face).collect_array::<4>()?;
        classes.union(index[&e1], index[&e3]);
        classes.union(index[&e2], index[&e4]);
    }
    let classes = classes.into_labeling();
    let mut sums = vec![(0., 0usize); edges.len()];
    for (&class, length) in classes.iter().zip(lengths) {
        sums[class].0 += length;
        sums[class].1 += 1;
    }
    Some(edges.iter().zip(classes).map(|(&edge, class)| (edge, cells(sums[class].0 / sums[class].1 as f64).round().max(1.) as usize)).collect())
}

/// The quad mesh of a layout: its grids on the polycube, placed on the surface by the polycube map on the intrinsic
/// triangulation of the layout (which also gives the input mesh on the polycube): every grid point is found in the image
/// of an intrinsic triangle of its patch and carried onto the input surface by its barycentric coordinates there (see
/// `IntrinsicMap::grids_on_surface`). `None` if not every grid point is placed.
#[must_use]
pub fn build_quad_from_layout(layout: &Layout, density: QuadDensity) -> Option<Quad> {
    let polycube = layout.resized_polycube();
    let Some(resolution) = edge_resolutions(&polycube, layout, density) else {
        warn!("quad: the polycube is not made of quadrilaterals");
        return None;
    };
    let (grids, map) = pool().join(|| Grids::new(&polycube, &resolution), || layout.intrinsic_polycube_map(&polycube));
    let grids = grids?;
    let face_grids = grids.face_to_verts.iter().map(|(&face, rows)| FaceGrid { face, rows: rows.len(), columns: rows[0].len() }).collect_vec();
    let points = map.as_ref()?.grids_on_surface(&polycube, &face_grids);
    // (The input mesh on the polycube, for its view; empty without the map.)
    let triangle_mesh_polycube = map.as_ref().and_then(|map| layout.mesh_on_polycube(map)).or_else(|| Some(Mesh::default()));
    // (Every grid vertex once, from the first face it is in.)
    let mut on_surface = vec![None; grids.positions.len()];
    for (grid, rows) in face_grids.iter().zip(points?) {
        for (verts, row) in grids.face_to_verts[&grid.face].iter().zip(rows) {
            for (&vert, point) in verts.iter().zip(row) {
                on_surface[vert].get_or_insert(point);
            }
        }
    }
    let triangle_mesh_polycube = triangle_mesh_polycube?;
    let Ok((quad_mesh_polycube, vert_map, _)) = Mesh::<QUAD>::from(&grids.quads, &grids.positions) else {
        warn!("quad: the quad mesh could not be built from its faces");
        return None;
    };
    let key = |v: usize| *vert_map.key(v).unwrap();
    let mut quad_mesh = quad_mesh_polycube.clone();
    for (vert, point) in on_surface.into_iter().enumerate() {
        quad_mesh.set_position(key(vert), point?);
    }
    let face_to_verts = grids.face_to_verts.into_iter().map(|(face, rows)| (face, rows.into_iter().map(|row| row.into_iter().map(key).collect()).collect())).collect();
    let edge_to_verts = grids.edge_verts.into_iter().map(|(edge, verts)| (edge, verts.into_iter().map(key).collect())).collect();
    Some(Quad { triangle_mesh_polycube, quad_mesh_polycube, quad_mesh, face_to_verts, edge_to_verts })
}

// The grids of all polycube faces on the polycube, sharing their vertices (numbered in order of creation) along common
// edges and corners.
#[derive(Default)]
struct Grids {
    positions: Vec<Vector3D>,
    quads: Vec<Vec<usize>>,
    // The vertices of the grid of every face, by row and column.
    face_to_verts: HashMap<FaceKey<POLYCUBE>, Vec<Vec<usize>>>,
    // The vertices at the corners, and along every edge (from root to tip) whose twin has a grid.
    corner_vert: HashMap<VertKey<POLYCUBE>, usize>,
    edge_verts: HashMap<EdgeKey<POLYCUBE>, Vec<usize>>,
}

impl Grids {
    // The grids with `resolution` quads along every edge, face by face (depth first).
    fn new(polycube: &Mesh<POLYCUBE>, resolution: &HashMap<EdgeKey<POLYCUBE>, usize>) -> Option<Self> {
        let mut grids = Self::default();
        let mut queue = vec![polycube.face_ids()[0]];
        while let Some(face) = queue.pop() {
            if grids.face_to_verts.contains_key(&face) {
                continue;
            }
            queue.extend(polycube.neighbors(face).filter(|neighbor| !grids.face_to_verts.contains_key(neighbor)));
            grids.add_face(polycube, face, resolution)?;
        }
        if grids.face_to_verts.len() != polycube.face_ids().len() {
            warn!("quad: not all faces of the polycube are connected");
            return None;
        }
        Some(grids)
    }

    // Add the grid of a face, reusing the vertices of its corners and edges that already have them.
    fn add_face(&mut self, polycube: &Mesh<POLYCUBE>, face: FaceKey<POLYCUBE>, resolution: &HashMap<EdgeKey<POLYCUBE>, usize>) -> Option<()> {
        let edges = polycube.edges(face).collect_array::<4>()?;
        let square = Square::new(polycube, face)?;
        let (n, m) = (resolution[&edges[0]] + 1, resolution[&edges[1]] + 1);
        // The cell (i, j) of the t-th of the `count(k)` vertices along edge k (from corner k to corner k + 1): edge 0
        // is row 0, edge 1 column n - 1, edge 2 row m - 1 (backwards) and edge 3 column 0 (backwards).
        let cell = |k: usize, t: usize| match k {
            0 => (0, t),
            1 => (t, n - 1),
            2 => (m - 1, n - 1 - t),
            _ => (m - 1 - t, 0),
        };
        let count = |k: usize| if k.is_multiple_of(2) { n } else { m };

        let mut verts = vec![vec![None; n]; m];
        for (k, &edge) in edges.iter().enumerate() {
            if let Some(&vert) = self.corner_vert.get(&polycube.root(edge)) {
                let (i, j) = cell(k, 0);
                verts[i][j] = Some(vert);
            }
        }
        for (k, edge) in edges.iter().enumerate() {
            if let Some(edge_verts) = self.edge_verts.get(edge) {
                if edge_verts.len() != count(k) {
                    warn!("quad: the grids of neighboring faces do not match");
                    return None;
                }
                for (t, &vert) in edge_verts.iter().enumerate() {
                    let (i, j) = cell(k, t);
                    verts[i][j] = Some(vert);
                }
            }
        }
        // Quad (i, j), (i, j + 1), (i + 1, j + 1), (i + 1, j); its new vertices, at (j / (n - 1), i / (m - 1)) in the
        // unit square of the face (as `FaceGrid`), are created in this order.
        for i in 0..m - 1 {
            for j in 0..n - 1 {
                let quad = [(i, j), (i, j + 1), (i + 1, j + 1), (i + 1, j)].map(|(a, b)| {
                    *verts[a][b].get_or_insert_with(|| {
                        self.positions.push(square.point([b as f64 / (n - 1) as f64, a as f64 / (m - 1) as f64]));
                        self.positions.len() - 1
                    })
                });
                self.quads.push(quad.to_vec());
            }
        }
        let verts = verts.into_iter().map(|row| row.into_iter().map(Option::unwrap).collect_vec()).collect_vec();
        // The corners, and the edges reversed (for their twins).
        for (k, &edge) in edges.iter().enumerate() {
            let at = |t: usize| verts[cell(k, t).0][cell(k, t).1];
            self.corner_vert.insert(polycube.root(edge), at(0));
            self.edge_verts.insert(polycube.twin(edge), (0..count(k)).rev().map(at).collect());
        }
        self.face_to_verts.insert(face, verts);
        Some(())
    }
}
