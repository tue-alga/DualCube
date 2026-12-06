//! Points of the polycube carried back onto the surface through the polycube map on the intrinsic triangulation
//! (`IntrinsicMap`): a point of a polycube face is found in the image of a triangle of its patch (in the unit square of
//! the face), and its barycentric coordinates there, applied to the intrinsic triangle, give a point of the input
//! surface (see `Intrinsic::locate_on_input`). Also: the surface of the layout as an ordinary mesh on the polycube.

use crate::intrinsic_map::IntrinsicMap;
use crate::layout::Layout;
use dualcube_dual::prelude::*;

// Points this close (in the unit square) to a triangle lie in it.
const IN_TRIANGLE: f64 = 1e-9;

/// The unit square of a polycube face: its first corner and the sides from it (to the second and the last corner).
#[derive(Clone, Copy, Debug)]
pub struct Square {
    origin: Vector3D,
    u: Vector3D,
    w: Vector3D,
}

impl Square {
    /// The unit square of a polycube face (its corners the roots of its edges, in order).
    #[must_use]
    pub fn new(polycube: &Mesh<POLYCUBE>, face: FaceKey<POLYCUBE>) -> Option<Self> {
        let [c0, c1, _, c3] = polycube.edges(face).map(|e| polycube.position(polycube.root(e))).collect_array::<4>()?;
        Some(Self { origin: c0, u: c1 - c0, w: c3 - c0 })
    }

    /// The point of the face at these coordinates in its unit square.
    #[must_use]
    pub fn point(&self, [x, y]: [f64; 2]) -> Vector3D {
        self.origin + self.u * x + self.w * y
    }

    /// The coordinates of a point of the face in its unit square.
    #[must_use]
    pub fn coordinates(&self, p: Vector3D) -> [f64; 2] {
        let p = p - self.origin;
        [p.dot(&self.u) / self.u.norm_squared(), p.dot(&self.w) / self.w.norm_squared()]
    }
}

/// A regular grid on a polycube face: `rows` by `columns` points, point (i, j) at (j / (columns - 1), i / (rows - 1))
/// in the unit square of the face (see `Square`).
#[derive(Clone, Copy, Debug)]
pub struct FaceGrid {
    pub face: FaceKey<POLYCUBE>,
    pub rows: usize,
    pub columns: usize,
}

impl IntrinsicMap {
    /// The points of the given grids on the input surface (per grid, by row and column). A point is found in the
    /// triangles of its patch whose images contain it; on a side or corner of the face, only the vertices on that side
    /// or corner count, so it lies on the path. `None` if a point lies in no triangle of its patch.
    #[must_use]
    pub fn grids_on_surface(&self, polycube: &Mesh<POLYCUBE>, grids: &[FaceGrid]) -> Option<Vec<Vec<Vec<Vector3D>>>> {
        let t = &self.triangulation;
        let index: HashMap<FaceKey<POLYCUBE>, usize> = grids.iter().enumerate().map(|(g, grid)| (grid.face, g)).collect();
        let squares = grids.iter().map(|grid| Square::new(polycube, grid.face)).collect::<Option<Vec<_>>>()?;
        if grids.iter().any(|grid| grid.rows < 2 || grid.columns < 2) {
            return None;
        }
        // The triangles are those of the faces by their smallest halfedge, in order (see `IntrinsicMap::triangles`).
        let first = (0..t.halfedges()).filter(|&h| t.face(h).into_iter().min() == Some(h)).collect_vec();
        if first.len() != self.triangles.len() {
            return None;
        }

        // Per point: how far inside (the smallest barycentric coordinate), the triangle, and the coordinates.
        let mut best: Vec<Vec<(f64, usize, [f64; 3])>> = grids.iter().map(|grid| vec![(f64::NEG_INFINITY, usize::MAX, [0.; 3]); grid.rows * grid.columns]).collect();
        for (k, (vertices, patch)) in self.triangles.iter().enumerate() {
            let Some(&g) = index.get(patch) else {
                continue;
            };
            let FaceGrid { rows, columns, .. } = grids[g];
            let (x_step, y_step) = ((columns - 1) as f64, (rows - 1) as f64);
            let q = vertices.map(|v| squares[g].coordinates(self.image[v]));
            let area = geom::orient2(q[0], q[1], q[2]);
            if area.abs() < 1e-300 {
                continue;
            }
            let range = |lo: f64, hi: f64, step: f64, count: usize| {
                let from = ((lo - IN_TRIANGLE) * step).ceil().max(0.) as usize;
                let to = (((hi + IN_TRIANGLE) * step).floor().max(-1.) as isize).min(count as isize - 1);
                from..(to + 1).max(0) as usize
            };
            let (xs, ys) = (q.map(|p| p[0]), q.map(|p| p[1]));
            let min = |a: [f64; 3]| a.into_iter().fold(f64::INFINITY, f64::min);
            let max = |a: [f64; 3]| a.into_iter().fold(f64::NEG_INFINITY, f64::max);
            for i in range(min(ys), max(ys), y_step, rows) {
                for j in range(min(xs), max(xs), x_step, columns) {
                    let p = [j as f64 / x_step, i as f64 / y_step];
                    let mut w = [geom::orient2(q[1], q[2], p) / area, geom::orient2(q[2], q[0], p) / area, geom::orient2(q[0], q[1], p) / area];
                    let inside = min(w);
                    let slot = &mut best[g][i * columns + j];
                    if inside < -IN_TRIANGLE || inside <= slot.0 {
                        continue;
                    }
                    // On a side of the face: only the vertices on it.
                    let mut snap = |axis: usize, at: f64| {
                        for (c, weight) in w.iter_mut().enumerate() {
                            if (q[c][axis] - at).abs() > IN_TRIANGLE {
                                *weight = 0.;
                            }
                        }
                    };
                    if i == 0 || i == rows - 1 {
                        snap(1, p[1]);
                    }
                    if j == 0 || j == columns - 1 {
                        snap(0, p[0]);
                    }
                    let w = w.map(|x| x.max(0.));
                    let sum: f64 = w.iter().sum();
                    if sum <= 0. {
                        continue;
                    }
                    *slot = (inside, k, w.map(|x| x / sum));
                }
            }
        }

        let missing = best.iter().flatten().filter(|&&(_, k, _)| k == usize::MAX).count();
        if missing > 0 {
            debug!("grids_on_surface: {missing} points lie in no triangle of their patch");
            return None;
        }
        let points = best.iter().flatten().map(|&(_, k, w)| (first[k], w)).collect_vec();
        let input = &self.input;
        let locations = t.locate_on_input(&input.triangulation, &points)?;
        let mut positions = locations.into_iter().map(|location| {
            let p = input.triangulation.position_at(location, &input.positions);
            Vector3D::new(p[0], p[1], p[2])
        });
        Some(grids.iter().map(|grid| (0..grid.rows).map(|_| positions.by_ref().take(grid.columns).collect()).collect()).collect())
    }
}

impl Layout {
    /// The surface of the layout as an ordinary mesh with every vertex at its image under `map` (on the polycube; the
    /// map places the paths by arc length along their polycube edges). `None` if a vertex has no image.
    #[must_use]
    pub fn mesh_on_polycube(&self, map: &IntrinsicMap) -> Option<Mesh<INPUT>> {
        let mut mesh = self.granulated_mesh.to_mesh();
        for vert in mesh.vert_ids() {
            mesh.set_position(vert, *map.image.get(vert.index())?);
        }
        Some(mesh)
    }
}
