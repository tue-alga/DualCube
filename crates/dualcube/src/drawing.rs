//! Loops and paths drawn as fixed-width bands on the surface.
//!
//! A loop gets a strip on each side to show its sides (as in Polycuber). Its negative side is to its left, seen from
//! outside along the loop.

use crate::prelude::*;

/// A point of a polyline with the surface normal and the direction to its left (for a loop: its negative side).
/// The left is lengthened at bends (a miter, at most twice) so the band keeps a constant width.
#[derive(Clone, Copy, Debug)]
pub struct LoopFrame {
    pub position: Vector3D,
    pub normal: Vector3D,
    pub negative: Vector3D,
}

/// A path of the layout as a band (see [`band_frames`]); `flat` if it lies between patches with the same normal.
#[derive(Clone, Debug)]
pub struct PathBand {
    pub frames: Vec<LoopFrame>,
    pub flat: bool,
}

impl Solution {
    /// The frames at the points of a loop, in loop order.
    #[must_use]
    pub fn loop_frames(&self, loop_id: LoopID) -> Vec<LoopFrame> {
        let mesh = self.mesh_ref.as_ref();
        let curve = &self.loops[loop_id];
        let points = curve.positions(mesh);
        let n = points.len();
        let Some(faces) = curve.segment_faces(mesh).filter(|_| n >= 2) else {
            return vec![];
        };
        // The normal of every segment: that of the face it lies in; at every point: between those of its segments.
        let segments = faces.iter().map(|&f| mesh.normal(f)).collect_vec();
        let normals = (0..n).map(|i| (segments[i] + segments[(i + n - 1) % n]).try_normalize(1e-12).unwrap_or(segments[i])).collect_vec();
        frames(&points, &normals, &segments, true)
    }

    /// The frames of a loop for drawing it as a band (see [`band_frames`]).
    #[must_use]
    pub fn loop_band(&self, loop_id: LoopID, spacing: f64) -> Vec<LoopFrame> {
        let points = self.loop_frames(loop_id).iter().map(|f| (f.position, f.normal)).collect_vec();
        band_frames(&points, true, spacing)
    }

    /// The frames of every loop for drawing it on `map`: the granulated mesh of the layout with other positions (e.g.,
    /// its polycube map), resampled at about `spacing` (in the units of `map`). Every point of a loop is carried over by
    /// its barycentric coordinates in its triangle of the granulated mesh. The loops are sampled densely enough that
    /// their straight segments stay above the bends of the map (they are lifted by about `spacing` when drawn).
    #[must_use]
    pub fn loop_bands_on(&self, map: &Mesh<INPUT>, spacing: f64) -> Vec<(LoopID, Vec<LoopFrame>)> {
        let Some(layout) = &self.layout else {
            return vec![];
        };
        // (Over the layout's surface as an ordinary mesh, with the same keys.)
        let granulated = &layout.granulated_mesh.to_mesh();
        let lookup = granulated.bvh();
        let mapped = |point: Vector3D| -> Option<(Vector3D, Vector3D)> {
            let face = lookup.nearest(&[point.x, point.y, point.z]);
            let [a, b, c] = granulated.vertices(face).collect_array::<3>()?;
            let triangle = (granulated.position(a), granulated.position(b), granulated.position(c));
            let closest = geom::point_on_triangle(point, triangle);
            let (u, v, w) = geom::barycentric(closest, triangle);
            let position = geom::from_barycentric(u, v, w, (map.position(a), map.position(b), map.position(c)));
            Some((position, map.normal(face)))
        };
        let spacing = spacing.max(f64::MIN_POSITIVE);
        self.loops
            .keys()
            .map(|loop_id| {
                let frames = self.loop_frames(loop_id);
                let n = frames.len();
                let mut points = vec![];
                for i in 0..n {
                    let (p, q) = (frames[i].position, frames[(i + 1) % n].position);
                    let (Some(from), Some(to)) = (mapped(p), mapped(q)) else {
                        continue;
                    };
                    // (Consecutive points share a triangle of the input mesh: the segment between them lies on it.)
                    let pieces = ((to.0 - from.0).norm() / spacing).ceil().clamp(1., 1000.) as usize;
                    points.push(from);
                    points.extend((1..pieces).filter_map(|k| mapped(p + (q - p) * (k as f64 / pieces as f64))));
                }
                (loop_id, band_frames(&points, true, spacing))
            })
            .collect()
    }

    /// The paths of the layout (each once) as bands on its refined mesh.
    #[must_use]
    pub fn path_bands(&self, spacing: f64) -> Vec<PathBand> {
        self.layout.as_ref().map_or(vec![], |layout| {
            // (Drawn on the layout's surface as an ordinary mesh, with the same keys.)
            self.path_bands_on(&layout.granulated_mesh.to_mesh(), spacing)
        })
    }

    /// As [`Solution::path_bands`], on a mesh with moved vertices (e.g., mapped onto the polycube).
    #[must_use]
    pub fn path_bands_on(&self, mesh: &Mesh<INPUT>, spacing: f64) -> Vec<PathBand> {
        let (Some(layout), Some(polycube)) = (&self.layout, &self.polycube) else {
            return vec![];
        };
        let structure = &polycube.structure;
        layout
            .polycube_edges()
            .into_iter()
            .filter_map(|edge| Some((edge, layout.edge_to_path.get(&edge)?)))
            .map(|(edge, path)| {
                let points = path.iter().map(|&v| (mesh.position(v), mesh.normal(v))).collect_vec();
                PathBand { frames: band_frames(&points, false, spacing), flat: structure.normal(structure.face(edge)) == structure.normal(structure.face(structure.twin(edge))) }
            })
            .collect()
    }
}

// The band frames of a polyline (points with normals), resampled to at least `spacing` apart so that a wide band
// does not fold over itself. The ends of an open polyline are kept.
fn band_frames(points: &[(Vector3D, Vector3D)], closed: bool, spacing: f64) -> Vec<LoopFrame> {
    if points.len() < 2 {
        return vec![];
    }
    let mut kept: Vec<(Vector3D, Vector3D)> = vec![];
    let last = points[points.len() - 1];
    for &point in points {
        if kept.last().is_none_or(|previous| (point.0 - previous.0).norm() >= spacing) {
            kept.push(point);
        }
    }
    // The last kept point is at least `spacing` from the end: the first point (closed), or the last one, which is
    // kept (open; replacing a kept point close to it).
    let (minimum, end) = if closed { (3, kept[0].0) } else { (1, last.0) };
    while kept.len() > minimum && (kept[kept.len() - 1].0 - end).norm() < spacing {
        kept.pop();
    }
    if !closed {
        kept.push(last);
    }
    if kept.len() < minimum {
        kept = points.to_vec();
    }
    let (positions, normals): (Vec<_>, Vec<_>) = kept.into_iter().unzip();
    let n = positions.len();
    let segment_normals = (0..n).map(|i| normals[i] + normals[(i + 1) % n]).collect_vec();
    frames(&positions, &normals, &segment_normals, closed)
}

/// A regular polygon around a point in the plane of the normal: the round cap of a band's end.
#[must_use]
pub fn disk(center: Vector3D, normal: Vector3D, radius: f64, sides: usize) -> Vec<Vector3D> {
    let normal = normal.try_normalize(1e-12).unwrap_or_else(Vector3D::z);
    let other = if normal.x.abs() < 0.9 { Vector3D::x() } else { Vector3D::y() };
    let u = normal.cross(&other).normalize();
    let v = normal.cross(&u);
    (0..sides)
        .map(|k| {
            let angle = std::f64::consts::TAU * k as f64 / sides as f64;
            center + (u * angle.cos() + v * angle.sin()) * radius
        })
        .collect()
}

// The frames of a polyline, given the normals at its points and of its segments (point i to i + 1).
fn frames(positions: &[Vector3D], normals: &[Vector3D], segment_normals: &[Vector3D], closed: bool) -> Vec<LoopFrame> {
    let n = positions.len();
    let segments = if closed { n } else { n - 1 };
    // The left of every segment.
    let lefts = (0..segments).map(|i| segment_normals[i].cross(&(positions[(i + 1) % n] - positions[i])).try_normalize(1e-12).unwrap_or_else(Vector3D::zeros)).collect_vec();
    (0..n)
        .map(|i| {
            let normal = normals[i];
            let before = if closed || i > 0 { lefts[(i + segments - 1) % segments] } else { Vector3D::zeros() };
            let after = if i < segments { lefts[i] } else { Vector3D::zeros() };
            let mean = before + after;
            let mean = (mean - normal * mean.dot(&normal)).try_normalize(1e-12);
            let negative = mean.map_or_else(Vector3D::zeros, |m| {
                // Miter, at most twice as long.
                let reference = if after.norm() > 0. { after } else { before };
                m / m.dot(&reference).max(0.5)
            });
            LoopFrame { position: positions[i], normal, negative }
        })
        .collect()
}
