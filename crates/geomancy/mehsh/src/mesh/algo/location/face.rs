//! Nearest-face queries with a bounding volume hierarchy.

use crate::prelude::*;
use bvh::{
    aabb::{Aabb, Bounded},
    bounding_hierarchy::{BHShape, BoundingHierarchy},
    bvh::Bvh,
    point_query::PointDistance,
};

/// The (triangular) faces of a mesh in a bounding volume hierarchy (`bvh`), for nearest-face queries.
#[derive(Debug, Clone)]
pub struct FaceLocation<M: Tag> {
    bvh: Bvh<f64, 3>,
    triangles: Vec<BvhTriangle<M>>,
}

impl<M: Tag> FaceLocation<M> {
    /// The face nearest to the given point. Panics for a mesh without faces.
    #[must_use]
    pub fn nearest(&self, point: &[f64; 3]) -> FaceKey<M> {
        let (t, _) = self.bvh.nearest_to(nalgebra::Point3::from_slice(point), &self.triangles).expect("a mesh with faces");
        t.face
    }

    /// The face closest to the given point, with the barycentric coordinates of the closest point on it (over the
    /// corners of the face in order, see [`Mesh::triangle`]); `None` for a mesh without faces.
    #[must_use]
    pub fn closest(&self, point: Vector3D) -> Option<(FaceKey<M>, [f64; 3])> {
        let (t, _) = self.bvh.nearest_to(nalgebra::Point3::from(point), &self.triangles)?;
        Some((t.face, geom::bary_on_triangle(point, (t.corners[0], t.corners[1], t.corners[2]))))
    }

    /// The point of the surface closest to the given point (the given point for a mesh without faces).
    #[must_use]
    pub fn closest_point(&self, point: Vector3D) -> Vector3D {
        self.bvh.nearest_to(nalgebra::Point3::from(point), &self.triangles).map_or(point, |(t, _)| geom::point_on_triangle(point, (t.corners[0], t.corners[1], t.corners[2])))
    }
}

impl<M: Tag> Default for FaceLocation<M> {
    fn default() -> Self {
        Self { bvh: Bvh::build::<BvhTriangle<M>>(&mut []), triangles: Vec::new() }
    }
}

impl<M: Tag> Mesh<M> {
    /// The faces in a bounding volume hierarchy (see `FaceLocation`).
    #[must_use]
    pub fn bvh(&self) -> FaceLocation<M> {
        let mut triangles = self.face_ids().iter().enumerate().map(|(i, &face)| BvhTriangle { corners: self.triangle(face).unwrap_or_else(|| panic!("Expected exactly three vertices for face {face:?}")), node_index: i, face }).collect_vec();
        FaceLocation {
            // (In parallel, on the current rayon pool; the same hierarchy as `Bvh::build`.)
            bvh: Bvh::build_par(&mut triangles),
            triangles,
        }
    }
}

// A triangle with its face, and its node in the hierarchy.
#[derive(Debug, Clone)]
struct BvhTriangle<M: Tag> {
    corners: [Vector3D; 3],
    node_index: usize,
    face: FaceKey<M>,
}

impl<M: Tag> PointDistance<f64, 3> for BvhTriangle<M> {
    fn distance_squared(&self, query_point: nalgebra::Point<f64, 3>) -> f64 {
        // The BVH compares this against squared AABB distances, so it must be squared too.
        let p = query_point.coords;
        let closest = geom::point_on_triangle(p, (self.corners[0], self.corners[1], self.corners[2]));
        (p - closest).norm_squared()
    }
}

impl<M: Tag> Bounded<f64, 3> for BvhTriangle<M> {
    fn aabb(&self) -> Aabb<f64, 3> {
        let (min, max) = geom::bounds(self.corners);
        Aabb::with_bounds(min.into(), max.into())
    }
}

impl<M: Tag> BHShape<f64, 3> for BvhTriangle<M> {
    fn set_bh_node_index(&mut self, index: usize) {
        self.node_index = index;
    }

    fn bh_node_index(&self) -> usize {
        self.node_index
    }
}
