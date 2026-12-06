//! Piecewise linear curves on the input triangles, as segments per triangle (the form the loop map draws).

use crate::arrangement::curve_point;
pub use crate::arrangement::SurfaceCurveError;
use crate::loops::{FaceSegment, Loop};
use crate::{PropertyViolationError, types::prelude::*};

/// Coordinates `(u, v)` mean barycentric weights `(1-u-v, u, v)` in face vertex order.
pub type SurfaceArc = FaceSegment;

impl FaceSegment {
    /// Map triangle coordinates to the input surface.
    pub fn position(mesh: &Mesh<INPUT>, face: FaceID, p: [f64; 2]) -> Vector3D {
        let corners: Vec<_> = mesh.vertices(face).map(|v| mesh.position(v)).collect();
        corners[0] * (1. - p[0] - p[1]) + corners[1] * p[0] + corners[2] * p[1]
    }
}

impl Loop {
    /// The closed curve through the given segments, in order.
    pub fn from_surface(mesh: &Mesh<INPUT>, direction: Direction, surface: &[SurfaceArc]) -> Self {
        Self::new(surface.iter().map(|arc| curve_point(mesh, arc.face, arc.from)).collect(), direction)
    }

    /// Every segment in traversal order, including repeated triangle and edge visits.
    pub fn surface_arcs(&self, mesh: &Mesh<INPUT>) -> Result<Vec<SurfaceArc>, PropertyViolationError> {
        match self.segments(mesh) {
            Some(segments) if !segments.is_empty() => Ok(segments),
            Some(_) => Err(PropertyViolationError::PathEmpty),
            None => Err(PropertyViolationError::UnknownError),
        }
    }
}