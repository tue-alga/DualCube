//! Geometry: bounding boxes, segment intersection, closest points, barycentric and triangle coordinates, and 2D
//! polygons. Coplanarity uses the exact orientation predicate of
//! [Shewchuk 1997](https://doi.org/10.1007/PL00009321) (`robust` crate).

use crate::utils::primitives::{Vector2D, Vector3D};

fn are_points_coplanar(a: Vector3D, b: Vector3D, c: Vector3D, d: Vector3D) -> bool {
    let coord = |v: Vector3D| robust::Coord3D { x: v.x, y: v.y, z: v.z };
    robust::orient3d(coord(a), coord(b), coord(c), coord(d)) == 0.0
}

fn project_point_onto_plane(point: Vector3D, plane: (Vector3D, Vector3D), reference: Vector3D) -> Vector2D {
    Vector2D::new((point - reference).dot(&plane.0), (point - reference).dot(&plane.1))
}

fn segment_intersection_2d(p_u: Vector2D, p_v: Vector2D, q_u: Vector2D, q_v: Vector2D) -> Option<Vector2D> {
    let (x1, x2, x3, x4, y1, y2, y3, y4) = (p_u.x, p_v.x, q_u.x, q_v.x, p_u.y, p_v.y, q_u.y, q_v.y);

    let t_numerator = (x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4);
    let u_numerator = (x1 - x3) * (y1 - y2) - (y1 - y3) * (x1 - x2);
    let denominator = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4);

    // `t` and `u` are dimensionless, but the denominator scales with |p| * |q|: test parallelism relative to that.
    const INTERSECTION_EPS: f64 = 1.0e-12;
    let scale = (p_v - p_u).norm() * (q_v - q_u).norm();
    if denominator.abs() <= INTERSECTION_EPS * scale {
        return None;
    }

    let t = t_numerator / denominator;
    let u = u_numerator / denominator;
    if !(-INTERSECTION_EPS..=1.0 + INTERSECTION_EPS).contains(&t) || !(-INTERSECTION_EPS..=1.0 + INTERSECTION_EPS).contains(&u) {
        return None;
    }

    Some(Vector2D::new(t.mul_add(x2 - x1, x1), t.mul_add(y2 - y1, y1)))
}

/// The intersection point of two segments, if they are coplanar, not parallel, and intersect.
#[must_use]
pub fn segment_intersection_3d(p_u: Vector3D, p_v: Vector3D, q_u: Vector3D, q_v: Vector3D) -> Option<Vector3D> {
    if !are_points_coplanar(p_u, p_v, q_u, q_v) {
        return None;
    }

    let p = p_v - p_u;
    let q = q_v - q_u;
    if p.norm() < 1.0e-12 || q.norm() < 1.0e-12 {
        return None;
    }
    let normal = p.cross(&q);
    if normal.norm() <= 1.0e-12 * p.norm() * q.norm() {
        return None;
    }
    let normal_vector = normal.normalize();
    let reference_point = p_u;
    let plane = (p.normalize(), p.cross(&normal_vector).normalize());

    segment_intersection_2d(project_point_onto_plane(p_u, plane, reference_point), project_point_onto_plane(p_v, plane, reference_point), project_point_onto_plane(q_u, plane, reference_point), project_point_onto_plane(q_v, plane, reference_point)).map(|point_in_2d| reference_point + (plane.0 * point_in_2d.x) + (plane.1 * point_in_2d.y))
}

/// The barycentric coordinates of the closest point on triangle `t` to `p` (as `point_on_triangle`).
#[must_use]
pub fn bary_on_triangle(p: Vector3D, t: (Vector3D, Vector3D, Vector3D)) -> [f64; 3] {
    let (a, b, c) = t;
    let (ab, ac, ap) = (b - a, c - a, p - a);
    let (d1, d2) = (ab.dot(&ap), ac.dot(&ap));
    if d1 <= 0. && d2 <= 0. {
        return [1., 0., 0.];
    }
    let bp = p - b;
    let (d3, d4) = (ab.dot(&bp), ac.dot(&bp));
    if d3 >= 0. && d4 <= d3 {
        return [0., 1., 0.];
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0. && d1 >= 0. && d3 <= 0. {
        let v = d1 / (d1 - d3);
        return [1. - v, v, 0.];
    }
    let cp = p - c;
    let (d5, d6) = (ab.dot(&cp), ac.dot(&cp));
    if d6 >= 0. && d5 <= d6 {
        return [0., 0., 1.];
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0. && d2 >= 0. && d6 <= 0. {
        let w = d2 / (d2 - d6);
        return [1. - w, 0., w];
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0. && (d4 - d3) >= 0. && (d5 - d6) >= 0. {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return [0., 1. - w, w];
    }
    let denom = 1. / (va + vb + vc);
    let (v, w) = (vb * denom, vc * denom);
    [1. - v - w, v, w]
}

/// The closest point on triangle `t` to `p`.
#[must_use]
pub fn point_on_triangle(p: Vector3D, t: (Vector3D, Vector3D, Vector3D)) -> Vector3D {
    // Voronoi-region classification; no epsilons, and well-defined for degenerate triangles.
    // Ericson 2004, "Real-Time Collision Detection", Sec. 5.1.5: https://doi.org/10.1201/b14581
    let (a, b, c) = t;

    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(&ap);
    let d2 = ac.dot(&ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }

    let bp = p - b;
    let d3 = ab.dot(&bp);
    let d4 = ac.dot(&bp);
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }

    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        return a + ab * (d1 / (d1 - d3));
    }

    let cp = p - c;
    let d5 = ab.dot(&cp);
    let d6 = ac.dot(&cp);
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }

    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        return a + ac * (d2 / (d2 - d6));
    }

    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        return b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)));
    }

    let denom = va + vb + vc;
    if denom == 0.0 {
        // Fully degenerate.
        return point_on_edge(p, a, b);
    }
    let v = vb / denom;
    let w = vc / denom;
    a + ab * v + ac * w
}

/// The closest point on segment `a`-`b` to `p`.
fn point_on_edge(p: Vector3D, a: Vector3D, b: Vector3D) -> Vector3D {
    let ab = b - a;
    let len_sq = ab.dot(&ab);
    if len_sq == 0.0 {
        return a;
    }
    let t = (p - a).dot(&ab) / len_sq;
    let t_clamped = t.clamp(0.0, 1.0);
    a + ab * t_clamped
}

/// The barycentric coordinates of `p` with respect to triangle `t`.
#[must_use]
#[inline]
pub fn barycentric(p: Vector3D, t: (Vector3D, Vector3D, Vector3D)) -> (f64, f64, f64) {
    let (a, b, c) = t;
    let ab = b - a;
    let ac = c - a;
    let d00 = ab.dot(&ab);
    let d01 = ab.dot(&ac);
    let d11 = ac.dot(&ac);
    let denom = d00 * d11 - d01 * d01;

    let ap2 = p - a;
    let d20 = ap2.dot(&ab);
    let d21 = ap2.dot(&ac);

    // `denom` scales with length^4, so the degeneracy test is relative (else small triangles count as degenerate).
    if denom <= f64::EPSILON * d00 * d11 {
        // A line or a point: parameterize along the longest edge.
        // Each side: its start, its vector, and the indices of its endpoints.
        let (bc, ca) = (c - b, a - c);
        let sides = [(ab.dot(&ab), a, ab, [0, 1]), (bc.dot(&bc), b, bc, [1, 2]), (ca.dot(&ca), c, ca, [2, 0])];
        let (len2, start, side, [i, j]) = sides.into_iter().max_by(|x, y| x.0.total_cmp(&y.0)).unwrap();
        if len2 <= 0.0 {
            return (1.0, 0.0, 0.0);
        }
        let t = (p - start).dot(&side) / len2;
        let mut bar = [0.0; 3];
        bar[i] = 1.0 - t;
        bar[j] = t;
        return (bar[0], bar[1], bar[2]);
    }

    let bar_b = (d11 * d20 - d01 * d21) / denom;
    let bar_c = (d00 * d21 - d01 * d20) / denom;
    let bar_a = 1.0 - bar_b - bar_c;

    (bar_a, bar_b, bar_c)
}

/// The smallest barycentric coordinate of `p` projected onto triangle `abc` (non-negative iff inside), or negative
/// infinity for a degenerate triangle. Scale invariant (no absolute thresholds, which misfire on small triangles).
#[must_use]
pub fn min_barycentric(p: Vector3D, a: Vector3D, b: Vector3D, c: Vector3D) -> f64 {
    let (ab, ac, ap) = (b - a, c - a, p - a);
    let (d00, d01, d11) = (ab.dot(&ab), ab.dot(&ac), ac.dot(&ac));
    let (d20, d21) = (ap.dot(&ab), ap.dot(&ac));
    let denom = d00 * d11 - d01 * d01;
    if denom <= f64::EPSILON * d00 * d11 {
        return f64::NEG_INFINITY;
    }
    let v = (d11 * d20 - d01 * d21) / denom;
    let w = (d00 * d21 - d01 * d20) / denom;
    (1. - v - w).min(v).min(w)
}

/// The axis-aligned bounding box of `points`, as its minimum and maximum corners (infinite, and inverted, if there
/// are no points).
#[must_use]
pub fn bounds(points: impl IntoIterator<Item = Vector3D>) -> (Vector3D, Vector3D) {
    points.into_iter().fold((Vector3D::repeat(f64::INFINITY), Vector3D::repeat(f64::NEG_INFINITY)), |(min, max), p| (min.inf(&p), max.sup(&p)))
}

/// Where the 2D segments `a`-`b` and `c`-`d` cross, as the parameters along both, if both lie strictly between
/// `margin` and `1 - margin` (so touching ends and parallel segments do not count).
#[must_use]
pub fn segment_crossing_2d(a: [f64; 2], b: [f64; 2], c: [f64; 2], d: [f64; 2], margin: f64) -> Option<(f64, f64)> {
    let cross = |p: [f64; 2], q: [f64; 2]| p[0] * q[1] - p[1] * q[0];
    let (r, s, ac) = ([b[0] - a[0], b[1] - a[1]], [d[0] - c[0], d[1] - c[1]], [c[0] - a[0], c[1] - a[1]]);
    let denominator = cross(r, s);
    if denominator.abs() < 1e-18 {
        return None;
    }
    let t = cross(ac, s) / denominator;
    let u = cross(ac, r) / denominator;
    let inside = |x: f64| margin < x && x < 1. - margin;
    (inside(t) && inside(u)).then_some((t, u))
}

/// The triangle coordinates `(u, v)` of the corners of a triangle: a point `(u, v)` is the corner combination with
/// weights [`triangle_weights`].
pub const TRIANGLE_CORNERS: [[f64; 2]; 3] = [[0., 0.], [1., 0.], [0., 1.]];

/// The weights of the three corners at the point with triangle coordinates `(u, v)`: `(1 - u - v, u, v)`.
#[must_use]
pub fn triangle_weights([u, v]: [f64; 2]) -> [f64; 3] {
    [1. - u - v, u, v]
}

/// The point at `t` along side `side` of a triangle, in triangle coordinates (side `k` runs from corner `k` to corner
/// `k + 1`).
#[must_use]
pub fn triangle_side_point(side: usize, t: f64) -> [f64; 2] {
    [[t, 0.], [1. - t, t], [0., 1. - t]][side]
}

/// The position along side `side` of a point on it (the inverse of [`triangle_side_point`]).
#[must_use]
pub fn triangle_side_parameter([u, v]: [f64; 2], side: usize) -> f64 {
    [u, v, 1. - v][side]
}

/// The side a point (in triangle coordinates) lies on: the first side whose opposite corner has a weight below
/// `tolerance` in absolute value.
#[must_use]
pub fn triangle_side(p: [f64; 2], tolerance: f64) -> Option<usize> {
    let weights = triangle_weights(p);
    (0..3).find(|&k| weights[(k + 2) % 3].abs() < tolerance)
}

/// The 2D point `a + t (b - a)`.
#[must_use]
pub fn lerp2(a: [f64; 2], b: [f64; 2], t: f64) -> [f64; 2] {
    [a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])]
}

/// Twice the signed area of the 2D triangle `a`, `b`, `p` (positive if counter-clockwise).
#[must_use]
pub fn orient2(a: [f64; 2], b: [f64; 2], p: [f64; 2]) -> f64 {
    // (Shewchuk's adaptive predicate: its sign is exact for the given coordinates, 0 only if they are collinear.)
    let coord = |q: [f64; 2]| robust::Coord { x: q[0], y: q[1] };
    robust::orient2d(coord(a), coord(b), coord(p))
}

/// The signed area of a 2D polygon (positive if counter-clockwise), by the shoelace formula.
#[must_use]
pub fn polygon_area(polygon: &[[f64; 2]]) -> f64 {
    (0..polygon.len())
        .map(|i| {
            let (a, b) = (polygon[i], polygon[(i + 1) % polygon.len()]);
            a[0] * b[1] - b[0] * a[1]
        })
        .sum::<f64>()
        / 2.
}

/// The mean of the corners of a 2D polygon.
#[must_use]
pub fn polygon_vertex_mean(polygon: &[[f64; 2]]) -> [f64; 2] {
    let n = polygon.len() as f64;
    [polygon.iter().map(|p| p[0]).sum::<f64>() / n, polygon.iter().map(|p| p[1]).sum::<f64>() / n]
}

/// The centroid (center of mass) of a 2D polygon, or the mean of its corners if its area is below `min_area`
/// (in absolute value).
#[must_use]
pub fn polygon_centroid(polygon: &[[f64; 2]], min_area: f64) -> [f64; 2] {
    let a = polygon_area(polygon);
    if a.abs() < min_area {
        return polygon_vertex_mean(polygon);
    }
    let (mut cx, mut cy) = (0., 0.);
    for i in 0..polygon.len() {
        let (p, q) = (polygon[i], polygon[(i + 1) % polygon.len()]);
        let cross = p[0] * q[1] - q[0] * p[1];
        cx += (p[0] + q[0]) * cross;
        cy += (p[1] + q[1]) * cross;
    }
    [cx / (6. * a), cy / (6. * a)]
}

/// The part of a convex polygon in a half-plane, by one step of
/// [Sutherland and Hodgman 1974](https://doi.org/10.1145/360767.360802) clipping. Corners are kept where
/// `distance` (to the boundary line, signed, positive inside) is at least `-tolerance`, and new corners are made
/// where a side crosses from beyond `tolerance` on one side to beyond it on the other.
///
/// Corners may carry data: `on_line(p, dq)` makes the kept corner `p` within `tolerance` of the line (with `dq` the
/// distance of the next corner), and `cut(p, q, t, leaving)` makes the corner at `t` from `p` along side `p`-`q`,
/// where the side leaves (or enters) the half-plane.
pub fn clip_polygon<V: Clone>(polygon: &[V], distance: impl Fn(&V) -> f64, tolerance: f64, on_line: impl Fn(&V, f64) -> V, cut: impl Fn(&V, &V, f64, bool) -> V) -> Vec<V> {
    let distances = polygon.iter().map(distance).collect::<Vec<_>>();
    let mut part = vec![];
    for i in 0..polygon.len() {
        let j = (i + 1) % polygon.len();
        let (p, q, dp, dq) = (&polygon[i], &polygon[j], distances[i], distances[j]);
        if dp > tolerance {
            part.push(p.clone());
            if dq < -tolerance {
                part.push(cut(p, q, dp / (dp - dq), true));
            }
        } else if dp >= -tolerance {
            part.push(on_line(p, dq));
        } else if dq > tolerance {
            part.push(cut(p, q, dp / (dp - dq), false));
        }
    }
    part
}

/// The point of triangle `t` with barycentric coordinates (u, v, w).
#[must_use]
#[inline]
pub fn from_barycentric(u: f64, v: f64, w: f64, t: (Vector3D, Vector3D, Vector3D)) -> Vector3D {
    t.0 * u + t.1 * v + t.2 * w
}
