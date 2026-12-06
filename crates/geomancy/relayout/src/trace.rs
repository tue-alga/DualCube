//! Straight lines in a map of a region of the cut, traced back onto the surface.

use crate::{Map, Set, V2, cut::Cut, mesh::Mesh, param::inside, surface::Point};

/// Where a traced line starts: at a vertex of the cut, or inside a triangle (at the given position).
#[derive(Clone, Copy, Debug)]
pub enum Start {
    Vertex(usize),
    Inside(usize),
}

/// Where a traced line ends: at a vertex of the cut, or at a position in the map.
#[derive(Clone, Copy, Debug)]
pub enum End {
    Vertex(usize),
    Point(V2),
}

#[derive(Clone, Copy, Debug)]
enum Step {
    Vertex(usize),
    /// On the edge from `u` to `v` of triangle `t`, at `s`.
    Edge(usize, usize, usize, f64),
}

/// The surface points of the straight line from `from` (at `start`) to vertex `end`, through the triangles of `region`
/// (mapped by `uv`, counterclockwise), without passing through the vertices of `blocked` (other than `end`). After the
/// start (not included) to the end (included): the caller adds the start. `None` where the line leaves the region,
/// meets a blocked vertex or a flipped triangle, or misses the end.
#[allow(clippy::too_many_arguments, reason = "the region, its map and the line; built once per move and shared by its traces")]
pub fn trace(mesh: &Mesh, cut: &Cut, region: &Set<usize>, around: &Map<usize, Vec<usize>>, uv: &Map<usize, V2>, blocked: &Set<usize>, start: Start, from: V2, end: usize) -> Option<Vec<Point>> {
    trace_to(mesh, cut, region, around, uv, blocked, start, from, End::Vertex(end)).map(|(points, _)| points)
}

/// As `trace`, to a vertex or to a position in the map; with the triangle where it ends (at a position).
#[allow(clippy::too_many_arguments, reason = "as `trace`")]
pub fn trace_to(mesh: &Mesh, cut: &Cut, region: &Set<usize>, around: &Map<usize, Vec<usize>>, uv: &Map<usize, V2>, blocked: &Set<usize>, start: Start, from: V2, end: End) -> Option<(Vec<Point>, Option<usize>)> {
    const EPS: f64 = 1e-9;
    let (to, end_vertex) = match end {
        End::Vertex(v) => (*uv.get(&v)?, Some(v)),
        End::Point(p) => (p, None),
    };
    let end = end_vertex.unwrap_or(usize::MAX);
    let mut arrived = false;
    let mut steps: Vec<Step> = vec![];
    // The line runs from `anchor` to `to` (re-anchored at every vertex it passes through).
    let mut anchor = from;
    let mut at_vertex = match start {
        Start::Vertex(w) => Some(w),
        Start::Inside(_) => None,
    };
    let mut triangle = match start {
        Start::Inside(t) => t,
        Start::Vertex(_) => usize::MAX,
    };
    let mut entry: Option<(usize, usize)> = None;
    let mut lambda = 0.;
    let limit = 4 * region.len() + 16;
    for _ in 0..limit {
        if let Some(w) = at_vertex {
            if w == end {
                break;
            }
            if !matches!(start, Start::Vertex(s) if s == w) && blocked.contains(&w) {
                return None;
            }
            anchor = uv[&w];
            let d = to - anchor;
            // The triangle around `w` whose wedge contains the direction to the end.
            let mut next = None;
            for &t in around.get(&w)? {
                let tri = cut.triangles[t];
                let i = tri.iter().position(|&x| x == w)?;
                let (b, c) = (tri[(i + 1) % 3], tri[(i + 2) % 3]);
                let (pb, pc) = (uv[&b] - anchor, uv[&c] - anchor);
                if pb.perp(&pc) <= 0. {
                    continue;
                }
                let tol = 1e-12 * d.norm() * pb.norm().max(pc.norm());
                if pb.perp(&d) >= -tol && d.perp(&pc) >= -tol {
                    next = Some((t, b, c));
                    break;
                }
            }
            let (t, b, c) = next?;
            if end_vertex.is_none() && inside(cut, uv, t, to).is_some() {
                at_vertex = None;
                triangle = t;
                arrived = true;
                break;
            }
            let (pb, pc) = (uv[&b], uv[&c]);
            let e = pc - pb;
            let denom = d.perp(&e);
            if denom.abs() < 1e-300 {
                return None;
            }
            let l = (pb - anchor).perp(&e) / denom;
            let s = (pb - anchor).perp(&d) / denom;
            if l > 1. + EPS {
                return None;
            }
            lambda = l;
            if s <= EPS {
                steps.push(Step::Vertex(b));
                at_vertex = Some(b);
                continue;
            }
            if s >= 1. - EPS {
                steps.push(Step::Vertex(c));
                at_vertex = Some(c);
                continue;
            }
            steps.push(Step::Edge(t, b, c, s));
            let n = *cut.halfedges.get(&(c, b))?;
            if !region.contains(&n) {
                return None;
            }
            at_vertex = None;
            triangle = n;
            entry = Some((b, c));
            continue;
        }
        let tri = cut.triangles[triangle];
        if tri.contains(&end) {
            break;
        }
        if end_vertex.is_none() && inside(cut, uv, triangle, to).is_some() {
            arrived = true;
            break;
        }
        let d = to - anchor;
        let mut best: Option<(f64, usize, usize, f64)> = None;
        for i in 0..3 {
            let (a, b) = (tri[i], tri[(i + 1) % 3]);
            if entry.is_some_and(|(x, y)| (x == a && y == b) || (x == b && y == a)) {
                continue;
            }
            let (pa, pb) = (uv[&a], uv[&b]);
            let e = pb - pa;
            let denom = d.perp(&e);
            if denom.abs() < 1e-300 {
                continue;
            }
            let l = (pa - anchor).perp(&e) / denom;
            let s = (pa - anchor).perp(&d) / denom;
            if (-EPS..=1. + EPS).contains(&s) && l > lambda - EPS && best.is_none_or(|(bl, ..)| l > bl) {
                best = Some((l, a, b, s.clamp(0., 1.)));
            }
        }
        let (l, a, b, s) = best?;
        if l > 1. + EPS {
            return None;
        }
        lambda = l;
        if s <= EPS || s >= 1. - EPS {
            let v = if s <= EPS { a } else { b };
            steps.push(Step::Vertex(v));
            at_vertex = Some(v);
            continue;
        }
        steps.push(Step::Edge(triangle, a, b, s));
        let n = *cut.halfedges.get(&(b, a))?;
        if !region.contains(&n) {
            return None;
        }
        triangle = n;
        entry = Some((a, b));
    }
    if end_vertex.is_some() && at_vertex != Some(end) && !(at_vertex.is_none() && cut.triangles[triangle].contains(&end)) {
        return None;
    }
    if end_vertex.is_none() && !arrived {
        return None;
    }
    let mut points = vec![];
    for step in steps {
        points.push(match step {
            Step::Vertex(v) => cut.origins[v],
            Step::Edge(t, u, v, s) => cut.point_on(mesh, t, u, v, s),
        });
    }
    if end_vertex.is_some() {
        points.push(cut.origins[end]);
        return Some((points, None));
    }
    let bary = inside(cut, uv, triangle, to)?;
    points.push(cut.point_in(mesh, triangle, bary));
    Some((points, Some(triangle)))
}

/// Per vertex, the triangles of `region` around it.
pub fn around(cut: &Cut, region: &[usize]) -> Map<usize, Vec<usize>> {
    let mut result: Map<usize, Vec<usize>> = Map::default();
    for &t in region {
        for v in cut.triangles[t] {
            result.entry(v).or_default().push(t);
        }
    }
    result
}
