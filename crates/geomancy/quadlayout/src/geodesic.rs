//! Shortest paths between surface points: the strip of faces between them (by Dijkstra over the faces), unfolded into
//! the plane, and the shortest path through it (the funnel algorithm).

use crate::mesh::{Edge, Face, Mesh, Triangles, Vert};
use crate::{V2, surface::Point};
use mehsh::prelude::HasPosition;

/// The faces from a face of `p` to a face of `q`, adjacent across edges (fewest centroid distance).
fn strip(mesh: &Mesh, p: Point, q: Point) -> Option<Vec<Face>> {
    let targets = q.faces(mesh);
    let centroid = |f: Face| {
        let [a, b, c] = mesh.corner_positions(f);
        (a + b + c) / 3.
    };
    let start = p.position(mesh);
    let starts = p.faces(mesh).into_iter().map(|f| (f, (centroid(f) - start).norm()));
    let successors = |&f: &Face, _: Option<&()>, out: &mut Vec<(Face, f64, ())>| {
        out.extend((0..3).filter_map(|i| mesh.neighbor(f, i)).map(|g| (g, (centroid(g) - centroid(f)).norm(), ())));
    };
    fastar::Search::new().run(starts, successors, |_| 0., |f| targets.contains(f)).ok().map(|path| path.nodes)
}

/// The shortest path from `p` to `q` within the strip of faces between them, as surface points from `p` to `q`
/// (both included), consecutive points sharing a face.
pub fn connect(mesh: &Mesh, p: Point, q: Point) -> Option<Vec<Point>> {
    let Some(faces) = strip(mesh, p, q) else {
        if std::env::var_os("QUADMESHER_DEBUG").is_some() {
            eprintln!("funnel: no strip");
        }
        return None;
    };
    if faces.len() == 1 {
        return Some(vec![p, q]);
    }
    // Unfold: the 2D position of every vertex of the strip (faces placed one by one across their shared edges).
    let mut flat: crate::Map<Vert, V2> = crate::Map::default();
    let f0 = faces[0];
    let [a, b, c] = mesh.corners(f0);
    let [pa, pb, pc] = mesh.corner_positions(f0);
    let lab = (pb - pa).norm();
    let x = (pc - pa).dot(&(pb - pa)) / lab;
    let y = ((pc - pa).norm_squared() - x * x).max(0.).sqrt();
    flat.insert(a, V2::new(0., 0.));
    flat.insert(b, V2::new(lab, 0.));
    flat.insert(c, V2::new(x, y));
    // Portals: per pair of consecutive faces, the shared edge as (left, right) seen walking along the strip.
    let mut portals: Vec<(Vert, Vert, Edge)> = vec![];
    for w in faces.windows(2) {
        let (f, g) = (w[0], w[1]);
        let i = (0..3).find(|&i| mesh.neighbor(f, i) == Some(g))?;
        let e = mesh.sides(f)[i];
        // (In f, side i runs from u to v counterclockwise: walking out of f across it, u is on the right.)
        let corners = mesh.corners(f);
        let (u, v) = (corners[i], corners[(i + 1) % 3]);
        portals.push((v, u, e));
        let third = *mesh.corners(g).iter().find(|&&x| x != u && x != v)?;
        if !flat.contains_key(&third) {
            let (fu, fv) = (flat[&u], flat[&v]);
            let (pu, pv, pt) = (mesh.position(u), mesh.position(v), mesh.position(third));
            let l = (pv - pu).norm();
            let along = (pt - pu).dot(&(pv - pu)) / l;
            let off = ((pt - pu).norm_squared() - along * along).max(0.).sqrt();
            let dir = (fv - fu) / l;
            let normal = V2::new(dir.y, -dir.x);
            // (g lies to the right of u -> v, as f lies to its left.)
            flat.insert(third, fu + dir * along + normal * off);
        }
    }
    let at = |pt: Point, f: Face| -> Option<V2> {
        let bary = pt.bary_in(mesh, f)?;
        let face = mesh.corners(f);
        Some(flat[&face[0]] * bary[0] + flat[&face[1]] * bary[1] + flat[&face[2]] * bary[2])
    };
    let start = at(p, faces[0])?;
    let end = at(q, *faces.last()?)?;
    // Simple stupid funnel algorithm (Mononen).
    // (Portal 0 is the start, as in Mononen's formulation.)
    let mut left_pts: Vec<(V2, Option<Vert>)> = std::iter::once((start, None)).chain(portals.iter().map(|&(l, _, _)| (flat[&l], Some(l)))).collect();
    let mut right_pts: Vec<(V2, Option<Vert>)> = std::iter::once((start, None)).chain(portals.iter().map(|&(_, r, _)| (flat[&r], Some(r)))).collect();
    left_pts.push((end, None));
    right_pts.push((end, None));
    let n = left_pts.len();
    let mut path: Vec<(V2, Option<Vert>)> = vec![(start, None)];
    let mut apex = start;
    let mut apex_index: usize;
    let (mut left, mut right) = (start, start);
    let (mut left_index, mut right_index) = (0usize, 0usize);
    let mut i = 1usize;
    let mut guard = 0;
    while i < n {
        guard += 1;
        if guard > 100 * n + 100 {
            if std::env::var_os("QUADMESHER_DEBUG").is_some() {
                eprintln!("funnel: no progress ({} portals)", n);
            }
            return None;
        }
        let (l, r) = (left_pts[i].0, right_pts[i].0);
        // Right side.
        if (right - apex).perp(&(r - apex)) >= 0. {
            if apex == right || (left - apex).perp(&(r - apex)) < 0. {
                right = r;
                right_index = i;
            } else {
                path.push((left, left_pts[left_index].1));
                apex = left;
                apex_index = left_index;
                left = apex;
                right = apex;
                left_index = apex_index;
                right_index = apex_index;
                i = apex_index + 1;
                continue;
            }
        }
        // Left side.
        if (left - apex).perp(&(l - apex)) <= 0. {
            if apex == left || (right - apex).perp(&(l - apex)) > 0. {
                left = l;
                left_index = i;
            } else {
                path.push((right, right_pts[right_index].1));
                apex = right;
                apex_index = right_index;
                left = apex;
                right = apex;
                left_index = apex_index;
                right_index = apex_index;
                i = apex_index + 1;
                continue;
            }
        }
        i += 1;
    }
    path.push((end, None));
    // The points: the bends (mesh vertices) and the crossings of the portals between them.
    let mut points = vec![p];
    let mut k = 0;
    for w in path.windows(2) {
        let (a, b) = (w[0].0, w[1].0);
        // The portals that the segment crosses (those between the two bends).
        while k < portals.len() {
            let (l, r, e) = portals[k];
            if Some(l) == w[1].1 || Some(r) == w[1].1 {
                break;
            }
            let (pl, pr) = (flat[&l], flat[&r]);
            let d = b - a;
            let s = pr - pl;
            let denom = d.perp(&s);
            // (A segment of no length, or along the portal: the crossing is where its start projects.)
            let mu = if denom.abs() <= 1e-12 * d.norm() * s.norm() || d.norm() <= 1e-14 * s.norm() { (a - pl).dot(&s) / s.norm_squared().max(1e-300) } else { (pl - a).perp(&d) / denom };
            let mu = mu.clamp(0., 1.);
            // (The crossing at `mu` from l to r.)
            let [e0, e1] = mesh.ends(e);
            let t = if e0 == l { mu } else { 1. - mu };
            points.push(if t <= 1e-12 {
                Point::Vertex(e0)
            } else if t >= 1. - 1e-12 {
                Point::Vertex(e1)
            } else {
                Point::Edge(e, t)
            });
            k += 1;
        }
        if let Some(v) = w[1].1 {
            points.push(Point::Vertex(v));
            // (Skip the portals that this bend vertex lies on.)
            while k < portals.len() && (portals[k].0 == v || portals[k].1 == v) {
                k += 1;
            }
        }
    }
    points.push(q);
    let mut clean: Vec<Point> = vec![];
    for x in points {
        if clean.last().is_none_or(|y| y.key() != x.key()) {
            clean.push(x);
        }
    }
    let joined = clean.windows(2).all(|w| {
        let f = w[0].faces(mesh);
        w[1].faces(mesh).iter().any(|g| f.contains(g))
    });
    if joined {
        return Some(clean);
    }
    // (Fallback for a degenerate funnel: through the middles of the portals.)
    let mut fallback = vec![p];
    fallback.extend(portals.iter().map(|&(_, _, e)| Point::Edge(e, 0.5)));
    fallback.push(q);
    Some(fallback)
}
