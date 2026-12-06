//! The surface cut along a layout: every face that the layout passes through is split by a constrained Delaunay
//! triangulation of its points and arc pieces (in the plane of the face), and every triangle is assigned to its patch.

use crate::{
    Map, Set, V3,
    layout::Layout,
    mesh::{Face, Mesh, Triangles},
    surface::{Key, Point},
};
use mehsh::prelude::HasPosition;
use spade::{ConstrainedDelaunayTriangulation, Point2, Triangulation};

#[derive(Clone, Debug)]
pub struct Cut {
    pub positions: Vec<V3>,
    /// The point on the surface of every vertex (the first ones are the mesh's vertices: vertex `v` of the mesh is
    /// vertex `v.index()` of the cut).
    pub origins: Vec<Point>,
    /// Counterclockwise, as the faces of the mesh.
    pub triangles: Vec<[usize; 3]>,
    /// The face of the mesh that every triangle lies in.
    pub triangle_face: Vec<Face>,
    pub triangle_patch: Vec<usize>,
    pub patch_triangles: Vec<Vec<usize>>,
    /// Per arc, its vertices from its first corner to its last.
    pub arc_vertices: Vec<Vec<usize>>,
    pub corner_vertices: Vec<usize>,
    /// The triangle of every directed edge.
    pub halfedges: Map<(usize, usize), usize>,
    /// The edges along arcs (smaller vertex first).
    pub constrained: Set<(usize, usize)>,
}

#[derive(Debug)]
struct Nodes {
    positions: Vec<V3>,
    origins: Vec<Point>,
    index: Map<Key, usize>,
}

impl Nodes {
    fn add(&mut self, mesh: &Mesh, p: Point) -> usize {
        *self.index.entry(p.key()).or_insert_with(|| {
            self.positions.push(p.position(mesh));
            self.origins.push(p);
            self.positions.len() - 1
        })
    }
}

impl Cut {
    pub fn build(mesh: &Mesh, layout: &Layout) -> Result<Self, String> {
        let verts = mesh.vert_ids();
        if verts.iter().enumerate().any(|(i, v)| v.index() != i) {
            return Err("the mesh has removed vertices".into());
        }
        let mut nodes = Nodes { positions: verts.iter().map(|&v| mesh.position(v)).collect(), origins: verts.iter().map(|&v| Point::Vertex(v)).collect(), index: verts.iter().map(|&v| (Key::Vertex(v), v.index())).collect() };
        let corner_vertices: Vec<usize> = layout.corners.iter().map(|&p| nodes.add(mesh, p)).collect();
        let mut arc_vertices: Vec<Vec<usize>> = vec![];
        for (a, arc) in layout.arcs.iter().enumerate() {
            let mut vertices: Vec<usize> = vec![];
            for &p in &arc.points {
                let v = nodes.add(mesh, p);
                if vertices.last() != Some(&v) {
                    vertices.push(v);
                }
            }
            if vertices.first() != Some(&corner_vertices[arc.ends[0]]) || vertices.last() != Some(&corner_vertices[arc.ends[1]]) {
                return Err(format!("arc {a} does not run between its corners"));
            }
            arc_vertices.push(vertices);
        }

        // Per face: its inner points and arc pieces; per edge: the points on it.
        let mut edge_points: Vec<Vec<(f64, usize)>> = vec![vec![]; mesh.nr_edge_slots()];
        let mut face_points: Vec<Vec<usize>> = vec![vec![]; mesh.faces.slots()];
        for (v, origin) in nodes.origins.iter().enumerate().skip(verts.len()) {
            match *origin {
                Point::Edge(e, t) => edge_points[mesh.edge_index(e)].push((t, v)),
                Point::Face(f, _) => face_points[f.index()].push(v),
                Point::Vertex(_) => unreachable!(),
            }
        }
        let mut face_segments: Vec<Vec<(usize, usize)>> = vec![vec![]; mesh.faces.slots()];
        let mut constrained: Set<(usize, usize)> = Set::default();
        for (a, vertices) in arc_vertices.iter().enumerate() {
            for (k, w) in vertices.windows(2).enumerate() {
                let (p, q) = (nodes.origins[w[0]], nodes.origins[w[1]]);
                let pf = p.faces(mesh);
                let common: Vec<Face> = q.faces(mesh).into_iter().filter(|f| pf.contains(f)).collect();
                let Some(&f) = common.first() else {
                    return Err(format!("arc {a}: points {k} and {} share no face ({p:?}, {q:?})", k + 1));
                };
                constrained.insert((w[0].min(w[1]), w[0].max(w[1])));
                // (Along an edge, the piece is part of the boundary of the faces beside it.)
                let along = mesh.sides(f).iter().any(|&e| p.on_edge(mesh, e) && q.on_edge(mesh, e));
                if !along {
                    face_segments[f.index()].push((w[0], w[1]));
                }
            }
        }

        // (The faces that the layout passes through are split in parallel.)
        let faces = mesh.face_ids();
        let split: Vec<Face> = faces.iter().copied().filter(|&f| mesh.sides(f).iter().any(|&e| !edge_points[mesh.edge_index(e)].is_empty()) || !face_points[f.index()].is_empty() || !face_segments[f.index()].is_empty()).collect();
        let pieces: Vec<Result<Vec<[usize; 3]>, String>> = {
            use rayon::prelude::*;
            split.par_iter().map(|&f| split_face(mesh, f, &nodes, &edge_points, &face_points[f.index()], &face_segments[f.index()])).collect()
        };
        let mut pieces_of: Vec<Option<Vec<[usize; 3]>>> = vec![None; mesh.faces.slots()];
        for (&f, p) in split.iter().zip(pieces) {
            pieces_of[f.index()] = Some(p?);
        }
        let mut triangles = Vec::with_capacity(faces.len() + 4 * split.len());
        let mut triangle_face = Vec::with_capacity(triangles.capacity());
        for f in faces {
            match pieces_of[f.index()].take() {
                None => {
                    triangles.push(mesh.corners(f).map(|v| v.index()));
                    triangle_face.push(f);
                }
                Some(pieces) => {
                    for t in pieces {
                        triangles.push(t);
                        triangle_face.push(f);
                    }
                }
            }
        }

        let _ = constrained;
        Self::assemble(layout, nodes.positions, nodes.origins, triangles, triangle_face, arc_vertices, corner_vertices)
    }

    /// The cut from its triangles (counterclockwise, each in a face of the mesh) and the vertices of its arcs and corners:
    /// its edges, and every triangle assigned to its patch (the region to the left of the patch's sides).
    #[allow(clippy::too_many_arguments)]
    pub fn assemble(layout: &Layout, positions: Vec<V3>, origins: Vec<Point>, triangles: Vec<[usize; 3]>, triangle_face: Vec<Face>, arc_vertices: Vec<Vec<usize>>, corner_vertices: Vec<usize>) -> Result<Self, String> {
        let constrained: Set<(usize, usize)> = arc_vertices.iter().flat_map(|v| v.windows(2).map(|w| (w[0].min(w[1]), w[0].max(w[1])))).collect();
        let mut halfedges: Map<(usize, usize), usize> = Map::default();
        for (t, tri) in triangles.iter().enumerate() {
            for i in 0..3 {
                if halfedges.insert((tri[i], tri[(i + 1) % 3]), t).is_some() {
                    return Err(format!("the cut is not manifold at edge ({}, {})", tri[i], tri[(i + 1) % 3]));
                }
            }
        }
        for &(u, v) in &constrained {
            if !halfedges.contains_key(&(u, v)) && !halfedges.contains_key(&(v, u)) {
                return Err(format!("an arc piece ({u}, {v}) is missing from the cut (arcs overlap)"));
            }
        }

        // Patches: the components between the arcs, each named by the arcs that it lies to the left of.
        let mut component = vec![usize::MAX; triangles.len()];
        let mut count = 0;
        for start in 0..triangles.len() {
            if component[start] != usize::MAX {
                continue;
            }
            component[start] = count;
            let mut stack = vec![start];
            while let Some(t) = stack.pop() {
                let tri = triangles[t];
                for i in 0..3 {
                    let (u, v) = (tri[i], tri[(i + 1) % 3]);
                    if constrained.contains(&(u.min(v), u.max(v))) {
                        continue;
                    }
                    if let Some(&n) = halfedges.get(&(v, u))
                        && component[n] == usize::MAX
                    {
                        component[n] = count;
                        stack.push(n);
                    }
                }
            }
            count += 1;
        }
        let mut patch_of_component = vec![usize::MAX; count];
        for (p, sides) in layout.patches.iter().enumerate() {
            for side in sides {
                let vertices = &arc_vertices[side.arc];
                for k in 0..vertices.len() - 1 {
                    let (u, v) = if side.forward { (vertices[k], vertices[k + 1]) } else { (vertices[vertices.len() - 1 - k], vertices[vertices.len() - 2 - k]) };
                    let Some(&t) = halfedges.get(&(u, v)) else {
                        return Err(format!("patch {p}: no triangle to the left of arc {} (the layout may be oriented against the surface)", side.arc));
                    };
                    let c = component[t];
                    if patch_of_component[c] != usize::MAX && patch_of_component[c] != p {
                        return Err(format!("patches {} and {p} are not separated by the arcs", patch_of_component[c]));
                    }
                    patch_of_component[c] = p;
                }
            }
        }
        if patch_of_component.contains(&usize::MAX) {
            return Err("a region between the arcs belongs to no patch".into());
        }
        let triangle_patch: Vec<usize> = component.iter().map(|&c| patch_of_component[c]).collect();
        let mut patch_triangles = vec![vec![]; layout.patches.len()];
        for (t, &p) in triangle_patch.iter().enumerate() {
            patch_triangles[p].push(t);
        }
        let mut components_of_patch = vec![0; layout.patches.len()];
        for &p in &patch_of_component {
            components_of_patch[p] += 1;
        }
        if let Some(p) = components_of_patch.iter().position(|&c| c != 1) {
            return Err(format!("patch {p} has {} regions", components_of_patch[p]));
        }
        Ok(Self { positions, origins, triangles, triangle_face, triangle_patch, patch_triangles, arc_vertices, corner_vertices, halfedges, constrained })
    }

    /// The length of the polyline through `vertices`.
    pub fn length(&self, vertices: &[usize]) -> f64 {
        vertices.windows(2).map(|w| (self.positions[w[1]] - self.positions[w[0]]).norm()).sum()
    }

    /// The vertices of a side of a patch, from its start to its end.
    pub fn side_vertices(&self, side: crate::layout::Side) -> Vec<usize> {
        let mut v = self.arc_vertices[side.arc].clone();
        if !side.forward {
            v.reverse();
        }
        v
    }

    /// The surface point at barycentric coordinates `b` over the vertices of triangle `t`.
    pub fn point_in(&self, mesh: &Mesh, t: usize, b: [f64; 3]) -> Point {
        let f = self.triangle_face[t];
        let mut c = [0.; 3];
        for (k, &v) in self.triangles[t].iter().enumerate() {
            let o = self.origins[v].bary_in(mesh, f).expect("a vertex of a triangle lies in its face");
            for i in 0..3 {
                c[i] += b[k] * o[i];
            }
        }
        Point::from_bary(mesh, f, c, 1e-14)
    }

    /// The surface point at `s` from vertex `u` to vertex `v` of triangle `t`.
    pub fn point_on(&self, mesh: &Mesh, t: usize, u: usize, v: usize, s: f64) -> Point {
        let tri = self.triangles[t];
        let mut b = [0.; 3];
        b[tri.iter().position(|&x| x == u).expect("u is a vertex of t")] = 1. - s;
        b[tri.iter().position(|&x| x == v).expect("v is a vertex of t")] = s;
        self.point_in(mesh, t, b)
    }
}

/// The constrained Delaunay triangulation of face `f` with its points and arc pieces.
fn split_face(mesh: &Mesh, f: Face, nodes: &Nodes, edge_points: &[Vec<(f64, usize)>], inner: &[usize], segments: &[(usize, usize)]) -> Result<Vec<[usize; 3]>, String> {
    let face = mesh.corners(f).map(|v| v.index());
    let sides = mesh.sides(f);
    let [p0, p1, p2] = mesh.corner_positions(f);
    let ex = (p1 - p0).normalize();
    let ey = (p1 - p0).cross(&(p2 - p0)).cross(&ex).normalize();
    let corners2 = [p0, p1, p2].map(|p| ((p - p0).dot(&ex), (p - p0).dot(&ey)));
    let flat = |v: usize| -> (f64, f64) {
        let b = nodes.origins[v].bary_in(mesh, f).expect("a node of this face");
        (b[0] * corners2[0].0 + b[1] * corners2[1].0 + b[2] * corners2[2].0, b[0] * corners2[0].1 + b[1] * corners2[1].1 + b[2] * corners2[2].1)
    };
    // The boundary: the corners and the points of the sides, in order; and per node the sides it lies on.
    let mut boundary = vec![];
    let mut sides_of: Map<usize, u8> = Map::default();
    for (i, &corner) in face.iter().enumerate() {
        boundary.push(corner);
        *sides_of.entry(corner).or_default() |= (1 << i) | (1 << ((i + 2) % 3));
        let e = sides[i];
        let reversed = mesh.root(e).index() != corner;
        let mut points: Vec<(f64, usize)> = edge_points[mesh.edge_index(e)].iter().map(|&(t, v)| (if reversed { 1. - t } else { t }, v)).collect();
        points.sort_by(|a, b| a.0.total_cmp(&b.0));
        for (_, v) in points {
            boundary.push(v);
            *sides_of.entry(v).or_default() |= 1 << i;
        }
    }
    let mut cdt = ConstrainedDelaunayTriangulation::<Point2<f64>>::new();
    let mut node_of: Map<usize, usize> = Map::default();
    let mut handle: Map<usize, spade::handles::FixedVertexHandle> = Map::default();
    for &v in boundary.iter().chain(inner) {
        let (x, y) = flat(v);
        let h = cdt.insert(Point2::new(x, y)).map_err(|e| format!("face {f}: {e:?}"))?;
        if let Some(&w) = node_of.get(&h.index())
            && w != v
        {
            return Err(format!("face {f}: points {w} and {v} coincide"));
        }
        node_of.insert(h.index(), v);
        handle.insert(v, h);
    }
    let pieces = (0..boundary.len()).map(|k| (boundary[k], boundary[(k + 1) % boundary.len()]));
    for (u, v) in pieces.chain(segments.iter().copied()) {
        let (a, b) = (handle[&u], handle[&v]);
        if a == b {
            continue;
        }
        if !cdt.can_add_constraint(a, b) {
            if std::env::var_os("QUADMESHER_DEBUG").is_some() {
                eprintln!("face {f}: corners {:?}", corners2);
                for &w in boundary.iter().chain(inner) {
                    eprintln!("  node {w} at {:?} ({:?})", flat(w), nodes.origins[w]);
                }
                for &(x, y) in segments {
                    eprintln!("  segment {x} -> {y}");
                }
            }
            return Err(format!("face {f}: arcs cross between points {u} and {v}"));
        }
        cdt.add_constraint(a, b);
    }
    let mut result = vec![];
    for t in cdt.inner_faces() {
        let tri = t.vertices().map(|h| node_of[&h.fix().index()]);
        let shared = tri.iter().fold(0b111_u8, |m, v| m & sides_of.get(v).copied().unwrap_or(0));
        if shared != 0 {
            // (Three points on one side: a sliver from rounding.)
            continue;
        }
        result.push(tri);
    }
    Ok(result)
}

/// The point at `fraction` of the length along a polyline of the cut.
pub fn at_length(cut: &Cut, vertices: &[usize], fraction: f64) -> V3 {
    let total = cut.length(vertices);
    let target = fraction * total;
    let mut walked = 0.;
    for w in vertices.windows(2) {
        let (a, b) = (cut.positions[w[0]], cut.positions[w[1]]);
        let l = (b - a).norm();
        if walked + l >= target && l > 0. {
            return a + (b - a) * ((target - walked) / l);
        }
        walked += l;
    }
    cut.positions[*vertices.last().unwrap()]
}
