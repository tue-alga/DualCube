//! Quad layouts on a surface: corners, arcs and patches.

use crate::{
    Map, V3,
    mesh::{Mesh, Triangles},
    surface::Point,
};

/// A side of a patch: an arc, traversed forward (from its first corner to its second) or backward.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Side {
    pub arc: usize,
    pub forward: bool,
}

#[derive(Clone, Debug)]
pub struct Arc {
    /// Its first and last corner.
    pub ends: [usize; 2],
    /// From its first corner to its last (both included); consecutive points share a face.
    pub points: Vec<Point>,
}

#[derive(Clone, Debug)]
pub struct Layout {
    pub corners: Vec<Point>,
    pub arcs: Vec<Arc>,
    /// Per patch, its four sides counterclockwise (the patch to the left of each side).
    pub patches: Vec<[Side; 4]>,
}

impl Side {
    /// The corner where this side starts.
    pub fn start(&self, layout: &Layout) -> usize {
        layout.arcs[self.arc].ends[if self.forward { 0 } else { 1 }]
    }

    pub fn end(&self, layout: &Layout) -> usize {
        layout.arcs[self.arc].ends[if self.forward { 1 } else { 0 }]
    }
}

impl Layout {
    /// A layout from polygons (as in an OBJ file): its corners are the vertices whose valence is not two, and its arcs
    /// the chains between them. Every position is projected onto the surface; coordinates within `snap` (barycentric)
    /// of an edge or a vertex are moved onto it.
    pub fn from_polygons(mesh: &Mesh, positions: &[V3], polygons: &[Vec<usize>], snap: f64) -> Result<Self, String> {
        let locator = mesh.bvh();
        let points: Vec<Point> = positions
            .iter()
            .map(|&p| {
                let (f, b) = locator.closest(p).ok_or("a point has no closest face")?;
                Ok(Point::from_bary(mesh, f, b, snap))
            })
            .collect::<Result<_, String>>()?;
        let mut neighbors: Vec<Vec<usize>> = vec![vec![]; positions.len()];
        for polygon in polygons {
            for k in 0..polygon.len() {
                let (a, b) = (polygon[k], polygon[(k + 1) % polygon.len()]);
                if !neighbors[a].contains(&b) {
                    neighbors[a].push(b);
                }
                if !neighbors[b].contains(&a) {
                    neighbors[b].push(a);
                }
            }
        }
        let mut corner_of: Map<usize, usize> = Map::default();
        let mut corners = vec![];
        for v in 0..positions.len() {
            if !neighbors[v].is_empty() && neighbors[v].len() != 2 {
                corner_of.insert(v, corners.len());
                corners.push(points[v]);
            }
        }
        let mut arcs: Vec<Arc> = vec![];
        // (Every layout edge is in one arc: keyed by its first edge from either end.)
        let mut arc_of: Map<(usize, usize), (usize, bool)> = Map::default();
        let mut patches = vec![];
        for (p, polygon) in polygons.iter().enumerate() {
            let n = polygon.len();
            let Some(first) = (0..n).find(|&k| corner_of.contains_key(&polygon[k])) else {
                return Err(format!("polygon {p} has no corner"));
            };
            let mut sides = vec![];
            let mut k = first;
            loop {
                let mut chain = vec![polygon[k]];
                let mut j = (k + 1) % n;
                while !corner_of.contains_key(&polygon[j]) {
                    chain.push(polygon[j]);
                    j = (j + 1) % n;
                }
                chain.push(polygon[j]);
                let key = (chain[0], chain[1]);
                let side = if let Some(&(a, forward)) = arc_of.get(&key) {
                    Side { arc: a, forward }
                } else {
                    let a = arcs.len();
                    arcs.push(Arc { ends: [corner_of[&chain[0]], corner_of[&chain[chain.len() - 1]]], points: chain.iter().map(|&v| points[v]).collect() });
                    arc_of.insert(key, (a, true));
                    arc_of.insert((chain[chain.len() - 1], chain[chain.len() - 2]), (a, false));
                    Side { arc: a, forward: true }
                };
                sides.push(side);
                k = j;
                if k == first {
                    break;
                }
            }
            let sides: [Side; 4] = sides.try_into().map_err(|s: Vec<Side>| format!("polygon {p} has {} sides, not 4", s.len()))?;
            patches.push(sides);
        }
        // (Points that share no face are joined by the shortest path between them.)
        let mut joined_paths = 0;
        for (a, arc) in arcs.iter_mut().enumerate() {
            let mut points = vec![arc.points[0]];
            for w in arc.points.windows(2) {
                let f = w[0].faces(mesh);
                if w[1].faces(mesh).iter().any(|g| f.contains(g)) {
                    points.push(w[1]);
                    continue;
                }
                let path = crate::geodesic::connect(mesh, w[0], w[1]).ok_or_else(|| format!("arc {a}: no path between {:?} and {:?}", w[0], w[1]))?;
                points.extend(path.into_iter().skip(1));
                joined_paths += 1;
            }
            arc.points = points;
        }
        if joined_paths > 0 {
            eprintln!("joined {joined_paths} pairs of points by shortest paths");
        }
        // (Spikes, where an arc goes out and comes back to the same position, and repeated points are removed.)
        // (Within a thousandth of the mean edge, points are the same.)
        let eps = 1e-3 * mesh.mean_edge_length();
        let mut spikes = 0;
        for arc in &mut arcs {
            // (An arc from a corner back to itself comes back to its first point at its end: that is no spike.)
            let first = usize::from(arc.ends[0] == arc.ends[1]);
            let mut kept: Vec<Point> = vec![];
            for (k, &p) in arc.points.iter().enumerate() {
                let last = k + 1 == arc.points.len();
                let q = p.position(mesh);
                if let Some(prev) = kept.last()
                    && (prev.position(mesh) - q).norm() <= eps
                {
                    if last {
                        kept.pop();
                        kept.push(p);
                    }
                    continue;
                }
                // (Back at a point of the last few: the loop since is removed.)
                if let Some(i) = (kept.len().saturating_sub(32).max(first)..kept.len().saturating_sub(1)).rev().find(|&i| (kept[i].position(mesh) - q).norm() <= eps) {
                    kept.truncate(i + 1);
                    if last {
                        kept.pop();
                        kept.push(p);
                    }
                    spikes += 1;
                    continue;
                }
                kept.push(p);
            }
            // (Only where the cleaned arc still runs through faces, from one end to the other.)
            let joined = kept.windows(2).all(|w| {
                let f = w[0].faces(mesh);
                w[1].faces(mesh).iter().any(|g| f.contains(g))
            });
            if joined && kept.len() >= 2 {
                arc.points = kept;
            }
        }
        if spikes > 0 {
            eprintln!("removed {spikes} spikes from the arcs");
        }
        Ok(Self { corners, arcs, patches })
    }

    /// Per arc, the patch to its left (it is a forward side of it) and to its right, with the index of that side.
    pub fn arc_patches(&self) -> Vec<[Option<(usize, usize)>; 2]> {
        let mut result = vec![[None, None]; self.arcs.len()];
        for (p, sides) in self.patches.iter().enumerate() {
            for (k, side) in sides.iter().enumerate() {
                result[side.arc][if side.forward { 0 } else { 1 }] = Some((p, k));
            }
        }
        result
    }

    /// The layout as polygons: per patch the points of its sides, as positions on `mesh`.
    pub fn polygons(&self, mesh: &Mesh) -> (Vec<V3>, Vec<Vec<usize>>) {
        let mut positions: Vec<V3> = self.corners.iter().map(|p| p.position(mesh)).collect();
        let mut inner: Vec<Vec<usize>> = vec![];
        for arc in &self.arcs {
            let start = positions.len();
            positions.extend(arc.points[1..arc.points.len() - 1].iter().map(|p| p.position(mesh)));
            inner.push((start..positions.len()).collect());
        }
        let polygons = self
            .patches
            .iter()
            .map(|sides| {
                let mut polygon = vec![];
                for side in sides {
                    polygon.push(side.start(self));
                    if side.forward {
                        polygon.extend(inner[side.arc].iter().copied());
                    } else {
                        polygon.extend(inner[side.arc].iter().rev().copied());
                    }
                }
                polygon
            })
            .collect();
        (positions, polygons)
    }

    /// The same layout with every patch reversed (for a layout oriented against the surface).
    pub fn reversed(&self) -> Self {
        let patches = self.patches.iter().map(|sides| [3, 2, 1, 0].map(|k| Side { arc: sides[k].arc, forward: !sides[k].forward })).collect();
        Self { corners: self.corners.clone(), arcs: self.arcs.clone(), patches }
    }
}
