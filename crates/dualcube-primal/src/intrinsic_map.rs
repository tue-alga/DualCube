//! The polycube map on the exact intrinsic triangulation of a layout (see `straighten::Exact`): every patch is the set of
//! intrinsic triangles between the paths of its polycube face. Every path gets a vertex at its middle (by intrinsic arc
//! length), and every chord (an edge between two path vertices that is not on a path) is split, so no triangle has all
//! its corners on the boundary. The boundary goes onto the polycube face by intrinsic arc length (each half of a path
//! onto half of its polycube edge), and the inside by mean value weights
//! ([Floater 2003](https://doi.org/10.1016/S0167-8396(03)00002-5)): they are positive and the boundary is convex, so
//! the map has no folds (Tutte, Floater). Also: the distortion of that map (exact, per intrinsic triangle). It is quick
//! (a sparse system per patch, in parallel), and is used for the distortion term of the quality, for the center loops
//! (see `Layout::center_lines`) and for the quad mesh (see `inverse_map`).
//!
//! Every patch is mapped on its own: the flips, splits and the system of a patch only involve its triangles, and its map
//! goes into the unit square of its face (see `Square`), whatever the size of the polycube. So the distortion alone
//! (see `Layout::intrinsic_distortion`) reuses the map of every patch whose triangles it mapped before: a mutation of a
//! layout changes a few patches.

use crate::double::{Double, solve_sparse};
use crate::inverse_map::Square;
use crate::layout::Layout;
use crate::straighten::{Exact, Failure};
use dualcube_dual::prelude::*;
use faer::linalg::solvers::Solve;
use faer::sparse::{SparseColMat, Triplet};
use mehsh::intrinsic::{InputMesh, Intrinsic};
use orx_parallel::{IntoParIter, ParIter};
use std::sync::{Arc, LazyLock, Mutex, PoisonError};

// At most this symmetric Dirichlet energy per triangle (as `mesher-quad`'s map distortion).
const CAP: f64 = 10.;

// The maps of patches, by a fingerprint of everything one is made of (see `map_patches`). (At most this many triangles
// kept.)
const KEPT_TRIANGLES: usize = 2_000_000;
type Kept = Mutex<(HashMap<u128, Arc<PatchMap>>, usize)>;
static KEPT: LazyLock<Kept> = LazyLock::new(|| Mutex::new((HashMap::default(), 0)));

// A fingerprint of the numbers written to it: two 64-bit states, each word mixed into both (a multiply and xor-shift
// per word, as `splitmix64` finishes; with different constants, so they are independent), in order.
struct Fingerprint(u64, u64);

impl Fingerprint {
    fn new() -> Self {
        Self(0x243f_6a88_85a3_08d3, 0x1319_8a2e_0370_7344)
    }

    fn add(&mut self, x: u64) {
        let mix = |mut z: u64, m: u64| {
            z = (z ^ (z >> 31)).wrapping_mul(m);
            z ^ (z >> 29)
        };
        self.0 = mix(self.0.rotate_left(23) ^ x, 0xbf58_476d_1ce4_e5b9);
        self.1 = mix(self.1.rotate_left(41).wrapping_add(x), 0x94d0_49bb_1331_11eb);
    }

    fn finish(&self) -> u128 {
        (u128::from(self.0) << 64) | u128::from(self.1)
    }
}

/// The polycube map of a layout on its intrinsic triangulation (see the module doc).
#[derive(Clone, Debug)]
pub struct IntrinsicMap {
    /// The triangulation the map is on: the exact intrinsic triangulation of the layout, its paths split at their
    /// middles and its chords split.
    pub triangulation: Intrinsic,
    /// The vertex at the middle of every path (in the order of `Layout::polycube_edges`); it goes onto the middle of
    /// its polycube edge.
    pub midpoints: Vec<usize>,
    /// Every path, by its halfedges (in the order of `Layout::polycube_edges`).
    pub paths: Vec<Vec<usize>>,
    /// The patch (polycube face) of the face of every halfedge.
    pub patch: Vec<Option<FaceKey<POLYCUBE>>>,
    /// Every intrinsic triangle (by its vertices, counter-clockwise), with its polycube face.
    pub triangles: Vec<([usize; 3], FaceKey<POLYCUBE>)>,
    /// The lengths of the sides of every triangle (side `k` from vertex `k` to `k + 1`).
    pub lengths: Vec<[f64; 3]>,
    /// The position of every vertex on the polycube.
    pub image: Vec<Vector3D>,
    /// The area-weighted mean symmetric Dirichlet energy of the map (see `distortion`), and its flipped triangles.
    pub distortion: f64,
    pub flipped: usize,
    /// The input of the triangulation (see `Intrinsic::locate_on_input`).
    pub input: Arc<InputMesh<INPUT>>,
}

// A triangle of a patch, as the distortion needs it: its area, the Jacobian of its map into the unit square of the
// patch (its columns, in a frame of the triangle with its first side along the first axis; `None` if the triangle is
// degenerate), and twice the signed area of its image there.
#[derive(Clone, Copy)]
struct Piece {
    area: f64,
    jacobian: Option<[[f64; 2]; 2]>,
    signed: f64,
}

impl Piece {
    // The piece of the triangle with side lengths `l` (side k from vertex k to k + 1) and corners `p` in the unit square.
    fn new(l: [f64; 3], p: [[f64; 2]; 3]) -> Self {
        let area = heron(l);
        let (e1, e2) = ([p[1][0] - p[0][0], p[1][1] - p[0][1]], [p[2][0] - p[0][0], p[2][1] - p[0][1]]);
        // The triangle in the plane: vertex 0 at the origin, vertex 1 on the x axis, vertex 2 at (x2, y2).
        // (Without cancellation: the height from the area.)
        let x2 = (l[0] + (l[2] - l[1]) * (l[2] + l[1]) / l[0]) / 2.;
        let y2 = 2. * area / l[0];
        // (J = E A^-1 with A = [[l0, x2], [0, y2]] and E = [e1 e2].)
        let jacobian = (l[0] > 0. && y2 > 0.).then(|| {
            let c1 = [e1[0] / l[0], e1[1] / l[0]];
            [c1, [(e2[0] - x2 * c1[0]) / y2, (e2[1] - x2 * c1[1]) / y2]]
        });
        Self { area, jacobian, signed: e1[0] * e2[1] - e1[1] * e2[0] }
    }
}

// The map of one patch in the unit square of its face (see `Square`), as the distortion needs it: its triangles, in the
// order of their smallest halfedges.
struct PatchMap {
    pieces: Vec<Piece>,
}

/// The area-weighted mean symmetric Dirichlet energy, (s1^2 + s2^2 + 1/s1^2 + 1/s2^2) / 4 with the singular values s1 and
/// s2 of the map of a triangle (1 if isometric; at most `CAP`), the image scaled to the area of the surface; and the
/// number of flipped triangles (facing against their polycube face). Flipped and degenerate triangles are left out of
/// the mean. Of the maps of the patches, onto their faces of `polycube`.
fn distortion(polycube: &Mesh<POLYCUBE>, maps: &[(FaceKey<POLYCUBE>, Arc<PatchMap>)]) -> (f64, usize) {
    // The sides of the unit square of every face (see `Square`), and how its normal is turned to the face's.
    let squares = maps
        .iter()
        .map(|&(face, _)| {
            let corners = polycube.edges(face).map(|e| polycube.position(polycube.root(e))).collect_vec();
            let (u, w) = (corners[1] - corners[0], corners[3] - corners[0]);
            (u, w, u.cross(&w).dot(&polycube.normal(face)))
        })
        .collect_vec();
    let rest_area = maps.iter().flat_map(|(_, map)| &map.pieces).map(|piece| piece.area).sum::<f64>();
    let image_area = maps.iter().zip(&squares).map(|((_, map), (u, w, _))| u.cross(w).norm() * map.pieces.iter().map(|piece| piece.signed.abs() / 2.).sum::<f64>()).sum::<f64>();
    let scale = (rest_area / image_area.max(1e-300)).sqrt();
    let (mut energy, mut weight, mut flipped) = (0., 0., 0);
    for ((_, map), &(u, w, turn)) in maps.iter().zip(&squares) {
        let (u, w) = (u * scale, w * scale);
        for piece in &map.pieces {
            if piece.signed * turn <= 0. {
                flipped += 1;
                continue;
            }
            let Some([c1, c2]) = piece.jacobian else {
                continue;
            };
            // (The Jacobian onto the face, by its columns: their Frobenius norm and determinant.)
            let (j1, j2) = (u * c1[0] + w * c1[1], u * c2[0] + w * c2[1]);
            let frobenius = j1.norm_squared() + j2.norm_squared();
            let det = j1.cross(&j2).norm();
            if !(det > 0.) {
                continue;
            }
            energy += piece.area * ((frobenius + frobenius / (det * det)) / 4.).min(CAP);
            weight += piece.area;
        }
    }
    (energy / weight.max(1e-300), flipped)
}

// The area of a triangle with these side lengths (without cancellation, see `mehsh::intrinsic::triangle_area`).
fn heron([a, b, c]: [f64; 3]) -> f64 {
    mehsh::intrinsic::triangle_area(a, b, c)
}

impl Layout {
    /// The layout's polycube with the lengths of its paths (see `Polycube::resize`).
    #[must_use]
    pub fn resized_polycube(&self) -> Mesh<POLYCUBE> {
        let mut polycube = (*self.polycube_ref).clone();
        polycube.resize(&self.dual_ref, Some(self));
        polycube.structure
    }

    /// The polycube map on the intrinsic triangulation of the layout (see the module doc), onto `polycube` (the
    /// layout's polycube with the lengths of its paths). `None` if the layout has no exact state or a patch is not a
    /// disk bounded by its four paths.
    #[must_use]
    pub fn intrinsic_polycube_map(&self, polycube: &Mesh<POLYCUBE>) -> Option<IntrinsicMap> {
        let polycube_edges = self.polycube_edges();
        let exact = self.current_exact(&polycube_edges).ok()?;
        intrinsic_map(&exact, &polycube_edges, &self.polycube_ref.structure, polycube).ok()
    }

    /// The distortion of the polycube map onto `polycube` and its flipped triangles (as `IntrinsicMap::distortion` and
    /// `IntrinsicMap::flipped`), reusing the maps of patches mapped before (see the module doc).
    #[must_use]
    pub fn intrinsic_distortion(&self, polycube: &Mesh<POLYCUBE>) -> Option<(f64, usize)> {
        let polycube_edges = self.polycube_edges();
        let Exact { intrinsic, triangulation, paths, .. } = self.current_exact(&polycube_edges).ok()?;
        let mapped = map_patches(&intrinsic, triangulation, paths, &polycube_edges, &self.polycube_ref.structure, true).ok()?;
        Some(distortion(polycube, &mapped.maps))
    }
}

// The path of every polycube edge in `polycube_edges`.
pub(crate) fn path_index(polycube_edges: &[EdgeKey<POLYCUBE>]) -> HashMap<EdgeKey<POLYCUBE>, usize> {
    polycube_edges.iter().enumerate().map(|(p, &e)| (e, p)).collect()
}

// The halfedges of a polycube edge (from its root), with its face to their left: its path, or that of its twin
// reversed (see `path_index`).
pub(crate) fn side(t: &Intrinsic, paths: &[Vec<usize>], index: &HashMap<EdgeKey<POLYCUBE>, usize>, structure: &Mesh<POLYCUBE>, edge: EdgeKey<POLYCUBE>) -> Vec<usize> {
    match index.get(&edge) {
        Some(&p) => paths[p].clone(),
        None => paths[index[&structure.twin(edge)]].iter().rev().map(|&h| t.twin(h)).collect(),
    }
}

pub(crate) fn intrinsic_map(exact: &Exact, polycube_edges: &[EdgeKey<POLYCUBE>], structure: &Mesh<POLYCUBE>, polycube: &Mesh<POLYCUBE>) -> Result<IntrinsicMap, Failure> {
    let Mapped { t, midpoints, paths, patch: patch_of, sides, free, maps } = map_patches(&exact.intrinsic, exact.triangulation.clone(), exact.paths.clone(), polycube_edges, structure, false)?;
    let fail = |reason: &str| {
        debug!("intrinsic_polycube_map: {reason}");
        Failure
    };
    // The boundary: every half of a side by intrinsic arc length, from its corner to the middle of its polycube edge
    // and on to the next corner (as in the unit square, see `map_patches`); the inside from the unit square.
    let middle_of: HashSet<usize> = midpoints.iter().copied().collect();
    let mut image: Vec<Option<Vector3D>> = vec![None; t.vertices()];
    for (face, halfedges) in &sides {
        let corners = structure.edges(*face).map(|e| polycube.position(polycube.root(e))).collect_vec();
        for (k, side) in halfedges.iter().enumerate() {
            let (from, to) = (corners[k], corners[(k + 1) % 4]);
            let middle = (from + to) / 2.;
            let split = side.iter().position(|&h| middle_of.contains(&t.tip(h))).ok_or_else(|| fail("a side has no middle"))?;
            for (half, a, b) in [(&side[..=split], from, middle), (&side[split + 1..], middle, to)] {
                let total = half.iter().map(|&h| t.length(h)).sum::<f64>();
                let mut along = 0.;
                image[t.root(half[0])] = Some(a);
                for (i, &h) in half.iter().enumerate() {
                    along += t.length(h);
                    image[t.tip(h)] = Some(if i + 1 == half.len() { b } else { a + (b - a) * (along / total) });
                }
            }
        }
    }
    let squares = sides.iter().map(|&(face, _)| Square::new(polycube, face).ok_or_else(|| fail("a patch has no square"))).collect::<Result<Vec<_>, _>>()?;
    for (v, unit) in free.iter().enumerate() {
        if let Some(unit) = unit {
            image[v] = Some(squares[patch_of[t.out(v)] as usize].point(*unit));
        }
    }
    let image = image.into_iter().map(|p| p.expect("every vertex is mapped")).collect_vec();
    // (Diagnostics: images far outside the polycube mean the map is broken.)
    let corners = structure.vert_ids().into_iter().map(|v| polycube.position(v)).collect_vec();
    let (lo, hi) = corners.iter().fold((Vector3D::repeat(f64::INFINITY), Vector3D::repeat(f64::NEG_INFINITY)), |(lo, hi), p| (lo.inf(p), hi.sup(p)));
    let margin = 0.01 * (hi - lo).norm();
    let outside = image.iter().filter(|p| (0..3).any(|d| !(p[d] >= lo[d] - margin && p[d] <= hi[d] + margin))).count();
    if outside > 0 {
        warn!("intrinsic_polycube_map: {outside} of {} vertices mapped outside the polycube (box {lo:?} to {hi:?})", image.len());
    }

    // The triangles (by their smallest halfedges), and the distortion of their map.
    let (mut triangles, mut lengths, mut patch) = (vec![], vec![], vec![None; t.halfedges()]);
    for f in (0..t.halfedges()).filter(|&h| h < t.next(h) && h < t.prev(h)) {
        let face = sides[patch_of[f] as usize].0;
        triangles.push((t.face(f).map(|h| t.root(h)), face));
        lengths.push(t.face(f).map(|h| t.length(h)));
        for h in t.face(f) {
            patch[h] = Some(face);
        }
    }
    let (distortion, flipped) = distortion(polycube, &maps);
    Ok(IntrinsicMap { triangulation: t, midpoints, paths, patch, triangles, lengths, image, distortion, flipped, input: exact.intrinsic.clone() })
}

// The patches of a layout mapped (see `map_patches`): the triangulation with its paths split at their middles (and the
// chords of the patches mapped here split), the patch (its index in `sides`) of every halfedge, the sides of every
// polycube face, the point in the unit square of every free vertex mapped here, and the map of every patch.
struct Mapped {
    t: Intrinsic,
    midpoints: Vec<usize>,
    paths: Vec<Vec<usize>>,
    patch: Vec<u32>,
    sides: Vec<(FaceKey<POLYCUBE>, [Vec<usize>; 4])>,
    free: Vec<Option<[f64; 2]>>,
    maps: Vec<(FaceKey<POLYCUBE>, Arc<PatchMap>)>,
}

// Map the patches of the triangulation `t` of a layout with its `paths` (see the module doc), every one into the unit
// square of its face; with `reuse`, a patch mapped before (with the same triangles, by a fingerprint) is taken from
// `KEPT`, and is not refined here.
fn map_patches(input_mesh: &Arc<InputMesh<INPUT>>, mut t: Intrinsic, mut paths: Vec<Vec<usize>>, polycube_edges: &[EdgeKey<POLYCUBE>], structure: &Mesh<POLYCUBE>, reuse: bool) -> Result<Mapped, Failure> {
    let fail = |reason: &str| {
        debug!("intrinsic_polycube_map: {reason}");
        Failure
    };
    let input = &input_mesh.triangulation;
    let (base_halfedges, base_vertices) = (t.halfedges(), t.vertices());
    // A vertex at the middle of every path (near it: see `Intrinsic::placed`).
    let mut midpoints = vec![];
    for path in &mut paths {
        let half = path.iter().map(|&h| t.length(h)).sum::<f64>() / 2.;
        // (The step that reaches the middle, and the length before it.)
        let (mut before, mut start) = (0., 0.);
        let k = path.iter().position(|&h| {
            start = before;
            before += t.length(h);
            before >= half
        });
        let k = k.ok_or_else(|| fail("a path has no length"))?;
        let (h, tip) = (path[k], t.tip(path[k]));
        let m = t.split_edge(input, h, t.placed(h, (half - start) / t.length(h)));
        path.insert(k + 1, t.halfedge(m, tip).ok_or_else(|| fail("a split path edge has no second half"))?);
        midpoints.push(m);
    }
    let mut on_path = vec![false; t.halfedges()];
    let mut on_boundary = vec![false; t.vertices()];
    for &h in paths.iter().flatten() {
        on_path[h] = true;
        on_path[t.twin(h)] = true;
        on_boundary[t.root(h)] = true;
        on_boundary[t.tip(h)] = true;
    }

    // The patch of every halfedge, by flood fill from the sides of every polycube face.
    let index = path_index(polycube_edges);
    let mut patch = vec![u32::MAX; t.halfedges()];
    let mut sides: Vec<(FaceKey<POLYCUBE>, [Vec<usize>; 4])> = vec![];
    let mut stack = vec![];
    for (p, face) in structure.face_ids().into_iter().enumerate() {
        let edges = structure.edges(face).collect_array::<4>().ok_or_else(|| fail("a polycube face is not a quadrilateral"))?;
        let halfedges = edges.map(|edge| side(&t, &paths, &index, structure, edge));
        stack.extend(halfedges.iter().flatten().copied());
        while let Some(h) = stack.pop() {
            match patch[h] {
                u32::MAX => {}
                q if q == p as u32 => continue,
                _ => return Err(fail("two patches meet across a non-path edge")),
            }
            for k in t.face(h) {
                patch[k] = p as u32;
                if !on_path[k] {
                    stack.push(t.twin(k));
                }
            }
        }
        sides.push((face, halfedges));
    }
    if patch.contains(&u32::MAX) {
        return Err(fail("not every triangle lies in a patch"));
    }
    // The triangles of every patch, by their smallest halfedges, in order.
    let faces_of = |t: &Intrinsic, patch: &[u32]| {
        let mut faces = vec![vec![]; sides.len()];
        for f in (0..t.halfedges()).filter(|&h| h < t.next(h) && h < t.prev(h)) {
            faces[patch[f] as usize].push(f);
        }
        faces
    };

    // The patches mapped before: by everything a patch's map is made of, so that the same fingerprint means the same
    // map (its sides, and every halfedge of its triangles: its twin, its root and its length). Halfedges and vertices
    // added here by their places among those added, as these follow the order of the paths. (Flips, splits and the
    // system of a patch go in the order of the halfedges and vertices of the patch, which is that of their numbers
    // wherever they are added.) (The map is intrinsic: how the triangles lie over the input only enters the lengths of
    // the edges split here, and only by rounding.)
    let mut maps: Vec<Option<Arc<PatchMap>>> = vec![None; sides.len()];
    let mut keys = vec![0; sides.len()];
    if reuse {
        let faces = faces_of(&t, &patch);
        let numbered = |x: usize, base: usize| if x < base { x as u64 } else { (1 << 62) | (x - base) as u64 };
        let key = |p: usize| {
            let mut fingerprint = Fingerprint::new();
            fingerprint.add(Arc::as_ptr(input_mesh) as usize as u64);
            for side in &sides[p].1 {
                fingerprint.add(side.len() as u64);
                side.iter().for_each(|&h| fingerprint.add(numbered(h, base_halfedges)));
            }
            for &f in &faces[p] {
                for h in t.face(f) {
                    fingerprint.add(numbered(h, base_halfedges));
                    fingerprint.add(numbered(t.twin(h), base_halfedges));
                    fingerprint.add(numbered(t.root(h), base_vertices));
                    fingerprint.add(t.length(h).to_bits());
                }
            }
            fingerprint.finish()
        };
        keys = (0..sides.len()).collect_vec().into_par().with_pool(pool()).map(key).collect();
        let kept = KEPT.lock().unwrap_or_else(PoisonError::into_inner);
        for (map, key) in maps.iter_mut().zip(&keys) {
            *map = kept.0.get(key).cloned();
        }
    }
    let todo: Vec<bool> = maps.iter().map(Option::is_none).collect();

    // (Delaunay inside the patches, the paths fixed: no triangle is flat, as its long side would not be Delaunay, and
    // the mean value weights are well behaved.)
    // (Mean value weights do not need a Delaunay triangulation, only finite angles: where the flips do not end, the
    // map goes on without.)
    let start = (0..t.halfedges()).filter(|&h| t.edge(h) == h && !on_path[h] && todo[patch[h] as usize]).collect_vec();
    let delaunay = t.make_delaunay_from(start, |e| on_path[e]).is_some();
    if !delaunay {
        debug!("intrinsic_polycube_map: the patches do not become Delaunay; continuing");
    }
    // (Vertices on paths are fixed by the boundary: an edge between two of them that is not on a path is a chord. A
    // triangle with all its vertices on one side would be mapped onto a segment, so every chord is split, at its
    // middle (see `Intrinsic::placed`); its new vertex is free, and so is one end of each of its new edges.)
    let chords = (0..t.halfedges()).filter(|&h| t.edge(h) == h && !on_path[h] && todo[patch[h] as usize] && on_boundary[t.root(h)] && on_boundary[t.tip(h)]).collect_vec();
    for h in chords {
        let p = patch[h];
        t.split_edge(input, h, t.placed(h, 0.5));
        patch.resize(t.halfedges(), p);
        on_boundary.resize(t.vertices(), false);
    }

    // The boundary: every half of a side by intrinsic arc length, from its corner to the middle of its polycube edge
    // and on to the next corner, in the unit square of the face (see `Square`), whose corners are those of the sides in
    // order. (The middle is the same point from both patches of a side.)
    const UNIT: [[f64; 2]; 4] = [[0., 0.], [1., 0.], [1., 1.], [0., 1.]];
    let lerp = |a: [f64; 2], b: [f64; 2], f: f64| [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f];
    let middle_of: HashSet<usize> = midpoints.iter().copied().collect();
    let mut unit: Vec<HashMap<usize, [f64; 2]>> = vec![HashMap::default(); sides.len()];
    for (p, (_, halfedges)) in sides.iter().enumerate().filter(|&(p, _)| todo[p]) {
        let on_square = &mut unit[p];
        for (k, side) in halfedges.iter().enumerate() {
            let (unit_from, unit_to) = (UNIT[k], UNIT[(k + 1) % 4]);
            let unit_middle = lerp(unit_from, unit_to, 0.5);
            let split = side.iter().position(|&h| middle_of.contains(&t.tip(h))).ok_or_else(|| fail("a side has no middle"))?;
            for (half, unit_a, unit_b) in [(&side[..=split], unit_from, unit_middle), (&side[split + 1..], unit_middle, unit_to)] {
                let total = half.iter().map(|&h| t.length(h)).sum::<f64>();
                let mut along = 0.;
                on_square.insert(t.root(half[0]), unit_a);
                for (i, &h) in half.iter().enumerate() {
                    along += t.length(h);
                    on_square.insert(t.tip(h), if i + 1 == half.len() { unit_b } else { lerp(unit_a, unit_b, along / total) });
                }
            }
        }
    }

    // The inside: mean value weights, (tan(alpha / 2) + tan(beta / 2)) / |vu| for the angles alpha and beta at v on
    // both sides of the edge vu, a sparse system per patch (they do not touch), in parallel.
    let mut by_patch: Vec<Vec<usize>> = vec![vec![]; sides.len()];
    for v in (0..t.vertices()).filter(|&v| !on_boundary[v]) {
        let p = patch[t.out(v)] as usize;
        if todo[p] {
            by_patch[p].push(v);
        }
    }
    // The row of every free vertex in the system of its patch.
    let mut row = vec![usize::MAX; t.vertices()];
    for free in &by_patch {
        for (i, &v) in free.iter().enumerate() {
            row[v] = i;
        }
    }
    // (A degenerate corner counts as a right angle, a zero length as tiny.)
    let half_tan = |angle: f64| {
        let x = (angle / 2.).tan();
        if x.is_finite() && x >= 0. { x } else { 1. }
    };
    // (Where the mean value weights of a vertex are degenerate (all its corners flat), uniform weights: still a convex
    // combination, so the map stays one to one by Tutte's theorem.)
    let weights_of = |v: usize| {
        let weights = t.around(v).into_iter().map(|h| (t.tip(h), (half_tan(t.corner(h)) + half_tan(t.corner(t.next(t.twin(h))))) / t.length(h).max(1e-14))).collect_vec();
        let sum: f64 = weights.iter().map(|w| w.1).sum();
        if sum > 0. && sum.is_finite() && weights.iter().all(|w| w.1.is_finite() && w.1 >= 0.) { weights } else { weights.into_iter().map(|(u, _)| (u, 1.)).collect_vec() }
    };
    let faces = faces_of(&t, &patch);
    // The map of a patch: its system solved (in its unit square), and its triangles; with the points of its free
    // vertices.
    let solve = |p: usize| -> Result<(Arc<PatchMap>, Vec<[f64; 2]>), Failure> {
        let (free, on_square) = (&by_patch[p], &unit[p]);
        let boundary = |u: usize| on_square.get(&u).copied();
        let n = free.len();
        let (mut triplets, mut rhs) = (vec![], faer::Mat::<f64>::zeros(n, 2));
        for (i, &v) in free.iter().enumerate() {
            // (Every row divided by its diagonal, the sum of its weights: a vertex is the weighted mean of its neighbors,
            // with weights that sum to 1, however far apart they are, which keeps the system well conditioned.)
            let weights = weights_of(v);
            let diagonal: f64 = weights.iter().map(|&(_, w)| w).sum();
            if !(diagonal > 0. && diagonal.is_finite()) {
                return Err(fail("a vertex has no finite positive weights"));
            }
            for (u, w) in weights {
                let w = w / diagonal;
                match boundary(u) {
                    None if free.get(row[u]) == Some(&u) => {
                        triplets.push(Triplet::new(i, row[u], -w));
                    }
                    Some(q) => {
                        for c in 0..2 {
                            rhs[(i, c)] += w * q[c];
                        }
                    }
                    None => return Err(fail("two patches touch")),
                }
            }
            triplets.push(Triplet::new(i, i, 1.));
        }
        let points = if n == 0 {
            vec![]
        } else {
            let matrix = SparseColMat::<usize, f64>::try_new_from_triplets(n, n, &triplets).map_err(|_| fail("the system cannot be built"))?;
            // (Not symmetric, but the weights are positive and every row is diagonally dominant.)
            let lu = matrix.sp_lu().map_err(|_| fail("the system cannot be factorized"))?;
            let solution = lu.solve(&rhs);
            (0..n).map(|i| [solution[(i, 0)], solution[(i, 1)]]).collect_vec()
        };
        // (The solution lies in the square: every vertex is a weighted mean of its neighbors, with positive weights. A
        // float solution outside it, or not a number, lost where nearly coincident vertices lie: then the system is
        // solved again in double-double, see `solve_precisely`.)
        let inside = |q: &[f64; 2]| q.iter().all(|x| (0. ..=1.).contains(x));
        let points = if points.iter().all(inside) { points } else { solve_precisely(free, &row, &|v| weights_of(v), &boundary) };
        let point = |v: usize| boundary(v).or_else(|| (free.get(row[v]) == Some(&v)).then(|| points[row[v]]));
        let mut pieces = Vec::with_capacity(faces[p].len());
        for &f in &faces[p] {
            let [a, b, c] = t.face(f).map(|h| point(t.root(h)));
            let corners = a.zip(b).zip(c).map(|((a, b), c)| [a, b, c]).ok_or_else(|| fail("a triangle has a corner in another patch"))?;
            pieces.push(Piece::new(t.face(f).map(|h| t.length(h)), corners));
        }
        Ok((Arc::new(PatchMap { pieces }), points))
    };
    let computed = (0..sides.len()).filter(|&p| todo[p]).collect_vec().into_par().with_pool(pool()).map(|p| solve(p).map(|result| (p, result))).collect::<Vec<_>>();
    let mut free = vec![None; t.vertices()];
    let mut kept = reuse.then(|| KEPT.lock().unwrap_or_else(PoisonError::into_inner));
    for result in computed {
        let (p, (map, points)) = result?;
        for (&v, &q) in by_patch[p].iter().zip(&points) {
            free[v] = Some(q);
        }
        // (Not kept where the flips did not end: there the map may depend on other patches.)
        if let Some(kept) = kept.as_mut().filter(|_| delaunay) {
            if kept.1 + map.pieces.len() > KEPT_TRIANGLES {
                **kept = (HashMap::default(), 0);
            }
            kept.1 += map.pieces.len();
            kept.0.insert(keys[p], map.clone());
        }
        maps[p] = Some(map);
    }
    drop(kept);
    let maps = sides.iter().zip(maps).map(|(&(face, _), map)| (face, map.expect("every patch is mapped"))).collect();
    Ok(Mapped { t, midpoints, paths, patch, sides, free, maps })
}

// The system of the free vertices of a patch (see `intrinsic_map`), in double-double: the weights of every vertex as
// computed, their sum as its diagonal without rounding (so the coupling of nearly coincident vertices to the rest is
// kept).
fn solve_precisely(free: &[usize], row: &[usize], weights_of: &dyn Fn(usize) -> Vec<(usize, f64)>, boundary: &dyn Fn(usize) -> Option<[f64; 2]>) -> Vec<[f64; 2]> {
    let is_free = |u: usize| free.get(row[u]) == Some(&u);
    let mut rows = vec![];
    let mut rhs = vec![[Double::ZERO; 2]; free.len()];
    for (k, &v) in free.iter().enumerate() {
        let mut diagonal = Double::ZERO;
        let mut entries = vec![];
        for (u, w) in weights_of(v) {
            let w = Double::from(w);
            diagonal = diagonal + w;
            if is_free(u) {
                entries.push((row[u], -w));
            } else if let Some(p) = boundary(u) {
                for c in 0..2 {
                    rhs[k][c] = rhs[k][c] + w * Double::from(p[c]);
                }
            }
        }
        entries.push((k, diagonal));
        rows.push(entries);
    }
    solve_sparse(&rows, &mut rhs)
}
