//! Center loops: every loop moved through the middle of the patches of the layout (`Solution::center_loops`).
//!
//! Every patch (dual to an intersection of two loops) is mapped onto the unit square by the intrinsic polycube map
//! (see `Layout::center_lines`). Its two loops become the lines x = 1/2 and y = 1/2: they cross once, in the patch, and
//! lines of different patches meet only at the middles of sides, so every loop crosses the same loops in the same
//! order. The layout stays as it is. The lines are traced over the input mesh: the loops are these curves exactly (their
//! crossings of the input edges and their bends).

use crate::prelude::*;
use slotmap::SlotMap;

// The patch of every intersection, and the side of every segment leaving one (see `patches_and_sides`).
type PatchOf = HashMap<LoopIntersectionID, FaceKey<POLYCUBE>>;
type SideOf = HashMap<LoopSegmentID, EdgeKey<POLYCUBE>>;

impl Solution {
    /// This solution with every loop through the middle of its layout patches, keeping the layout. `None` without a
    /// layout or its polycube map.
    #[must_use]
    pub fn center_loops(&self) -> Option<Self> {
        let timer = std::time::Instant::now();
        let dual = self.dual.as_ref().ok()?;
        let layout = self.layout.as_ref()?;
        let structure = &layout.polycube_ref.structure;
        let loop_structure = &dual.loop_structure;
        let (patch_of, side_of) = patches_and_sides(dual, &layout.polycube_ref)?;

        // Every loop as its chain of steps through patches (from the entry to the exit side of each).
        let steps = self.loops.keys().map(|loop_id| {
            let chain = loop_chain(dual, loop_id);
            let n = chain.len();
            // (The entry side: of the arriving segment, as a leaving one: its twin.)
            let line = (n >= 2).then(|| (0..n).map(|k| Some((patch_of[&chain[k].0], *side_of.get(&loop_structure.twin(chain[(k + n - 1) % n].1))?, *side_of.get(&chain[k].1)?))).collect::<Option<Vec<_>>>());
            Some((loop_id, line.flatten()?))
        });
        let steps = steps.collect::<Option<Vec<_>>>()?;
        let mut loops: SlotMap<LoopID, Loop> = self.loops.clone();
        // On the exact state: the lines inserted into its triangulation, traced over its base mesh.
        let Some(lines) = layout.center_lines(&steps.iter().map(|(_, line)| line.clone()).collect_vec()) else {
            warn!("center_loops: the center lines cannot be inserted");
            return None;
        };
        for ((loop_id, _), points) in steps.iter().zip(lines.points) {
            let points = without_spikes(points);
            let points = chords_only(&self.mesh_ref, points);
            loops[*loop_id] = Loop::new(points, self.loops[*loop_id].direction);
        }

        // The dual structure of the traced loops: the same, with every intersection in the base face of the center of
        // its patch.
        let new_dual = Dual::from(self.mesh_ref.clone(), &loops).ok()?;
        let face_of = |old: LoopIntersectionID| lines.centers.get(&patch_of[&old]).copied();
        let old_of = old_intersections(dual, &new_dual, loops.keys(), face_of)?;
        let region_to_vertex = region_corners(&new_dual, structure, |intersection| old_of.get(&intersection).map(|old| patch_of[old]))?;

        let mut result = self.clone();
        result.order = EdgeOrder::build(&loops);
        result.loops = loops;
        if let Some(polycube) = result.polycube.as_mut() {
            polycube.region_to_vertex = region_to_vertex.clone();
        }
        if let Some(layout) = result.layout.as_mut() {
            // Its region tracking still describes the old loops; mutations do not need it.
            std::sync::Arc::make_mut(&mut layout.polycube_ref).region_to_vertex = region_to_vertex;
            layout.dual_ref = std::sync::Arc::new(new_dual.clone());
        }
        result.dual = Ok(new_dual);
        result.drop_search_data();
        info!("center_loops: {} loops in {:.2?}; quality {:?}", result.loops.len(), timer.elapsed(), result.score());
        Some(result)
    }
}

// The patch of every intersection, and the side (polycube half-edge) that every segment leaving an intersection
// crosses. A segment crosses the polycube edge between the corners of its two regions; the orientation convention is
// whichever gives every intersection a single patch.
fn patches_and_sides(dual: &Dual, polycube: &Polycube) -> Option<(PatchOf, SideOf)> {
    let (loop_structure, structure) = (&dual.loop_structure, &polycube.structure);
    let corner_of = |region: LoopRegionID| polycube.region_to_vertex.get_by_left(&region).copied();
    let directed = |segment: LoopSegmentID, forward: bool| {
        let a = corner_of(loop_structure.face(segment))?;
        let b = corner_of(loop_structure.face(loop_structure.twin(segment)))?;
        let (u, v) = if forward { (a, b) } else { (b, a) };
        structure.edge_between_verts(u, v).map(|(edge, _)| edge)
    };
    [true, false].into_iter().find_map(|forward| {
        let mut patch_of = HashMap::default();
        let mut side_of = HashMap::default();
        for intersection in loop_structure.vert_ids() {
            let mut patch = None;
            for segment in loop_structure.edges(intersection) {
                let side = directed(segment, forward)?;
                if *patch.get_or_insert(structure.face(side)) != structure.face(side) {
                    return None;
                }
                side_of.insert(segment, side);
            }
            patch_of.insert(intersection, patch?);
        }
        Some((patch_of, side_of))
    })
}

// The polycube corner of every region of a new dual structure: the one shared by the patches of its intersections
// (`patch_of`). `None` unless every region has exactly one, and every corner has a region.
fn region_corners(new_dual: &Dual, structure: &Mesh<POLYCUBE>, patch_of: impl Fn(LoopIntersectionID) -> Option<FaceKey<POLYCUBE>>) -> Option<BiHashMap<LoopRegionID, VertKey<POLYCUBE>>> {
    let new_structure = &new_dual.loop_structure;
    let mut region_to_vertex = BiHashMap::default();
    for region in new_structure.face_ids() {
        let Some(corners) = new_structure.vertices(region).map(|intersection| Some(structure.vertices(patch_of(intersection)?).collect::<HashSet<_>>())).collect::<Option<Vec<_>>>() else {
            warn!("center_loops: an intersection lies in no patch");
            return None;
        };
        let common = corners.into_iter().reduce(|common, corners| common.intersection(&corners).copied().collect())?;
        if common.len() != 1 {
            warn!("center_loops: a region has {} corners", common.len());
            return None;
        }
        region_to_vertex.insert_no_overwrite(region, *common.iter().next()?).ok()?;
    }
    (region_to_vertex.len() == structure.vert_ids().len()).then_some(region_to_vertex)
}

// The old intersection of every intersection of a new dual structure of the same loops: the one at the same place
// along its loops, where the crossed loops agree. Where they agree at several places (the loop crosses the same loops
// periodically), the one where most intersections lie in the base face of the center of their patch (`face_of`, of
// the old intersections; the loop structure places a crossing within a few faces of where the lines cross). `None` if
// a loop crosses differently or its loops disagree.
fn old_intersections(dual: &Dual, new_dual: &Dual, loop_ids: impl IntoIterator<Item = LoopID>, face_of: impl Fn(LoopIntersectionID) -> Option<FaceID>) -> Option<HashMap<LoopIntersectionID, LoopIntersectionID>> {
    let mut old_of: HashMap<LoopIntersectionID, LoopIntersectionID> = HashMap::default();
    for loop_id in loop_ids {
        let old = loop_chain(dual, loop_id).into_iter().map(|(i, _)| i).collect_vec();
        let new = loop_chain(new_dual, loop_id).into_iter().map(|(i, _)| i).collect_vec();
        let (old_order, new_order) = (crossing_order(dual, loop_id), crossing_order(new_dual, loop_id));
        let n = old.len();
        let same_faces = |shift: usize| (0..n).filter(|&j| Some(new_dual.intersection(new[j]).face) == face_of(old[(j + shift) % n])).count();
        let shift = (0..n).filter(|&shift| new.len() == n && (0..n).all(|j| new_order[j] == old_order[(j + shift) % n])).max_by_key(|&shift| same_faces(shift));
        let Some(shift) = shift else {
            warn!("center_loops: loop {loop_id:?} crosses differently");
            return None;
        };
        for j in 0..n {
            let previous = old_of.insert(new[j], old[(j + shift) % n]);
            if previous.is_some_and(|previous| previous != old[(j + shift) % n]) {
                warn!("center_loops: the loops through an intersection disagree on its old intersection");
                return None;
            }
        }
    }
    Some(old_of)
}

// The intersections of a loop in order, each with the segment leaving it.
fn loop_chain(dual: &Dual, loop_id: LoopID) -> Vec<(LoopIntersectionID, LoopSegmentID)> {
    let structure = &dual.loop_structure;
    let next: HashMap<_, _> = structure.edge_ids().into_iter().filter(|&segment| dual.segment_to_loop(segment) == loop_id && dual.segment_to_orientation(segment) == Sign::Positive).map(|segment| (structure.root(segment), segment)).collect();
    let Some(&start) = next.keys().next() else {
        return vec![];
    };
    let mut chain = vec![];
    let mut at = start;
    while let Some(&segment) = next.get(&at) {
        chain.push((at, segment));
        at = structure.toor(segment);
        if at == start || chain.len() > next.len() {
            break;
        }
    }
    chain
}

// The loops crossed by a loop, in order, starting anywhere.
fn crossing_order(dual: &Dual, loop_id: LoopID) -> Vec<LoopID> {
    loop_chain(dual, loop_id)
        .into_iter()
        .map(|(intersection, _)| {
            let [a, b] = dual.intersection(intersection).loops;
            if a == loop_id { b } else { a }
        })
        .collect()
}

// The points without repeats and without spikes (a point whose neighbours are one and the same point: the curve goes
// there and straight back, a zero-width excursion of the trace that the insertion reads as retracing). Points count as
// the same within `SAME` (in their face's or edge's own coordinates), as the exact trace is rounded to floats.
fn without_spikes(points: Vec<CurvePoint>) -> Vec<CurvePoint> {
    const SAME: f64 = 1e-9;
    let same = |a: &CurvePoint, b: &CurvePoint| match (*a, *b) {
        (CurvePoint::Edge { edge: e, along: s }, CurvePoint::Edge { edge: f, along: t }) => e == f && (s - t).abs() < SAME,
        (CurvePoint::Face { face: f, uv: p }, CurvePoint::Face { face: g, uv: q }) => f == g && (p[0] - q[0]).abs() < SAME && (p[1] - q[1]).abs() < SAME,
        (CurvePoint::Vertex { vert: v }, CurvePoint::Vertex { vert: w }) => v == w,
        _ => false,
    };
    let mut out: Vec<CurvePoint> = Vec::with_capacity(points.len());
    for p in points {
        if out.last().is_some_and(|q| same(q, &p)) {
            continue;
        }
        if out.len() >= 2 && same(&out[out.len() - 2], &p) {
            out.pop();
            continue;
        }
        out.push(p);
    }
    // Around the closing point as well.
    loop {
        let n = out.len();
        if n < 4 {
            break;
        }
        if same(&out[n - 1], &out[0]) {
            out.pop();
        } else if same(&out[n - 2], &out[0]) {
            out.pop();
            out.remove(0);
        } else if same(&out[n - 1], &out[1]) {
            out.remove(0);
            out.pop();
        } else {
            break;
        }
    }
    out
}

// The line with its bends inside faces dropped: between consecutive crossings of input edges it becomes the straight
// chord of the face it crosses. Two such chords in a triangle cross iff their ends interleave on its boundary, i.e. iff
// the bent pieces crossed an odd number of times; center lines cross at most once per patch and never themselves, so
// the crossings stay as they were. A visit that enters and leaves a face through the same edge keeps its middle bend
// (else the chord would run along that edge).
fn chords_only(mesh: &Mesh<INPUT>, points: Vec<CurvePoint>) -> Vec<CurvePoint> {
    let n = points.len();
    let anchors: Vec<usize> = (0..n).filter(|&k| !matches!(points[k], CurvePoint::Face { .. })).collect();
    if anchors.len() < 3 {
        return points;
    }
    let mut out = vec![];
    for (i, &a) in anchors.iter().enumerate() {
        out.push(points[a]);
        let b = anchors[(i + 1) % anchors.len()];
        let between = if b > a { b - a - 1 } else { b + n - a - 1 };
        if between == 0 {
            continue;
        }
        let same_edge = match (points[a], points[b]) {
            (CurvePoint::Edge { edge: e, .. }, CurvePoint::Edge { edge: f, .. }) => mesh.canonical(e) == mesh.canonical(f),
            _ => true,
        };
        if same_edge {
            out.push(points[(a + 1 + between / 2) % n]);
        }
    }
    out
}
