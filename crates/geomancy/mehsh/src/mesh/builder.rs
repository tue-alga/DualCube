//! Building a mesh from polygons, and its face components.

use crate::prelude::*;
use std::collections::VecDeque;

/// Polygons as lists of corner indices: a list per polygon, or (as read from files) one list of all corners with the
/// start of every polygon in it.
pub(crate) trait Polygons {
    fn len(&self) -> usize;
    fn corners(&self, i: usize) -> &[usize];

    fn iter(&self) -> impl Iterator<Item = &[usize]> {
        (0..self.len()).map(|i| self.corners(i))
    }
}

impl Polygons for [Vec<usize>] {
    fn len(&self) -> usize {
        <[Vec<usize>]>::len(self)
    }

    fn corners(&self, i: usize) -> &[usize] {
        &self[i]
    }
}

/// All corners in one list; polygon `i` is `corners[starts[i]..starts[i + 1]]` (for the file formats).
#[cfg(feature = "obj")]
#[derive(Default)]
pub(crate) struct FlatPolygons {
    pub(crate) corners: Vec<usize>,
    pub(crate) starts: Vec<usize>,
}

#[cfg(feature = "obj")]
impl FlatPolygons {
    /// Polygons with the given numbers of corners, in order.
    pub(crate) fn new(corners: Vec<usize>, sizes: impl IntoIterator<Item = usize>) -> Self {
        let mut starts = vec![0];
        starts.extend(sizes.into_iter().scan(0, |at, size| {
            *at += size;
            Some(*at)
        }));
        Self { corners, starts }
    }
}

#[cfg(feature = "obj")]
impl Polygons for FlatPolygons {
    fn len(&self) -> usize {
        self.starts.len() - 1
    }

    fn corners(&self, i: usize) -> &[usize] {
        &self.corners[self.starts[i]..self.starts[i + 1]]
    }
}

impl<M: Tag> Mesh<M> {
    /// Builds a half-edge mesh from polygons (indices into `positions`), with maps from the input indices.
    /// Face `[v0, v1, v2]` gets half-edges `v0->v1`, `v1->v2`, `v2->v0`; fails if a half-edge has no twin.
    pub fn from(faces: &[Vec<usize>], positions: &[Vector3D]) -> Result<MeshWithMaps<M>, MeshError<M>> {
        Self::from_polygons(faces, positions)
    }

    /// Like [`Mesh::from`], with the keys of the vertices and faces in the order of `positions` and `faces` (vertex
    /// `i` gets the key with index `i`, and so does face `i`): every vertex must be used by a face.
    pub fn from_in_order(faces: &[Vec<usize>], positions: &[Vector3D]) -> Result<MeshWithMaps<M>, MeshError<M>> {
        Self::from_polygons_in(faces, positions, true, false)
    }

    /// Like [`Mesh::from_in_order`], for a surface that may have boundaries: every edge with a face on one side only
    /// gets a boundary half-edge on the other (without a face; see [`Mesh::is_boundary`]). Every vertex must be
    /// manifold: at most one boundary passes through it.
    pub fn from_open(faces: &[Vec<usize>], positions: &[Vector3D]) -> Result<MeshWithMaps<M>, MeshError<M>> {
        Self::from_polygons_in(faces, positions, true, true)
    }

    pub(crate) fn from_polygons(faces: &(impl Polygons + ?Sized), positions: &[Vector3D]) -> Result<MeshWithMaps<M>, MeshError<M>> {
        Self::from_polygons_in(faces, positions, false, false)
    }

    fn from_polygons_in(faces: &(impl Polygons + ?Sized), positions: &[Vector3D], in_order: bool, open: bool) -> Result<MeshWithMaps<M>, MeshError<M>> {
        // Validate first, so malformed files give an error instead of a panic.
        for (input_face, corners) in faces.iter().enumerate() {
            if corners.len() < 3 {
                return Err(MeshError::Invalid(format!("face {input_face} has {} vertices (need at least 3)", corners.len())));
            }
            if let Some(&bad) = corners.iter().find(|&&v| v >= positions.len()) {
                return Err(MeshError::Invalid(format!("face {input_face} references vertex {bad}, but only {} vertices exist", positions.len())));
            }
        }

        let half_edges: usize = faces.iter().map(<[usize]>::len).sum();
        let mut mesh = Self { verts: ids::IdxMap::with_capacity(positions.len()), edges: ids::IdxMap::with_capacity(half_edges), faces: ids::IdxMap::with_capacity(faces.len()), edge_root: ids::AssMap::with_capacity(half_edges), edge_face: ids::AssMap::with_capacity(half_edges), edge_next: ids::AssMap::with_capacity(half_edges), vert_repr: ids::AssMap::with_capacity(positions.len()), face_repr: ids::AssMap::with_capacity(faces.len()) };

        // Vertices in order of first use (or of `positions`).
        let mut vert_map = ids::IdMap::with_capacity(positions.len());
        let mut vert_lookup: Vec<Option<VertKey<M>>> = vec![None; positions.len()];
        let order: Box<dyn Iterator<Item = usize>> = if in_order { Box::new(0..positions.len()) } else { Box::new(faces.iter().flatten().copied()) };
        for input_vert in order {
            if vert_lookup[input_vert].is_none() {
                let vert_id = mesh.add_vertex(positions[input_vert]);
                vert_lookup[input_vert] = Some(vert_id);
                vert_map.insert(input_vert, vert_id);
            }
        }

        // The half-edges leaving each input vertex (as `(to, edge, used)`), in a flat array per vertex (as in
        // OpenMesh-like libraries): twins and duplicates are found among the few edges around one vertex instead of
        // in a hash map. The two half-edges of an edge get consecutive keys (as in OpenMesh): the first face that
        // uses the edge adds both, and the twin waits (unused) for the face on the other side.
        // (A vertex has as many outgoing half-edges as corners, and on a boundary one more: at most twice as many.)
        let room = if open { 2 } else { 1 };
        let mut start = vec![0usize; positions.len() + 1];
        for corners in faces.iter() {
            for &v in corners {
                start[v + 1] += room;
            }
        }
        for v in 0..positions.len() {
            start[v + 1] += start[v];
        }
        let mut fill = start.clone();
        let mut outgoing = vec![(usize::MAX, EdgeKey::<M>::default(), false); room * half_edges];

        let mut face_map = ids::IdMap::with_capacity(faces.len());
        let mut edge_ids = Vec::with_capacity(8);
        for (input_face, corners) in faces.iter().enumerate() {
            let face_id = mesh.add_face();
            face_map.insert(input_face, face_id);

            edge_ids.clear();
            for i in 0..corners.len() {
                let (a, b) = (corners[i], corners[(i + 1) % corners.len()]);
                let from = vert_lookup[a].unwrap();
                let edge_id = match outgoing[start[a]..fill[a]].iter_mut().find(|(to, ..)| *to == b) {
                    Some((_, _, true)) => {
                        return Err(MeshError::DuplicateEdge(from, vert_lookup[b].unwrap()));
                    }
                    Some((_, edge, used)) => {
                        *used = true;
                        *edge
                    }
                    None => {
                        // More half-edges into `b` than out of it: one of them has no twin.
                        if fill[a] == start[a + 1] || fill[b] == start[b + 1] {
                            return Err(MeshError::NoTwin(from, vert_lookup[b].unwrap()));
                        }
                        let (edge, twin) = mesh.add_edge_pair();
                        outgoing[fill[a]] = (b, edge, true);
                        fill[a] += 1;
                        outgoing[fill[b]] = (a, twin, false);
                        fill[b] += 1;
                        edge
                    }
                };
                edge_ids.push(edge_id);
                mesh.vert_repr.insert(from, edge_id);
                mesh.edge_root.insert(edge_id, from);
                mesh.edge_face.insert(edge_id, face_id);
            }
            // The last half-edge represents the face.
            mesh.face_repr.insert(face_id, edge_ids[edge_ids.len() - 1]);
            for (i, &edge_id) in edge_ids.iter().enumerate() {
                mesh.edge_next.insert(edge_id, edge_ids[(i + 1) % edge_ids.len()]);
            }
        }
        // A twin that no face used: its half-edge has no twin, or (on an open surface) is a boundary half-edge.
        // (Per input vertex: its boundary half-edge and that half-edge's tip.)
        let mut boundary: Vec<Option<(EdgeKey<M>, usize)>> = vec![None; positions.len()];
        for a in 0..positions.len() {
            for &(b, edge, used) in &outgoing[start[a]..fill[a]] {
                if used {
                    continue;
                }
                if !open {
                    return Err(MeshError::NoTwin(vert_lookup[b].unwrap(), vert_lookup[a].unwrap()));
                }
                if boundary[a].replace((edge, b)).is_some() {
                    return Err(MeshError::Invalid(format!("two boundaries pass through vertex {a}: the surface is not manifold there")));
                }
                mesh.edge_root.insert(edge, vert_lookup[a].unwrap());
            }
        }
        // Every boundary half-edge is followed by the one leaving its tip (there is one: as many boundary edges come
        // into a vertex as leave it), and represents its root (as in OpenMesh).
        for a in 0..positions.len() {
            if let Some((edge, b)) = boundary[a] {
                let (next, _) = boundary[b].expect("a boundary continues at its tip");
                mesh.edge_next.insert(edge, next);
                mesh.vert_repr.insert(vert_lookup[a].unwrap(), edge);
            }
        }

        // Internal consistency checks; debug only, since `from` is on hot paths (e.g., refinement).
        #[cfg(debug_assertions)]
        {
            mesh.assert_properties();
            mesh.assert_references();
            mesh.assert_invariants();
        }

        mesh.is_polygonal()?;
        Ok((mesh, vert_map, face_map))
    }

    /// The connected components of the faces reached from `starts` by flood fill, without crossing the half-edges
    /// for which `blocked` holds, in the order of their first start face. `claim(face, id)` assigns a face to
    /// component `id` if it may join one (e.g., if it is not assigned yet), and tells whether it did. Every component
    /// lists its faces in the order they were claimed, by a breadth-first fill or else a depth-first fill.
    pub fn face_components(&self, starts: impl IntoIterator<Item = FaceKey<M>>, blocked: impl Fn(EdgeKey<M>) -> bool, mut claim: impl FnMut(FaceKey<M>, usize) -> bool, breadth_first: bool) -> Vec<Vec<FaceKey<M>>> {
        let mut components = vec![];
        for start in starts {
            let id = components.len();
            if !claim(start, id) {
                continue;
            }
            let mut component = vec![start];
            let mut frontier = VecDeque::from([start]);
            while let Some(face) = if breadth_first { frontier.pop_front() } else { frontier.pop_back() } {
                for edge in self.edges(face) {
                    if blocked(edge) {
                        continue;
                    }
                    let Some(neighbor) = self.face_of(self.twin(edge)) else { continue };
                    if claim(neighbor, id) {
                        component.push(neighbor);
                        frontier.push_back(neighbor);
                    }
                }
            }
            components.push(component);
        }
        components
    }
}
