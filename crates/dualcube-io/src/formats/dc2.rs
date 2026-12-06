//! `.dc` files of DualCube version 2 (`.dc` versions 1 and 2 of that line): the mesh as a slotmap half-edge structure
//! (keys with generations), the loops as half-edges with offsets or as arcs in faces. The mesh is built again with the
//! same vertices, faces and face corners (in slot order), and the loops are translated onto it. The dual structure, the
//! polycube and the layout of the file are not read: they are built again from the loops (the layout by embedding them
//! again). Neither are the skeleton stages nor the source path.

use crate::formats::legacy::{LegacyArc, LegacyLoop, Slot, curve_loops};
use anyhow::{Context, anyhow, bail};
use dualcube::prelude::*;
use serde::Deserialize;
use serde::de::IgnoredAny;
use slotmap::{DefaultKey, SecondaryMap, SlotMap};
use std::collections::HashMap;
use std::sync::Arc;

#[derive(Deserialize)]
struct File {
    solution: OldSolution,
}

#[derive(Deserialize)]
struct OldSolution {
    mesh_ref: OldMesh,
    loops: Vec<Slot<OldLoop>>,
}

// A map of the old mesh (`IdxMap`, `AssMap`): the slotmap, and a marker (ignored).
#[derive(Deserialize)]
struct Map<V> {
    map: V,
}

#[derive(Deserialize)]
struct OldMesh {
    verts: Map<SlotMap<DefaultKey, Vector3D>>,
    faces: Map<SlotMap<DefaultKey, IgnoredAny>>,
    edge_root: Map<SecondaryMap<DefaultKey, DefaultKey>>,
    edge_next: Map<SecondaryMap<DefaultKey, DefaultKey>>,
    face_repr: Map<SecondaryMap<DefaultKey, DefaultKey>>,
}

// A key of the old mesh (`ids::Key`): the slotmap key, and a marker (ignored).
#[derive(Clone, Copy, Deserialize)]
struct OldKey {
    raw: DefaultKey,
}

#[derive(Deserialize)]
struct OldArc {
    face: OldKey,
    from: [f64; 2],
}

#[derive(Deserialize)]
struct OldLoop {
    edges: Vec<OldKey>,
    direction: Direction,
    #[serde(default)]
    surface: Vec<OldArc>,
    #[serde(default)]
    offsets: Vec<f64>,
}

/// Reads the (decompressed) contents of a version 2 file as a solution of its loops, without a layout.
pub(crate) fn read(decompressed: &[u8]) -> anyhow::Result<SolutionPersistence> {
    let File { solution: OldSolution { mesh_ref: old, loops } } = rmp_serde::from_slice(decompressed).context("deserializing as a DualCube version 2 file")?;
    let root = |e: DefaultKey| old.edge_root.map.get(e).copied().ok_or_else(|| anyhow!("a half-edge without a root"));
    let next = |e: DefaultKey| old.edge_next.map.get(e).copied().ok_or_else(|| anyhow!("a half-edge without a next"));

    // The vertices and faces in slot order, every face by its corners from its representative half-edge (as the old
    // mesh iterates them, which the coordinates of the arcs refer to).
    let mut vert_index = SecondaryMap::new();
    let mut positions = Vec::with_capacity(old.verts.map.len());
    for (key, &position) in &old.verts.map {
        vert_index.insert(key, positions.len());
        positions.push(position);
    }
    let corner = |e: DefaultKey| root(e).and_then(|v| vert_index.get(v).copied().ok_or_else(|| anyhow!("a half-edge rooted at a missing vertex")));
    let mut face_index = SecondaryMap::new();
    let mut faces = Vec::with_capacity(old.faces.map.len());
    for key in old.faces.map.keys() {
        let first = *old.face_repr.map.get(key).ok_or_else(|| anyhow!("a face without a half-edge"))?;
        let mut corners = vec![];
        let mut e = first;
        loop {
            corners.push(corner(e)?);
            e = next(e)?;
            if e == first {
                break;
            }
            if corners.len() > positions.len() {
                bail!("a face whose half-edges do not cycle");
            }
        }
        face_index.insert(key, faces.len());
        faces.push(corners);
    }
    let (mesh, vert_ids, face_ids) = Mesh::<INPUT>::from_in_order(&faces, &positions).map_err(|err| anyhow!("building the mesh again: {err}"))?;

    // The half-edges by their ends, and for every triangle how far its corners turned (corner `j` of the new face is
    // corner `j + turn` of the old one).
    let edge_of: HashMap<(VertID, VertID), EdgeID> = mesh.edge_ids().into_iter().map(|e| ((mesh.root(e), mesh.toor(e)), e)).collect();
    let vert = |i: usize| *vert_ids.key(i).expect("vertices in order");
    let face = |i: usize| *face_ids.key(i).expect("faces in order");
    let turns: Vec<Option<usize>> = faces
        .iter()
        .enumerate()
        .map(|(i, old_corners)| {
            let new_corners: Vec<usize> = mesh.vertices(face(i)).map(|v| *vert_ids.id(&v).expect("vertices in order")).collect();
            (old_corners.len() == 3).then(|| (0..3).find(|&r| (0..3).all(|j| new_corners[j] == old_corners[(j + r) % 3]))).flatten()
        })
        .collect();
    let edge = |e: OldKey| -> anyhow::Result<EdgeID> {
        let (a, b) = (corner(e.raw)?, corner(next(e.raw)?)?);
        edge_of.get(&(vert(a), vert(b))).copied().ok_or_else(|| anyhow!("a half-edge that is not in the mesh"))
    };
    let arc = |arc: &OldArc| -> anyhow::Result<LegacyArc> {
        let i = *face_index.get(arc.face.raw).ok_or_else(|| anyhow!("an arc in a missing face"))?;
        let turn = turns[i].ok_or_else(|| anyhow!("an arc in a face that is not a triangle"))?;
        let weights = geom::triangle_weights(arc.from);
        Ok(LegacyArc { face: face(i), from: [weights[(1 + turn) % 3], weights[(2 + turn) % 3]] })
    };

    let loops = loops
        .into_iter()
        .map(|Slot { value, version }| {
            let value = value
                .map(|l| -> anyhow::Result<LegacyLoop> {
                    Ok(LegacyLoop { edges: l.edges.into_iter().map(edge).collect::<anyhow::Result<_>>()?, direction: l.direction, surface: l.surface.iter().map(arc).collect::<anyhow::Result<_>>()?, offsets: l.offsets })
                })
                .transpose()?;
            Ok(Slot { value, version })
        })
        .collect::<anyhow::Result<Vec<_>>>()?;
    let mesh_ref = Arc::new(mesh);
    let loops = curve_loops(&mesh_ref, loops)?;
    Ok(SolutionPersistence { mesh_ref, loops, layout: None })
}
