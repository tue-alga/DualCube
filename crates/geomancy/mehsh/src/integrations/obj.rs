//! Reading and writing OBJ files (feature `obj`).

use crate::mesh::builder::{FlatPolygons, Polygons};
use crate::prelude::*;
use crate::utils::ids::IdMap;
use std::io::{BufRead, Write};
use std::path::Path;

/// The vertices and polygons (zero-based) of an OBJ file, as they are (see [`Mesh::from_obj`] for the merging of
/// objects).
pub fn read_polygons(path: &Path) -> Result<(Vec<Vector3D>, Vec<Vec<usize>>), String> {
    let file = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let (verts, polygons) = Mesh::<()>::obj_to_elements(std::io::BufReader::new(file)).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok((verts, polygons.iter().map(<[usize]>::to_vec).collect()))
}

/// Writes vertices and polygons (zero-based) to an OBJ file, the coordinates exactly.
pub fn write_polygons(path: &Path, positions: &[Vector3D], polygons: &[Vec<usize>]) -> std::io::Result<()> {
    let mut out = std::io::BufWriter::new(std::fs::File::create(path)?);
    for p in positions {
        writeln!(out, "v {} {} {}", p.x, p.y, p.z)?;
    }
    for polygon in polygons {
        out.write_all(b"f")?;
        for v in polygon {
            write!(out, " {}", v + 1)?;
        }
        writeln!(out)?;
    }
    out.flush()
}

impl<M: Tag> Mesh<M> {
    pub fn from_obj(path: &Path) -> Result<MeshWithMaps<M>, MeshError<M>> {
        Self::read_with(path, "OBJ", Self::obj_to_elements)
    }

    pub fn to_obj(&self, path: &Path) -> Result<IdMap<VERT, M>, std::io::Error> {
        let mut out = std::io::BufWriter::new(std::fs::File::create(path)?);
        let verts = self.vert_ids();
        let mut vert_ids = IdMap::<VERT, M>::with_capacity(verts.len() + 1);
        for (i, &vert_id) in verts.iter().enumerate() {
            vert_ids.insert(i + 1, vert_id);
        }
        // Coordinates in the shortest form that reads back as the same float, so a round trip is exact.
        for &vert_id in &verts {
            let p = self.position(vert_id);
            writeln!(out, "v {} {} {}", p.x, p.y, p.z)?;
        }
        let face_ids = self.face_ids();
        for &face_id in &face_ids {
            let n = self.normal(face_id);
            writeln!(out, "vn {} {} {}", n.x, n.y, n.z)?;
        }
        for &face_id in &face_ids {
            out.write_all(b"f")?;
            for v in self.vertices(face_id) {
                write!(out, " {}", vert_ids.id(&v).unwrap())?;
            }
            writeln!(out)?;
        }
        out.flush()?;
        Ok(vert_ids)
    }

    // Reads an OBJ with `tobj` (f64). Each object/group is a separate model; vertices at the same position in
    // different models are merged, vertices within one model are kept.
    fn obj_to_elements(mut reader: impl BufRead) -> Result<(Vec<Vector3D>, FlatPolygons), tobj::LoadError> {
        let options = tobj::LoadOptions { single_index: false, triangulate: false, ignore_points: true, ignore_lines: true };
        let (models, _) = tobj::load_obj_buf(&mut reader, &options, |_| Err(tobj::LoadError::GenericFailure))?;
        let mut verts: Vec<Vector3D> = Vec::with_capacity(models.iter().map(|m| m.mesh.positions.len() / 3).sum());
        let mut corners = Vec::with_capacity(models.iter().map(|m| m.mesh.indices.len()).sum());
        let mut sizes = vec![];
        // Position -> (first vertex there, its model); only needed with more than one model.
        let mut first: HashMap<[u64; 3], (usize, usize)> = HashMap::default();
        for (m, model) in models.iter().enumerate() {
            let mesh = &model.mesh;
            let index = mesh
                .positions
                .chunks(3)
                .map(|p| {
                    let key = [p[0].to_bits(), p[1].to_bits(), p[2].to_bits()];
                    match first.get(&key) {
                        Some(&(i, model)) if model < m => i,
                        _ => {
                            verts.push(Vector3D::new(p[0], p[1], p[2]));
                            if models.len() > 1 {
                                first.entry(key).or_insert((verts.len() - 1, m));
                            }
                            verts.len() - 1
                        }
                    }
                })
                .collect_vec();
            corners.extend(mesh.indices.iter().map(|&i| index[i as usize]));
            // `face_arities` is empty if all faces are triangles.
            if mesh.face_arities.is_empty() {
                sizes.extend(std::iter::repeat_n(3, mesh.indices.len() / 3));
            } else {
                sizes.extend(mesh.face_arities.iter().map(|&arity| arity as usize));
            }
        }
        Ok((verts, FlatPolygons::new(corners, sizes)))
    }
}
