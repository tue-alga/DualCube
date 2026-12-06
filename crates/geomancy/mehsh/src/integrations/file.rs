//! Reading a mesh from a file, in the format given by its extension.

#[cfg(feature = "obj")]
use crate::mesh::builder::FlatPolygons;
use crate::prelude::*;
use std::path::Path;
#[cfg(feature = "obj")]
use std::{fs::File, io::BufReader};

fn unknown_extension<M>(path: &Path) -> MeshError<M> {
    MeshError::Invalid(format!("Unknown file extension: {path:?}"))
}

impl<M: Tag> Mesh<M> {
    /// Read a mesh from a file, in the format given by its extension (OBJ).
    pub fn from_file(path: &Path) -> Result<MeshWithMaps<M>, MeshError<M>> {
        let extension = path.extension().and_then(|e| e.to_str()).map(str::to_ascii_lowercase);
        match extension.as_deref() {
            #[cfg(feature = "obj")]
            Some("obj") => Self::from_obj(path),
            _ => Err(unknown_extension(path)),
        }
    }

    // Reads a mesh with `parse`; `format` (e.g., "OBJ") is for error messages.
    #[cfg(feature = "obj")]
    pub(crate) fn read_with<E: std::fmt::Display>(path: &Path, format: &str, parse: impl FnOnce(BufReader<File>) -> Result<(Vec<Vector3D>, FlatPolygons), E>) -> Result<MeshWithMaps<M>, MeshError<M>> {
        let file = File::open(path).map_err(|e| MeshError::Invalid(format!("Cannot read file: {path:?}\nErr: {e}")))?;
        if !path.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case(format)) {
            return Err(unknown_extension(path));
        }
        let (verts, faces) = parse(BufReader::new(file)).map_err(|e| MeshError::Invalid(format!("Something went wrong while reading the {format} file: {path:?}\nErr: {e}")))?;
        Self::from_input_polygons(&faces, &verts)
    }
}
