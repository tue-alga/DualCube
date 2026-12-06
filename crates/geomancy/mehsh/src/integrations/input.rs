//! Input validation: a single closed, oriented, manifold surface with finite coordinates, with clear errors.

use crate::mesh::builder::Polygons;
use crate::prelude::*;

// At most this many problems are listed in an error.
const LISTED: usize = 3;

impl<M: Tag> Mesh<M> {
    /// Builds a mesh (see `from`) after checking for finite coordinates, a closed oriented manifold, and one
    /// connected part.
    pub fn from_input(faces: &[Vec<usize>], verts: &[Vector3D]) -> Result<MeshWithMaps<M>, MeshError<M>> {
        Self::from_input_polygons(faces, verts)
    }

    pub(crate) fn from_input_polygons(faces: &(impl Polygons + ?Sized), verts: &[Vector3D]) -> Result<MeshWithMaps<M>, MeshError<M>> {
        let bad = verts.iter().filter(|p| p.iter().any(|c| !c.is_finite())).count();
        if bad > 0 {
            return Err(MeshError::Invalid(format!("{bad} vertices have coordinates that are not finite numbers (NaN or infinity)")));
        }
        if let Some((f, &v)) = faces.iter().enumerate().find_map(|(f, face)| face.iter().find(|&&v| v >= verts.len()).map(|v| (f, v))) {
            return Err(MeshError::Invalid(format!("face {} refers to vertex {}, but there are only {} vertices", f + 1, v + 1, verts.len())));
        }

        // Building finds every edge used twice and every edge without a twin; only then are they all listed.
        let (mesh, vert_map, face_map) = Self::from_polygons(faces, verts).map_err(|error| Self::edge_problems(faces, verts).unwrap_or(error))?;
        let parts = mesh.count_parts();
        if parts > 1 {
            return Err(MeshError::NotConnected(parts));
        }
        // Zero-area faces are allowed, but layout paths cannot be smoothed over them.
        let degenerate = mesh.faces.ids().filter(|&face| mesh.size(face).partial_cmp(&0.) != Some(std::cmp::Ordering::Greater)).count();
        if degenerate > 0 {
            warn!("{degenerate} faces have zero area (e.g., coincident corners): smoothing the paths will not work on this mesh");
        }
        Ok((mesh, vert_map, face_map))
    }

    // The number of connected parts (see `face_components`).
    fn count_parts(&self) -> usize {
        let mut seen = vec![false; self.faces.slots()];
        self.face_components(self.faces.ids(), |_| false, |face, _| !std::mem::replace(&mut seen[face.index()], true), false).len()
    }

    /// The error for the edges used twice in the same direction, or else for the edges without a twin, if any.
    fn edge_problems(faces: &(impl Polygons + ?Sized), verts: &[Vector3D]) -> Option<MeshError<M>> {
        let at = |v: usize| verts.get(v).map_or_else(|| "?".to_owned(), |p| format!("({:.4}, {:.4}, {:.4})", p.x, p.y, p.z));
        // Every directed edge once, and every edge in both directions.
        let mut directed: HashMap<(usize, usize), usize> = HashMap::default();
        for face in faces.iter() {
            for i in 0..face.len() {
                let (a, b) = (face[i], face[(i + 1) % face.len()]);
                if a != b {
                    *directed.entry((a, b)).or_default() += 1;
                }
            }
        }
        let mut twice: Vec<(usize, usize)> = directed.iter().filter(|&(_, &n)| n > 1).map(|(&e, _)| e).collect();
        let mut open: Vec<(usize, usize)> = directed.keys().filter(|&&(a, b)| !directed.contains_key(&(b, a))).copied().collect();
        twice.sort_unstable();
        open.sort_unstable();
        let list = |edges: &[(usize, usize)]| edges.iter().take(LISTED).map(|&(a, b)| format!("{} - {}", at(a), at(b))).collect::<Vec<_>>().join(", ");
        if !twice.is_empty() {
            return Some(MeshError::Invalid(format!(
                "{} edges are used twice in the same direction: the faces are not consistently oriented (some are \
                 flipped), or more than two faces meet at an edge (the surface is not manifold). E.g., at {}",
                twice.len(),
                list(&twice)
            )));
        }
        if !open.is_empty() {
            return Some(MeshError::Invalid(format!("the surface is not closed: {} edges border only one face (holes, or a boundary). E.g., at {}", open.len(), list(&open))));
        }
        None
    }
}
