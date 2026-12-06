//! Conversion to Bevy meshes and wireframe gizmos (feature `bevy`).

use crate::prelude::*;
use rayon::prelude::*;

#[derive(Default)]
pub struct MeshBuilder {
    positions: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    colors: Vec<[f32; 4]>,
    uvs: Vec<[f32; 2]>,
}

impl MeshBuilder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds a triangle (in the coordinates of a mesh, see `normalize`) with vertex normals and a flat color (sRGB).
    pub fn add_triangle(&mut self, corners: [Vector3D; 3], normals: [Vector3D; 3], [r, g, b]: [f32; 3]) {
        self.add_triangle_rgba(corners, normals, [[r, g, b, 1.]; 3]);
    }

    /// Adds a triangle with a color (sRGB) and an opacity per corner (for a material that blends).
    pub fn add_triangle_rgba(&mut self, corners: [Vector3D; 3], normals: [Vector3D; 3], colors: [[f32; 4]; 3]) {
        for ((corner, normal), [r, g, b, a]) in corners.into_iter().zip(normals).zip(colors) {
            let [r, g, b, _] = srgb_to_linear([r, g, b]);
            self.positions.push(to_f32(corner));
            self.normals.push(to_f32(normal));
            self.colors.push([r, g, b, a]);
            self.uvs.push([0., 0.]);
        }
    }

    /// Scales and then translates all positions.
    pub fn normalize(&mut self, scale: f64, translation: Vector3D) {
        for position in &mut self.positions {
            *position = [position[0].mul_add(scale as f32, translation.x as f32), position[1].mul_add(scale as f32, translation.y as f32), position[2].mul_add(scale as f32, translation.z as f32)];
        }
    }

    #[must_use]
    pub fn build(self) -> bevy::mesh::Mesh {
        bevy::mesh::Mesh::new(bevy::mesh::PrimitiveTopology::TriangleList, bevy::asset::RenderAssetUsages::RENDER_WORLD | bevy::asset::RenderAssetUsages::MAIN_WORLD)
            .with_inserted_indices(bevy::mesh::Indices::U32((0..self.positions.len() as u32).collect::<Vec<_>>()))
            .with_inserted_attribute(bevy::mesh::Mesh::ATTRIBUTE_POSITION, self.positions)
            .with_inserted_attribute(bevy::mesh::Mesh::ATTRIBUTE_NORMAL, self.normals)
            .with_inserted_attribute(bevy::mesh::Mesh::ATTRIBUTE_COLOR, self.colors)
            .with_inserted_attribute(bevy::mesh::Mesh::ATTRIBUTE_UV_0, self.uvs)
    }
}

/// The Bevy mesh, with faces colored by `color_map` (sRGB; black if missing), scaled and translated by
/// `Mesh::scale_translation`, with that translation and scale.
#[must_use]
pub fn to_bevy<M: Tag>(mesh: &Mesh<M>, color_map: &HashMap<FaceKey<M>, [f32; 3]>) -> (bevy::mesh::Mesh, Vector3D, f64) {
    if mesh.faces.is_empty() {
        return (MeshBuilder::new().build(), Vector3D::zeros(), 1.);
    }
    let [bevy_mesh] = to_bevy_mapped(mesh, mesh, [color_map]);
    let (scale, translation) = mesh.scale_translation();
    (bevy_mesh, translation, scale)
}

/// The Bevy meshes of a mesh in several colorings, shaded as `shading`: a mesh with the same vertices (and faces) at
/// other positions, whose vertex normals are used. For example, a map of a surface onto another shape, shaded as the
/// surface.
#[must_use]
pub fn to_bevy_mapped<M: Tag, const N: usize>(mesh: &Mesh<M>, shading: &Mesh<M>, color_maps: [&HashMap<FaceKey<M>, [f32; 3]>; N]) -> [bevy::mesh::Mesh; N] {
    if mesh.faces.is_empty() {
        return std::array::from_fn(|_| MeshBuilder::new().build());
    }
    let (scale, translation) = mesh.scale_translation();
    builders(mesh, shading, color_maps).map(|mut builder| {
        builder.normalize(scale, translation);
        builder.build()
    })
}

// The builders of `to_bevy_mapped`, in mesh coordinates.
fn builders<M: Tag, const N: usize>(mesh: &Mesh<M>, shading: &Mesh<M>, color_maps: [&HashMap<FaceKey<M>, [f32; 3]>; N]) -> [MeshBuilder; N] {
    // Every vertex normal once, instead of once per face corner.
    let vert_normals: HashMap<VertKey<M>, [f32; 3]> = mesh.vert_ids().par_iter().map(|&v| (v, to_f32(shading.normal(v)))).collect::<Vec<_>>().into_iter().collect();

    let triangulated_faces = mesh
        .face_ids()
        .par_iter()
        .map(|&id| {
            let verts = mesh.vertices(id).collect_vec();
            let c = color_maps.map(|color_map| srgb_to_linear(color_map.get(&id).copied().unwrap_or([0., 0., 0.])));
            // Triangles as-is; quads split along v1-v3; larger polygons fan from v0.
            let corners: Vec<VertKey<M>> = match verts.as_slice() {
                &[v0, v1, v2] => vec![v0, v1, v2],
                &[v0, v1, v2, v3] => vec![v3, v0, v1, v1, v2, v3],
                vs if vs.len() > 4 => (1..vs.len() - 1).flat_map(|i| [vs[0], vs[i], vs[i + 1]]).collect(),
                _ => vec![],
            };
            let p = corners.iter().map(|&v| to_f32(mesh.position(v))).collect_vec();
            let n = corners.iter().map(|v| vert_normals[v]).collect_vec();
            (p, n, c)
        })
        .collect::<Vec<_>>();

    let total_len: usize = triangulated_faces.iter().map(|(p, _, _)| p.len()).sum();
    info!("Building mesh for Bevy with {total_len} vertices.");

    let mut positions = Vec::with_capacity(total_len);
    let mut normals = Vec::with_capacity(total_len);
    let mut colors: [Vec<[f32; 4]>; N] = std::array::from_fn(|_| Vec::with_capacity(total_len));

    for (p, n, c) in triangulated_faces {
        for (colors, c) in colors.iter_mut().zip(c) {
            colors.extend(std::iter::repeat_n(c, p.len()));
        }
        positions.extend(p);
        normals.extend(n);
    }
    // The geometry is copied for all but the last coloring.
    let mut colors = colors.into_iter();
    std::array::from_fn(|i| {
        let (positions, normals) = if i + 1 == N { (std::mem::take(&mut positions), std::mem::take(&mut normals)) } else { (positions.clone(), normals.clone()) };
        MeshBuilder { uvs: vec![[0., 0.]; positions.len()], positions, normals, colors: colors.next().expect("a coloring") }
    })
}

/// The wireframe as Bevy gizmos.
#[must_use]
pub fn gizmos<M: Tag>(mesh: &Mesh<M>, color: [f32; 3]) -> bevy::gizmos::GizmoAsset {
    let mut gizmo = bevy::gizmos::GizmoAsset::new();
    let (scale, translation) = mesh.scale_translation();
    // Half-edges come in twin pairs; draw each undirected edge once.
    for e in mesh.edge_ids_iter().filter(|&e| e < mesh.twin(e)) {
        let u = mesh.position(mesh.root(e));
        let v = mesh.position(mesh.toor(e));
        let [u, v] = [u, v].map(|p| bevy::math::Vec3::from(to_f32(p * scale + translation)));
        gizmo.line(u, v, bevy::color::Color::srgb_from_array(color));
    }
    gizmo
}

fn to_f32(vec: Vector3D) -> [f32; 3] {
    [vec.x as f32, vec.y as f32, vec.z as f32]
}

fn srgb_to_linear(color: [f32; 3]) -> [f32; 4] {
    bevy::color::ColorToComponents::to_f32_array(bevy::color::Color::srgb_from_array(color).to_linear())
}
