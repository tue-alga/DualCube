//! Render objects (meshes and gizmos per scene), their visibility settings,
//! and the systems that keep the spawned entities in sync with them.

use super::Objects;
use super::slicer::{ObjectBounds, Slice};
use super::surface::{Shading, Surface, SurfaceMaterial, SurfaceParams, TranslucentMaterial, TranslucentSurface};
use crate::colors::Kolor;
use crate::resources::Configuration;
use bevy::mesh::{Mesh as BevyMesh, VertexAttributeValues};
use bevy::prelude::*;
use bevy_toon::ToonMaterial;
use mehsh::prelude::*;
use rustc_hash::FxHashMap as HashMap;
use std::sync::Arc;

/// How the input mesh is placed in the view (see `Mesh::scale_translation`).
#[derive(Default, Debug, Clone)]
pub struct MeshProperties {
    pub scale: f64,
    pub translation: Vector3D,
}

impl MeshProperties {
    /// A position on the mesh in the view.
    pub fn to_view(&self, position: Vector3D) -> Vec3 {
        super::gizmos::world_to_view(position, self.translation, self.scale)
    }

    /// A position in the view on the mesh.
    pub fn to_world(&self, p: Vec3) -> Vector3D {
        (Vector3D::new(f64::from(p.x), f64::from(p.y), f64::from(p.z)) - self.translation) / self.scale
    }
}

/// Marks the input mesh, the target for raycasting in the interactive modes.
#[derive(Component)]
pub struct MainMesh;

/// A single renderable feature of a [`RenderObject`]. Its data is shared (cloning it is cheap): a feature that is the
/// same in a new store (e.g., the input mesh, or the skeleton layers, during an optimization) is not copied into the
/// assets again, so it is not uploaded again either (see `sync_renders`).
#[derive(Clone)]
pub enum RenderAsset {
    Mesh(Arc<BevyMesh>),
    TranslucentMesh(Arc<BevyMesh>),
    Gizmo { asset: Arc<GizmoAsset>, line_width: f32, depth_bias: f32 },
}

impl RenderAsset {
    pub fn mesh(mesh: BevyMesh) -> Self {
        Self::Mesh(Arc::new(mesh))
    }

    pub fn translucent_mesh(mesh: BevyMesh) -> Self {
        Self::TranslucentMesh(Arc::new(mesh))
    }

    /// Lines of the given width (in pixels), without depth bias.
    pub fn gizmo(asset: GizmoAsset, line_width: f32) -> Self {
        Self::Gizmo { asset: Arc::new(asset), line_width, depth_bias: 0. }
    }

    // Whether the two are the same feature (the same shared data, drawn the same way).
    fn same(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Mesh(a), Self::Mesh(b)) | (Self::TranslucentMesh(a), Self::TranslucentMesh(b)) => Arc::ptr_eq(a, b),
            (Self::Gizmo { asset: a, line_width: wa, depth_bias: da }, Self::Gizmo { asset: b, line_width: wb, depth_bias: db }) => Arc::ptr_eq(a, b) && wa == wb && da == db,
            _ => false,
        }
    }

    // (An empty mesh, e.g. the loops of an axis without loops, is not rendered: Bevy warns about it.)
    fn is_empty(&self) -> bool {
        matches!(self, Self::Mesh(mesh) if mesh.count_vertices() == 0)
    }

    /// How the feature is shown in the list of layers: its kind, and its most common colors.
    pub fn icon(&self) -> LayerIcon {
        let (kind, colors): (_, Vec<LinearRgba>) = match self {
            Self::Mesh(mesh) | Self::TranslucentMesh(mesh) => {
                let colors = match mesh.attribute(BevyMesh::ATTRIBUTE_COLOR) {
                    Some(VertexAttributeValues::Float32x4(colors)) => colors.iter().map(|&c| LinearRgba::from_f32_array(c)).collect(),
                    _ => Vec::new(),
                };
                let kind = if matches!(self, Self::Mesh(_)) { LayerKind::Surface } else { LayerKind::Translucent };
                (kind, colors)
            }
            Self::Gizmo { asset, .. } => {
                let buffer = asset.buffer();
                let colors = buffer.list_colors.iter().chain(&buffer.strip_colors).copied().collect();
                (LayerKind::Lines, colors)
            }
        };
        LayerIcon { kind, colors: common_colors(&colors) }
    }
}

/// How a layer is shown in the list of layers (see `RenderAsset::icon`).
#[derive(Clone, Debug, PartialEq)]
pub struct LayerIcon {
    pub kind: LayerKind,
    /// Its most common colors (at most three, the most common first; none for a feature without content).
    pub colors: Vec<Kolor>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayerKind {
    Surface,
    Translucent,
    Lines,
}

// The most common of the colors (in sRGB), from a sample of at most a few thousand of them; colors that make up less
// than a twentieth of the sample are left out (but for the most common one, e.g. of a gradient).
fn common_colors(colors: &[LinearRgba]) -> Vec<Kolor> {
    const SAMPLE: usize = 4096;
    let step = colors.len().div_ceil(SAMPLE).max(1);
    let mut counts: HashMap<[u8; 3], usize> = HashMap::default();
    let mut total = 0;
    for color in colors.iter().step_by(step) {
        // (The strips are separated by NaN.)
        if color.red.is_nan() {
            continue;
        }
        counts.entry(Srgba::from(*color).to_u8_array_no_alpha()).and_modify(|n| *n += 1).or_insert(1);
        total += 1;
    }
    let mut counts: Vec<_> = counts.into_iter().collect();
    counts.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    counts.into_iter().enumerate().take_while(|&(i, (_, n))| i == 0 || n * 20 >= total).take(3).map(|(_, count)| count).map(|(c, _)| c.map(|v| f32::from(v) / 255.)).collect()
}

/// All renderable features of one of the [`Objects`], keyed by label.
#[derive(Clone, Default)]
pub struct RenderObject {
    pub labels: Vec<String>,
    pub features: HashMap<String, RenderAsset>,
}

impl RenderObject {
    pub fn add(&mut self, label: &str, asset: RenderAsset) -> &mut Self {
        self.labels.push(label.to_owned());
        if !asset.is_empty() {
            self.features.insert(label.to_owned(), asset);
        }
        self
    }

    pub fn mesh<M: Tag>(&mut self, mesh: &mehsh::prelude::Mesh<M>, color_map: &HashMap<FaceKey<M>, Kolor>, label: &str) -> &mut Self {
        self.add(label, RenderAsset::mesh(mehsh::integrations::bevy::to_bevy(mesh, color_map).0))
    }

    pub fn gizmo(&mut self, gizmo: GizmoAsset, width: f32, label: &str) -> &mut Self {
        self.add(label, RenderAsset::gizmo(gizmo, width))
    }
}

#[derive(Default, Resource)]
pub struct RenderObjectStore {
    pub objects: HashMap<Objects, RenderObject>,
}

#[derive(Clone, Default, PartialEq)]
pub struct RenderObjectSetting {
    pub labels: Vec<String>,
    /// Whether each feature is shown, by label.
    pub visible: HashMap<String, bool>,
}

#[derive(Default, Resource)]
pub struct RenderObjectSettingStore {
    pub objects: HashMap<Objects, RenderObjectSetting>,
    /// The icons of the layers with content (see `RenderAsset::icon`); the layers without have none.
    pub icons: HashMap<(Objects, String), LayerIcon>,
    last_applied_objects: HashMap<Objects, RenderObjectSetting>,
}

/// Syncs the settings store with the object store: every feature gets a
/// visibility toggle, newly seen features start with their default visibility.
pub fn update_render_settings(render_object_store: Res<'_, RenderObjectStore>, mut render_settings_store: ResMut<'_, RenderObjectSettingStore>) {
    let default = |object: &Objects, label: &str| matches!((object, label), (Objects::InputMesh, "lambert" | "wireframe") | (Objects::Polycube | Objects::PolycubeMap, "colored" | "paths" | "flat paths"));
    if !render_object_store.is_changed() {
        return;
    }
    render_settings_store.icons = render_object_store
        .objects
        .iter()
        .flat_map(|(&object, render_object)| {
            render_object
                .features
                .iter()
                .map(move |(label, asset)| ((object, label.clone()), asset.icon()))
                // (E.g. the lines of the loops of an axis without loops.)
                .filter(|(_, icon)| !icon.colors.is_empty())
        })
        .collect();
    for (object, render_object) in &render_object_store.objects {
        let mut settings = render_settings_store.objects.get(object).map_or_else(HashMap::default, |s| s.visible.clone());
        // (Also for features without content yet, e.g. empty meshes: a view chosen now sets their visibility.)
        for label in &render_object.labels {
            settings.entry(label.clone()).or_insert(default(object, label));
        }
        let new_setting = RenderObjectSetting { labels: render_object.labels.clone(), visible: settings };
        if render_settings_store.objects.get(object) != Some(&new_setting) {
            render_settings_store.objects.insert(*object, new_setting);
        }
    }
}

/// The handles of a spawned feature (its asset is replaced in place when the feature changes).
enum SpawnedAsset {
    Mesh(Handle<BevyMesh>),
    TranslucentMesh(Handle<BevyMesh>),
    Gizmo(Handle<GizmoAsset>),
}

/// The spawned entities of the visible features and the covers of the objects, and the materials of the objects.
#[derive(Default)]
pub struct Spawned {
    // (With the feature as it was last applied: it is only applied again when it changed.)
    features: HashMap<(Objects, String), (Entity, SpawnedAsset, RenderAsset)>,
    covers: HashMap<Objects, Entity>,
    materials: HashMap<Objects, Materials>,
}

/// The materials of an object (each object has its own, as the slice is in its coordinates, see `slicer`): of its cover
/// (the background), of its translucent features and loops (blended, for the glow on their negative side), of its
/// opaque surfaces (unlit and toon-shaded), and of the ghost of the part of its surface sliced away.
#[derive(Clone)]
struct Materials {
    background: Handle<StandardMaterial>,
    translucent: Handle<TranslucentMaterial>,
    flat: Handle<SurfaceMaterial>,
    toon: Handle<SurfaceMaterial>,
    ghost: Handle<TranslucentMaterial>,
}

impl Materials {
    fn new(keep: (Vec3, Vec3), ghost: bool, materials: &mut Assets<StandardMaterial>, surface_materials: &mut Assets<SurfaceMaterial>, translucent_materials: &mut Assets<TranslucentMaterial>) -> Self {
        let mut surface = |shading| surface_materials.add(SurfaceMaterial { base: ToonMaterial::default(), extension: Surface { params: SurfaceParams::new(shading, keep) } });
        let flat = surface(Shading::Unlit);
        // (DUALCUBE_UNLIT set: no toon shading, every surface flat in its colors, e.g. for a figure.)
        let toon = surface(if std::env::var_os("DUALCUBE_UNLIT").is_some() { Shading::Unlit } else { Shading::Toon });
        let mut translucent = |shading, keep| translucent_materials.add(TranslucentMaterial { base: ToonMaterial::default(), extension: TranslucentSurface { params: SurfaceParams::new(shading, keep) } });
        Self { flat, toon, translucent: translucent(Shading::Unlit, keep), ghost: translucent(Shading::Ghost, ghost_keep(keep, ghost)), background: materials.add(StandardMaterial { unlit: true, ..default() }) }
    }

    /// Follows the slice (the box kept, in the world), with or without the ghost of the part cut away.
    fn set_keep(&self, keep: (Vec3, Vec3), ghost: bool, surface_materials: &mut Assets<SurfaceMaterial>, translucent_materials: &mut Assets<TranslucentMaterial>) {
        for handle in [&self.flat, &self.toon] {
            if let Some(mut material) = surface_materials.get_mut(handle) {
                material.extension.params.set_keep(keep);
            }
        }
        if let Some(mut material) = translucent_materials.get_mut(&self.translucent) {
            material.extension.params.set_keep(keep);
        }
        if let Some(mut material) = translucent_materials.get_mut(&self.ghost) {
            material.extension.params.set_keep(ghost_keep(keep, ghost));
        }
    }
}

/// The box the ghost leaves out: the box kept, or everything (so nothing of the ghost is drawn) without the ghost.
fn ghost_keep(keep: (Vec3, Vec3), ghost: bool) -> (Vec3, Vec3) {
    if ghost { keep } else { (Vec3::splat(f32::MIN), Vec3::splat(f32::MAX)) }
}

/// Keeps the spawned entities in sync with the object store, the visibility settings and the slice. Features that stay
/// visible keep their entities: on new data their assets are replaced in place, so the view never shows an empty frame
/// (despawning and respawning everything would make the renders flicker on every update, e.g. during an optimization).
pub fn sync_renders(
    mut commands: Commands<'_, '_>, mut meshes: ResMut<'_, Assets<BevyMesh>>, mut gizmos: ResMut<'_, Assets<GizmoAsset>>, mut standard_materials: ResMut<'_, Assets<StandardMaterial>>, mut surface_materials: ResMut<'_, Assets<SurfaceMaterial>>, mut translucent_materials: ResMut<'_, Assets<TranslucentMaterial>>, configuration: Res<'_, Configuration>, slice: Res<'_, Slice>, bounds: Res<'_, ObjectBounds>, render_object_store: Res<'_, RenderObjectStore>,
    mut render_settings_store: ResMut<'_, RenderObjectSettingStore>, mut spawned: Local<'_, Spawned>,
) {
    let content_changed = render_object_store.is_changed();
    let settings_changed = render_settings_store.objects != render_settings_store.last_applied_objects;
    let slice_changed = slice.is_changed() || bounds.is_changed();
    if !content_changed && !settings_changed && !configuration.is_changed() && !slice_changed {
        return;
    }

    // (Created once per object; the background follows the style, the surfaces the slice.)
    let background = super::clear_color();
    for object in Objects::ALL {
        let keep = slice.kept_in_world(&bounds, object);
        let materials = spawned.materials.entry(object).or_insert_with(|| Materials::new(keep, slice.ghost, &mut standard_materials, &mut surface_materials, &mut translucent_materials));
        if let Some(mut material) = standard_materials.get_mut(&materials.background)
            && material.base_color != background
        {
            material.base_color = background;
        }
        if slice_changed {
            materials.set_keep(keep, slice.ghost, &mut surface_materials, &mut translucent_materials);
        }
    }
    if content_changed || settings_changed {
        spawn_features(&mut commands, &mut meshes, &mut gizmos, &render_object_store, &mut render_settings_store, &mut spawned, content_changed);
    }
    // The lines are sliced on the CPU (they are drawn by Bevy's gizmos), from the lines as they are.
    if slice_changed || ((content_changed || settings_changed) && slice.cuts()) {
        for ((object, _), (_, handle, applied)) in &spawned.features {
            if let (SpawnedAsset::Gizmo(handle), RenderAsset::Gizmo { asset, .. }) = (handle, applied)
                && let Some(mut current) = gizmos.get_mut(handle)
            {
                *current = match slice.kept(&bounds, *object) {
                    Some(keep) => slice_lines(asset, keep),
                    None => (**asset).clone(),
                };
            }
        }
    }
}

// Despawns the features that are gone or hidden, and spawns (or updates) the visible ones and the covers.
fn spawn_features(commands: &mut Commands<'_, '_>, meshes: &mut Assets<BevyMesh>, gizmos: &mut Assets<GizmoAsset>, render_object_store: &RenderObjectStore, render_settings_store: &mut RenderObjectSettingStore, spawned: &mut Spawned, content_changed: bool) {
    let visible = |object: Objects, label: &str| render_settings_store.objects.get(&object).and_then(|s| s.visible.get(label)).is_some_and(|&v| v);

    // Despawn the features that are gone or hidden, and the covers of the objects that are gone.
    spawned.features.retain(|(object, label), (entity, _, _)| {
        let keep = render_object_store.objects.get(object).is_some_and(|o| o.features.contains_key(label)) && visible(*object, label);
        if !keep {
            commands.entity(*entity).despawn();
        }
        keep
    });
    spawned.covers.retain(|object, entity| {
        let keep = render_object_store.objects.contains_key(object);
        if !keep {
            commands.entity(*entity).despawn();
        }
        keep
    });

    for (&object, render_object) in &render_object_store.objects {
        let translation = Vec3::from(object);
        let materials = spawned.materials[&object].clone();
        for (label, asset) in &render_object.features {
            if !visible(object, label) {
                continue;
            }
            let key = (object, label.clone());
            // On new data, replace the assets of the spawned features in place (unless they are the same).
            match (spawned.features.get_mut(&key), asset) {
                (Some((_, _, applied)), _) if !content_changed || applied.same(asset) => continue,
                (Some((_, SpawnedAsset::Mesh(handle), applied)), RenderAsset::Mesh(mesh)) | (Some((_, SpawnedAsset::TranslucentMesh(handle), applied)), RenderAsset::TranslucentMesh(mesh)) => {
                    if let Some(mut current) = meshes.get_mut(&*handle) {
                        *current = (**mesh).clone();
                    }
                    *applied = asset.clone();
                    continue;
                }
                (Some((entity, SpawnedAsset::Gizmo(handle), applied)), RenderAsset::Gizmo { asset: gizmo_asset, line_width, depth_bias }) => {
                    if let Some(mut current) = gizmos.get_mut(&*handle) {
                        *current = (**gizmo_asset).clone();
                    }
                    commands.entity(*entity).insert(gizmo(handle.clone(), *line_width, *depth_bias));
                    *applied = asset.clone();
                    continue;
                }
                // A feature of another kind under the same label: respawn it.
                (Some((entity, _, _)), _) => {
                    commands.entity(*entity).despawn();
                }
                (None, _) => {}
            }
            let spawned_feature = match asset {
                RenderAsset::Mesh(mesh) | RenderAsset::TranslucentMesh(mesh) => {
                    let translucent = matches!(asset, RenderAsset::TranslucentMesh(_));
                    let handle = meshes.add((**mesh).clone());
                    let mut entity = commands.spawn((Mesh3d(handle.clone()), Transform::from_translation(translation)));
                    // The translucent objects and the loops are blended; the polycube is unlit; the surface meshes (and
                    // the polycube map, shaded as the input mesh) are toon-shaded; the colorings of the model's surface
                    // (and of the polycube map) also show the ghost of the part sliced away.
                    let sliced = matches!((object, label.as_str()), (Objects::InputMesh, "gray" | "black" | "lambert" | "features" | "protrusions" | "segmentation" | "alignment") | (Objects::PolycubeMap, "gray" | "black" | "colored"));
                    if translucent || label.ends_with("loops") {
                        entity.insert(MeshMaterial3d(materials.translucent.clone()));
                    } else if object == Objects::Polycube {
                        entity.insert(MeshMaterial3d(materials.flat.clone()));
                    } else if sliced {
                        entity.insert(MeshMaterial3d(materials.toon.clone()));
                        // (With the ghost of the part sliced away, see `slicer`.)
                        entity.with_child((Mesh3d(handle.clone()), MeshMaterial3d(materials.ghost.clone())));
                    } else {
                        entity.insert(MeshMaterial3d(materials.toon.clone()));
                    }
                    if object == Objects::InputMesh && super::objects::skeleton::SkeletonLayer::from_label(label).is_none_or(|layer| layer.is_surface()) {
                        entity.insert(MainMesh);
                    }
                    let handle = if translucent { SpawnedAsset::TranslucentMesh(handle) } else { SpawnedAsset::Mesh(handle) };
                    (entity.id(), handle, asset.clone())
                }
                RenderAsset::Gizmo { asset: gizmo_asset, line_width, depth_bias } => {
                    let handle = gizmos.add((**gizmo_asset).clone());
                    let entity = commands.spawn((gizmo(handle.clone(), *line_width, *depth_bias), Transform::from_translation(translation)));
                    (entity.id(), SpawnedAsset::Gizmo(handle), asset.clone())
                }
            };
            spawned.features.insert(key, spawned_feature);
        }

        // A cover such that the object is view-blocked from the others.
        spawned.covers.entry(object).or_insert_with(|| commands.spawn((Mesh3d(meshes.add(Sphere::new(400.))), MeshMaterial3d(materials.background.clone()), Transform::from_translation(translation))).id());
    }

    render_settings_store.last_applied_objects = render_settings_store.objects.clone();
}

/// The lines with both ends in the box kept by the slice (in the coordinates of their object, see `Slice::kept`).
fn slice_lines(lines: &GizmoAsset, (min, max): (Vec3, Vec3)) -> GizmoAsset {
    let kept = |p: Vec3| p.cmpge(min).all() && p.cmple(max).all();
    let buffer = lines.buffer();
    let mut sliced = GizmoAsset::new();
    let list = buffer.list_positions.chunks_exact(2).zip(buffer.list_colors.chunks_exact(2));
    // (The strips are separated by NaN.)
    let strips = buffer.strip_positions.windows(2).zip(buffer.strip_colors.windows(2)).filter(|(p, _)| p[0].is_finite() && p[1].is_finite());
    for (p, c) in list.chain(strips) {
        if kept(p[0]) && kept(p[1]) {
            sliced.line_gradient(p[0], p[1], c[0], c[1]);
        }
    }
    sliced
}

fn gizmo(handle: Handle<GizmoAsset>, width: f32, depth_bias: f32) -> Gizmo {
    let line_config = GizmoLineConfig { width, joints: GizmoLineJoint::Round(4), ..Default::default() };
    Gizmo { handle, line_config, depth_bias }
}
