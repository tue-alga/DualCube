//! The layers of the skeleton initialization on the model: the deflated mesh, the skeleton graphs (raw, refined,
//! labeled), the surface patches of the skeleton nodes and their boundaries, and the placed cubes.

pub(crate) mod cubes;

use super::super::store::{RenderAsset, RenderObject, RenderObjectStore};
use crate::colors::{self, Perspective};
use crate::render::Objects;
use crate::resources::{Configuration, InputResource, SkeletonResource};
use bevy::mesh::{Mesh as BevyMesh, VertexAttributeValues};
use bevy::prelude::*;
use bevy::tasks::futures_lite::future;
use bevy::tasks::{AsyncComputeTaskPool, Task};
use dualcube::prelude::*;
use dualcube::skeleton::{DualLoops, LabeledSkeleton, Skeleton, SkeletonEdgeID, SkeletonNodeID};
use mehsh::integrations::bevy::MeshBuilder;
use std::f64::consts::{PI, TAU};
use std::sync::Arc;

// Width of the patch boundaries.
const BOUNDARY_WIDTH: f32 = 1.5;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SkeletonLayer {
    Skeleton,
    GraySkeleton,
    Raw,
    TreeLabeled,
    Labeled,
    Patches,
    TranslucentPatches,
    Boundaries,
    OptimizedPatches,
    TranslucentOptimizedPatches,
    OptimizedBoundaries,
    OptimizedSkeleton,
    OptimizedGraySkeleton,
    Deflated,
    PlacedSkeleton,
    NodeCubes,
    NodeCubeEdges,
    Cubes,
    CubesPrimal,
    CubesDual,
    CubeEdges,
    LiftedLoops,
}

impl SkeletonLayer {
    pub const ALL: [Self; 22] = [Self::Skeleton, Self::GraySkeleton, Self::Raw, Self::TreeLabeled, Self::Labeled, Self::Patches, Self::TranslucentPatches, Self::Boundaries, Self::OptimizedPatches, Self::TranslucentOptimizedPatches, Self::OptimizedBoundaries, Self::OptimizedSkeleton, Self::OptimizedGraySkeleton, Self::Deflated, Self::PlacedSkeleton, Self::NodeCubes, Self::NodeCubeEdges, Self::Cubes, Self::CubesPrimal, Self::CubesDual, Self::CubeEdges, Self::LiftedLoops];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Skeleton => "skeleton",
            Self::GraySkeleton => "gray skeleton",
            Self::Raw => "raw skeleton",
            Self::TreeLabeled => "tree labeled skeleton",
            Self::Labeled => "labeled skeleton",
            Self::Patches => "patches",
            Self::TranslucentPatches => "translucent patches",
            Self::Boundaries => "patch boundaries",
            Self::OptimizedPatches => "optimized patches",
            Self::TranslucentOptimizedPatches => "translucent optimized patches",
            Self::OptimizedBoundaries => "optimized patch boundaries",
            Self::OptimizedSkeleton => "optimized skeleton",
            Self::OptimizedGraySkeleton => "optimized gray skeleton",
            Self::Deflated => "deflated",
            Self::PlacedSkeleton => "placed skeleton",
            Self::NodeCubes => "node cubes",
            Self::NodeCubeEdges => "node cube edges",
            Self::Cubes => "placed cubes",
            Self::CubesPrimal => "primal cubes",
            Self::CubesDual => "dual cubes",
            Self::CubeEdges => "cube edges",
            Self::LiftedLoops => "lifted loops",
        }
    }

    pub fn from_label(label: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|layer| layer.label() == label)
    }

    pub fn is_surface(self) -> bool {
        matches!(self, Self::Patches | Self::TranslucentPatches | Self::Boundaries | Self::OptimizedPatches | Self::TranslucentOptimizedPatches | Self::OptimizedBoundaries | Self::LiftedLoops)
    }
}

/// The layers of the skeleton initialization (see `build`): those shown, and those being built in the background (from
/// a copy of the results; building them takes long on large models, and would hold up the frames).
#[derive(Resource, Default)]
pub struct SkeletonLayers {
    shown: RenderObject,
    building: Option<Task<RenderObject>>,
}

impl SkeletonLayers {
    /// Whether new layers are being built.
    pub fn pending(&self) -> bool {
        self.building.is_some()
    }
}

/// Keeps the skeleton layers of the input mesh up to date: builds them anew in the background when the results change
/// (the layers shown stay until the new ones are ready; a newer change replaces a build that has not finished).
pub fn sync(state: Res<'_, SkeletonResource>, input: Res<'_, InputResource>, configuration: Option<Res<'_, Configuration>>, mut store: ResMut<'_, RenderObjectStore>, mut layers: ResMut<'_, SkeletonLayers>, mut built_width: Local<'_, Option<f64>>) {
    // (The lifted loops are drawn as wide as the loops.)
    let loop_width = configuration.map_or(Configuration::default().loop_width, |c| c.loop_width);
    if state.is_changed() || input.is_changed() || *built_width != Some(loop_width) {
        *built_width = Some(loop_width);
        let (mesh, snapshot) = (input.mesh.clone(), state.snapshot());
        layers.building = Some(AsyncComputeTaskPool::get().spawn(async move { build(&mesh, &snapshot, loop_width) }));
    }
    let built = layers.building.as_mut().and_then(|task| future::block_on(future::poll_once(task)));
    if let Some(built) = built {
        layers.building = None;
        layers.shown = built;
    } else if !store.is_changed() {
        return;
    }
    if let Some(object) = store.objects.get_mut(&Objects::InputMesh) {
        object.labels.retain(|label| SkeletonLayer::from_label(label).is_none());
        object.features.retain(|label, _| SkeletonLayer::from_label(label).is_none());
        for label in &layers.shown.labels {
            object.add(label, layers.shown.features[label].clone());
        }
    }
}

pub(crate) fn build(mesh: &Arc<mehsh::prelude::Mesh<INPUT>>, state: &SkeletonResource, loop_width: f64) -> RenderObject {
    let mut object = RenderObject::default();
    let Some(contracted) = state.contracted_mesh() else {
        return object;
    };
    let (scale, translation) = mesh.scale_translation();
    // A chosen contraction stage replaces the final positions.
    let stages = state.contraction_stages.as_ref();
    let stage = state.contraction_stage.and_then(|i| stages.and_then(|s| s.get(i)).filter(|p| p.len() == contracted.nr_verts()));
    let index: std::collections::HashMap<_, _> = contracted.vert_ids().into_iter().enumerate().map(|(i, v)| (v, i)).collect();
    let position = |v| stage.map_or_else(|| contracted.position(v), |p| p[index[&v]]);
    let mut deflated = MeshBuilder::new();
    for f in contracted.face_ids() {
        let points: Vec<_> = contracted.vertices(f).map(position).collect();
        let p = [points[0], points[1], points[2]];
        let normal = (p[1] - p[0]).cross(&(p[2] - p[0])).try_normalize(1e-20).unwrap_or(Vector3D::z());
        deflated.add_triangle(p, [normal; 3], colors::LIGHT_GRAY);
    }
    deflated.normalize(scale, translation);
    object.add(SkeletonLayer::Deflated.label(), RenderAsset::mesh(deflated.build()));
    let Some(extraction) = state.extraction() else {
        return object;
    };
    let current = state.current_skeleton().unwrap_or(&extraction.skeleton);
    // One color per node for every stage, the optimized skeleton first.
    let progress = &state.progress;
    let optimized = progress.optimized.as_ref().map(|o| &o.labeled.skeleton);
    let stages: Vec<_> = [optimized, Some(current), Some(&extraction.raw)].into_iter().flatten().collect();
    let colors = region_colors(&stages);
    object.add(SkeletonLayer::Skeleton.label(), RenderAsset::mesh(graph(current, None, &colors, scale, translation)));
    object.add(SkeletonLayer::GraySkeleton.label(), RenderAsset::mesh(graph(current, None, &HashMap::default(), scale, translation)));
    object.add(SkeletonLayer::Raw.label(), RenderAsset::mesh(graph(&extraction.raw, None, &colors, scale, translation)));
    if let Some(attempt) = &progress.labeling
        && let Some(skeleton) = &attempt.tree_skeleton
    {
        object.add(SkeletonLayer::TreeLabeled.label(), RenderAsset::mesh(graph_with_labels(skeleton, |e| attempt.tree_labels.get(e).copied(), |e| !attempt.tree_labels.contains_key(e), |_| colors::LIGHT_GRAY, scale, translation)));
    }
    let labeled = if let Some(attempt) = &progress.labeling { Some(graph_with_labels(&attempt.skeleton, |e| attempt.labels.get(e).copied(), |e| attempt.outside_tree(e), |_| colors::LIGHT_GRAY, scale, translation)) } else { progress.labeled.as_ref().map(|labeled| graph(&labeled.skeleton, Some(labeled), &colors, scale, translation)) };
    if let Some(labeled) = labeled {
        object.add(SkeletonLayer::Labeled.label(), RenderAsset::mesh(labeled));
    }
    if let Some(optimized) = &progress.optimized {
        let labeled = &optimized.labeled;
        object.add(SkeletonLayer::OptimizedSkeleton.label(), RenderAsset::mesh(graph(&labeled.skeleton, Some(labeled), &colors, scale, translation)));
        object.add(SkeletonLayer::OptimizedGraySkeleton.label(), RenderAsset::mesh(graph(&labeled.skeleton, None, &HashMap::default(), scale, translation)));
    }
    if let Some(realized) = progress.optimized.as_ref().or(progress.realized.as_ref()) {
        cubes::add(&mut object, realized, &colors);
    }
    if let Some(drawing) = progress.drawing.as_ref().filter(|d| !d.lifted.is_empty()) {
        object.gizmo(loop_lines(mesh, &drawing.lifted, loop_width, scale, translation), super::input_mesh::LOOP_WIDTH, SkeletonLayer::LiftedLoops.label());
    }
    let surfaces = [(Some(current), SkeletonLayer::Patches, SkeletonLayer::TranslucentPatches, SkeletonLayer::Boundaries), (optimized, SkeletonLayer::OptimizedPatches, SkeletonLayer::TranslucentOptimizedPatches, SkeletonLayer::OptimizedBoundaries)];
    for (skeleton, patches, translucent, boundaries) in surfaces {
        let Some(skeleton) = skeleton else {
            continue;
        };
        match dualcube::skeleton::geometry::SurfaceGeometry::build(mesh, skeleton) {
            Ok(geometry) => {
                add_surface(&mut object, &colors, &geometry, (patches, translucent, boundaries), scale, translation);
            }
            Err(error) => warn!("Could not build {} geometry: {error}", patches.label()),
        }
    }
    object
}

fn add_surface(object: &mut RenderObject, colors: &HashMap<SkeletonNodeID, [f32; 3]>, geometry: &dualcube::skeleton::geometry::SurfaceGeometry, (patch_layer, translucent_layer, boundary_layer): (SkeletonLayer, SkeletonLayer, SkeletonLayer), scale: f64, translation: Vector3D) {
    let mut patches = MeshBuilder::new();
    for triangle in &geometry.triangles {
        let [a, b, c] = triangle.points;
        let normal = (b - a).cross(&(c - a)).normalize();
        let color = colors.get(&triangle.node).copied().unwrap_or(colors::LIGHT_GRAY);
        patches.add_triangle(triangle.points, [normal; 3], color);
    }
    patches.normalize(scale, translation);
    let mut patches = patches.build();
    object.add(patch_layer.label(), RenderAsset::mesh(patches.clone()));
    // The translucent variant, for the combined views.
    if let Some(VertexAttributeValues::Float32x4(colors)) = patches.attribute_mut(BevyMesh::ATTRIBUTE_COLOR) {
        for color in colors {
            color[3] = 0.3;
        }
    }
    object.add(translucent_layer.label(), RenderAsset::translucent_mesh(patches));
    object.gizmo(boundary_lines(geometry, |_| true, scale, translation), BOUNDARY_WIDTH, boundary_layer.label());
}

// The patch boundaries it keeps, as lines.
fn boundary_lines(geometry: &dualcube::skeleton::geometry::SurfaceGeometry, keep: impl Fn(SkeletonEdgeID) -> bool, scale: f64, translation: Vector3D) -> GizmoAsset {
    let mut lines = GizmoAsset::new();
    let at = |p| crate::render::gizmos::world_to_view(p, translation, scale);
    for boundary in geometry.boundaries.iter().filter(|b| keep(b.edge)) {
        for pair in boundary.points.windows(2) {
            lines.line(at(pair[0]), at(pair[1]), colors::to_bevy(colors::DARK_GRAY));
        }
    }
    lines
}

/// All loops as lines on the surface in their colors, as in the Dual view (see `input_mesh::loop_lines`).
fn loop_lines(mesh: &Arc<mehsh::prelude::Mesh<INPUT>>, loops: &DualLoops, loop_width: f64, scale: f64, translation: Vector3D) -> GizmoAsset {
    let mut solution = Solution::new(mesh.clone());
    solution.loops = loops.clone();
    let half = crate::render::gizmos::loop_half_width(mesh.as_ref(), loop_width);
    let mut lines = GizmoAsset::new();
    for (id, curve) in &solution.loops {
        let frames = solution.loop_band(id, half);
        let color = colors::to_bevy(colors::from_direction(curve.direction, Perspective::Dual));
        crate::render::gizmos::frame_lines(&mut lines, &frames, true, super::input_mesh::LOOP_LIFT * half, color, translation, scale);
    }
    lines
}

/// Labeled: edges in axis colors and gray nodes; else gray edges and nodes in their colors.
pub(crate) fn graph(skeleton: &Skeleton, labeled: Option<&LabeledSkeleton>, node_colors: &HashMap<SkeletonNodeID, colors::Kolor>, scale: f64, translation: Vector3D) -> BevyMesh {
    let node_color = |id| if labeled.is_some() { colors::LIGHT_GRAY } else { node_colors.get(&id).copied().unwrap_or(colors::LIGHT_GRAY) };
    graph_with_labels(skeleton, |e| labeled.and_then(|s| s.labels.get(e)).copied(), |_| false, node_color, scale, translation)
}

fn graph_with_labels(skeleton: &Skeleton, label: impl Fn(SkeletonEdgeID) -> Option<dualcube::skeleton::EdgeLabel>, non_tree: impl Fn(SkeletonEdgeID) -> bool, node_color: impl Fn(SkeletonNodeID) -> colors::Kolor, scale: f64, translation: Vector3D) -> BevyMesh {
    let mut builder = MeshBuilder::new();
    let position = |id| skeleton.nodes[id].position * scale + translation;
    let edge_color = |id: SkeletonEdgeID| label(id).map_or(colors::LIGHT_GRAY, |label| colors::from_direction(label.direction, Perspective::Primal));
    for (id, edge) in &skeleton.edges {
        tube(
            &mut builder,
            position(edge.nodes[0]),
            position(edge.nodes[1]),
            // Repair subdivisions inherit non-MST status; unresolved cycle edges stay gray.
            if non_tree(id) { 0.2 } else { 0.09 },
            edge_color(id),
        );
    }
    for id in skeleton.nodes.keys() {
        sphere(&mut builder, position(id), 0.2, node_color(id));
    }
    builder.build()
}

fn sphere(builder: &mut MeshBuilder, center: Vector3D, radius: f64, color: colors::Kolor) {
    let normal = |i: usize, j: usize| {
        let theta = PI * i as f64 / 8.;
        let phi = TAU * j as f64 / 12.;
        Vector3D::new(theta.sin() * phi.cos(), theta.cos(), theta.sin() * phi.sin())
    };
    for i in 0..8 {
        for j in 0..12 {
            let [a, b, c, d] = [normal(i, j), normal(i, j + 1), normal(i + 1, j + 1), normal(i + 1, j)];
            for normals in [[a, b, c], [a, c, d]] {
                if (normals[1] - normals[0]).cross(&(normals[2] - normals[0])).norm_squared() > 1e-20 {
                    builder.add_triangle(normals.map(|n| center + radius * n), normals, color);
                }
            }
        }
    }
}

fn tube(builder: &mut MeshBuilder, a: Vector3D, b: Vector3D, radius: f64, color: colors::Kolor) {
    let Some(axis) = (b - a).try_normalize(1e-12) else {
        return;
    };
    let reference = if axis.x.abs() < 0.9 { Vector3D::x() } else { Vector3D::y() };
    let u = axis.cross(&reference).normalize();
    let v = axis.cross(&u);
    for i in 0..12 {
        let normal = |j| {
            let theta = TAU * j as f64 / 12.;
            u * theta.cos() + v * theta.sin()
        };
        let (n, m) = (normal(i), normal(i + 1));
        builder.add_triangle([a + radius * n, a + radius * m, b + radius * m], [n, m, m], color);
        builder.add_triangle([a + radius * n, b + radius * m, b + radius * n], [n, m, n], color);
    }
}

/// Muted colors for the regions (patches, nodes).
pub(crate) const PASTEL: [colors::Kolor; 10] = [
    [0.561, 0.725, 0.788], // dusty blue
    [0.890, 0.710, 0.561], // sand
    [0.663, 0.780, 0.608], // sage
    [0.831, 0.604, 0.604], // dusty rose
    [0.718, 0.651, 0.820], // lavender
    [0.902, 0.835, 0.549], // straw
    [0.561, 0.776, 0.706], // seafoam
    [0.780, 0.635, 0.486], // tan
    [0.616, 0.663, 0.788], // slate
    [0.839, 0.706, 0.784], // mauve
];

/// A color per node of the skeleton stages, shared by all their layers. Node IDs carry over between stages, so the
/// stages are colored together, the first (the optimized skeleton, else the labeled one) before the nodes only the later
/// ones have. Greedily: none of the colors of its already colored neighbors in any stage (the fewest of them if all are
/// taken), then the least used, then the next in the cycle after the previous pick.
pub(crate) fn region_colors(stages: &[&Skeleton]) -> HashMap<SkeletonNodeID, colors::Kolor> {
    let mut neighbors: HashMap<_, Vec<_>> = HashMap::default();
    for edge in stages.iter().flat_map(|s| s.edges.values()) {
        let [a, b] = edge.nodes;
        if a != b {
            neighbors.entry(a).or_default().push(b);
            neighbors.entry(b).or_default().push(a);
        }
    }
    let mut chosen = HashMap::default();
    let mut used = [0usize; PASTEL.len()];
    let mut next = 0;
    for id in stages.iter().flat_map(|s| s.nodes.keys()) {
        if chosen.contains_key(&id) {
            continue;
        }
        let mut clashes = [0usize; PASTEL.len()];
        for n in neighbors.get(&id).into_iter().flatten() {
            if let Some(&c) = chosen.get(n) {
                clashes[c] += 1;
            }
        }
        let color = (0..PASTEL.len()).min_by_key(|&c| (clashes[c], used[c], (c + PASTEL.len() - next) % PASTEL.len())).unwrap();
        chosen.insert(id, color);
        used[color] += 1;
        next = (color + 1) % PASTEL.len();
    }
    chosen.into_iter().map(|(id, c)| (id, PASTEL[c])).collect()
}
