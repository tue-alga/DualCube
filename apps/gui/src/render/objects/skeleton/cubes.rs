//! The placed cubes of the skeleton initialization: a cuboid per skeleton node and edge (the edges beveled along
//! their axis), in the colors of the patches and of the edge labels, with their edges; the node cubes alone; and the
//! labeled skeleton at the centers of its node cubes.

use super::{RenderAsset, RenderObject, SkeletonLayer, graph};
use crate::colors::{self, Perspective};
use bevy::prelude::GizmoAsset;
use dualcube::prelude::*;
use dualcube::skeleton::{CuboidOwner, RealizedSkeleton, SkeletonNodeID};
use mehsh::integrations::bevy::MeshBuilder;

/// Which cuboids are colored (the others gray).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CubeColoring {
    /// The node cubes by patch, the edge cubes by axis.
    Combined,
    /// Only the node cubes, by patch.
    Primal,
    /// Only the edge cubes, by axis.
    Dual,
}

impl CubeColoring {
    const fn colors_nodes(self) -> bool {
        !matches!(self, Self::Dual)
    }

    const fn colors_edges(self) -> bool {
        !matches!(self, Self::Primal)
    }
}

// One mesh per coloring (the cuboids it leaves out gray); the edges are shared.
const COLORINGS: [(SkeletonLayer, CubeColoring); 3] = [(SkeletonLayer::Cubes, CubeColoring::Combined), (SkeletonLayer::CubesPrimal, CubeColoring::Primal), (SkeletonLayer::CubesDual, CubeColoring::Dual)];

pub(crate) fn add(object: &mut RenderObject, realized: &RealizedSkeleton, palette: &HashMap<SkeletonNodeID, colors::Kolor>) {
    let layout = realized.cuboids();
    if layout.cuboids.is_empty() {
        return;
    }
    let mut lower = Vector3D::repeat(f64::INFINITY);
    let mut upper = Vector3D::repeat(f64::NEG_INFINITY);
    for cube in layout.cuboids.values() {
        lower = lower.inf(&(cube.center - cube.size / 2.));
        upper = upper.sup(&(cube.center + cube.size / 2.));
    }
    let scale = 32. / (upper - lower).amax();
    let translation = -(lower + upper) * (scale / 2.);
    let hidden = layout.hidden_faces();
    let mut builders = COLORINGS.map(|_| MeshBuilder::new());
    let mut lines = GizmoAsset::new();
    // The node cubes alone (in their colors), with their edges.
    let mut nodes = MeshBuilder::new();
    let mut node_lines = GizmoAsset::new();
    for (id, cube) in &layout.cuboids {
        let node = matches!(cube.owner, CuboidOwner::Node(_));
        let fills = COLORINGS.map(|(_, coloring)| match cube.owner {
            CuboidOwner::Node(_) if !coloring.colors_nodes() => colors::LIGHT_GRAY,
            CuboidOwner::Edge(_) if !coloring.colors_edges() => colors::LIGHT_GRAY,
            CuboidOwner::Node(node) => palette.get(&node).copied().unwrap_or(colors::LIGHT_GRAY),
            CuboidOwner::Edge(edge) => colors::from_direction(realized.labeled.labels[edge].direction, Perspective::Primal),
        });
        let edge_axis = match cube.owner {
            CuboidOwner::Node(_) => None,
            CuboidOwner::Edge(edge) => Some(match realized.labeled.labels[edge].direction {
                Direction::X => 0,
                Direction::Y => 1,
                Direction::Z => 2,
            }),
        };
        let half = cube.size / 2.;
        let mut inner = half;
        if let Some(axis) = edge_axis {
            let width = cube.size[(axis + 1) % 3].min(cube.size[(axis + 2) % 3]) * 0.16;
            for d in 0..3 {
                if d != axis {
                    inner[d] -= width;
                }
            }
        }
        let mut face = |mut corners: Vec<Vector3D>, normal: Vector3D, fills: [colors::Kolor; 3]| {
            if (corners[1] - corners[0]).cross(&(corners[2] - corners[0])).dot(&normal) < 0. {
                corners.reverse();
            }
            for p in &mut corners {
                *p += cube.center;
            }
            let node_builder = node.then_some((&mut nodes, fills[0]));
            for (builder, color) in builders.iter_mut().zip(fills).chain(node_builder) {
                for i in 1..corners.len() - 1 {
                    builder.add_triangle([corners[0], corners[i], corners[i + 1]], [normal; 3], color);
                }
            }
            for i in 0..corners.len() {
                let view = |p| crate::render::gizmos::world_to_view(p, translation, scale);
                let (from, to) = (view(corners[i]), view(corners[(i + 1) % corners.len()]));
                let color = colors::to_bevy(colors::DARK_GRAY);
                lines.line(from, to, color);
                if node {
                    node_lines.line(from, to, color);
                }
            }
        };
        for axis in 0..3 {
            for positive in [false, true] {
                if hidden.contains(&(id, axis, positive)) {
                    continue;
                }
                let mut normal = Vector3D::zeros();
                normal[axis] = if positive { 1. } else { -1. };
                let mut u = Vector3D::zeros();
                let u_axis = (axis + 1) % 3;
                u[u_axis] = inner[u_axis];
                let mut v = Vector3D::zeros();
                let v_axis = (axis + 2) % 3;
                v[v_axis] = inner[v_axis];
                let center = normal * half[axis];
                face(vec![center - u - v, center + u - v, center + u + v, center - u + v], normal, fills);
            }
        }
        let Some(axis) = edge_axis else {
            continue;
        };
        let bevel = fills.map(|color| color.map(|c| c * 0.8));
        // Bevel only the four longitudinal edges; endpoint joints stay flush.
        let u = (axis + 1) % 3;
        let v = (axis + 2) % 3;
        for a in [-1., 1.] {
            for b in [-1., 1.] {
                let mut p = Vector3D::zeros();
                p[u] = a * half[u];
                p[v] = b * inner[v];
                p[axis] = -half[axis];
                let mut q = p;
                q[u] = a * inner[u];
                q[v] = b * half[v];
                let mut r = q;
                r[axis] = half[axis];
                let mut s = p;
                s[axis] = half[axis];
                let mut normal = Vector3D::zeros();
                normal[u] = a;
                normal[v] = b;
                face(vec![p, q, r, s], normal.normalize(), bevel);
            }
        }
    }
    for ((layer, _), mut builder) in COLORINGS.into_iter().zip(builders) {
        builder.normalize(scale, translation);
        object.add(layer.label(), RenderAsset::mesh(builder.build()));
    }
    object.gizmo(lines, 1., SkeletonLayer::CubeEdges.label());
    nodes.normalize(scale, translation);
    object.add(SkeletonLayer::NodeCubes.label(), RenderAsset::mesh(nodes.build()));
    object.gizmo(node_lines, 1., SkeletonLayer::NodeCubeEdges.label());
    // The labeled skeleton at the centers of its node cubes.
    let mut placed = realized.labeled.skeleton.clone();
    for (id, node) in &mut placed.nodes {
        node.position = realized.node_positions[id];
    }
    object.add(SkeletonLayer::PlacedSkeleton.label(), RenderAsset::mesh(graph(&placed, Some(&realized.labeled), &HashMap::default(), scale, translation)));
}
