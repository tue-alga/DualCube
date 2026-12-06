//! Skeleton data models and contracts for the initialization pipeline.

use dualcube_dual::{Loop, LoopID};
use dualcube_dual::types::prelude::{Direction, EdgeID, Sign, Vector3D};
use serde::{Deserialize, Serialize};
use slotmap::{SecondaryMap, SlotMap};
use rustc_hash::FxHashMap as HashMap;

slotmap::new_key_type! {
    /// A node in one skeleton. Keys are local to that skeleton and its clones.
    pub struct SkeletonNodeID;
    /// An edge in one skeleton. Keys are local to that skeleton and its clones.
    pub struct SkeletonEdgeID;
    /// One occurrence of a boundary crossing an input-mesh edge.
    pub struct BoundaryCrossingID;
    /// A cuboid in one target layout. Keys are local to that layout and its clones.
    pub struct CuboidID;
}

/// A curve skeleton whose patches are surface regions bounded by its edge loops.
///
/// Successful extraction returns connected genus-zero patches with disjoint boundaries.
/// Regions may contain no original vertices. Input mesh topology remains immutable.
/// Validation reconstructs the regions from crossing order and face arcs.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Skeleton {
    pub nodes: SlotMap<SkeletonNodeID, SkeletonNode>,
    pub edges: SlotMap<SkeletonEdgeID, SkeletonEdge>,
    pub surface: BoundarySurface,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SkeletonNode {
    /// Embedded position in the coordinate system of the original input mesh.
    pub position: Vector3D,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SkeletonEdge {
    /// Left and right surface regions along the oriented boundary loop.
    /// Their order also defines the orientation used by [`EdgeLabel`].
    pub nodes: [SkeletonNodeID; 2],
    pub boundary: PatchBoundary,
}

impl SkeletonEdge {
    /// The endpoint that is not `node`.
    pub fn other(&self, node: SkeletonNodeID) -> SkeletonNodeID {
        self.nodes[usize::from(self.nodes[0] == node)]
    }
}

impl Skeleton {
    /// Edges at a node.
    pub fn incident(
        &self,
        node: SkeletonNodeID,
    ) -> impl Iterator<Item = (SkeletonEdgeID, &SkeletonEdge)> {
        self.edges
            .iter()
            .filter(move |(_, e)| e.nodes.contains(&node))
    }

    pub fn degrees(&self) -> SecondaryMap<SkeletonNodeID, usize> {
        let mut degree: SecondaryMap<_, _> = self.nodes.keys().map(|n| (n, 0)).collect();
        for edge in self.edges.values() {
            for node in edge.nodes {
                degree[node] += 1;
            }
        }
        degree
    }
}

/// An oriented, simple closed curve on the input surface; no axis is prescribed.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct PatchBoundary {
    /// Cyclic traversal, without repeating the first occurrence at the end.
    /// An input edge may occur repeatedly, with distinct crossing IDs.
    pub crossings: Vec<BoundaryCrossingID>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BoundaryCrossing {
    /// Half-edge of the triangle the traversal exits; it enters through its twin.
    /// The arc to the next crossing lies in the triangle of that twin.
    pub exit: EdgeID,
}

/// Shared combinatorial ordering of all boundary crossings on the immutable input.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct BoundarySurface {
    pub crossings: SlotMap<BoundaryCrossingID, BoundaryCrossing>,
    /// Root-to-tip order on the smaller of each pair of twin half-edge IDs.
    /// Each occurrence belongs to one loop and appears exactly once in these orders.
    // Geometry uses uniform offsets initially; topology depends only on this order.
    pub edge_order: HashMap<EdgeID, Vec<BoundaryCrossingID>>,
    /// Optional root-to-tip parameters of occurrences on their edges (geometry only, see
    /// `skeletonize::smoothing`). Missing ones are spaced evenly between their neighbors.
    #[serde(default)]
    pub offsets: HashMap<BoundaryCrossingID, f64>,
}

/// Signed principal axis from `SkeletonEdge::nodes[0]` to `nodes[1]` in the
/// target cube layout, not necessarily in the input-space embedding.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct EdgeLabel {
    pub direction: Direction,
    pub sign: Sign,
}

/// Correspondence between target solids and skeleton elements.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CuboidOwner {
    /// A node cube, entirely owned by that node's patch.
    Node(SkeletonNodeID),
    /// One stretched connection between the endpoint node faces.
    /// Its central cross-section corresponds to the edge's patch boundary.
    Edge(SkeletonEdgeID),
}

/// An axis-aligned box in target space: a node cube or an edge cuboid.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Cuboid {
    /// Finite target-space coordinates.
    pub center: Vector3D,
    /// Finite, strictly positive side lengths along X, Y, and Z.
    pub size: Vector3D,
    /// Links target geometry to the skeleton's input-surface patches.
    pub owner: CuboidOwner,
}

/// Node cubes, stretched edge cuboids, and their face adjacencies, derived from a
/// [`RealizedSkeleton`] for drawing.
///
/// Every node has one unit cube; every edge has one cuboid joining its endpoint cubes.
/// Global intersections and coincident solids are allowed; only connections imply adjacency.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct CuboidLayout {
    pub cuboids: SlotMap<CuboidID, Cuboid>,
    pub connections: Vec<[CuboidID; 2]>,
}

/// Combinatorial labeling, before cube placement. Every edge has a signed axis.
/// Incident outward ports are distinct, and positive edge lengths admit consistent
/// coordinates. Global intersections and coincident nodes are allowed.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LabeledSkeleton {
    pub skeleton: Skeleton,
    pub labels: SecondaryMap<SkeletonEdgeID, EdgeLabel>,
}

/// Labeled skeleton with target geometry, used by optimization and completion.
/// Its cuboids follow from the positions and labels ([`RealizedSkeleton::cuboids`]).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RealizedSkeleton {
    pub labeled: LabeledSkeleton,
    /// Target-space node centers; the input-space embedding stays in `labeled`.
    pub node_positions: SecondaryMap<SkeletonNodeID, Vector3D>,
}

/// Dual loops drawn on the surface, to be primalized into a polycube segmentation.
pub type DualLoops = SlotMap<LoopID, Loop>;
