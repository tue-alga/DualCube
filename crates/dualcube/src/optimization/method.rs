//! The method of the optimization, as independent switches (`Method`), with two presets:
//!
//! - `Preset::Paper`: the method of "Robust construction of polycube segmentations via dual loops"
//!   ([Snoep, Speckmann, Verbeek, SGP 2025](https://doi.org/10.1111/cgf.70195)): an evolution with random loop additions
//!   and removals, loops by angle, the score fidelity - beta * loops, and the paper's corners and paths. (The paper
//!   started from the best of many random cubes; this version starts from the crossing cube.)
//! - `Preset::New`: everything added since (the default): the penalty score, targeted mutations of the loops, primal
//!   cycles (hill climbing of the layout), straightened paths, refitted loops, and the final layout optimized by
//!   relayout.
//!
//! Both run on the same exact intrinsic triangulation and loop representation, which do not change the algorithms.

use crate::prelude::*;
use serde::de::DeserializeOwned;
use serde::de::value::{Error, StrDeserializer};
use serde::{Deserialize, Serialize};

// The penalty per loop (beta) of the paper.
const PAPER_BETA: f64 = 0.001;

/// The first loop structure (see `Solution::initialize`). `Crossing` is for genus 0 (on a surface with handles it falls
/// back to `Skeleton`); `Skeleton` starts any genus. (The starts of earlier versions are read as the nearest one.)
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Init {
    /// The best of a few cubes: a random long loop, then two long loops that cross it at guaranteed places.
    #[default]
    #[serde(alias = "random", alias = "graph-cut")]
    Crossing,
    /// The loops of the skeleton method: contraction, surgery, labeling, cube placement, completion.
    #[serde(alias = "cut-system", alias = "planes", alias = "tunnels", alias = "deformation")]
    Skeleton,
}

impl Init {
    /// All, in the order of the menus.
    pub const ALL: [Self; 2] = [Self::Crossing, Self::Skeleton];

    /// Its name (as on the command line).
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Crossing => "crossing",
            Self::Skeleton => "skeleton",
        }
    }

    /// What it does, in a line.
    #[must_use]
    pub const fn about(self) -> &'static str {
        match self {
            Self::Crossing => "best of a few cubes: a random long loop, and two long loops that cross it at guaranteed places (genus 0)",
            Self::Skeleton => "the skeleton method (any genus)",
        }
    }

    /// Whether it only starts surfaces of genus 0.
    #[must_use]
    pub const fn genus_0_only(self) -> bool {
        matches!(self, Self::Crossing)
    }
}

/// The search over the loop structures.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Search {
    /// Simulated annealing (`Solution::anneal`).
    #[default]
    Annealing,
    /// The evolution of the paper (`optimization::framework::evolution`).
    Evolution,
}

/// The mutations of the loop structures.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Mutations {
    /// Additions, replacements, merges and removals aimed at bad regions and loops, chosen adaptively.
    #[default]
    Targeted,
    /// The paper's: loops added at random positions, or a random loop removed, equally likely.
    Random,
}

/// The settings to start from.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Preset {
    Paper,
    /// (Named `full` before: still read as such.)
    #[default]
    #[serde(alias = "full")]
    New,
}

/// How the optimization runs (see the module docs).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Method {
    pub init: Init,
    pub search: Search,
    pub mutations: Mutations,
    /// How loops are routed over the surface.
    pub loop_cost: LoopCost,
    /// What the search maximizes.
    pub score: Score,
    /// How the corners of a layout are chosen.
    pub corners: CornerRule,
    /// How the paths of a layout are routed.
    pub path_cost: PathCost,
    /// Alternate the search over the loops with hill climbing of the layout.
    pub primal_cycles: bool,
    /// Straighten the paths of the results.
    pub straighten: bool,
    /// Fit the loops of the results to the middles of their patches.
    pub refit_loops: bool,
    /// Optimize the embedding of the final layout by relayout (`Solution::relocate_layout`), once, at the end.
    pub relocate: bool,
}

impl Default for Method {
    fn default() -> Self {
        Self::new()
    }
}

impl From<Preset> for Method {
    fn from(preset: Preset) -> Self {
        match preset {
            Preset::Paper => Self::paper(),
            Preset::New => Self::new(),
        }
    }
}

impl Method {
    /// Everything added since the paper.
    #[must_use]
    pub const fn new() -> Self {
        Self { init: Init::Crossing, search: Search::Annealing, mutations: Mutations::Targeted, loop_cost: LoopCost::Flow, score: Score::Penalty, corners: CornerRule::Normals, path_cost: PathCost::Ridges, primal_cycles: true, straighten: true, refit_loops: true, relocate: true }
    }

    /// The method of the paper.
    #[must_use]
    pub const fn paper() -> Self {
        Self { init: Init::Crossing, search: Search::Evolution, mutations: Mutations::Random, loop_cost: LoopCost::Angle, score: Score::Alignment, corners: CornerRule::Labels, path_cost: PathCost::Alignment, primal_cycles: false, straighten: false, refit_loops: false, relocate: false }
    }

    /// As in benchmark sessions from before the methods: the new method without relayout.
    /// The method of benchmark session files that name none: the new method without relayout.
    pub const fn legacy() -> Self {
        Self { relocate: false, ..Self::new() }
    }

    /// The default quality criterion of this method.
    #[must_use]
    pub fn quality(&self) -> QualityParams {
        let defaults = QualityWeights::default();
        let weights = match self.score {
            Score::Penalty => defaults,
            Score::Alignment => QualityWeights { score: Score::Alignment, complexity: PAPER_BETA, ..defaults },
        };
        QualityParams { weights }
    }

    /// How this method constructs layouts.
    #[must_use]
    pub const fn layout_rules(&self) -> LayoutRules {
        LayoutRules { corners: self.corners, paths: self.path_cost }
    }

    /// The path insertion orders tried for a final embedding: the paper's paths are routed shortest first only.
    #[must_use]
    pub fn layout_candidates(&self) -> usize {
        if self.path_cost == PathCost::Alignment { FAST_LAYOUT_CANDIDATES } else { LAYOUT_CANDIDATES }
    }
}

/// A switch of a `Method` by its name (as in saved sessions), for command lines.
///
/// # Errors
/// If there is no such value; the message lists the values.
pub fn parse_choice<T: DeserializeOwned>(name: &str) -> Result<T, String> {
    T::deserialize(StrDeserializer::<Error>::new(name)).map_err(|error| error.to_string())
}

impl Solution {
    /// Use the given method (from the next initialization or optimization), with its score.
    pub fn set_method(&mut self, method: Method) {
        self.method = method;
        self.quality.weights.score = method.score;
    }
}
