//! The commands and their flags.

use clap::{Args, Parser, Subcommand};
use dualcube::prelude::{CornerRule, CoupledParams, Init, LoopCost, Method, Mutations, PathCost, Preset, QualityParams, QualityWeights, Score, Search, parse_choice};
use std::path::PathBuf;

/// The command line.
#[derive(Parser, Debug)]
#[command(
    name = "cli",
    about = "DualCube CLI",
    after_help = "\
QUALITY (the criterion used to compare solutions):
  score = 1 / (1 + fidelity + 0.5 distortion + beta * loops + features * unseparated features)
  with --score alignment (--preset paper): score = alignment - beta * loops

METHOD (how the optimization runs):
  --preset paper   the method of the SGP 2025 paper
  --preset new     everything added since (default; `full` still works)
  every switch (--init, --search, --mutations, --loop-cost, --score, --corners, --path-cost, --primal-cycles,
  --straighten, --refit-loops, --relocate) overrides the preset

INITIALIZATION (--init, the first loop structure):
  crossing     best of a few cubes: a random long loop, and two long loops that cross it at guaranteed
               places (genus 0; default)
  skeleton     the skeleton method (any genus)
  crossing starts a surface with handles by the skeleton

INPUT: obj meshes, or dc solutions

Examples:
  cli import bunny.obj
  cli initialize --input bunny.obj --output bunny.dc --reconstruct
  cli anneal --input bunny.dc --steps 60 --output annealed.dc
  cli anneal --input bunny.dc --beta 0.001 --output annealed.dc
  cli benchmark --input meshes --seconds 1200 --name bouba
  cli benchmark --input meshes --preset paper --name paper
  cli benchmark --input meshes --preset new --search evolution --name new_evolution
  cli score --input annealed.dc --csv scores.csv
  cli reconstruct --input loops.dc --output result.dc --unit
  cli export --input result.dc --format obj --output result.obj"
)]
pub struct Cli {
    #[command(subcommand)]
    pub command: Option<Command>,
}

#[derive(Subcommand, Debug)]
pub enum Command {
    /// Import a mesh (obj) or a solution (dc) and print a short summary.
    Import { input: PathBuf },
    /// Initialize the loop structure of an input mesh or solution: three loops that cross pairwise twice (a cube).
    #[command(alias = "init")]
    Initialize {
        #[command(flatten)]
        files: Files,
        #[command(flatten)]
        quality: Quality,
        #[command(flatten)]
        method: MethodArgs,
        /// Also build the dual structure, the polycube and its layout (see reconstruct).
        #[arg(long)]
        reconstruct: bool,
        #[command(flatten)]
        unit: Unit,
    },
    /// Optimize a solution as the GUI does, by its method: by default alternating cycles of the loops and the layout; the
    /// loops until they stall, then the layout until it stalls, then post-processed.
    Anneal {
        #[command(flatten)]
        files: Files,
        /// Annealing steps per cycle.
        #[arg(long)]
        steps: Option<usize>,
        /// Children per step.
        #[arg(long)]
        offspring: Option<usize>,
        #[command(flatten)]
        quality: Quality,
        #[command(flatten)]
        method: MethodArgs,
        /// Also build the dual structure, the polycube and its layout (see reconstruct).
        #[arg(long)]
        reconstruct: bool,
        #[command(flatten)]
        unit: Unit,
    },
    /// Initialize and optimize every model (a folder: all obj in it), --runs times, into a new session folder in
    /// --output (open it in the GUI's benchmark window).
    Benchmark(BenchmarkArgs),
    /// Print all quality terms of a solution and its score (a solution without a complete layout is reconstructed).
    Score {
        #[arg(short, long)]
        input: PathBuf,
        #[command(flatten)]
        quality: Quality,
        #[command(flatten)]
        method: MethodArgs,
        /// Append a row (with a header for a new file), to compare many solutions.
        #[arg(long)]
        csv: Option<PathBuf>,
    },
    /// Reconstruct the dual structure, the polycube and its layout from the loops.
    Reconstruct {
        #[command(flatten)]
        files: Files,
        #[command(flatten)]
        unit: Unit,
    },
    /// Export a solution in the requested format.
    Export {
        #[arg(short, long)]
        input: PathBuf,
        /// The output file [default: output].
        #[arg(short, long)]
        output: Option<PathBuf>,
        /// dc, obj, flag, apg or nlr.
        #[arg(short, long)]
        format: String,
    },
}

/// The input and output of a command.
#[derive(Args, Debug)]
pub struct Files {
    #[arg(short, long)]
    pub input: PathBuf,
    /// The output file [default: the input with extension .dc].
    #[arg(short, long)]
    pub output: Option<PathBuf>,
}

/// Whether the polycube has unit edge lengths (default), or lengths following the layout.
#[derive(Args, Debug)]
pub struct Unit {
    /// Unit edge lengths for the polycube (default).
    #[arg(long, overrides_with = "no_unit")]
    unit: bool,
    /// Edge lengths following the layout.
    #[arg(long, overrides_with = "unit")]
    no_unit: bool,
}

impl Unit {
    pub fn get(&self) -> bool {
        !self.no_unit
    }
}

/// The quality criterion (see the help text).
#[derive(Args, Debug)]
pub struct Quality {
    /// Penalty per loop [default: 0.01; 0.001 with --score alignment].
    #[arg(long)]
    beta: Option<f64>,
    /// Penalty per protrusion not separated by loops of all three axes [default: 0.05].
    #[arg(long)]
    features: Option<f64>,
    /// Weight of the fast estimate of the polycube map distortion [default: 0.5].
    #[arg(long)]
    distortion: Option<f64>,
}

impl Quality {
    /// The criterion: the default of the method, with the given weights.
    pub fn params(&self, method: &Method) -> QualityParams {
        let defaults = method.quality().weights;
        QualityParams { weights: QualityWeights { complexity: self.beta.unwrap_or(defaults.complexity), features: self.features.unwrap_or(defaults.features), distortion: self.distortion.unwrap_or(defaults.distortion), ..defaults } }
    }
}

/// The method of the optimization (see `dualcube::optimization::method`): a preset, and switches that override it.
#[derive(Args, Debug)]
pub struct MethodArgs {
    /// The settings to start from: paper or full [default: full].
    #[arg(long, value_parser = parse_choice::<Preset>)]
    preset: Option<Preset>,
    /// The first loop structure: crossing or skeleton.
    #[arg(long, value_parser = parse_choice::<Init>)]
    init: Option<Init>,
    /// The search over the loops: annealing or evolution.
    #[arg(long, value_parser = parse_choice::<Search>)]
    search: Option<Search>,
    /// The mutations of the loops: targeted or random.
    #[arg(long, value_parser = parse_choice::<Mutations>)]
    mutations: Option<Mutations>,
    /// How loops are routed: flow or angle.
    #[arg(long, value_parser = parse_choice::<LoopCost>)]
    loop_cost: Option<LoopCost>,
    /// What the search maximizes: penalty or alignment.
    #[arg(long, value_parser = parse_choice::<Score>)]
    score: Option<Score>,
    /// How corners are chosen: normals or labels.
    #[arg(long, value_parser = parse_choice::<CornerRule>)]
    corners: Option<CornerRule>,
    /// How paths are routed: ridges or alignment.
    #[arg(long, value_parser = parse_choice::<PathCost>)]
    path_cost: Option<PathCost>,
    /// Alternate the search over the loops with hill climbing of the layout: true or false.
    #[arg(long)]
    primal_cycles: Option<bool>,
    /// Straighten the paths of the results: true or false.
    #[arg(long)]
    straighten: Option<bool>,
    /// Fit the loops of the results to the middles of their patches: true or false.
    #[arg(long)]
    refit_loops: Option<bool>,
    /// Optimize the final layout by relayout, kept if it scores higher: true or false.
    #[arg(long)]
    relocate: Option<bool>,
}

impl MethodArgs {
    pub fn params(&self) -> Method {
        let mut method = Method::from(self.preset.unwrap_or_default());
        method.init = self.init.unwrap_or(method.init);
        method.search = self.search.unwrap_or(method.search);
        method.mutations = self.mutations.unwrap_or(method.mutations);
        method.loop_cost = self.loop_cost.unwrap_or(method.loop_cost);
        method.score = self.score.unwrap_or(method.score);
        method.corners = self.corners.unwrap_or(method.corners);
        method.path_cost = self.path_cost.unwrap_or(method.path_cost);
        method.primal_cycles = self.primal_cycles.unwrap_or(method.primal_cycles);
        method.straighten = self.straighten.unwrap_or(method.straighten);
        method.refit_loops = self.refit_loops.unwrap_or(method.refit_loops);
        method.relocate = self.relocate.unwrap_or(method.relocate);
        method
    }
}

/// The options of a benchmark.
#[derive(Args, Debug)]
pub struct BenchmarkArgs {
    /// Models (obj files) and folders of models.
    #[arg(short, long = "input", required_unless_present = "resume")]
    pub inputs: Vec<PathBuf>,
    #[arg(short, long, default_value = ".benchmarks")]
    pub output: PathBuf,
    #[arg(long, default_value = "benchmark")]
    pub name: String,
    #[arg(long, default_value_t = 1)]
    pub runs: usize,
    /// Seconds per run.
    #[arg(long, default_value_t = 60.)]
    pub seconds: f64,
    /// The dual cycles stop after this many in a row without a higher dual score (0: never).
    #[arg(long, default_value_t = CoupledParams::default().dual_patience)]
    pub dual_patience: usize,
    /// Then the optimization stops after this many primal cycles in a row without a higher primal score (0: never).
    #[arg(long, default_value_t = CoupledParams::default().primal_patience)]
    pub primal_patience: usize,
    #[command(flatten)]
    pub quality: Quality,
    #[command(flatten)]
    pub method: MethodArgs,
    /// Share (0 to 1) of the CPU threads to use.
    #[arg(long, default_value_t = 1., value_parser = share)]
    pub cpu: f64,
    /// Continue a stopped session folder with its own options (the others are ignored).
    #[arg(long)]
    pub resume: Option<PathBuf>,
}

fn share(value: &str) -> Result<f64, String> {
    value.parse::<f64>().map(|share| share.clamp(0., 1.)).map_err(|error| error.to_string())
}
