//! Runs the parsed commands.

use crate::parser::{BenchmarkArgs, Command, Files, MethodArgs, Quality, Unit};
use dualcube::prelude::*;
use dualcube_io::benchmark::{self, BenchmarkParams, BenchmarkProgress};
use dualcube_io::figure::FigureStyle;
use std::io::Write as _;
use std::path::{Path, PathBuf};

pub fn run(command: Command) -> anyhow::Result<()> {
    match command {
        Command::Benchmark(args) => {
            let dir = match &args.resume {
                Some(dir) => benchmark::resume_benchmark(dir, &FigureStyle::default(), &BenchmarkProgress::default())?,
                None => new_benchmark(args)?,
            };
            println!("Results in `{}`", dir.display());
        }
        Command::Import { input } => {
            let solution = dualcube_io::import_solution(&input)?;
            println!("Imported `{}`: verts={}, faces={}, loops={}", input.display(), solution.mesh_ref.nr_verts(), solution.mesh_ref.nr_faces(), solution.loops.len());
        }
        Command::Initialize { files, quality, method, reconstruct, unit } => {
            let mut solution = dualcube_io::import_solution(&files.input)?;
            configure(&mut solution, &quality, &method);
            solution.initialize();
            save("initialize", solution, reconstruct.then_some(unit), files)?;
        }
        Command::Anneal { files, steps, offspring, quality, method, reconstruct, unit } => {
            // As the GUI's optimization: flow graphs, `Solution::optimize` with post-processing.
            let mut solution = dualcube_io::import_solution(&files.input)?;
            configure(&mut solution, &quality, &method);
            solution.prepare_flow();
            ensure_layout(&mut solution)?;
            let defaults = CoupledParams::default();
            let params = CoupledParams { loops: AnnealParams { steps: steps.unwrap_or(defaults.loops.steps), offspring: offspring.unwrap_or(defaults.loops.offspring) }, ..defaults };
            let annealed = solution.optimize(&params, &OptimizationMonitor::default()).map_err(|_| anyhow::anyhow!("annealing produced no valid solution"))?;
            save("anneal", annealed, reconstruct.then_some(unit), files)?;
        }
        Command::Reconstruct { files, unit } => save("reconstruct", dualcube_io::import_solution(&files.input)?, Some(unit), files)?,
        Command::Score { input, quality, method, csv } => {
            let mut solution = dualcube_io::import_solution(&input)?;
            configure(&mut solution, &quality, &method);
            ensure_layout(&mut solution)?;
            let report = solution.quality_report().ok_or_else(|| anyhow::anyhow!("solution has no complete layout"))?;
            let score = solution.score();
            print_report(&report, score);
            if let Some(csv) = csv {
                append_csv(&csv, &input, &report, score)?;
                println!("Appended to `{}`", csv.display());
            }
        }
        Command::Export { input, output, format } => {
            let solution = dualcube_io::import_solution(&input)?;
            let output = output.unwrap_or_else(|| PathBuf::from("output"));
            dualcube_io::export_solution_as(&solution, &output, &format)?;
            println!("Wrote `{}`", output.display());
            print_solution_summary("export", &input, &output, &solution);
        }
    }

    Ok(())
}

// Sets the method and the quality criterion of a solution.
fn configure(solution: &mut Solution, quality: &Quality, method: &MethodArgs) {
    let method = method.params();
    solution.quality = quality.params(&method);
    solution.set_method(method);
}

// Runs a benchmark in a new session folder; returns the folder.
fn new_benchmark(args: BenchmarkArgs) -> anyhow::Result<PathBuf> {
    let BenchmarkArgs { inputs, output, name, runs, seconds, dual_patience, primal_patience, quality, method, cpu, resume: _ } = args;
    let method = method.params();
    let quality = quality.params(&method);
    // A folder stands for the models in it.
    let models = inputs.into_iter().flat_map(|input| if input.is_dir() { benchmark::models_in(&input) } else { vec![input] }).collect::<Vec<_>>();
    anyhow::ensure!(!models.is_empty(), "no models found");
    println!("Benchmark `{name}`: {} models, {runs} runs each, {seconds} s per run", models.len());
    let params = CoupledParams { dual_patience, primal_patience, max_seconds: seconds, ..CoupledParams::default() };
    let config = BenchmarkParams { name, models, runs, seconds, params, quality, cpu, method };
    benchmark::run_benchmark(config, &output, &FigureStyle::default(), &BenchmarkProgress::default())
}

// Reconstructs the solution if it has no complete layout (e.g., loops only, or a bare mesh).
fn ensure_layout(solution: &mut Solution) -> anyhow::Result<()> {
    if !solution.layout.as_ref().is_some_and(Layout::is_complete) {
        solution.reconstruct_solution(false)?;
    }
    if solution.layout.is_none() {
        anyhow::bail!("solution has no valid loop structure (initialize it first)");
    }
    Ok(())
}

fn format_option(value: Option<f64>) -> String {
    value.map_or_else(|| "none".to_owned(), |v| format!("{v:.6}"))
}

fn report_terms(report: &QualityReport) -> Vec<(&'static str, String)> {
    let corners = report.corners.map_or_else(|| "none".to_owned(), |c| c.to_string());
    let labeling_corners = report.labeling_corners.map_or_else(|| "none".to_owned(), |c| c.to_string());
    vec![("alignment", format_option(report.alignment)), ("fidelity", format_option(report.fidelity)), ("distortion", format_option(report.distortion)), ("loops", report.loops.to_string()), ("corners", corners), ("labeling_fidelity", format_option(report.labeling_fidelity)), ("labeling_corners", labeling_corners)]
}

fn print_report(report: &QualityReport, score: Option<f64>) {
    println!("quality terms:");
    for (name, value) in report_terms(report) {
        println!("  {name:<20} {value}");
    }
    println!("score: {}", format_option(score));
}

fn append_csv(path: &Path, input: &Path, report: &QualityReport, score: Option<f64>) -> anyhow::Result<()> {
    let terms = report_terms(report);
    let new_file = !path.exists();
    let mut file = std::fs::OpenOptions::new().create(true).append(true).open(path)?;
    if new_file {
        writeln!(file, "input,{},score", terms.iter().map(|(name, _)| *name).collect::<Vec<_>>().join(","))?;
    }
    let values = terms.into_iter().map(|(_, value)| value).collect::<Vec<_>>().join(",");
    writeln!(file, "{},{values},{}", input.display(), format_option(score))?;
    Ok(())
}

// Writes the result of a command (reconstructed first if asked, with `Unit`) to `output` (default: the input as `.dc`),
// by its extension (without one, as `.dc`).
fn save(command: &str, mut solution: Solution, reconstruct: Option<Unit>, Files { input, output }: Files) -> anyhow::Result<()> {
    if let Some(unit) = reconstruct {
        solution.reconstruct_solution(unit.get())?;
    }
    let output = output.unwrap_or_else(|| input.with_extension("dc"));
    if output.extension().is_some() {
        dualcube_io::export_solution(&solution, &output)?;
    } else {
        dualcube_io::export_solution_as(&solution, &output.with_extension("dc"), "dc")?;
    }
    println!("Wrote `{}`", output.display());
    print_solution_summary(command, &input, &output, &solution);
    Ok(())
}

fn print_solution_summary(command: &str, input: &Path, output: &Path, solution: &Solution) {
    let layout = solution.layout.as_ref().map_or("none", |l| if l.is_complete() { "complete" } else { "incomplete" });
    println!(
        "summary command={command} input={} output={} quality={} loops={} verts={} faces={} dual={} layout={layout} \
         polycube={}",
        input.display(),
        output.display(),
        format_option(solution.score()),
        solution.loops.len(),
        solution.mesh_ref.nr_verts(),
        solution.mesh_ref.nr_faces(),
        solution.dual.is_ok(),
        solution.polycube.is_some()
    );
}
