//! Certify that every patch is contractible in the enclosed volume.
//!
//! The g boundary loops off a spanning tree of the skeleton leave the surface connected; if each
//! bounds a disk in the volume, cutting along the disks leaves a ball, which certifies every patch.
//! A loop without a disk joins the tree and others are tried; certification fails when the loops
//! without disks close a cycle.
//!
//! Disks are found by DiskScissors (`diskscissors` on PATH, or `DISKSCISSORS_EXECUTABLE`) in a
//! TetGen tetrahedralization, refined along a loop whose vertex walk is not simple ([`refine`]).
//! Loops run in parallel from several fixed seed tets (its run time depends strongly on the seed),
//! with increasing timeouts for loops that no spanning tree avoids.

mod refine;

use crate::{Skeleton, SkeletonEdgeID, SkeletonResult};
use dualcube_dual::types::prelude::*;
use std::path::{Path, PathBuf};
use std::process::Command;

/// Seconds DiskScissors gets per loop, one rung per round. A round runs only for loops that ran
/// out of time on the rung before (and, in [`run_with`], only when no spanning tree avoids
/// them); a loop still out of time on the last rung is a miss.
pub const TIMEOUT_LADDER: [u64; 4] = [10, 60, 300, 3000];

#[derive(Clone, Debug)]
pub struct Options {
    /// DiskScissors executable, interpreted inside WSL when `use_wsl` is set.
    pub executable: PathBuf,
    /// Time per loop for each round (default [`TIMEOUT_LADDER`]); a loop without a disk may
    /// keep DiskScissors searching.
    pub timeouts: Vec<std::time::Duration>,
    /// Run through WSL, with paths converted. As for TetGen: the default on Windows unless
    /// the executable has an `.exe` extension.
    pub use_wsl: bool,
    /// DiskScissors runs at once: `DISKSCISSORS_JOBS`, else the available cores.
    pub jobs: usize,
}

impl Default for Options {
    fn default() -> Self {
        let executable: PathBuf = std::env::var_os("DISKSCISSORS_EXECUTABLE")
            .map_or_else(|| "diskscissors".into(), PathBuf::from);
        let use_wsl = cfg!(windows) && executable.extension().is_none_or(|ext| ext != "exe");
        Self {
            executable,
            timeouts: TIMEOUT_LADDER.map(std::time::Duration::from_secs).to_vec(),
            use_wsl,
            jobs: std::env::var("DISKSCISSORS_JOBS")
                .ok()
                .and_then(|jobs| jobs.parse().ok())
                .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, usize::from)),
        }
    }
}

/// Why a loop has no disk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Miss {
    /// DiskScissors found no disk.
    NoDisk,
    /// DiskScissors did not finish within the timeout.
    Timeout,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Failure {
    /// The loops without disks close a cycle in the skeleton, so every spanning tree leaves
    /// one of them to certify.
    NoTree { misses: Vec<(SkeletonEdgeID, Miss)> },
    /// TetGen or DiskScissors could not run.
    Unavailable(String),
}

impl std::fmt::Display for Failure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoTree { misses } => write!(
                f,
                "Cannot certify the skeleton: {} boundary loops without disks close a cycle ({misses:?})",
                misses.len()
            ),
            Self::Unavailable(reason) => write!(f, "Cannot certify the skeleton: {reason}"),
        }
    }
}

impl std::error::Error for Failure {}

/// The loops whose disks certify the skeleton, and the ones that got none.
#[derive(Clone, Debug, Default)]
pub struct Certificate {
    pub tree: Vec<SkeletonEdgeID>,
    pub disks: Vec<SkeletonEdgeID>,
    pub misses: Vec<(SkeletonEdgeID, Miss)>,
}

pub fn run(mesh: &Mesh<INPUT>, skeleton: &Skeleton) -> Result<Certificate, Failure> {
    // Genus 1: surgery's integer homology is taken as exact (π₁ = ℤ for a solid torus).
    if skeleton.edges.len() == skeleton.nodes.len() {
        return Ok(Certificate::default());
    }
    run_with(mesh, skeleton, &Options::default())
}

pub fn run_with(
    mesh: &Mesh<INPUT>,
    skeleton: &Skeleton,
    options: &Options,
) -> Result<Certificate, Failure> {
    let mut certificate = Certificate::default();
    let mut volume = None;
    let mut round = 0;
    loop {
        let forced: Vec<_> = certificate.misses.iter().map(|m| m.0).collect();
        let Some(tree) = spanning_tree(mesh, skeleton, &forced) else {
            if round + 1 < options.timeouts.len()
                && certificate.misses.iter().any(|m| m.1 == Miss::Timeout)
            {
                round += 1;
                certificate.misses.retain(|m| m.1 == Miss::NoDisk);
                tracing::info!(
                    "Certification: retrying loops that ran out of time with {:?}",
                    options.timeouts[round]
                );
                continue;
            }
            return Err(Failure::NoTree {
                misses: certificate.misses,
            });
        };
        let pending: Vec<_> = skeleton
            .edges
            .keys()
            .filter(|e| !tree.contains(e) && !certificate.disks.contains(e))
            .collect();
        if !pending.is_empty() && volume.is_none() {
            tracing::info!(
                "Certification: {} loops beside a spanning tree",
                skeleton.edges.len() + 1 - skeleton.nodes.len()
            );
            volume = Some(Volume::new(mesh).map_err(|e| Failure::Unavailable(e.to_string()))?);
        }
        let mut missed = false;
        for (edge, found) in pending.iter().zip(check(
            volume.as_ref(),
            mesh,
            skeleton,
            &pending,
            options,
            round,
        )) {
            match found.map_err(|e| Failure::Unavailable(e.to_string()))? {
                Ok(()) => certificate.disks.push(*edge),
                Err(miss) => {
                    tracing::info!("Certification: {edge:?} has no disk ({miss:?}); retrying");
                    certificate.misses.push((*edge, miss));
                    missed = true;
                }
            }
        }
        if !missed {
            certificate.tree = tree;
            tracing::info!(
                "Certification: {} disks, {} loops without disks",
                certificate.disks.len(),
                certificate.misses.len()
            );
            return Ok(certificate);
        }
    }
}

/// Check loops on `options.jobs` threads, with as many attempts per loop as fill them; results
/// in the order of `edges`.
fn check(
    volume: Option<&Volume>,
    mesh: &Mesh<INPUT>,
    skeleton: &Skeleton,
    edges: &[SkeletonEdgeID],
    options: &Options,
    round: usize,
) -> Vec<SkeletonResult<Result<(), Miss>>> {
    let Some(volume) = volume else {
        return Vec::new();
    };
    attempt_all(edges.len(), options.jobs, round, |i, attempt| {
        volume.certify(
            mesh,
            skeleton,
            edges[i],
            options,
            options.timeouts[round],
            attempt,
        )
    })
}

/// Run `n` items on `jobs` threads, with as many attempts per item as fill them, each from its
/// own seed; the first disk of an item cancels its other attempts. Per item: a disk when any
/// attempt found one, else the first error, else out of time when any attempt was.
fn attempt_all(
    n: usize,
    jobs: usize,
    round: usize,
    run: impl Fn(usize, Attempt<'_>) -> SkeletonResult<Result<(), Miss>> + Sync,
) -> Vec<SkeletonResult<Result<(), Miss>>> {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    let jobs = jobs.max(1);
    let attempts = jobs.div_ceil(n.max(1));
    let next = AtomicUsize::new(0);
    let found: Vec<_> = (0..n).map(|_| AtomicBool::new(false)).collect();
    let outcomes: Vec<_> = (0..n).map(|_| std::sync::Mutex::new(Vec::new())).collect();
    std::thread::scope(|scope| {
        for _ in 0..jobs.min(n * attempts) {
            scope.spawn(|| {
                loop {
                    let item = next.fetch_add(1, Ordering::Relaxed);
                    if item >= n * attempts {
                        break;
                    }
                    let (attempt, i) = (item / n, item % n);
                    if found[i].load(Ordering::Relaxed) {
                        continue;
                    }
                    let outcome = run(
                        i,
                        Attempt {
                            task: item,
                            seed: round * attempts + attempt,
                            cancel: &found[i],
                        },
                    );
                    if matches!(outcome, Ok(Ok(()))) {
                        found[i].store(true, Ordering::Relaxed);
                    }
                    outcomes[i].lock().unwrap().push(outcome);
                }
            });
        }
    });
    outcomes
        .into_iter()
        .map(|o| {
            let outcomes = o.into_inner().unwrap();
            if outcomes.iter().any(|o| matches!(o, Ok(Ok(())))) {
                return Ok(Ok(()));
            }
            let mut result = Ok(Err(Miss::NoDisk));
            for outcome in outcomes {
                match outcome {
                    Err(error) => return Err(error),
                    Ok(Err(Miss::Timeout)) => result = Ok(Err(Miss::Timeout)),
                    _ => {}
                }
            }
            result
        })
        .collect()
}

/// Disks for single vertex cycles, as surgery needs them before each self-arc it dissolves.
pub(crate) struct LoopCheck {
    volume: Volume,
    options: Options,
    checked: usize,
}

impl LoopCheck {
    pub(crate) fn new(mesh: &Mesh<INPUT>, options: Options) -> SkeletonResult<Self> {
        Ok(Self {
            volume: Volume::new(mesh)?,
            options,
            checked: 0,
        })
    }

    /// Loops checked so far.
    pub(crate) fn checked(&self) -> usize {
        self.checked
    }

    /// Whether a simple vertex cycle on the surface bounds a disk. Each round runs one attempt
    /// per job from different seed tets; a round that only ran out of time is retried with the
    /// next timeout, and the last one counts as a miss.
    pub(crate) fn disk(&mut self, walk: &[VertID]) -> SkeletonResult<Result<(), Miss>> {
        self.checked += 1;
        let walk: Vec<_> = walk.iter().map(|v| self.volume.index[v]).collect();
        let cells = self.volume.tets.len();
        let mut miss = Miss::NoDisk;
        for (round, &timeout) in self.options.timeouts.iter().enumerate() {
            let [outcome] = attempt_all(1, self.options.jobs, round, |_, attempt| {
                let volume = &self.volume;
                volume.disk(&volume.mesh, cells, &self.options, timeout, &walk, attempt)
            })
            .try_into()
            .expect("one item");
            miss = match outcome? {
                Ok(()) => return Ok(Ok(())),
                Err(miss) => miss,
            };
            if miss == Miss::NoDisk {
                break;
            }
        }
        Ok(Err(miss))
    }
}

/// One DiskScissors run of a loop: its file names, its seed number, and whether another run
/// already found a disk.
#[derive(Clone, Copy)]
struct Attempt<'a> {
    task: usize,
    seed: usize,
    cancel: &'a std::sync::atomic::AtomicBool,
}

/// A spanning tree containing `forced`, otherwise preferring long loops, so the loops left to
/// certify are short. `None` when `forced` closes a cycle.
pub fn spanning_tree(
    mesh: &Mesh<INPUT>,
    skeleton: &Skeleton,
    forced: &[SkeletonEdgeID],
) -> Option<Vec<SkeletonEdgeID>> {
    let index: HashMap<_, _> = skeleton
        .nodes
        .keys()
        .enumerate()
        .map(|(i, n)| (n, i))
        .collect();
    let mut components = petgraph::unionfind::UnionFind::new(index.len());
    let length = |e: SkeletonEdgeID| skeleton.edges[e].boundary.length(mesh, &skeleton.surface);
    let mut rest: Vec<_> = skeleton
        .edges
        .keys()
        .filter(|e| !forced.contains(e))
        .collect();
    rest.sort_by(|&a, &b| length(b).total_cmp(&length(a)).then(a.cmp(&b)));
    let mut tree = Vec::new();
    for (i, &edge) in forced.iter().chain(&rest).enumerate() {
        let [a, b] = skeleton.edges[edge].nodes.map(|n| index[&n]);
        if components.union(a, b) {
            tree.push(edge);
        } else if i < forced.len() {
            return None;
        }
    }
    Some(tree)
}

/// A simple vertex walk beside a boundary loop, if either side has one.
///
/// Consecutive crossings share a triangle, and the uncrossed vertices of that triangle on one
/// side are equal or joined by an uncrossed edge. So each side's walk stays in a strip beside
/// the loop and is homotopic to it; a simple one is then isotopic to it on the surface.
pub fn walk(mesh: &Mesh<INPUT>, skeleton: &Skeleton, edge: SkeletonEdgeID) -> Option<Vec<VertID>> {
    let exits: Vec<_> = skeleton.edges[edge]
        .boundary
        .crossings
        .iter()
        .map(|&c| skeleton.surface.crossings[c].exit)
        .collect();
    [
        exits.iter().map(|&e| mesh.toor(e)).collect::<Vec<_>>(),
        exits.iter().map(|&e| mesh.root(e)).collect(),
    ]
    .into_iter()
    .map(reduce)
    .find(|walk| walk.len() >= 3 && walk.iter().collect::<HashSet<_>>().len() == walk.len())
}

/// The closed walk without repeated vertices in a row and without backtracks (`a, b, a`),
/// which leaves its homotopy class unchanged.
fn reduce(walk: Vec<VertID>) -> Vec<VertID> {
    let mut result: Vec<VertID> = Vec::new();
    for v in walk {
        result.push(v);
        loop {
            let n = result.len();
            if n >= 2 && result[n - 1] == result[n - 2] {
                result.pop();
            } else if n >= 3 && result[n - 1] == result[n - 3] {
                result.truncate(n - 2);
            } else {
                break;
            }
        }
    }
    // Close the cycle: the same reductions across the seam.
    loop {
        let n = result.len();
        if n >= 2 && result[0] == result[n - 1] {
            result.pop();
        } else if n >= 3 && result[1] == result[n - 1] {
            result.pop();
            result.remove(0);
        } else if n >= 3 && result[0] == result[n - 2] {
            result.truncate(n - 2);
        } else {
            break;
        }
    }
    result
}

/// A tetrahedralization of the enclosed volume, written once for DiskScissors.
struct Volume {
    directory: PathBuf,
    mesh: PathBuf,
    /// Volume vertex of each surface vertex.
    index: HashMap<VertID, usize>,
    vertices: Vec<Vector3D>,
    tets: Vec<[usize; 4]>,
    /// `directory` as seen from WSL, converted on first use.
    wsl_directory: std::sync::OnceLock<String>,
}

impl Volume {
    fn new(mesh: &Mesh<INPUT>) -> SkeletonResult<Self> {
        let tets = crate::skeletonize::surgery::tetrahedralize::tetrahedralize(mesh)?;
        let index = tets
            .input_vertices
            .iter()
            .enumerate()
            .map(|(i, &v)| (v, i))
            .collect();
        let directory = scratch_directory()?;
        let path = directory.join("volume.vtk");
        write_vtk(&path, &tets.vertices, &tets.tets)?;
        Ok(Self {
            directory,
            mesh: path,
            index,
            vertices: tets.vertices,
            tets: tets.tets,
            wsl_directory: std::sync::OnceLock::new(),
        })
    }

    /// Whether a boundary loop bounds a disk: through the walk beside it when simple, else in
    /// the volume refined along it.
    fn certify(
        &self,
        mesh: &Mesh<INPUT>,
        skeleton: &Skeleton,
        edge: SkeletonEdgeID,
        options: &Options,
        timeout: std::time::Duration,
        attempt: Attempt<'_>,
    ) -> SkeletonResult<Result<(), Miss>> {
        if let Some(walk) = walk(mesh, skeleton, edge) {
            let walk: Vec<_> = walk.iter().map(|v| self.index[v]).collect();
            let cells = self.tets.len();
            return self.disk(&self.mesh, cells, options, timeout, &walk, attempt);
        }
        let boundary = &skeleton.edges[edge].boundary;
        let refined = refine::refine(
            mesh,
            &skeleton.surface,
            &[boundary],
            &self.index,
            &self.vertices,
            &self.tets,
        );
        let path = self.directory.join(format!("refined-{}.vtk", attempt.task));
        write_vtk(&path, &refined.vertices, &refined.tets)?;
        let walk: Vec<_> = boundary
            .crossings
            .iter()
            .map(|c| refined.crossings[c])
            .collect();
        let found = self.disk(&path, refined.tets.len(), options, timeout, &walk, attempt);
        let _ = std::fs::remove_file(&path);
        found
    }

    /// Whether DiskScissors finds a disk bounded by the walk. It reports success only by
    /// printing `Snip`; its exit status is zero either way. Files are named by the attempt's
    /// task, so attempts can run at once; its search starts in a tet (of `cells`) fixed by the
    /// seed number and the loop. A cancelled attempt counts as out of time.
    #[allow(clippy::too_many_arguments)]
    fn disk(
        &self,
        volume: &Path,
        cells: usize,
        options: &Options,
        timeout: std::time::Duration,
        walk: &[usize],
        attempt: Attempt<'_>,
    ) -> SkeletonResult<Result<(), Miss>> {
        let path = self.directory.join(format!("loop-{}.txt", attempt.task));
        let log = self.directory.join(format!("output-{}.txt", attempt.task));
        let seed = seed_cell(attempt.seed, walk, cells).to_string();
        let text: Vec<_> = walk.iter().map(usize::to_string).collect();
        std::fs::write(&path, text.join("\n") + "\n")?;
        let mut command;
        if options.use_wsl {
            let directory = match self.wsl_directory.get() {
                Some(directory) => directory,
                None => {
                    let converted = wsl_path(&self.directory)?;
                    self.wsl_directory.get_or_init(|| converted)
                }
            };
            // Joined by hand: `Path::join` would insert a Windows separator.
            command = Command::new("wsl.exe");
            command
                .arg("--exec")
                .arg(&options.executable)
                .arg(format!("{directory}/{}", file_name(volume)?))
                .arg(format!("{directory}/{}", file_name(&path)?))
                .args(["-s", &seed]);
        } else {
            command = Command::new(&options.executable);
            command.arg(volume).arg(&path).args(["-s", &seed]);
        }
        let mut child = command
            .stdout(std::fs::File::create(&log)?)
            .stderr(std::process::Stdio::null())
            .spawn()
            .map_err(|e| format!("running {}: {e}", options.executable.display()))?;
        let start = std::time::Instant::now();
        let status = loop {
            if let Some(status) = child.try_wait()? {
                break status;
            }
            if start.elapsed() > timeout
                || attempt.cancel.load(std::sync::atomic::Ordering::Relaxed)
            {
                child.kill()?;
                child.wait()?;
                return Ok(Err(Miss::Timeout));
            }
            std::thread::sleep(std::time::Duration::from_millis(20));
        };
        // A nonzero status means it did not run (e.g. WSL could not find it), not "no disk".
        if !status.success() {
            return Err(format!("running {}: {status}", options.executable.display()).into());
        }
        let output = std::fs::read_to_string(&log)?;
        Ok(if output.lines().any(|l| l.trim() == "Snip") {
            Ok(())
        } else {
            Err(Miss::NoDisk)
        })
    }
}

impl Drop for Volume {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.directory);
    }
}

/// A tet among `cells` for an attempt's seed number, spread by the loop's first vertices.
fn seed_cell(seed: usize, walk: &[usize], cells: usize) -> usize {
    let mut hash = 0x9e37_79b9_7f4a_7c15_u64 ^ seed as u64;
    for &v in walk.iter().take(4) {
        hash = (hash ^ v as u64).wrapping_mul(0x0100_0000_01b3);
        hash ^= hash >> 29;
    }
    (hash % cells.max(1) as u64) as usize
}

/// The final component of a path in the scratch directory, for joining onto its WSL form.
fn file_name(path: &Path) -> SkeletonResult<&str> {
    path.file_name()
        .and_then(|name| name.to_str())
        .ok_or_else(|| format!("no file name in {}", path.display()).into())
}

/// The path as seen from WSL.
fn wsl_path(path: &Path) -> SkeletonResult<String> {
    let converted = Command::new("wsl.exe")
        .args(["--exec", "wslpath", "-u"])
        .arg(path)
        .output()
        .map_err(|e| format!("running wslpath: {e}"))?;
    if !converted.status.success() {
        return Err(format!(
            "WSL path conversion failed: {}",
            String::from_utf8_lossy(&converted.stderr)
        )
        .into());
    }
    Ok(String::from_utf8_lossy(&converted.stdout).trim().to_owned())
}

fn scratch_directory() -> std::io::Result<PathBuf> {
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let directory = std::env::temp_dir().join(format!(
        "dualcube-certify-{}-{}",
        std::process::id(),
        COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&directory)?;
    Ok(directory)
}

/// Legacy ASCII VTK unstructured grid of tetrahedra.
fn write_vtk(path: &Path, vertices: &[Vector3D], tets: &[[usize; 4]]) -> std::io::Result<()> {
    use std::fmt::Write;
    let mut text =
        String::from("# vtk DataFile Version 2.0\ntets\nASCII\nDATASET UNSTRUCTURED_GRID\n");
    let _ = writeln!(text, "POINTS {} double", vertices.len());
    for p in vertices {
        let _ = writeln!(text, "{} {} {}", p.x, p.y, p.z);
    }
    let _ = writeln!(text, "CELLS {} {}", tets.len(), tets.len() * 5);
    for t in tets {
        let _ = writeln!(text, "4 {} {} {} {}", t[0], t[1], t[2], t[3]);
    }
    let _ = writeln!(text, "CELL_TYPES {}", tets.len());
    for _ in tets {
        text.push_str("10\n");
    }
    std::fs::write(path, text)
}

#[cfg(test)]
mod tests;
