//! The tetrahedralization by TetGen (`tetgen` on PATH, or `TETGEN_EXECUTABLE`; on Windows through WSL unless the
//! executable has an `.exe` extension). TetGen may refine the surface with boundary Steiner points; [`conform`] adopts
//! that surface as the input and remembers its volume.

use dualcube_dual::types::prelude::*;

/// A tetrahedralized solid: the input vertices first, followed by any interior Steiner vertices.
#[derive(Clone, Debug)]
pub struct TetrahedralMesh {
    pub vertices: Vec<Vector3D>,
    pub tets: Vec<[usize; 4]>,
    /// `vertices[i]` corresponds to `input_vertices[i]` for every input vertex.
    pub input_vertices: Vec<VertID>,
}

// The positions (in `mesh.vert_ids()` order) and the triangles (by those indices) of a triangle mesh.
fn surface_of(mesh: &Mesh<INPUT>) -> crate::SkeletonResult<(Vec<VertID>, Vec<[f64; 3]>, Vec<[usize; 3]>)> {
    let input_vertices = mesh.vert_ids();
    let index = ids::DenseIndex::of(&input_vertices);
    let positions: Vec<[f64; 3]> = input_vertices.iter().map(|&v| mesh.position(v)).map(|p| [p.x, p.y, p.z]).collect();
    let mut triangles = Vec::new();
    for f in mesh.face_ids() {
        let vs: Vec<usize> = mesh.vertices(f).map(|v| index[&v]).collect();
        let [a, b, c] = vs[..] else {
            return Err("TetGen .smesh export expects triangles".into());
        };
        triangles.push([a, b, c]);
    }
    Ok((input_vertices, positions, triangles))
}

// The volume of the last surface (kept by `conform` and every tetrahedralization; TetGen need not give it again from a
// refined surface).
type Cached = (Vec<[f64; 3]>, Vec<[usize; 3]>, Vec<Vector3D>, Vec<[usize; 4]>);
static CACHE: std::sync::Mutex<Option<Cached>> = std::sync::Mutex::new(None);

fn lookup(positions: &[[f64; 3]], triangles: &[[usize; 3]]) -> Option<(Vec<Vector3D>, Vec<[usize; 4]>)> {
    let cache = CACHE.lock().unwrap();
    let (p, t, vertices, tets) = cache.as_ref()?;
    (p == positions && t == triangles).then(|| (vertices.clone(), tets.clone()))
}

fn store(positions: Vec<[f64; 3]>, triangles: Vec<[usize; 3]>, vertices: Vec<Vector3D>, tets: Vec<[usize; 4]>) {
    *CACHE.lock().unwrap() = Some((positions, triangles, vertices, tets));
}

// The boundary triangles of the tets (sorted).
fn boundary(tets: &[[usize; 4]]) -> HashSet<[usize; 3]> {
    let mut incidence: HashMap<[usize; 3], usize> = HashMap::default();
    for t in tets {
        for [i, j, k] in [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]] {
            let mut face = [t[i], t[j], t[k]];
            face.sort_unstable();
            *incidence.entry(face).or_default() += 1;
        }
    }
    incidence.into_iter().filter_map(|(face, count)| (count == 1).then_some(face)).collect()
}

/// The volume of `mesh` from an earlier [`conform`], else TetGen's, which must keep the surface.
pub fn tetrahedralize(mesh: &Mesh<INPUT>) -> crate::SkeletonResult<TetrahedralMesh> {
    let (input_vertices, positions, triangles) = surface_of(mesh)?;
    if let Some((vertices, tets)) = lookup(&positions, &triangles) {
        return Ok(TetrahedralMesh { vertices, tets, input_vertices });
    }
    let (vertices, tets) = tet_mesh(&positions, &triangles)?;
    let expected: HashSet<[usize; 3]> = triangles
        .iter()
        .map(|&t| {
            let mut k = t;
            k.sort_unstable();
            k
        })
        .collect();
    if boundary(&tets) != expected {
        return Err("TetGen refined the input surface; use the surface from `conform` as the input".into());
    }
    store(positions, triangles, vertices.clone(), tets.clone());
    Ok(TetrahedralMesh { vertices, tets, input_vertices })
}

/// Tetrahedralize `mesh` once for all later [`tetrahedralize`] calls in this process. Returns `None` when the volume
/// keeps the input surface, else the refined surface (the input vertices first, in `mesh.vert_ids()` order, then the
/// Steiner points; triangles oriented like the input) and the number of added vertices: TetGen may split input edges
/// and faces, and the refined surface replaces the input. The volume is remembered for that surface, since TetGen need
/// not reproduce it from the refined surface. Boundary splitting is allowed (no `-Y`): TetGen's surface is taken as it
/// is.
pub fn conform(mesh: &Mesh<INPUT>) -> crate::SkeletonResult<Option<(Mesh<INPUT>, usize)>> {
    let (_, positions, triangles) = surface_of(mesh)?;
    if lookup(&positions, &triangles).is_some() {
        return Ok(None);
    }
    let (vertices, tets) = tet_mesh(&positions, &triangles)?;
    let n = positions.len();
    // The boundary triangles, oriented away from their tet.
    let on_boundary = boundary(&tets);
    let mut faces = vec![];
    for t in &tets {
        let [a, b, c, d] = t.map(|i| vertices[i]);
        let positive = (b - a).cross(&(c - a)).dot(&(d - a)) > 0.;
        for [i, j, k] in [[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]] {
            let mut key = [t[i], t[j], t[k]];
            key.sort_unstable();
            if on_boundary.contains(&key) {
                faces.push(if positive { [t[i], t[j], t[k]] } else { [t[i], t[k], t[j]] });
            }
        }
    }
    // Same orientation as the input faces TetGen kept.
    let rotated = |t: [usize; 3]| {
        let i = (0..3).min_by_key(|&i| t[i]).unwrap_or(0);
        [t[i], t[(i + 1) % 3], t[(i + 2) % 3]]
    };
    let input: HashSet<[usize; 3]> = triangles.iter().map(|&t| rotated(t)).collect();
    let same = faces.iter().filter(|&&[a, b, c]| input.contains(&rotated([a, b, c]))).count();
    let flipped = faces.iter().filter(|&&[a, b, c]| input.contains(&rotated([a, c, b]))).count();
    if flipped > same {
        for face in &mut faces {
            face.swap(1, 2);
        }
    }
    // Surface vertices: the input ones keep their index, Steiner points follow; the interior points after.
    let mut on = vec![false; vertices.len()];
    for &v in faces.iter().flatten() {
        on[v] = true;
    }
    if on[..n].iter().any(|&on| !on) {
        return Err("TetGen moved an input vertex off the boundary".into());
    }
    let unchanged = on.iter().filter(|&&on| on).count() == n && faces.len() == input.len() && faces.iter().all(|&f| input.contains(&rotated(f)));
    if unchanged {
        store(positions, triangles, vertices, tets);
        return Ok(None);
    }
    let mut remap = vec![usize::MAX; vertices.len()];
    let mut order = vec![];
    for v in (0..vertices.len()).filter(|&v| on[v]).chain((0..vertices.len()).filter(|&v| !on[v])) {
        remap[v] = order.len();
        order.push(v);
    }
    let surface = on.iter().filter(|&&on| on).count();
    let surface_positions: Vec<Vector3D> = order[..surface].iter().map(|&v| vertices[v]).collect();
    let faces: Vec<Vec<usize>> = faces.iter().map(|f| f.iter().map(|&v| remap[v]).collect()).collect();
    let refined = Mesh::<INPUT>::from_in_order(&faces, &surface_positions).map_err(|e| format!("TetGen surface is not a valid mesh: {e:?}"))?.0;
    let (_, key_positions, key_triangles) = surface_of(&refined)?;
    store(key_positions, key_triangles, order.iter().map(|&v| vertices[v]).collect(), tets.iter().map(|t| t.map(|v| remap[v])).collect());
    Ok(Some((refined, surface - n)))
}

/// TetGen's switches: a piecewise linear complex, no merging of coplanar facets, quiet; Steiner points on the boundary
/// are allowed (no `-Y`).
const FLAGS: &str = "-pMQ";

/// The TetGen executable (`TETGEN_EXECUTABLE`, else `tetgen` on PATH), and whether it runs inside WSL.
fn tetgen_executable() -> (std::path::PathBuf, bool) {
    let executable = std::env::var_os("TETGEN_EXECUTABLE").map_or_else(|| "tetgen".into(), std::path::PathBuf::from);
    let wsl = cfg!(windows) && executable.extension().is_none_or(|ext| ext != "exe");
    (executable, wsl)
}

fn tet_mesh(positions: &[[f64; 3]], triangles: &[[usize; 3]]) -> crate::SkeletonResult<(Vec<Vector3D>, Vec<[usize; 4]>)> {
    use std::fmt::Write as _;
    use std::process::Command;
    let n = positions.len();
    if n == 0 || triangles.is_empty() {
        return Err("Cannot tetrahedralize an empty mesh".into());
    }
    if positions.iter().flatten().any(|x| !x.is_finite()) {
        return Err("TetGen input contains non-finite positions".into());
    }
    let work = Scratch::new()?;
    // The input vertices marked -(i + 2), so they are found among TetGen's nodes.
    let mut text = String::new();
    writeln!(text, "{n} 3 0 1").unwrap();
    for (i, p) in positions.iter().enumerate() {
        writeln!(text, "{} {:?} {:?} {:?} {}", i, p[0], p[1], p[2], -(i as i64) - 2).unwrap();
    }
    writeln!(text, "{} 1", triangles.len()).unwrap();
    for t in triangles {
        writeln!(text, "3 {} {} {} 0", t[0], t[1], t[2]).unwrap();
    }
    writeln!(text, "0\n0").unwrap();
    let input = work.0.join("surface.smesh");
    std::fs::write(&input, text)?;

    let (executable, wsl) = tetgen_executable();
    let run = |flags: &str| -> std::io::Result<std::process::Output> {
        let mut command;
        let path;
        if wsl {
            let converted = Command::new("wsl.exe").args(["--exec", "wslpath", "-u"]).arg(&input).output()?;
            if !converted.status.success() {
                return Err(std::io::Error::other(format!("WSL path conversion failed: {}", String::from_utf8_lossy(&converted.stderr))));
            }
            path = std::path::PathBuf::from(String::from_utf8_lossy(&converted.stdout).trim());
            command = Command::new("wsl.exe");
            command.arg("--exec").arg(&executable);
        } else {
            path = input.clone();
            command = Command::new(&executable);
        }
        command.arg(flags).arg(path).output().map_err(|e| std::io::Error::new(e.kind(), format!("Could not launch TetGen ({}): {e}", executable.display())))
    };
    let output = run(FLAGS)?;
    if !output.status.success() {
        // Exit code 3 is TetGen's self-intersection stop; it may also crash on intersecting facets, which its detection
        // mode reports before crashing too.
        let intersects = output.status.code() == Some(3) || run("-pd").is_ok_and(|o| String::from_utf8_lossy(&o.stdout).contains("intersect"));
        if intersects {
            return Err(format!("The input surface self-intersects (TetGen {FLAGS}: {})", output.status).into());
        }
        return Err(format!("TetGen failed ({}):\n{}\n{}", output.status, String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr)).into());
    }

    // The nodes: the input vertices (by their markers) first, in order, then the Steiner points.
    let (nodes, markers, raw) = read_nodes(&work.0.join("surface.1.node"))?;
    let mut original = vec![None; n];
    for (i, (p, &marker)) in nodes.iter().zip(&markers).enumerate() {
        if p.iter().any(|x| !x.is_finite()) {
            return Err("TetGen returned non-finite positions".into());
        }
        let index = -marker - 2;
        if index >= 0 {
            let index = index as usize;
            if index >= n || original[index].replace(i).is_some() {
                return Err("TetGen returned invalid or duplicate input markers".into());
            }
            let expected = Vector3D::from(positions[index]);
            if (Vector3D::from(*p) - expected).norm() > 1e-12 * expected.norm().max(1.) {
                return Err("TetGen moved an input vertex".into());
            }
        }
    }
    let mut order: Vec<usize> = original.into_iter().collect::<Option<_>>().ok_or("TetGen omitted an input vertex")?;
    let inputs: HashSet<usize> = order.iter().copied().collect();
    order.extend((0..nodes.len()).filter(|i| !inputs.contains(i)));
    let mut remap = vec![0; order.len()];
    for (new, &old) in order.iter().enumerate() {
        remap[old] = new;
    }
    let vertices: Vec<[f64; 3]> = order.iter().map(|&i| nodes[i]).collect();

    let vertices: Vec<Vector3D> = vertices.iter().map(|p| Vector3D::new(p[0], p[1], p[2])).collect();
    let mut tets = vec![];
    let mut seen: HashSet<[usize; 4]> = HashSet::default();
    let mut incidence: HashMap<[usize; 3], usize> = HashMap::default();
    for tet in read_tets(&work.0.join("surface.1.ele"), &raw)? {
        let t = tet.map(|i| remap[i]);
        let mut key = t;
        key.sort_unstable();
        let [a, b, c, d] = t.map(|i| vertices[i]);
        let volume = (b - a).cross(&(c - a)).dot(&(d - a));
        if key.windows(2).any(|w| w[0] == w[1]) || !seen.insert(key) || !volume.is_finite() || volume == 0. {
            return Err("TetGen returned a duplicate or degenerate cell".into());
        }
        for [i, j, k] in [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]] {
            let mut face = [t[i], t[j], t[k]];
            face.sort_unstable();
            *incidence.entry(face).or_default() += 1;
        }
        tets.push(t);
    }
    if tets.is_empty() || incidence.values().any(|&count| count > 2) {
        return Err("TetGen returned an empty or non-manifold volume".into());
    }
    Ok((vertices, tets))
}

/// A scratch directory of its own, removed when dropped.
struct Scratch(std::path::PathBuf);

impl Scratch {
    fn new() -> std::io::Result<Self> {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        loop {
            let path = std::env::temp_dir().join(format!("dualcube-tetgen-{}-{}", std::process::id(), NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)));
            match std::fs::create_dir(&path) {
                Ok(()) => return Ok(Self(path)),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
                Err(e) => return Err(e),
            }
        }
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

// The lines of a TetGen file without comments and blank lines.
fn lines(path: &std::path::Path) -> crate::SkeletonResult<Vec<String>> {
    Ok(std::fs::read_to_string(path)?.lines().map(|l| l.split('#').next().unwrap_or("").trim().to_owned()).filter(|l| !l.is_empty()).collect())
}

/// The nodes of a `.node` file: positions, markers, and the index of every node id.
fn read_nodes(path: &std::path::Path) -> crate::SkeletonResult<(Vec<[f64; 3]>, Vec<i64>, HashMap<usize, usize>)> {
    let lines = lines(path)?;
    let header: Vec<usize> = lines.first().ok_or("an empty .node file")?.split_whitespace().map(str::parse).collect::<Result<_, _>>()?;
    let [count, 3, attributes, marked, ..] = header[..] else {
        return Err("an invalid .node header".into());
    };
    let (mut nodes, mut markers, mut raw) = (vec![], vec![], HashMap::default());
    for (local, line) in lines.iter().skip(1).take(count).enumerate() {
        let tokens: Vec<&str> = line.split_whitespace().collect();
        if tokens.len() < 4 + attributes + usize::from(marked != 0) {
            return Err(format!("an invalid .node line: {line}").into());
        }
        raw.insert(tokens[0].parse()?, local);
        nodes.push([tokens[1].parse()?, tokens[2].parse()?, tokens[3].parse()?]);
        markers.push(if marked != 0 { tokens[4 + attributes].parse()? } else { 0 });
    }
    if nodes.len() != count {
        return Err("a .node file with too few nodes".into());
    }
    Ok((nodes, markers, raw))
}

/// The tets of an `.ele` file, by node index.
fn read_tets(path: &std::path::Path, raw: &HashMap<usize, usize>) -> crate::SkeletonResult<Vec<[usize; 4]>> {
    let lines = lines(path)?;
    let header: Vec<usize> = lines.first().ok_or("an empty .ele file")?.split_whitespace().map(str::parse).collect::<Result<_, _>>()?;
    let [count, 4, ..] = header[..] else {
        return Err("only tet4 .ele files are supported".into());
    };
    let tets = lines
        .iter()
        .skip(1)
        .take(count)
        .map(|line| {
            let tokens: Vec<&str> = line.split_whitespace().collect();
            let node = |k: usize| -> crate::SkeletonResult<usize> { Ok(*raw.get(&tokens.get(k).ok_or("a short .ele line")?.parse::<usize>()?).ok_or("a tet with a missing node")?) };
            Ok([node(1)?, node(2)?, node(3)?, node(4)?])
        })
        .collect::<crate::SkeletonResult<Vec<_>>>()?;
    if tets.len() != count {
        return Err("an .ele file with too few tets".into());
    }
    Ok(tets)
}
