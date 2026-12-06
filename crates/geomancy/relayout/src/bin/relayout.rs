//! relayout eval <target.obj> <layout.obj> [--snap S] [--labels FILE] [--features ANGLE [--crease-length L] [--corner-report]]
//! relayout optimize <target.obj> <layout.obj> <out dir> [--iterations N] [--snap S] [--no-corners] [--no-arcs]
//!     [--corner-limit DEGREES] [--labels FILE [--align W]] [--features ANGLE [--crease-length L] [--feature-weight W]]
//!
//! The layout is a polygon OBJ: one quad per patch, with the points of its arcs (vertices of valence two) between its
//! corners; consecutive points must share a triangle of the target. `--labels` names a file of one label per patch (0..6
//! as +X, -X, +Y, -Y, +Z, -Z): both commands report the alignment of the patches with their labels, and `--align` adds
//! it to the energy with weight W. `--features` takes the creases of at least ANGLE degrees and at least L (default 0.1)
//! times the root of the area long: both commands report the fraction of the crease length along arcs, `--feature-weight`
//! adds the crease length inside patches to the energy with weight W, and `--corner-report` lists the patch corners of
//! more than 150 degrees. `--corner-limit` is the largest inner angle at a patch corner (default 150). `optimize` writes
//! `layout.obj` (the optimized layout), `cut_before.obj`/`cut_after.obj` with `*_patch.txt` (the cut surface and the
//! patch of every triangle), and `history.txt` (per iteration: energy, seconds, flipped triangles, stretch).

use mehsh::integrations::obj::{read_polygons, write_polygons};
use relayout::{Cut, Layout, Mesh, Triangles, V3, energy, mesh, relocate};
use std::io::Write;
use std::path::Path;

fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

fn load(args: &[String], snap: f64) -> Result<(Mesh, Layout), String> {
    let mesh = mesh::from_obj(Path::new(&args[0]))?;
    let (positions, polygons) = read_polygons(Path::new(&args[1]))?;
    let layout = Layout::from_polygons(&mesh, &positions, &polygons, snap)?;
    // (A layout oriented against the surface is reversed.)
    let layout = match Cut::build(&mesh, &layout) {
        Ok(_) => layout,
        Err(first) => {
            let reversed = layout.reversed();
            match Cut::build(&mesh, &reversed) {
                Ok(_) => {
                    println!("layout reversed (it was oriented against the surface)");
                    reversed
                }
                Err(_) => return Err(first),
            }
        }
    };
    println!("target: {} vertices, {} faces; layout: {} corners, {} arcs, {} patches", mesh.nr_verts(), mesh.nr_faces(), layout.corners.len(), layout.arcs.len(), layout.patches.len());
    Ok((mesh, layout))
}

/// DualCube's alignment: the area-weighted mean over the triangles of the dot product of the unit normal with the label
/// of its patch (labels 0..6 as +X, -X, +Y, -Y, +Z, -Z, one per patch in `path`).
fn alignment(cut: &Cut, path: &str) -> Option<f64> {
    let labels: Vec<usize> = std::fs::read_to_string(path).ok()?.lines().filter_map(|l| l.trim().parse().ok()).collect();
    let (mut sum, mut area) = (0., 0.);
    for (t, tri) in cut.triangles.iter().enumerate() {
        let p = tri.map(|v| cut.positions[v]);
        let n = (p[1] - p[0]).cross(&(p[2] - p[0]));
        let a = n.norm() / 2.;
        if a <= 0. {
            continue;
        }
        let l = *labels.get(cut.triangle_patch[t])?;
        let mut d = V3::zeros();
        d[l / 2] = if l % 2 == 0 { 1. } else { -1. };
        sum += a * n.normalize().dot(&d);
        area += a;
    }
    Some(sum / area)
}

fn write_cut(dir: &Path, name: &str, cut: &Cut) -> std::io::Result<()> {
    write_polygons(&dir.join(format!("{name}.obj")), &cut.positions, &cut.triangles.iter().map(|t| t.to_vec()).collect::<Vec<_>>())?;
    std::fs::write(dir.join(format!("{name}_patch.txt")), cut.triangle_patch.iter().map(|p| format!("{p}\n")).collect::<String>())
}

fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let flag = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).and_then(|v| v.parse::<f64>().ok());
    let positional: Vec<String> = {
        let mut out = vec![];
        let mut skip = false;
        for a in &args {
            if skip {
                skip = false;
                continue;
            }
            if a == "--snap" || a == "--iterations" || a == "--labels" || a == "--align" || a == "--corner-limit" || a == "--features" || a == "--feature-weight" || a == "--crease-length" {
                skip = true;
                continue;
            }
            if !a.starts_with("--") {
                out.push(a.clone());
            }
        }
        out
    };
    let snap = flag("--snap").unwrap_or(1e-4);
    match positional.first().map(String::as_str) {
        Some("eval") if positional.len() >= 3 => {
            let timer = std::time::Instant::now();
            let (mesh, layout) = load(&positional[1..], snap)?;
            let t0 = std::time::Instant::now();
            let cut = Cut::build(&mesh, &layout)?;
            let t1 = std::time::Instant::now();
            let e = energy::evaluate(&cut, &layout, energy::Weights::default())?;
            println!("cut {:.1} ms, energy {:.1} ms", (t1 - t0).as_secs_f64() * 1e3, t1.elapsed().as_secs_f64() * 1e3);
            println!("energy {:.6} stretch {:.4} flipped {} ({:.2e} of the area) cut {} triangles; {:.3} s", e.total, e.stretch, e.flipped, e.flipped_area, cut.triangles.len(), timer.elapsed().as_secs_f64());
            if let Some(path) = args.iter().position(|a| a == "--labels").and_then(|i| args.get(i + 1)) {
                println!("alignment {:.4}", alignment(&cut, path).unwrap_or(f64::NAN));
            }
            if let Some(angle) = flag("--features") {
                let features = relayout::features::Features::new(&mesh, angle, flag("--crease-length").unwrap_or(0.1));
                println!("creases {:.4} followed ({} corners, length {:.3} of the root of the area)", features.followed(&cut), features.corners.len(), features.length / mesh.area().sqrt());
                if args.iter().any(|a| a == "--corner-report") {
                    for p in 0..layout.patches.len() {
                        for (k, angle) in energy::corner_angles(&cut, &layout, p).into_iter().enumerate() {
                            if angle > 150. {
                                let o = cut.origins[cut.side_vertices(layout.patches[p][k])[0]];
                                println!("  patch {p} corner {k}: {angle:.1} degrees at {o:?} (near a crease: {})", features.near(o));
                            }
                        }
                    }
                }
            }
            Ok(())
        }
        Some("optimize") if positional.len() >= 4 => {
            let (mesh, mut layout) = load(&positional[1..], snap)?;
            let dir = Path::new(&positional[3]);
            std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
            write_cut(dir, "cut_before", &Cut::build(&mesh, &layout)?).map_err(|e| e.to_string())?;
            let options = relocate::Options { iterations: flag("--iterations").map(|x| x as usize).unwrap_or(50), corners: !args.iter().any(|a| a == "--no-corners"), arcs: !args.iter().any(|a| a == "--no-arcs"), corner_limit: Some(flag("--corner-limit").unwrap_or(150.)), ..Default::default() };
            let before = Cut::build(&mesh, &layout)?;
            let labels = args.iter().position(|a| a == "--labels").and_then(|i| args.get(i + 1)).cloned();
            let aligned_before = labels.as_ref().and_then(|l| alignment(&before, l));
            let mut options = options;
            if let (Some(l), Some(w)) = (&labels, flag("--align")) {
                let directions: Vec<V3> = std::fs::read_to_string(l)
                    .map_err(|e| e.to_string())?
                    .lines()
                    .filter_map(|x| x.trim().parse::<usize>().ok())
                    .map(|k| {
                        let mut d = V3::zeros();
                        d[k / 2] = if k % 2 == 0 { 1. } else { -1. };
                        d
                    })
                    .collect();
                options.labels = Some((directions, w));
            }
            // (The creases are measured with `--features angle`; they count in the energy with `--feature-weight`.)
            let features = flag("--features").map(|angle| std::sync::Arc::new(relayout::features::Features::new(&mesh, angle, flag("--crease-length").unwrap_or(0.1))));
            let followed_before = features.as_ref().map(|f| f.followed(&before));
            if let (Some(f), Some(w)) = (&features, flag("--feature-weight")) {
                options.features = Some((f.clone(), w));
            }
            let history = relocate::optimize(&mesh, &mut layout, &options)?;
            let cut = Cut::build(&mesh, &layout)?;
            if let (Some(l), Some(b)) = (&labels, aligned_before) {
                println!("alignment {:.4} -> {:.4}", b, alignment(&cut, l).unwrap_or(f64::NAN));
            }
            if let (Some(f), Some(b)) = (&features, followed_before) {
                println!("creases followed {:.4} -> {:.4}", b, f.followed(&cut));
            }
            write_cut(dir, "cut_after", &cut).map_err(|e| e.to_string())?;
            let (positions, polygons) = layout.polygons(&mesh);
            write_polygons(&dir.join("layout.obj"), &positions, &polygons).map_err(|e| e.to_string())?;
            let mut file = std::fs::File::create(dir.join("history.txt")).map_err(|e| e.to_string())?;
            for (i, h) in history.iter().enumerate() {
                writeln!(file, "{i} {} {} {} {}", h.energy.total, h.seconds, h.energy.flipped, h.energy.stretch).map_err(|e| e.to_string())?;
            }
            Ok(())
        }
        _ => Err("usage: relayout eval <target.obj> <layout.obj> | relayout optimize <target.obj> <layout.obj> <out dir> [--iterations N]".into()),
    }
}
