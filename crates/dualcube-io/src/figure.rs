//! Paper figures of a solution (input mesh, loops, segmentation, polycube) as SVG, PDF or PNG.
//!
//! All figures share one view and are equal-size squares, optionally labeled. Surfaces use a perspective projection
//! and the painter's algorithm; marks on them (loops, paths) are drawn afterwards where a depth buffer shows them.
//! The polycube uses a parallel projection with faces cut on its coordinate lattice, so back-to-front order is exact.
//! PDF and PNG are converted from the SVG.
//!
//! Painter's algorithm: [Newell et al. 1972, "A solution to the hidden surface problem"](https://doi.org/10.1145/800193.569954).

use anyhow::{Context, anyhow, bail};
use dualcube::prelude::*;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

/// A color (sRGB, components in [0, 1]).
pub type Rgb = [f32; 3];

/// The figures of a solution.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Figure {
    /// The input mesh (shaded).
    InputMesh,
    /// The loops on the input mesh.
    LoopStructure,
    /// The input mesh colored by patch, with the paths between patches.
    Segmentation,
    /// The polycube, in a parallel projection.
    Polycube,
}

impl Figure {
    pub const ALL: [Self; 4] = [Self::InputMesh, Self::LoopStructure, Self::Segmentation, Self::Polycube];

    /// Name in the label.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::InputMesh => "input mesh",
            Self::LoopStructure => "loop structure",
            Self::Segmentation => "polycube segmentation",
            Self::Polycube => "polycube",
        }
    }

    /// Short name for file names.
    #[must_use]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::InputMesh => "mesh",
            Self::LoopStructure => "loops",
            Self::Segmentation => "segmentation",
            Self::Polycube => "polycube",
        }
    }
}

/// The colors of the figures.
#[derive(Clone, Debug)]
pub struct FigureStyle {
    /// Patches and polycube faces, per normal axis (X, Y, Z).
    pub primal: [Rgb; 3],
    /// The loops, per axis.
    pub dual: [Rgb; 3],
    /// The input mesh.
    pub surface: Rgb,
    /// The input mesh under the loops (dark charcoal, as in the GUI's dual view).
    pub dark: Rgb,
    /// Paths and polycube edges.
    pub line: Rgb,
    /// How far the negative side of a loop is lightened toward white (as in Polycuber).
    pub light_mix: f32,
}

const fn rgb(r: u8, g: u8, b: u8) -> Rgb {
    [r as f32 / 255., g as f32 / 255., b as f32 / 255.]
}

impl Default for FigureStyle {
    /// The GUI's default colors (Nord).
    fn default() -> Self {
        let nord = [rgb(191, 97, 106), rgb(129, 161, 193), rgb(235, 203, 139)];
        Self { primal: nord, dual: nord, surface: [0.86, 0.86, 0.86], dark: [0.2, 0.2, 0.2], line: [0.145, 0.145, 0.145], light_mix: 0.4 }
    }
}

/// The label below a figure (the object's name is added per figure).
#[derive(Clone, Debug)]
pub struct Annotation {
    /// Input name (e.g., its file name).
    pub input: String,
    /// Solution quality.
    pub score: Option<f64>,
    /// The date (see [`today`]).
    pub date: String,
}

/// How the figures are drawn.
#[derive(Clone, Debug)]
pub struct FigureParams {
    /// Camera viewing direction.
    pub view: Vector3D,
    /// Up on the page (made orthogonal to `view`).
    pub up: Vector3D,
    /// Figure width and height (without label), in points.
    pub size: f64,
    /// Loop and path band widths, relative to the bounding box diagonal.
    pub loop_width: f64,
    pub path_width: f64,
    pub annotation: Option<Annotation>,
    /// A close-up: only the input faces (and loop bands) within this distance of this point are drawn.
    pub focus: Option<(Vector3D, f64)>,
}

impl Default for FigureParams {
    /// Isometric view (the GUI's default camera), 300 points, no label.
    fn default() -> Self {
        Self { view: -Vector3D::new(1., 1., 1.).normalize(), up: Vector3D::new(0., 1., 0.), size: 300., loop_width: 0.008, path_width: 0.004, annotation: None, focus: None }
    }
}

// Relative to the figure size.
const MARGIN: f64 = 0.04;
const POLYCUBE_EDGE_WIDTH: f64 = 0.004;
const FONT_SIZE: f64 = 0.032;
// Vertical field of view (degrees).
const FIELD_OF_VIEW: f64 = 30.;
// Face outline width in its own color (points), to hide hairline gaps between faces.
const SEAM: f64 = 0.25;
// Pixels per point of a PNG.
const PNG_SCALE: f32 = 4.;

/// The figure as SVG, or `None` if the solution lacks what it shows (loops, layout or polycube).
#[must_use]
pub fn figure_svg(solution: &Solution, figure: Figure, params: &FigureParams, style: &FigureStyle) -> Option<String> {
    let items = match figure {
        Figure::InputMesh => surface(&*solution.mesh_ref, params, |_| style.surface, &[]),
        Figure::LoopStructure => loop_structure(solution, params, style)?,
        Figure::Segmentation => segmentation(solution, params, style)?,
        Figure::Polycube => polycube(solution, params, style)?,
    };
    if items.is_empty() {
        return None;
    }
    let label = params.annotation.as_ref().map(|a| [Some(a.input.clone()), Some(figure.name().to_owned()), a.score.map(|score| format!("score {score:.4}")), Some(a.date.clone())].into_iter().flatten().join(" \u{b7} "));
    Some(to_svg(items, params.size, label.as_deref()))
}

/// Saves an SVG figure as SVG, PDF or PNG, by the path's extension.
pub fn save_figure(svg: &str, path: &Path) -> anyhow::Result<()> {
    let extension = path.extension().and_then(|e| e.to_str()).map(str::to_ascii_lowercase);
    let bytes = match extension.as_deref() {
        Some("svg") => svg.as_bytes().to_vec(),
        Some("pdf") => svg2pdf::to_pdf(&parse(svg)?, svg2pdf::ConversionOptions::default(), svg2pdf::PageOptions::default()).map_err(|e| anyhow!("converting to PDF failed: {e}"))?,
        Some("png") => {
            let tree = parse(svg)?;
            let size = tree.size().to_int_size().scale_by(PNG_SCALE).context("empty figure")?;
            let mut pixmap = resvg::tiny_skia::Pixmap::new(size.width(), size.height()).context("figure too large")?;
            resvg::render(&tree, resvg::tiny_skia::Transform::from_scale(PNG_SCALE, PNG_SCALE), &mut pixmap.as_mut());
            pixmap.encode_png()?
        }
        _ => bail!("unknown figure format: {path:?} (use svg, pdf or png)"),
    };
    std::fs::write(path, bytes).with_context(|| format!("writing {path:?}"))
}

/// Saves all figures the solution has, as `<dir>/<stem>_<figure>.<extension>`; returns their paths.
pub fn export_figures(solution: &Solution, dir: &Path, stem: &str, extension: &str, params: &FigureParams, style: &FigureStyle) -> anyhow::Result<Vec<PathBuf>> {
    Figure::ALL.into_iter().filter_map(|figure| Some((figure_svg(solution, figure, params, style)?, dir.join(format!("{stem}_{}.{extension}", figure.slug()))))).map(|(svg, path)| save_figure(&svg, &path).map(|()| path)).collect()
}

/// Today's local date, YYYY-MM-DD.
#[must_use]
pub fn today() -> String {
    chrono::Local::now().format("%Y-%m-%d").to_string()
}

// Parses the SVG for conversion, with the system fonts (loaded once) for the label.
fn parse(svg: &str) -> anyhow::Result<resvg::usvg::Tree> {
    static FONTS: OnceLock<Arc<resvg::usvg::fontdb::Database>> = OnceLock::new();
    let fonts = FONTS.get_or_init(|| {
        let mut database = resvg::usvg::fontdb::Database::new();
        database.load_system_fonts();
        Arc::new(database)
    });
    let options = resvg::usvg::Options { fontdb: fonts.clone(), ..Default::default() };
    Ok(resvg::usvg::Tree::from_str(svg, &options)?)
}

// Orthonormal camera axes, and the eye for perspective (`None`: parallel).
struct Camera {
    right: Vector3D,
    up: Vector3D,
    forward: Vector3D,
    eye: Option<Vector3D>,
}

impl Camera {
    // With `perspective`, the eye is placed so that all points are in view.
    fn new(params: &FigureParams, perspective: Option<&[Vector3D]>) -> Self {
        let forward = params.view.try_normalize(1e-12).unwrap_or(-Vector3D::z());
        let mut up = params.up - forward * params.up.dot(&forward);
        if up.norm() < 1e-9 {
            // View along `up`: pick any other direction.
            let other = if forward.x.abs() < 0.9 { Vector3D::x() } else { Vector3D::y() };
            up = other - forward * other.dot(&forward);
        }
        let up = up.normalize();
        let right = forward.cross(&up);
        let eye = perspective.map(|points| {
            let (min, max) = geom::bounds(points.iter().copied());
            let center = (min + max) / 2.;
            let radius = points.iter().map(|p| (p - center).norm()).fold(0., f64::max).max(1e-12);
            center - forward * (radius / (FIELD_OF_VIEW.to_radians() / 2.).sin())
        });
        Self { right, up, forward, eye }
    }

    // Page coordinates (y up, before fitting).
    fn project(&self, p: Vector3D) -> [f64; 2] {
        match self.eye {
            Some(eye) => {
                let q = p - eye;
                let z = q.dot(&self.forward).max(1e-12);
                [q.dot(&self.right) / z, q.dot(&self.up) / z]
            }
            None => [p.dot(&self.right), p.dot(&self.up)],
        }
    }

    // Larger is farther.
    fn depth(&self, p: Vector3D) -> f64 {
        match self.eye {
            Some(eye) => (p - eye).norm(),
            None => p.dot(&self.forward),
        }
    }

    // Whether a face at `p` with this normal faces the camera.
    fn faces(&self, p: Vector3D, normal: Vector3D) -> bool {
        match self.eye {
            Some(eye) => normal.dot(&(eye - p)) > 0.,
            None => normal.dot(&self.forward) < 0.,
        }
    }

    // Brightness, lit from above-left of the camera.
    fn shade(&self, normal: Vector3D) -> f32 {
        let light = (-self.forward + self.up * 0.6 - self.right * 0.4).normalize();
        let diffuse = normal.try_normalize(1e-12).map_or(0., |n| n.dot(&light).max(0.));
        (0.55 + 0.45 * diffuse) as f32
    }
}

fn bounds_2d<'a>(points: impl IntoIterator<Item = &'a [f64; 2]>) -> ([f64; 2], [f64; 2]) {
    let init = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
    points.into_iter().fold(init, |(min, max), p| ([0, 1].map(|k| min[k].min(p[k])), [0, 1].map(|k| max[k].max(p[k]))))
}

fn scaled(color: Rgb, factor: f32) -> Rgb {
    color.map(|c| (c * factor).clamp(0., 1.))
}

// A page item (before fitting); items are drawn in order.
enum Item {
    Polygon { points: Vec<[f64; 2]>, fill: Rgb },
    // A polycube edge.
    Line { from: [f64; 2], to: [f64; 2], color: Rgb },
}

// A flat band on a surface: a polyline and offsets to its other side. Drawn as one polygon per visible stretch,
// so it has no seams.
struct SurfaceMark {
    points: Vec<Vector3D>,
    offsets: Vec<Vector3D>,
    closed: bool,
    color: Rgb,
}

// Depth buffer pixels across, and how far (relative to the shape size) a mark may lie behind the surface.
const DEPTH_RESOLUTION: usize = 2048;
const DEPTH_TOLERANCE: f64 = 0.01;

// Nearest face depth per pixel.
struct DepthBuffer {
    min: [f64; 2],
    cell: f64,
    depth: Vec<f32>,
}

impl DepthBuffer {
    // From projected faces with corner depths (fanned into triangles).
    fn new(faces: &[Vec<([f64; 2], f64)>]) -> Self {
        let (min, max) = bounds_2d(faces.iter().flatten().map(|(p, _)| p));
        let n = DEPTH_RESOLUTION;
        let cell = ((max[0] - min[0]).max(max[1] - min[1]) / n as f64).max(1e-300);
        let mut buffer = Self { min, cell, depth: vec![f32::INFINITY; n * n] };
        for face in faces {
            for i in 1..face.len().saturating_sub(1) {
                buffer.rasterize([face[0], face[i], face[i + 1]]);
            }
        }
        buffer
    }

    fn pixel(&self, p: [f64; 2]) -> [f64; 2] {
        [0, 1].map(|k| (p[k] - self.min[k]) / self.cell)
    }

    // Depth is interpolated linearly on the page.
    fn rasterize(&mut self, corners: [([f64; 2], f64); 3]) {
        let n = DEPTH_RESOLUTION;
        let q = corners.map(|(p, _)| self.pixel(p));
        let area = geom::orient2(q[0], q[1], q[2]);
        if area.abs() < 1e-12 {
            return;
        }
        let (lo, hi) = bounds_2d(&q);
        let range = |k: usize| lo[k].floor().max(0.) as usize..=(hi[k].ceil() as usize).min(n - 1);
        for y in range(1) {
            for x in range(0) {
                let c = [x as f64 + 0.5, y as f64 + 0.5];
                let w = [1, 2, 0].map(|i| geom::orient2(q[i], q[(i + 1) % 3], c) / area);
                if w.iter().any(|&w| w < 0.) {
                    continue;
                }
                // w[k] weighs the corner opposite to the side it was measured on.
                let d = (w[0] * corners[0].1 + w[1] * corners[1].1 + w[2] * corners[2].1) as f32;
                let slot = &mut self.depth[y * n + x];
                *slot = slot.min(d);
            }
        }
    }

    fn shows(&self, p: [f64; 2], depth: f64, tolerance: f64) -> bool {
        let n = DEPTH_RESOLUTION;
        let [x, y] = self.pixel(p);
        if x < 0. || y < 0. || x >= n as f64 || y >= n as f64 {
            return true;
        }
        depth <= f64::from(self.depth[y as usize * n + x as usize]) + tolerance
    }
}

// In perspective, with all of the mesh in view: front faces back to front, then the visible parts of the marks back to
// front.
fn surface<M: Tag>(mesh: &Mesh<M>, params: &FigureParams, color: impl Fn(FaceKey<M>) -> Rgb, marks: &[SurfaceMark]) -> Vec<Item> {
    let near = |p: Vector3D| params.focus.is_none_or(|(center, radius)| (p - center).norm() <= radius);
    let camera = &Camera::new(params, Some(&mesh.vert_ids().into_iter().map(|v| mesh.position(v)).filter(|&p| near(p)).collect_vec()));
    let mut faces = mesh
        .face_ids()
        .into_iter()
        .filter_map(|face| {
            let corners = mesh.vertices(face).map(|v| mesh.position(v)).collect::<Vec<_>>();
            let centroid = corners.iter().sum::<Vector3D>() / corners.len().max(1) as f64;
            let normal = mesh.normal(face);
            (near(centroid) && camera.faces(centroid, normal)).then(|| (camera.depth(centroid), face, corners, normal))
        })
        .collect::<Vec<_>>();
    faces.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut items = faces.iter().map(|(_, face, corners, normal)| Item::Polygon { points: corners.iter().map(|&p| camera.project(p)).collect(), fill: scaled(color(*face), camera.shade(*normal)) }).collect_vec();
    if marks.is_empty() {
        return items;
    }

    let projected = faces.iter().map(|(_, _, corners, _)| corners.iter().map(|&p| (camera.project(p), camera.depth(p))).collect::<Vec<_>>()).collect::<Vec<_>>();
    let buffer = DepthBuffer::new(&projected);
    let (min, max) = geom::bounds(faces.iter().flat_map(|(_, _, corners, _)| corners.iter().copied()));
    let tolerance = DEPTH_TOLERANCE * (max - min).norm();
    let shows = |p: Vector3D| buffer.shows(camera.project(p), camera.depth(p), tolerance);
    let mut shown = vec![];
    for SurfaceMark { points, offsets, closed, color } in marks {
        let n = points.len();
        let segments = if *closed { n } else { n.saturating_sub(1) };
        let quad = |i: usize| {
            let j = (i + 1) % n;
            [points[i], points[j], points[j] + offsets[j], points[i] + offsets[i]]
        };
        let visible = (0..segments).map(|i| quad(i).iter().all(|&p| near(p)) && shows(quad(i).iter().sum::<Vector3D>() / 4.)).collect::<Vec<_>>();
        for run in visible_runs(&visible, *closed, n) {
            // Along the loop, then back along the other side.
            let mut outline = run.iter().map(|&i| points[i]).collect::<Vec<_>>();
            let last = (run[run.len() - 1] + 1) % n;
            outline.push(points[last]);
            outline.push(points[last] + offsets[last]);
            outline.extend(run.iter().rev().map(|&i| points[i] + offsets[i]));
            let depth = run.iter().map(|&i| camera.depth(points[i])).sum::<f64>() / run.len() as f64;
            let points = outline.iter().map(|&p| camera.project(p)).collect();
            shown.push((depth, Item::Polygon { points, fill: *color }));
        }
    }
    shown.sort_by(|a, b| b.0.total_cmp(&a.0));
    items.extend(shown.into_iter().map(|(_, item)| item));
    items
}

// The stretches of consecutive visible segments (indices modulo `n`); on a closed band, they start after a hidden
// segment (if any), so a stretch never breaks at index 0.
fn visible_runs(visible: &[bool], closed: bool, n: usize) -> Vec<Vec<usize>> {
    let start = if closed { visible.iter().position(|&v| !v).map_or(0, |i| i + 1) } else { 0 };
    let order = (0..visible.len()).map(|k| (start + k) % n).chunk_by(|&i| visible[i]);
    order.into_iter().filter(|(shown, _)| *shown).map(|(_, run)| run.collect()).collect()
}

// Loops as two-sided bands: the positive side in the loop's color, the negative side lighter (as in the GUI).
fn loop_structure(solution: &Solution, params: &FigureParams, style: &FigureStyle) -> Option<Vec<Item>> {
    if solution.loops.is_empty() {
        return None;
    }
    let mesh = &*solution.mesh_ref;
    // Half the band width.
    let half = 0.5 * params.loop_width * mesh.diagonal();
    let mut lines = vec![];
    for (loop_id, lewp) in &solution.loops {
        let positive = style.dual[lewp.direction as usize];
        let negative = positive.map(|c| c + (1. - c) * style.light_mix);
        // Resampled at about the band width, so it bends smoothly.
        let frames = solution.loop_band(loop_id, half);
        let points = frames.iter().map(|f| f.position).collect::<Vec<_>>();
        for (side, color) in [(-1., positive), (1., negative)] {
            lines.push(SurfaceMark { points: points.clone(), offsets: frames.iter().map(|f| f.negative * (side * half)).collect(), closed: true, color });
        }
    }
    Some(surface(mesh, params, |_| style.dark, &lines))
}

// The layout's refined mesh colored by patch, with the paths as bands.
fn segmentation(solution: &Solution, params: &FigureParams, style: &FigureStyle) -> Option<Vec<Item>> {
    let (layout, polycube) = (solution.layout.as_ref()?, solution.polycube.as_ref()?);
    // (Drawn on the layout's surface as an ordinary mesh, with the same keys.)
    let mesh = &layout.granulated_mesh.to_mesh();
    let structure = &polycube.structure;
    let mut colors = HashMap::default();
    for (&patch_id, patch) in &layout.face_to_patch {
        let (direction, _) = to_principal_direction(structure.normal(patch_id));
        for &face in &patch.faces {
            colors.insert(face, style.primal[direction as usize]);
        }
    }
    let half = 0.5 * params.path_width * mesh.diagonal();
    let mut lines = vec![];
    for band in solution.path_bands(half) {
        lines.push(SurfaceMark { points: band.frames.iter().map(|f| f.position - f.negative * half).collect(), offsets: band.frames.iter().map(|f| f.negative * (2. * half)).collect(), closed: false, color: style.line });
        // Round ends where paths meet.
        for end in [band.frames.first(), band.frames.last()].into_iter().flatten() {
            let points = disk(end.position, end.normal, half, 16);
            lines.push(SurfaceMark { offsets: points.iter().map(|p| end.position - p).collect(), points, closed: true, color: style.line });
        }
    }
    Some(surface(mesh, params, |face| colors.get(&face).copied().unwrap_or(style.surface), &lines))
}

// Parallel projection; faces are cut into the cells of the lattice of all face planes and sides, and drawn back to
// front, each with its face's boundary sides.
fn polycube(solution: &Solution, params: &FigureParams, style: &FigureStyle) -> Option<Vec<Item>> {
    let structure = &solution.polycube.as_ref()?.structure;
    let camera = Camera::new(params, None);

    // The front faces: normal axis, plane coordinate, extent on the two other axes (in cyclic order), and color.
    let mut faces = vec![];
    let mut extent = 0f64;
    for face in structure.face_ids() {
        let corners = structure.vertices(face).map(|v| structure.position(v)).collect::<Vec<_>>();
        let normal = structure.normal(face);
        let centroid = corners.iter().sum::<Vector3D>() / corners.len().max(1) as f64;
        if corners.is_empty() || !camera.faces(centroid, normal) {
            continue;
        }
        let axis = (0..3).max_by(|&a, &b| normal[a].abs().total_cmp(&normal[b].abs()))?;
        let side = |k: usize| corners.iter().fold([f64::INFINITY, f64::NEG_INFINITY], |[lo, hi], p| [lo.min(p[k]), hi.max(p[k])]);
        extent = extent.max((0..3).map(|k| side(k)[1] - side(k)[0]).fold(0., f64::max));
        // Flat colors, as in the GUI.
        let (direction, _) = to_principal_direction(normal);
        faces.push((axis, centroid[axis], tangents(axis).map(side), style.primal[direction as usize]));
    }
    if faces.is_empty() {
        return None;
    }

    // The distinct coordinates per axis of the faces' planes and sides (equal within `eps`).
    let eps = 1e-9 * extent.max(1e-12);
    let mut levels: [Vec<f64>; 3] = Default::default();
    for &(axis, plane, sides, _) in &faces {
        let [ia, ib] = tangents(axis);
        levels[axis].push(plane);
        levels[ia].extend(sides[0]);
        levels[ib].extend(sides[1]);
    }
    for values in &mut levels {
        values.sort_by(f64::total_cmp);
        values.dedup_by(|a, b| (*a - *b).abs() <= eps);
    }
    // The index of the level at or just below `x` on axis `k`.
    let index = |k: usize, x: f64| levels[k].partition_point(|&l| l <= x + eps).saturating_sub(1);

    // The cells, keyed by their doubled lattice coordinates projected on the view (larger is farther).
    let sign = [0, 1, 2].map(|k| if camera.forward[k].abs() < 1e-9 { 0. } else { camera.forward[k].signum() });
    let mut cells = vec![];
    for &(axis, plane, sides, fill) in &faces {
        let [ia, ib] = tangents(axis);
        let [[i0, i1], [j0, j1]] = [(ia, sides[0]), (ib, sides[1])].map(|(k, side)| side.map(|x| index(k, x)));
        for i in i0..i1 {
            for j in j0..j1 {
                let mut d = [0.; 3];
                d[axis] = 2. * index(axis, plane) as f64;
                d[ia] = 2. * i as f64 + 1.;
                d[ib] = 2. * j as f64 + 1.;
                let key: f64 = (0..3).map(|k| sign[k] * d[k]).sum();
                cells.push((key, axis, plane, sides, fill, [levels[ia][i], levels[ia][i + 1]], [levels[ib][j], levels[ib][j + 1]]));
            }
        }
    }
    // Farthest first.
    cells.sort_by(|x, y| y.0.total_cmp(&x.0));

    let mut items = vec![];
    for (_, axis, plane, sides, fill, [a0, a1], [b0, b1]) in cells {
        let [ia, ib] = tangents(axis);
        let point = |a: f64, b: f64| {
            let mut p = Vector3D::zeros();
            p[axis] = plane;
            p[ia] = a;
            p[ib] = b;
            camera.project(p)
        };
        items.push(Item::Polygon { points: vec![point(a0, b0), point(a1, b0), point(a1, b1), point(a0, b1)], fill });
        // Sides on the face boundary.
        let on = |x: f64, y: f64| (x - y).abs() <= eps;
        let boundary = [(on(a0, sides[0][0]), (a0, b0, a0, b1)), (on(a1, sides[0][1]), (a1, b0, a1, b1)), (on(b0, sides[1][0]), (a0, b0, a1, b0)), (on(b1, sides[1][1]), (a0, b1, a1, b1))];
        for (_, (pa, pb, qa, qb)) in boundary.into_iter().filter(|(side, _)| *side) {
            items.push(Item::Line { from: point(pa, pb), to: point(qa, qb), color: style.line });
        }
    }
    Some(items)
}

// The two axes other than `axis`, in cyclic order.
const fn tangents(axis: usize) -> [usize; 2] {
    [(axis + 1) % 3, (axis + 2) % 3]
}

fn hex(color: Rgb) -> String {
    let [r, g, b] = color.map(|c| (c.clamp(0., 1.) * 255.).round() as u8);
    format!("#{r:02x}{g:02x}{b:02x}")
}

fn escape(text: &str) -> String {
    text.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;").replace('"', "&quot;")
}

// Fits the items centered in a square of `size`, with the label below.
fn to_svg(items: Vec<Item>, size: f64, label: Option<&str>) -> String {
    let (min, max) = bounds_2d(items.iter().flat_map(|item| match item {
        Item::Polygon { points, .. } => points.iter().collect::<Vec<_>>(),
        Item::Line { from, to, .. } => vec![from, to],
    }));
    let span = (max[0] - min[0]).max(max[1] - min[1]).max(1e-12);
    let scale = size * (1. - 2. * MARGIN) / span;
    let center = [(min[0] + max[0]) / 2., (min[1] + max[1]) / 2.];
    // SVG y points down.
    let page = |p: &[f64; 2]| (size / 2. + (p[0] - center[0]) * scale, size / 2. - (p[1] - center[1]) * scale);

    let font = FONT_SIZE * size;
    let height = if label.is_some() { size + 2. * font } else { size };
    let mut svg = String::new();
    let _ = writeln!(svg, r#"<svg xmlns="http://www.w3.org/2000/svg" width="{size:.1}" height="{height:.1}" viewBox="0 0 {size:.1} {height:.1}">"#);
    for item in &items {
        match item {
            Item::Polygon { points, fill } => {
                let color = hex(*fill);
                let _ = write!(svg, r#"<path d=""#);
                for (i, p) in points.iter().enumerate() {
                    let (x, y) = page(p);
                    let _ = write!(svg, "{}{x:.2} {y:.2}", if i == 0 { 'M' } else { 'L' });
                }
                let _ = writeln!(svg, r#"Z" fill="{color}" stroke="{color}" stroke-width="{SEAM}" stroke-linejoin="round"/>"#);
            }
            Item::Line { from, to, color } => {
                let ((x0, y0), (x1, y1)) = (page(from), page(to));
                let _ = writeln!(svg, r#"<path d="M{x0:.2} {y0:.2}L{x1:.2} {y1:.2}" fill="none" stroke="{}" stroke-width="{:.2}" stroke-linecap="round"/>"#, hex(*color), POLYCUBE_EDGE_WIDTH * size);
            }
        }
    }
    if let Some(label) = label {
        let _ = writeln!(svg, r#"<text x="{:.2}" y="{:.2}" font-family="Helvetica, Arial, sans-serif" font-size="{font:.2}" fill="{}" text-anchor="middle">{}</text>"#, size / 2., size + 1.4 * font, hex([0.2, 0.2, 0.2]), escape(label));
    }
    svg.push_str("</svg>\n");
    svg
}
