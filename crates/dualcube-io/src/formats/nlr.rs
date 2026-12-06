//! The polycube with its quad mesh as the block-structured grid input files of Nlr (Royal Netherlands Aerospace
//! Centre): `.topol`, `.geom`, `.cdim` and `.bcdat`, inside a far-field box, plus the loops per axis as `.seg` files.

use crate::formats::Export;
use dualcube::prelude::*;
use std::io::Write;
use std::path::Path;

pub struct Nlr;

// The density of the quad mesh: quads per unit of the polycube.
const QUAD_DENSITY: QuadDensity = QuadDensity::Fixed(5);
const SIGNATURE: &str = " -- automatically generated via DualCube (Maxim Snoep)";
// Length of the shortest polycube edge (in lattice units).
const MIN_DIM: usize = 5;
// The far-field box scale relative to the polycube: the box is a cube of side 2 * FAR_FIELD * (largest polycube
// dimension).
const FAR_FIELD: f64 = MIN_DIM as f64 * 10.;

// The far-field box: its vertices are 70001 to 70008 (1-4 at the low x, 5-8 above them), edge 80ij joins vertices
// 7000i and 7000j, and its faces are (face, edge, edge, edge, edge).
const BOX_EDGES: [(usize, usize); 12] = [(1, 2), (2, 3), (3, 4), (4, 1), (5, 6), (6, 7), (7, 8), (8, 5), (1, 5), (2, 6), (3, 7), (4, 8)];
const BOX_FACES: [[usize; 5]; 6] = [[91234, 80102, 80304, 80203, 80401], [97658, 80506, 80708, 80805, 80607], [91485, 80105, 80408, 80401, 80805], [97326, 80206, 80307, 80607, 80203], [91562, 80102, 80506, 80105, 80206], [97843, 80304, 80708, 80307, 80408]];
// The box edge along each axis (i, j, k).
const BOX_AXES: [(Direction, char, usize); 3] = [(Direction::X, 'I', 80105), (Direction::Y, 'J', 80401), (Direction::Z, 'K', 80102)];

impl Export for Nlr {
    /// The quad mesh is built here (see `Solution::build_quad`); fails without a layout and polycube.
    fn export(solution: &Solution, path: &Path) -> anyhow::Result<()> {
        let (Ok(dual), Some(layout), Some(polycube)) = (&solution.dual, &solution.layout, &solution.polycube) else {
            anyhow::bail!("{}: the solution has no dual, layout or polycube", path.display());
        };
        let quad = solution.build_quad(QUAD_DENSITY).map_err(|err| anyhow::anyhow!("{}: quad mesh: {err:?}", path.display()))?;
        let grid = Grid::new(solution, dual, layout, polycube, &quad);
        grid.write_topol(&path.with_extension("topol"))?;
        grid.write_geom(&path.with_extension("geom"))?;
        grid.write_cdim(&path.with_extension("cdim"))?;
        grid.write_bcdat(&path.with_extension("bcdat"))?;
        grid.write_seg(path)
    }
}

// The polycube elements numbered as in the files: vertices from 10001, edges (one per twin pair) from 20001, faces
// from 30001.
struct Grid<'a> {
    solution: &'a Solution,
    dual: &'a Dual,
    layout: &'a Layout,
    polycube: &'a Polycube,
    structure: &'a Mesh<POLYCUBE>,
    quad: &'a Quad,
    vert_ids: HashMap<VertKey<POLYCUBE>, usize>,
    edge_ids: HashMap<EdgeKey<POLYCUBE>, usize>,
    face_ids: HashMap<FaceKey<POLYCUBE>, usize>,
}

impl<'a> Grid<'a> {
    fn new(solution: &'a Solution, dual: &'a Dual, layout: &'a Layout, polycube: &'a Polycube, quad: &'a Quad) -> Self {
        let structure = &polycube.structure;
        assert!(structure.verts.len() < 10000 && structure.edges.len() < 10000 && structure.faces.len() < 10000);
        let vert_ids = structure.vert_ids().into_iter().enumerate().map(|(i, id)| (id, 10001 + i)).collect();
        let edge_ids = structure.edge_ids().into_iter().filter(|&edge_id| edge_id < structure.twin(edge_id)).enumerate().map(|(i, id)| (id, 20001 + i)).collect();
        let face_ids = structure.face_ids().into_iter().enumerate().map(|(i, id)| (id, 30001 + i)).collect();
        Self { solution, dual, layout, polycube, structure, quad, vert_ids, edge_ids, face_ids }
    }

    // The number of an edge, or of its twin.
    fn edge_id(&self, edge: EdgeKey<POLYCUBE>) -> usize {
        self.edge_ids.get(&edge).copied().unwrap_or_else(|| self.edge_ids[&self.structure.twin(edge)])
    }

    fn write_topol(&self, path: &Path) -> anyhow::Result<()> {
        let structure = self.structure;
        info!("nlr: writing the topol file {}", path.display());
        let mut topol = std::fs::File::create(path)?;
        write!(topol, "'topol file <> {SIGNATURE}'\n'2nd line'\n'3rd line'\n'4th line'\n'5th line'")?;
        write!(topol, "\n NUMBER OF BLOCKS:\n       0\n NUMBER OF COMPOUND BLOCKS:\n       0")?;
        write!(topol, "\n NUMBER OF ELEMENTARY FACES:\n       {}\n        FACE       EDGE1       EDGE2       EDGE3       EDGE4       IDENT\n", structure.face_ids().len() + 6)?;
        let faces = structure.face_ids().into_iter().map(|face_id| {
            let edges = structure.edges(face_id).collect_vec();
            let [e1, e2, e3, e4] = [0, 2, 1, 3].map(|k| self.edge_id(edges[k]));
            format!("       {}       {e1}       {e2}       {e3}       {e4}       'FACE'", self.face_ids[&face_id])
        });
        write!(topol, "{}", faces.collect_vec().join("\n"))?;
        for [face, e1, e2, e3, e4] in BOX_FACES {
            write!(topol, "\n       {face}       {e1}       {e2}       {e3}       {e4}       'FACE'")?;
        }
        write!(topol, "\n NUMBER OF COMPOUND FACES:\n       0\n")?;
        write!(topol, " NUMBER OF ELEMENTARY EDGES:\n       {}\n        EDGE       VERT1       VERT2       IDENT\n", (structure.edge_ids().len() / 2) + 12)?;
        let edges = structure.edge_ids().into_iter().filter_map(|edge_id| {
            let id = self.edge_ids.get(&edge_id)?;
            let [v1, v2] = structure.vertices(edge_id).collect_array::<2>().unwrap().map(|v| self.vert_ids[&v]);
            Some(format!("       {id}       {v1}       {v2}       'EDGE'"))
        });
        write!(topol, "{}", edges.collect_vec().join("\n"))?;
        for (i, j) in BOX_EDGES {
            write!(topol, "\n       {}       {}       {}       'EDGE'", 80000 + 100 * i + j, 70000 + i, 70000 + j)?;
        }
        write!(topol, "\n NUMBER OF COMPOUND EDGES:\n       0")?;
        Ok(())
    }

    // The corners of the far-field box, around the input mesh, in the order of its vertex numbers.
    fn box_corners(&self) -> Vec<Vector3D> {
        let mesh = &self.dual.mesh_ref;
        let f = FAR_FIELD * mesh.max_dim();
        let v1 = mesh.center() - Vector3D::new(f, f, f);
        let mut corners = vec![];
        for start in [v1, v1 + 2. * Vector3D::new(f, 0., 0.)] {
            let a = start + 2. * Vector3D::new(0., 0., f);
            let b = a + 2. * Vector3D::new(0., f, 0.);
            corners.extend([start, a, b, b - 2. * Vector3D::new(0., 0., f)]);
        }
        corners
    }

    fn write_geom(&self, path: &Path) -> anyhow::Result<()> {
        let (structure, layout, quad) = (self.structure, self.layout, self.quad);
        info!("nlr: writing the geom file {}", path.display());
        let mut geom = std::fs::File::create(path)?;
        write!(geom, "'geom file <> {SIGNATURE}'")?;
        write!(geom, "\n NUMBER OF VERTICES:\n       {}\n        VERT       X Y Z                     IDENT\n", structure.nr_verts() + 8)?;
        let verts = structure.vert_ids().into_iter().map(|vert_id| {
            let edge_id = structure.edges(vert_id).next().unwrap();
            let position = layout.granulated_mesh.position(layout.edge_to_path[&edge_id][0]);
            format!("       {}       {}       'VERTEX'", self.vert_ids[&vert_id], xyz(position, "  "))
        });
        write!(geom, "{}", verts.collect_vec().join("\n"))?;
        for (i, corner) in self.box_corners().into_iter().enumerate() {
            write!(geom, "\n       {}       {}       'VERTEX'", 70001 + i, xyz(corner, "  "))?;
        }
        write!(geom, "\n NUMBER OF EDGES:\n       {}\n        EDGE       CONTROL POINTS\n", structure.nr_edges() / 2)?;
        let edges = structure.edge_ids().into_iter().filter_map(|edge_id| {
            let id = self.edge_ids.get(&edge_id)?;
            let verts = &quad.edge_to_verts[&edge_id];
            let points = verts.iter().map(|&v| format!("\n  {}", xyz(quad.quad_mesh.position(v), "  ")));
            Some(format!("       {id}       {}{}", verts.len(), points.collect::<String>()))
        });
        write!(geom, "{}", edges.collect_vec().join("\n"))?;
        write!(geom, "\n NUMBER OF FACES:\n       {}", structure.nr_faces())?;
        write!(geom, "\n FACE        X  Y\n")?;
        let faces = structure.face_ids().into_iter().map(|face_id| {
            let verts = &quad.face_to_verts[&face_id];
            let (width, height) = (verts.len(), verts[0].len());
            let mut text = format!("       {}       {width}  {height}", self.face_ids[&face_id]);
            for j in 0..height {
                for column in verts {
                    text += &format!("\n  {}", xyz(quad.quad_mesh.position(column[j]), "  "));
                }
            }
            text
        });
        write!(geom, "{}", faces.collect_vec().join("\n"))?;
        Ok(())
    }

    // Per loop, a polycube edge it crosses.
    fn edge_per_loop(&self) -> Vec<EdgeKey<POLYCUBE>> {
        let (dual, polycube) = (self.dual, self.polycube);
        self.solution
            .loops
            .keys()
            .map(|loop_id| {
                let segment = dual.loop_structure.edge_ids().into_iter().find(|&segment| dual.segment_to_loop(segment) == loop_id).unwrap();
                let [v1, v2] = dual.loop_structure.faces(segment).collect_array::<2>().unwrap().map(|region| *polycube.region_to_vertex.get_by_left(&region).unwrap());
                polycube.structure.edge_between_verts(v1, v2).unwrap().0
            })
            .collect()
    }

    // Per loop, the length of one polycube edge it crosses, and the lattice coordinates of a reference vertex.
    fn write_cdim(&self, path: &Path) -> anyhow::Result<()> {
        let structure = self.structure;
        let cartesian_scale = structure.max_dim();
        info!("nlr: writing the cdim file {}", path.display());
        let mut cdim = std::fs::File::create(path)?;
        write!(cdim, "'cdim file <> {SIGNATURE}'")?;
        let edge_per_loop = self.edge_per_loop();
        write!(cdim, "\n NUMBER OF USER SPECIFIED EDGE DIMENSIONS:\n       {}\n        EDGE       DIM\n", edge_per_loop.len() + 3)?;
        let dims = edge_per_loop.iter().map(|&e| format!("       {}       {}", self.edge_id(e), structure.size(e) as usize * MIN_DIM));
        write!(cdim, "{}", dims.collect_vec().join("\n"))?;
        for (_, _, box_edge) in BOX_AXES {
            write!(cdim, "\n       {box_edge}       {}", cartesian_scale * FAR_FIELD * 2.)?;
        }
        write!(cdim, "\n GRID LEVEL OF BASIC GRID AND COMPUTATIONAL GRID:\n       1 1")?;
        write!(cdim, "\n NUMBER OF BLOCKS WITH LOCAL GRID REFINEMENT:\n       0")?;
        for (direction, axis, box_edge) in BOX_AXES {
            let edges = edge_per_loop.iter().filter(|&&e| to_principal_direction(structure.vector(e)).0 == direction).map(|&e| format!("  {}", self.edge_id(e))).collect_vec();
            write!(cdim, "\n NUMBER OF EDGES IN {axis}-DIRECTION IN CARTESIAN SPACE:\n       {}\n  EDGES:\n  ", edges.len() + 1)?;
            write!(cdim, "{}  {box_edge}", edges.join("  "))?;
        }
        // The reference vertex (the one with the smallest x) and the box.
        write!(cdim, "\n NUMBER OF VERTICES WITH CARTESIAN COORDINATES:\n       2\n        VERT i j k\n")?;
        let reference = structure.vert_ids().into_iter().min_by_key(|&vert| OrderedFloat(structure.position(vert).x)).unwrap();
        let center_to_reference = structure.position(reference) - structure.center();
        let [x, y, z] = [center_to_reference.x, center_to_reference.y, center_to_reference.z].map(|c| c as i32);
        let w = (cartesian_scale * FAR_FIELD) as i32;
        write!(cdim, "       {} {x} {y} {z}\n       70001 -{w} -{w} -{w}\nSYMMETRY\n       0\nORIENTATION\n       0", self.vert_ids[&reference])?;
        Ok(())
    }

    // The polycube faces as solid walls.
    fn write_bcdat(&self, path: &Path) -> anyhow::Result<()> {
        let structure = self.structure;
        info!("nlr: writing the bcdat file {}", path.display());
        let mut bcdat = std::fs::File::create(path)?;
        write!(bcdat, "'cdim file <> {SIGNATURE}'\n\n        15  'NaS solid wall'        {}\n", structure.faces.len())?;
        let walls = structure.face_ids().into_iter().map(|face_id| format!("  {}", self.face_ids[&face_id]));
        write!(bcdat, "{}", walls.collect_vec().join("  "))?;
        Ok(())
    }

    // The loops of each axis as closed polylines, in `<path>.xloops.seg` and so on.
    fn write_seg(&self, path: &Path) -> anyhow::Result<()> {
        let solution = self.solution;
        for (extension, direction) in [("xloops.seg", Direction::X), ("yloops.seg", Direction::Y), ("zloops.seg", Direction::Z)] {
            let mut seg = std::fs::File::create(path.with_extension(extension))?;
            for loop_id in solution.loops.keys().filter(|&id| solution.loops[id].direction == direction) {
                let mut positions = solution.loop_positions(loop_id);
                positions.push(positions[0]);
                let lines = positions.iter().map(|&p| format!("    {}    ", xyz(p, "    "))).collect_vec();
                write!(seg, "    1\n    {}\n    1D SEGMENT\n{}\n", positions.len(), lines.join("\n"))?;
            }
        }
        Ok(())
    }
}

fn xyz(p: Vector3D, separator: &str) -> String {
    [p.x, p.y, p.z].map(float).join(separator)
}

// Shortest round-trip text: decimal with a fraction (e.g., "1.0"), or scientific below 1e-5 and from 1e16 (as `ryu`).
fn float(x: f64) -> String {
    if x != 0. && x.is_finite() && !(1e-5..1e16).contains(&x.abs()) {
        format!("{x:e}")
    } else {
        let mut text = format!("{x}");
        if !text.contains(['.', 'i', 'N']) {
            text.push_str(".0");
        }
        text
    }
}
