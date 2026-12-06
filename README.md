# DualCube: Robust Polycube Maps

**DualCube** is a research-oriented implementation of robust algorithms for polycube map construction.[^1][^2]

It provides:
- robust polycube segmentations on triangle meshes with arbitrary genus,
- an interactive GUI for visualization and manual interaction,
- a CLI for batch processing.

[^1]: SNOEP M., SPECKMANN B., VERBEEK K.: Polycubes via dual loops. In _Proceedings of the 2025 SIAM International Meshing Roundtable (IMR)_ (2025). [doi:10.1137/1.9781611978575.7](https://doi.org/10.1137/1.9781611978575.7)
[^2]: SNOEP M., SPECKMANN B., VERBEEK K.: Robust construction of polycube segmentations via dual loops. In _Proceedings of the 2025 Symposium on Geometry Processing (SGP)_ (2025). [doi:10.1111/cgf.70195](https://doi.org/10.1111/cgf.70195)

## Getting Started

### Prerequisites

DualCube requires the Rust programming language and the Cargo package manager. The recommended installation method is [rustup](https://rustup.rs/). To download or update the repository, you will also want [git](https://git-scm.com/install/).

#### Meshes with handles (optional)

Meshes of genus >= 1 need [TetGen](https://github.com/TetGen/TetGen) and, for genus >= 2,
[DiskScissors](https://github.com/SteffenHinderink/DiskScissors). Install both and set `TETGEN_EXECUTABLE` and
`DISKSCISSORS_EXECUTABLE` to their binaries (on Windows, a path that does not end in `.exe` runs inside WSL).

#### Tests

The tests use models of the [tue-alga/meshes](https://github.com/tue-alga/meshes) dataset: clone it next to this
repository (`../meshes`), or set `MESHES_DIR` to its `dataset` folder.

### Clone the project

To clone the development repository:
```
git clone https://www.github.com/maximsnoep/DualCube
cd DualCube
```

To clone the official stable repository:
```
git clone https://www.github.com/tue-alga/DualCube
cd DualCube
```

### Update to the latest version

```
git pull
```

### How to run

```
cargo run -p gui --release
```

## Status

DualCube is an active research codebase intended for experimentation, visualization, and batch testing. Interfaces, workflows, and file formats may continue to evolve.

## License

DualCube is licensed under the [MIT License](LICENSE).
