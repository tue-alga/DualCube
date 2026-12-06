//! The tests of the workspace (in `tests/`), and the test meshes of all tests. Tests that need internals of a crate use
//! items it marks `#[doc(hidden)] pub`, or stay with their crate: the unit tests of `skeleton`, `skeleton-numerics`,
//! `dualcube-dual` and the GUI, the integration tests of `skeleton` (`crates/skeleton/tests`), and the tests of the
//! geomancy crates. Tests find the test meshes with [`mesh`]: the smallest ones are written by this crate, the others
//! are models of the dataset <https://github.com/tue-alga/meshes> (a clone next to this repository, or at
//! `MESHES_DIR`).

use std::path::PathBuf;
use std::sync::OnceLock;

/// The meshes small enough to keep in the code, by file name.
const SMALL: [(&str, &str); 2] = [
    ("tetrahedron.obj", "v 0 0 0\nv 1 0 0\nv 0 0 1\nv 0 1 0\nf 1 2 3\nf 1 4 2\nf 1 3 4\nf 2 4 3\n"),
    (
        "hexahedron.obj",
        "v 0 0 0\nv 1 0 0\nv 1 0 1\nv 0 0 1\nv 0 1 0\nv 1 1 0\nv 1 1 1\nv 0 1 1\n\
         f 1 2 3 4\nf 8 7 6 5\nf 1 5 6 2\nf 2 6 7 3\nf 3 7 8 4\nf 4 8 5 1\n",
    ),
];

/// The folder of the dataset: `MESHES_DIR`, or else `meshes/dataset` next to this repository.
///
/// # Panics
/// If the folder does not exist.
#[must_use]
pub fn dataset() -> PathBuf {
    let dir = std::env::var_os("MESHES_DIR").map_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../meshes/dataset"), PathBuf::from);
    assert!(
        dir.is_dir(),
        "the test meshes are not at {}: clone https://github.com/tue-alga/meshes next to this \
         repository, or set MESHES_DIR to its `dataset` folder",
        dir.display()
    );
    dir
}

/// The path of a test mesh: `tetrahedron.obj` or `hexahedron.obj` (see `SMALL`), or a model of
/// the dataset by file name, in any of its categories (e.g. `mesh("bunny_quadwild.obj")`).
///
/// # Panics
/// If the dataset (see [`dataset`]) does not have the model.
#[must_use]
pub fn mesh(name: &str) -> PathBuf {
    if SMALL.iter().any(|&(small, _)| small == name) {
        return small_meshes().join(name);
    }
    let dataset = dataset();
    let mut categories: Vec<PathBuf> = std::fs::read_dir(&dataset).expect("the dataset folder").flatten().map(|entry| entry.path()).collect();
    categories.sort();
    categories.into_iter().map(|category| category.join(name)).find(|path| path.is_file()).unwrap_or_else(|| panic!("{name} is not in the dataset at {}", dataset.display()))
}

// The folder with the small meshes, written once per test process.
fn small_meshes() -> &'static PathBuf {
    static DIR: OnceLock<PathBuf> = OnceLock::new();
    DIR.get_or_init(|| {
        let dir = std::env::temp_dir().join(format!("dualcube-tests-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("a folder for the small test meshes");
        for (name, text) in SMALL {
            std::fs::write(dir.join(name), text).expect("a small test mesh");
        }
        dir
    })
}
