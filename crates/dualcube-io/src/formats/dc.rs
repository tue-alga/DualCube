//! The native format: a solution (see `SolutionPersistence`) as `MessagePack`, compressed with zstd, after a magic
//! header and with a format name and version inside.

use crate::formats::dc2;
use crate::formats::legacy::{LegacyLoop, Slot, curve_loops};
use crate::formats::{Export, Import};
use anyhow::{Context, bail};
use dualcube::prelude::*;
use serde::de::{DeserializeOwned, IgnoredAny};
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::sync::Arc;

pub struct Dc;

const DC_MAGIC: &[u8; 4] = b"DC01";
const DC_FORMAT: &str = "dualcube.dc";
// The versions read: 6 (loops as curve points, the layout by segments of the loop structure); 4 and 5 (loops as
// half-edges with offsets or surface arcs; the layout of version 5 is kept, that of version 4, keyed by polycube
// elements, is dropped, so the loops are embedded again); 1 and 2, files of DualCube version 2 with slotmap keys (only
// their loops, see `dc2`). Version 3 is not read.
const DC_VERSION: u32 = 6;

#[derive(Serialize, Deserialize)]
struct DcFile<S> {
    format: String,
    version: u32,
    solution: S,
}

// The loops of a version 4 or 5 file, in their older form.
#[derive(Deserialize)]
struct LoopsOld {
    mesh_ref: Arc<Mesh<INPUT>>,
    loops: Vec<Slot<LegacyLoop>>,
}

// The layout of a version 5 file (its segments are counted from the first crossing of a loop, its first point).
#[derive(Deserialize)]
struct Layout5 {
    #[serde(default)]
    layout: Option<StoredLayout>,
}

impl Export for Dc {
    fn export(solution: &Solution, path: &Path) -> anyhow::Result<()> {
        let path_save = path.with_extension("dc");
        let dc_file = DcFile { format: DC_FORMAT.to_owned(), version: DC_VERSION, solution: solution.to_persistence() };
        let mut serialized = Vec::new();
        dc_file.serialize(&mut rmp_serde::Serializer::new(&mut serialized).with_struct_map()).context("serializing Dc file with rmp-serde")?;
        let mut bytes = DC_MAGIC.to_vec();
        bytes.extend(zstd::stream::encode_all(serialized.as_slice(), 3).context("compressing Dc file with zstd")?);

        // Write to a temporary file and rename, so a failed write never destroys an existing save.
        let path_tmp = path_save.with_extension("dc.tmp");
        std::fs::write(&path_tmp, &bytes).with_context(|| format!("writing {}", path_tmp.display()))?;
        std::fs::rename(&path_tmp, &path_save).with_context(|| format!("moving {} to {}", path_tmp.display(), path_save.display()))?;
        info!("dc: wrote {} ({} bytes)", path_save.display(), bytes.len());
        Ok(())
    }
}

impl Import for Dc {
    fn import(path: &Path) -> anyhow::Result<Solution> {
        let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
        let Some(compressed) = bytes.strip_prefix(DC_MAGIC) else {
            bail!("not a Dc file: missing DC01 header");
        };
        let decompressed = zstd::decode_all(compressed).with_context(|| format!("decompressing {}", path.display()))?;
        let probe: DcFile<IgnoredAny> = rmp_serde::from_slice(&decompressed).with_context(|| format!("reading Dc version from {}", path.display()))?;
        if probe.format != DC_FORMAT {
            bail!("unsupported Dc format: {}", probe.format);
        }
        match probe.version {
            DC_VERSION => Ok(Solution::from_persistence(solution_of(&decompressed, path)?)),
            4 | 5 => {
                let LoopsOld { mesh_ref, loops } = solution_of(&decompressed, path)?;
                let loops = curve_loops(&mesh_ref, loops)?;
                let layout = if probe.version == 5 { solution_of::<Layout5>(&decompressed, path)?.layout } else { None };
                Ok(Solution::from_persistence(SolutionPersistence { mesh_ref, loops, layout }))
            }
            // (Versions 1 and 2 of DualCube version 2, with slotmap keys; see `dc2`.)
            1 | 2 => match dc2::read(&decompressed) {
                Ok(solution) => {
                    info!("dc: {} is a DualCube version 2 file; its loops are read, the rest is built again", path.display());
                    Ok(Solution::from_persistence(solution))
                }
                Err(err) => Err(err.context(format!("reading {} (version {})", path.display(), probe.version))),
            },
            version => bail!("unsupported Dc version {version} (this version reads versions 4 to {DC_VERSION}, and versions 1 and 2 of DualCube version 2; make older files again)"),
        }
    }
}

// The solution of a file, as `S`.
fn solution_of<S: DeserializeOwned>(decompressed: &[u8], path: &Path) -> anyhow::Result<S> {
    Ok(rmp_serde::from_slice::<DcFile<S>>(decompressed).with_context(|| format!("deserializing {}", path.display()))?.solution)
}
