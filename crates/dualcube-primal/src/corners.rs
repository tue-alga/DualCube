//! The score of a layout, as used by its mutations.

use crate::layout::Layout;

/// The quality of a layout (higher is better; `None` if it cannot be computed).
pub type LayoutScore<'a> = &'a (dyn Fn(&Layout) -> Option<f64> + Sync);
