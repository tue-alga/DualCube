//! The scenes: the render of the model (with the layers of the skeleton),
//! of the polycube, and of the polycube map.

pub mod input_mesh;
pub mod polycube;
pub mod polycube_map;
pub mod skeleton;

use std::sync::{Arc, Mutex, Weak};

/// What was built from the value behind an `Arc` (e.g., the layers of a mesh), kept for the last such value: built
/// again only for another one, so not on every refresh (e.g., during an optimization), and shared by the renders.
pub(crate) struct ArcCache<K, V>(Mutex<Option<(Weak<K>, V)>>);

impl<K, V: Clone> ArcCache<K, V> {
    pub(crate) const fn new() -> Self {
        Self(Mutex::new(None))
    }

    /// What `build` makes of `key`, from the cache if it was built for this very `key`.
    pub(crate) fn get(&self, key: &Arc<K>, build: impl FnOnce(&K) -> V) -> V {
        // (The weak reference keeps the allocation of its value, so another value is never mistaken for it.)
        if let Ok(cached) = self.0.lock()
            && let Some((cached, value)) = &*cached
            && Weak::ptr_eq(cached, &Arc::downgrade(key))
        {
            return value.clone();
        }
        let value = build(key);
        if let Ok(mut cached) = self.0.lock() {
            *cached = Some((Arc::downgrade(key), value.clone()));
        }
        value
    }
}
