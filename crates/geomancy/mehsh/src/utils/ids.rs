//! Typed keys (indices tagged with an element type and a mesh tag), and maps over them, stored as
//! plain arrays.
//!
//! Elements are only appended and never moved: a removed element leaves an empty slot that is never
//! reused, so a key always means the same element, and the key of a removed element finds nothing.

use serde::{Deserialize, Serialize};
use std::marker::PhantomData;

// The empty slot of an `AssMap`, and the index of the null key.
const NONE: u32 = u32::MAX;

#[derive(Serialize, Deserialize)]
#[serde(transparent, bound = "")]
pub struct Key<K, M> {
    idx: u32,
    #[serde(skip)]
    _marker: PhantomData<(K, M)>,
}

// (By hand: derived impls would require `K` and `M` to be `Clone`, `Copy`, `Eq`, ... too.)
impl<K, M> Clone for Key<K, M> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<K, M> Copy for Key<K, M> {}

// The null key, which refers to no element.
impl<K, M> Default for Key<K, M> {
    fn default() -> Self {
        Self::new(NONE)
    }
}

impl<K, M> PartialEq for Key<K, M> {
    fn eq(&self, other: &Self) -> bool {
        self.idx == other.idx
    }
}

impl<K, M> Eq for Key<K, M> {}

impl<K, M> std::hash::Hash for Key<K, M> {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.idx.hash(state);
    }
}

impl<K, M> PartialOrd for Key<K, M> {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl<K, M> Ord for Key<K, M> {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.idx.cmp(&other.idx)
    }
}

impl<K, M> std::fmt::Debug for Key<K, M> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Idx({})", self.idx)
    }
}

// For messages, e.g., "#12".
impl<K, M> std::fmt::Display for Key<K, M> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "#{}", self.idx)
    }
}

impl<K, M> Key<K, M> {
    /// The key with index `raw` (e.g., the index of a key of another mesh tag, see [`Key::raw`]).
    #[must_use]
    pub const fn new(raw: u32) -> Self {
        Self { idx: raw, _marker: PhantomData }
    }

    /// The index of the key.
    #[must_use]
    pub const fn raw(self) -> u32 {
        self.idx
    }

    /// The slot of the key in its map (unique among the elements of the map; e.g., for dense
    /// tables).
    #[must_use]
    #[inline]
    pub const fn index(&self) -> usize {
        self.idx as usize
    }
}

// The key of slot `slot`.
fn key_of<K, M>(slot: usize) -> Key<K, M> {
    let idx = u32::try_from(slot).ok().filter(|&idx| idx < NONE).expect("too many elements for 32-bit keys");
    Key::new(idx)
}

/// A dense table from keys to indices (e.g., of the elements of a mesh in a list): by the slots of
/// the keys. Indexing with a key that is not in the list gives `usize::MAX` or panics;
/// [`DenseIndex::get`] does not.
#[derive(Clone, Debug, Default)]
pub struct DenseIndex<K, M> {
    index: Vec<usize>,
    _marker: PhantomData<(K, M)>,
}

impl<K, M> DenseIndex<K, M> {
    /// The index of every key in the list.
    #[must_use]
    pub fn of(keys: &[Key<K, M>]) -> Self {
        let mut index = vec![usize::MAX; keys.iter().map(|k| k.index() + 1).max().unwrap_or(0)];
        for (i, key) in keys.iter().enumerate() {
            index[key.index()] = i;
        }
        Self { index, _marker: PhantomData }
    }

    /// The index of `key`, if it is in the list.
    #[must_use]
    pub fn get(&self, key: &Key<K, M>) -> Option<usize> {
        self.index.get(key.index()).copied().filter(|&i| i != usize::MAX)
    }
}

impl<K, M> std::ops::Index<&Key<K, M>> for DenseIndex<K, M> {
    type Output = usize;

    fn index(&self, key: &Key<K, M>) -> &usize {
        &self.index[key.index()]
    }
}

/// The elements of one kind (with a value each): appended, and removed by emptying their slot.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(bound(serialize = "V: Serialize", deserialize = "V: Deserialize<'de>"))]
pub struct IdxMap<K, M, V> {
    slots: Vec<Option<V>>,
    len: usize,
    #[serde(skip)]
    _marker: PhantomData<(K, M)>,
}

impl<K, M, V> Default for IdxMap<K, M, V> {
    fn default() -> Self {
        Self::with_capacity(0)
    }
}

impl<K, M, V> IdxMap<K, M, V> {
    #[must_use]
    pub fn convert<T>(other: &IdxMap<K, T, V>) -> Self
    where
        V: Clone,
    {
        Self { slots: other.slots.clone(), len: other.len, _marker: PhantomData }
    }

    /// An empty map with room for `capacity` values.
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        Self { slots: Vec::with_capacity(capacity), len: 0, _marker: PhantomData }
    }

    pub fn insert(&mut self, value: V) -> Key<K, M> {
        let key = key_of(self.slots.len());
        self.slots.push(Some(value));
        self.len += 1;
        key
    }

    /// The number of slots: the values and the empty slots that removed values left.
    #[must_use]
    pub fn slots(&self) -> usize {
        self.slots.len()
    }

    /// Removes the element; its slot stays empty (its key is not reused).
    pub fn remove(&mut self, key: Key<K, M>) -> bool {
        let removed = self.slots.get_mut(key.index()).and_then(Option::take).is_some();
        self.len -= usize::from(removed);
        removed
    }

    #[must_use]
    #[inline]
    pub fn get(&self, key: Key<K, M>) -> Option<&V> {
        self.slots.get(key.index())?.as_ref()
    }

    #[must_use]
    #[inline]
    pub fn get_mut(&mut self, key: Key<K, M>) -> Option<&mut V> {
        self.slots.get_mut(key.index())?.as_mut()
    }

    #[must_use]
    #[inline]
    pub fn contains(&self, key: Key<K, M>) -> bool {
        self.get(key).is_some()
    }

    /// The keys, in order.
    pub fn ids(&self) -> impl Iterator<Item = Key<K, M>> + '_ {
        // (Every slot index fits a key: `insert` checks it.)
        self.slots.iter().enumerate().filter(|(_, slot)| slot.is_some()).map(|(i, _)| Key::new(i as u32))
    }

    /// The values, in the order of their keys.
    pub fn vals(&self) -> impl Iterator<Item = &V> + '_ {
        self.slots.iter().flatten()
    }

    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }
}

/// A map from keys to keys (e.g., from half-edges to their next half-edges), as a plain array by
/// the slots of the keys.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(bound = "")]
pub struct AssMap<K1, K2, M> {
    slots: Vec<u32>,
    #[serde(skip)]
    _marker: PhantomData<(K1, K2, M)>,
}

impl<K1, K2, M> Default for AssMap<K1, K2, M> {
    fn default() -> Self {
        Self::with_capacity(0)
    }
}

impl<K1, K2, M> AssMap<K1, K2, M> {
    pub fn convert<T>(other: &AssMap<K1, K2, T>) -> Self {
        Self { slots: other.slots.clone(), _marker: PhantomData }
    }

    /// An empty map with room for keys in `capacity` slots.
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        Self { slots: Vec::with_capacity(capacity), _marker: PhantomData }
    }

    pub fn insert(&mut self, k1: Key<K1, M>, k2: Key<K2, M>) -> Option<Key<K2, M>> {
        let slot = k1.index();
        if slot >= self.slots.len() {
            self.slots.resize(slot + 1, NONE);
        }
        let old = std::mem::replace(&mut self.slots[slot], k2.idx);
        (old != NONE).then_some(Key::new(old))
    }

    #[must_use]
    #[inline]
    pub fn get(&self, key: Key<K1, M>) -> Option<Key<K2, M>> {
        let value = *self.slots.get(key.index())?;
        (value != NONE).then_some(Key::new(value))
    }

    #[must_use]
    #[inline]
    pub fn contains(&self, key: Key<K1, M>) -> bool {
        self.get(key).is_some()
    }

    pub fn remove(&mut self, key: Key<K1, M>) -> Option<Key<K2, M>> {
        let old = std::mem::replace(self.slots.get_mut(key.index())?, NONE);
        (old != NONE).then_some(Key::new(old))
    }
}

/// A bijection between indices (e.g., in an input file) and keys, stored as two plain arrays.
#[derive(Clone, Debug)]
pub struct IdMap<K, M> {
    keys: Vec<Option<Key<K, M>>>,
    ids: Vec<usize>,
}

impl<K, M> Default for IdMap<K, M> {
    fn default() -> Self {
        Self::new()
    }
}

impl<K, M> IdMap<K, M> {
    #[must_use]
    pub const fn new() -> Self {
        Self { keys: Vec::new(), ids: Vec::new() }
    }

    /// An empty map with room for `capacity` indices and keys.
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        Self { keys: Vec::with_capacity(capacity), ids: Vec::with_capacity(capacity) }
    }

    pub fn insert(&mut self, id: usize, key: Key<K, M>) {
        if id >= self.keys.len() {
            self.keys.resize(id + 1, None);
        }
        if key.index() >= self.ids.len() {
            self.ids.resize(key.index() + 1, usize::MAX);
        }
        // A bijection: forget what either side was mapped to before.
        if let Some(old) = self.keys[id].replace(key) {
            self.ids[old.index()] = usize::MAX;
        }
        let old_id = std::mem::replace(&mut self.ids[key.index()], id);
        if old_id != usize::MAX && old_id != id {
            self.keys[old_id] = None;
        }
    }

    #[must_use]
    pub fn key(&self, id: usize) -> Option<&Key<K, M>> {
        self.keys.get(id)?.as_ref()
    }

    #[must_use]
    pub fn id(&self, key: &Key<K, M>) -> Option<&usize> {
        self.ids.get(key.index()).filter(|&&id| id != usize::MAX)
    }
}

/// A map from keys to values, as a plain array by the slots of the keys.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(bound(serialize = "V: Serialize", deserialize = "V: Deserialize<'de>"))]
pub struct SecMap<K, M, V> {
    slots: Vec<Option<V>>,
    #[serde(skip)]
    _marker: PhantomData<(K, M)>,
}

impl<K, M, V> Default for SecMap<K, M, V> {
    fn default() -> Self {
        Self::new()
    }
}

impl<K, M, V> SecMap<K, M, V> {
    #[must_use]
    pub const fn new() -> Self {
        Self { slots: Vec::new(), _marker: PhantomData }
    }

    pub fn insert(&mut self, key: &Key<K, M>, val: V) {
        if key.index() >= self.slots.len() {
            self.slots.resize_with(key.index() + 1, || None);
        }
        self.slots[key.index()] = Some(val);
    }

    pub fn remove(&mut self, key: &Key<K, M>) -> Option<V> {
        self.slots.get_mut(key.index())?.take()
    }

    #[must_use]
    #[inline]
    pub fn get(&self, key: &Key<K, M>) -> Option<&V> {
        self.slots.get(key.index())?.as_ref()
    }

    #[must_use]
    #[inline]
    pub fn get_mut(&mut self, key: &Key<K, M>) -> Option<&mut V> {
        self.slots.get_mut(key.index())?.as_mut()
    }

    #[must_use]
    #[inline]
    pub fn contains_key(&self, key: &Key<K, M>) -> bool {
        self.get(key).is_some()
    }

    pub fn clear(&mut self) {
        self.slots.clear();
    }

    /// The keys with their values, in order.
    pub fn iter(&self) -> impl Iterator<Item = (Key<K, M>, &V)> + '_ {
        self.slots.iter().enumerate().filter_map(|(i, val)| Some((key_of(i), val.as_ref()?)))
    }
}
