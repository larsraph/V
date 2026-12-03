//! A hash table with a one-entry cache shared by reads, writes, and insertion.
//!
//! The cache points to a stored `(K, V)` tuple obtained through hashbrown's
//! public mutable-entry API. Keys are never copied into the cache. Structural
//! operations clear the pointer before touching the table, including operations
//! that might panic. Value-only access reborrows from the cached pointer, keeping
//! its parent provenance valid for subsequent reads and writes.

use std::borrow::Borrow;
use std::collections::HashMap;
use std::hash::{BuildHasher, Hash, RandomState};
use std::ptr::NonNull;

use hashbrown::HashTable;
use hashbrown::hash_table::Entry;

/// A hash map that caches its most recently accessed or inserted entry.
///
/// Both [`Self::get`] and [`Self::get_mut`] bypass hashing on a cache hit.
/// Missing lookups preserve the previous cache entry. Keys need not be `Copy`
/// or `Clone`, and lookups support borrowed keys (for example, `str` for `String`).
/// A custom hash builder can be supplied through [`Self::with_hasher`].
///
/// The underlying table is kept private so structural changes and fresh mutable
/// tuple references cannot invalidate a cached pointer without clearing it.
pub struct CachedMap<K, V, S = RandomState> {
    table: HashTable<(K, V)>,
    hash_builder: S,
    // Invariant: this points to a live tuple in `table`, and was derived from
    // an exclusive reference to that entire tuple. Value references on the
    // fast path are reborrowed from this pointer. Before any operation that
    // may move/drop entries or obtain independent mutable tuple references,
    // the cache is cleared (or replaced after a successful lookup).
    last: Option<NonNull<(K, V)>>,
}

// SAFETY: the tuple is owned by this table. Moving the wrapper transfers its
// allocation without moving the entries. Returned references borrow self and
// prevent transfer while in use. Each owned field is Send under these bounds.
unsafe impl<K: Send, V: Send, S: Send> Send for CachedMap<K, V, S> {}

// SAFETY: shared access cannot update the cache or obtain mutable value access.
// Shared key, value, and hash-builder access is Sync under these bounds.
unsafe impl<K: Sync, V: Sync, S: Sync> Sync for CachedMap<K, V, S> {}

impl<K, V> CachedMap<K, V> {
    /// Creates an empty map with the standard randomized hash builder.
    pub fn new() -> Self {
        Self::with_hasher(RandomState::new())
    }
}

impl<K, V, S> CachedMap<K, V, S> {
    /// Creates an empty map with the supplied hash builder.
    pub fn with_hasher(hash_builder: S) -> Self {
        Self {
            table: HashTable::new(),
            hash_builder,
            last: None,
        }
    }

    /// Returns the number of entries.
    pub fn len(&self) -> usize {
        self.table.len()
    }

    /// Returns whether the map has no entries.
    pub fn is_empty(&self) -> bool {
        self.table.is_empty()
    }

    /// Returns the number of entries the table can hold without reallocating.
    pub fn capacity(&self) -> usize {
        self.table.capacity()
    }

    /// Visits every stored key and value without changing the cache.
    pub fn iter(&self) -> impl Iterator<Item = (&K, &V)> {
        self.table.iter().map(|(key, value)| (key, value))
    }

    /// Removes every entry, clearing the cache before dropping any values.
    pub fn clear(&mut self) {
        self.last = None;
        self.table.clear();
    }

    fn cached_entry<Q: Eq + ?Sized>(&self, key: &Q) -> Option<NonNull<(K, V)>>
    where
        K: Borrow<Q>,
    {
        let ptr = self.last?;
        // SAFETY: the cache invariant guarantees a live tuple. Borrow only its
        // key, without exposing a mutable key or borrowing the value here.
        let stored_key = unsafe { &(*ptr.as_ptr()).0 };
        (stored_key.borrow() == key).then_some(ptr)
    }
}

impl<K: Eq + Hash, V, S: BuildHasher> CachedMap<K, V, S> {
    /// Inserts a value and caches the resulting entry, returning any old value.
    /// Replacing the cached entry avoids hashing and preserves its stored key.
    pub fn insert(&mut self, key: K, value: V) -> Option<V> {
        if let Some(ptr) = self.cached_entry(&key) {
            // SAFETY: the pointer has mutable provenance for the whole tuple.
            // Exclusive access to self ensures no returned reference is live.
            return Some(unsafe { std::mem::replace(&mut (*ptr.as_ptr()).1, value) });
        }

        // Clear before hashing or entry access: either may panic, and entry
        // insertion may relocate every tuple in the table.
        self.last = None;
        let hash = self.hash_builder.hash_one(&key);
        let (entry, previous) = match self.table.entry(
            hash,
            |entry| entry.0 == key,
            |entry| self.hash_builder.hash_one(&entry.0),
        ) {
            Entry::Occupied(entry) => {
                let pair = entry.into_mut();
                let previous = std::mem::replace(&mut pair.1, value);
                (pair, Some(previous))
            }
            Entry::Vacant(entry) => (entry.insert((key, value)).into_mut(), None),
        };
        self.last = Some(NonNull::from(entry));
        previous
    }

    /// Removes an entry, clearing the cache before accessing the table.
    pub fn remove<Q: Eq + Hash + ?Sized>(&mut self, key: &Q) -> Option<V>
    where
        K: Borrow<Q>,
    {
        self.last = None;
        let hash = self.hash_builder.hash_one(key);
        let entry = self
            .table
            .find_entry(hash, |entry| entry.0.borrow() == key)
            .ok()?;
        let ((_, value), _) = entry.remove();
        Some(value)
    }

    /// Returns a shared value reference, caching the stored tuple on a miss.
    pub fn get<Q: Eq + Hash + ?Sized>(&mut self, key: &Q) -> Option<&V>
    where
        K: Borrow<Q>,
    {
        let ptr = self.entry_ptr(key)?;
        // SAFETY: entry_ptr returns a live tuple with mutable provenance.
        // The shared value reference cannot outlive the borrow of self.
        Some(unsafe { &(*ptr.as_ptr()).1 })
    }

    /// Returns a mutable value reference, keeping the accessed entry cached.
    /// Repeated reads and writes of the same key do not hash or probe again.
    pub fn get_mut<Q: Eq + Hash + ?Sized>(&mut self, key: &Q) -> Option<&mut V>
    where
        K: Borrow<Q>,
    {
        let ptr = self.entry_ptr(key)?;
        // SAFETY: the pointer was derived from a mutable reference to the tuple,
        // never from a shared reference. All value references reborrow this
        // parent pointer; the exclusive self borrow prevents overlapping use.
        Some(unsafe { &mut (*ptr.as_ptr()).1 })
    }

    fn entry_ptr<Q: Eq + Hash + ?Sized>(&mut self, key: &Q) -> Option<NonNull<(K, V)>>
    where
        K: Borrow<Q>,
    {
        if let Some(ptr) = self.cached_entry(key) {
            return Some(ptr);
        }
        let hash = self.hash_builder.hash_one(key);
        let entry = self.table.find_mut(hash, |entry| entry.0.borrow() == key)?;
        let ptr = NonNull::from(entry);
        self.last = Some(ptr);
        Some(ptr)
    }

    /// Reserves room for additional entries, invalidating the cached pointer.
    pub fn reserve(&mut self, additional: usize) {
        self.last = None;
        self.table
            .reserve(additional, |entry| self.hash_builder.hash_one(&entry.0));
    }

    /// Releases excess table capacity, invalidating the cached pointer.
    pub fn shrink_to_fit(&mut self) {
        self.last = None;
        self.table
            .shrink_to_fit(|entry| self.hash_builder.hash_one(&entry.0));
    }

    /// Consumes the wrapper and rebuilds a standard hash map with its hash builder.
    /// This conversion rehashes the entries; it is not a constant-time unwrap.
    pub fn into_inner(self) -> HashMap<K, V, S> {
        let mut map = HashMap::with_capacity_and_hasher(self.table.len(), self.hash_builder);
        map.extend(self.table);
        map
    }
}

impl<K, V, S: Default> Default for CachedMap<K, V, S> {
    fn default() -> Self {
        Self::with_hasher(S::default())
    }
}

impl<K: Eq + Hash, V, S: BuildHasher + Clone> From<HashMap<K, V, S>> for CachedMap<K, V, S> {
    fn from(map: HashMap<K, V, S>) -> Self {
        let mut cached = Self::with_hasher(map.hasher().clone());
        cached.reserve(map.len());
        for (key, value) in map {
            cached.insert(key, value);
        }
        cached
    }
}

impl<K: Clone, V: Clone, S: Clone> Clone for CachedMap<K, V, S> {
    fn clone(&self) -> Self {
        // A cloned table owns different tuples; never copy the pointer.
        Self {
            table: self.table.clone(),
            hash_builder: self.hash_builder.clone(),
            last: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;
    use std::hash::{BuildHasherDefault, Hasher};
    use std::rc::Rc;

    use super::*;

    #[derive(Clone, Default)]
    struct CountingHasher {
        builds: Rc<Cell<usize>>,
        panic: Rc<Cell<bool>>,
    }

    impl BuildHasher for CountingHasher {
        type Hasher = std::collections::hash_map::DefaultHasher;

        fn build_hasher(&self) -> Self::Hasher {
            assert!(!self.panic.get(), "interrupted hashing");
            self.builds.set(self.builds.get() + 1);
            Self::Hasher::new()
        }
    }

    #[test]
    fn insertion_populates_the_cache_and_reads_and_writes_skip_hashing() {
        let hasher = CountingHasher::default();
        let builds = hasher.builds.clone();
        let mut map = CachedMap::with_hasher(hasher);
        map.insert(1, String::from("one"));
        let before = builds.get();
        let ptr = map.last.unwrap();
        assert_eq!(map.get(&1).map(String::as_str), Some("one"));
        map.get_mut(&1).unwrap().push('!');
        assert_eq!(map.get(&1).map(String::as_str), Some("one!"));
        *map.get_mut(&1).unwrap() = String::from("changed");
        assert_eq!(map.get(&1).map(String::as_str), Some("changed"));
        assert_eq!(map.last, Some(ptr));
        assert_eq!(builds.get(), before);

        assert_eq!(
            map.insert(1, String::from("replacement")),
            Some(String::from("changed"))
        );
        assert_eq!(map.get(&1).map(String::as_str), Some("replacement"));
        assert_eq!(builds.get(), before);
    }

    #[test]
    fn cache_misses_populate_both_read_and_write_paths() {
        let hasher = CountingHasher::default();
        let builds = hasher.builds.clone();
        let mut map = CachedMap::with_hasher(hasher);
        map.insert(1, 10);
        map.insert(2, 20);
        let before = builds.get();
        assert_eq!(map.get(&1), Some(&10));
        assert_eq!(builds.get(), before + 1);
        *map.get_mut(&2).unwrap() = 21;
        assert_eq!(builds.get(), before + 2);
        assert_eq!(map.get(&2), Some(&21));
        *map.get_mut(&2).unwrap() = 22;
        assert_eq!(builds.get(), before + 2);
    }

    #[test]
    fn misses_preserve_the_previous_entry() {
        let mut map = CachedMap::new();
        map.insert(1, 10);
        let ptr = map.last;
        assert_eq!(map.get(&2), None);
        assert_eq!(map.get_mut(&2), None);
        assert_eq!(map.last, ptr);
        *map.get_mut(&1).unwrap() = 11;
        assert_eq!(map.get(&1), Some(&11));
    }

    #[test]
    fn keys_need_not_be_copy_or_clone_and_support_borrowed_lookups() {
        let mut map = CachedMap::new();
        map.insert(String::from("chunk"), vec![1, 2]);
        assert_eq!(map.get("chunk"), Some(&vec![1, 2]));
        map.get_mut("chunk").unwrap().push(3);
        assert_eq!(map.get("chunk"), Some(&vec![1, 2, 3]));
        assert_eq!(map.remove("chunk"), Some(vec![1, 2, 3]));

        #[derive(PartialEq, Eq, Hash)]
        struct Key(u32);
        let mut nonclone = CachedMap::new();
        nonclone.insert(Key(1), 10);
        assert_eq!(nonclone.get(&Key(1)), Some(&10));
        *nonclone.get_mut(&Key(1)).unwrap() = 20;
        assert_eq!(nonclone.get(&Key(1)), Some(&20));
    }

    #[test]
    fn replacement_preserves_the_stored_key_on_both_paths() {
        struct Key(u32, &'static str);
        impl PartialEq for Key {
            fn eq(&self, other: &Self) -> bool {
                self.0 == other.0
            }
        }
        impl Eq for Key {}
        impl Hash for Key {
            fn hash<H: Hasher>(&self, state: &mut H) {
                self.0.hash(state);
            }
        }
        let mut map = CachedMap::new();
        map.insert(Key(1, "original"), 10);
        assert_eq!(map.insert(Key(1, "cached replacement"), 11), Some(10));
        map.insert(Key(2, "other"), 20);
        assert_eq!(map.insert(Key(1, "uncached replacement"), 12), Some(11));
        assert_eq!(map.get(&Key(1, "query")), Some(&12));
        assert_eq!(
            map.iter().find(|(key, _)| key.0 == 1).unwrap().0.1,
            "original"
        );
    }

    #[test]
    fn growth_and_replacement_cache_the_new_entry() {
        let mut map = CachedMap::new();
        for key in 0..256 {
            map.insert(key, key.to_string());
            assert!(map.last.is_some());
            assert_eq!(map.get(&key), Some(&key.to_string()));
            map.get_mut(&key).unwrap().push('!');
        }
        assert_eq!(
            map.insert(0, String::from("replaced")),
            Some(String::from("0!"))
        );
        assert_eq!(map.get(&0).map(String::as_str), Some("replaced"));
        assert_eq!(map.get(&255).map(String::as_str), Some("255!"));
    }

    #[test]
    fn removal_clear_and_capacity_changes_invalidate() {
        let mut map = CachedMap::new();
        map.insert(1, String::from("one"));
        map.reserve(100);
        assert!(map.last.is_none());
        map.get_mut(&1).unwrap().push('!');
        map.shrink_to_fit();
        assert!(map.last.is_none());
        assert_eq!(map.get(&1).map(String::as_str), Some("one!"));
        assert_eq!(map.remove(&1), Some(String::from("one!")));
        assert!(map.last.is_none());
        assert_eq!(map.get_mut(&1), None);
        map.insert(2, String::from("two"));
        map.clear();
        assert!(map.last.is_none());
        assert!(map.is_empty());
        assert_eq!(map.get(&2), None);
    }

    #[test]
    fn read_iteration_does_not_break_later_cached_writes() {
        let mut map = CachedMap::new();
        map.insert(1, String::from("one"));
        assert_eq!(
            map.iter().next().map(|(_, value)| value.as_str()),
            Some("one")
        );
        map.get_mut(&1).unwrap().push('!');
        assert_eq!(map.get(&1).map(String::as_str), Some("one!"));
        assert_eq!(
            map.iter().next().map(|(_, value)| value.as_str()),
            Some("one!")
        );
        map.get_mut(&1).unwrap().push('!');
    }

    #[test]
    fn panic_during_structural_access_leaves_the_cache_empty() {
        let hasher = CountingHasher::default();
        let panic = hasher.panic.clone();
        let mut map = CachedMap::with_hasher(hasher);
        map.insert(1, String::from("one"));
        panic.set(true);
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            map.insert(2, String::from("two"));
        }));
        assert!(result.is_err());
        assert!(map.last.is_none());
        panic.set(false);
        map.get_mut(&1).unwrap().push('!');
        assert_eq!(map.get(&1).map(String::as_str), Some("one!"));
    }

    #[test]
    fn clone_has_its_own_entries_and_starts_without_a_pointer() {
        let mut original = CachedMap::new();
        original.insert(String::from("key"), String::from("one"));
        let mut cloned = original.clone();
        assert!(cloned.last.is_none());
        original.get_mut("key").unwrap().push('?');
        assert_eq!(original.get("key").map(String::as_str), Some("one?"));
        drop(original);
        cloned.get_mut("key").unwrap().push('!');
        assert_eq!(cloned.get("key").map(String::as_str), Some("one!"));
    }

    #[test]
    fn cached_map_can_move_and_transfer_between_threads() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<CachedMap<u32, String>>();
        let mut map = CachedMap::new();
        map.insert(1, String::from("one"));
        let mut map = Box::new(map);
        assert_eq!(map.get(&1).map(String::as_str), Some("one"));
        std::thread::spawn(move || {
            map.get_mut(&1).unwrap().push('!');
            assert_eq!(map.get(&1).map(String::as_str), Some("one!"));
            assert_eq!(map.into_inner().get(&1).map(String::as_str), Some("one!"));
        })
        .join()
        .unwrap();
    }

    #[derive(Default)]
    struct CollisionHasher;
    impl Hasher for CollisionHasher {
        fn write(&mut self, _: &[u8]) {}
        fn finish(&self) -> u64 {
            0
        }
    }

    #[test]
    fn collisions_and_failed_lookups_allow_later_cached_writes() {
        let mut map = CachedMap::with_hasher(BuildHasherDefault::<CollisionHasher>::default());
        for key in 0..32 {
            map.insert(key, key);
        }
        for key in 0..32 {
            assert_eq!(map.get(&key), Some(&key));
            assert_eq!(map.get_mut(&100), None);
            *map.get_mut(&key).unwrap() += 1;
            assert_eq!(map.get(&key), Some(&(key + 1)));
        }
    }

    #[test]
    fn aligned_and_zero_sized_entries_work_on_both_paths() {
        #[repr(align(128))]
        struct Aligned(u32);
        let mut map = CachedMap::new();
        map.insert(1, Aligned(10));
        map.get_mut(&1).unwrap().0 += 1;
        assert_eq!(map.get(&1).unwrap().0, 11);
        let mut zero = CachedMap::new();
        zero.insert((), ());
        assert_eq!(zero.get(&()), Some(&()));
        assert_eq!(zero.get_mut(&()), Some(&mut ()));
        assert_eq!(zero.remove(&()), Some(()));
    }

    #[test]
    fn mixed_operations_match_an_uncached_map() {
        let mut cached = CachedMap::<u32, u32>::default();
        let mut reference = HashMap::new();
        let mut state = 12345_u32;
        for _ in 0..1000 {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            let key = (state >> 16) % 32;
            match state % 7 {
                0 => assert_eq!(cached.insert(key, state), reference.insert(key, state)),
                1 => assert_eq!(cached.remove(&key), reference.remove(&key)),
                2 => {
                    if let Some(value) = cached.get_mut(&key) {
                        *value = state;
                    }
                    if let Some(value) = reference.get_mut(&key) {
                        *value = state;
                    }
                }
                3 => cached.reserve(1),
                4 => cached.shrink_to_fit(),
                _ => {}
            }
            assert_eq!(cached.get(&key), reference.get(&key));
            assert_eq!(
                cached.get_mut(&key).map(|v| *v),
                reference.get(&key).copied()
            );
            assert_eq!(cached.len(), reference.len());
        }
        let converted = cached.into_inner();
        assert_eq!(converted, reference);
        let mut restored = CachedMap::from(converted);
        for (key, value) in reference {
            assert_eq!(restored.get(&key), Some(&value));
        }
    }
}
