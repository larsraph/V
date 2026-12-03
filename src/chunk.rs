//! Voxel chunks addressed by local coordinates, independent of storage layout.
//!
//! Fixed and runtime-sized storage are implemented in private child modules.
//! Public types are re-exported here so callers do not depend on file layout.

use bevy::prelude::UVec3;

mod coordinates;
mod dynamic_chunk;
mod static_chunk;

pub use coordinates::{Axis, Face};
pub use dynamic_chunk::{ChunkBufferError, DynamicChunk};
pub use static_chunk::{CHUNK_SIZE, CHUNK_VOLUME, StaticChunk};

/// A position lies outside the chunk's local bounds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("voxel position is outside the chunk")]
pub struct OutOfBounds;

/// A mutable voxel volume addressed exclusively by local coordinates.
///
/// Every coordinate below `dims()` must support `get` and `set`. Bounds and
/// storage remain stable during a query; iteration order is not guaranteed.
/// Values are read by copy, allowing compressed or procedural representations.
/// Import this trait to use the shared API on either chunk implementation.
pub trait Chunk {
    /// The voxel value stored at each coordinate.
    type Voxel;

    /// Returns the volume's dimensions in unit voxels.
    fn dims(&self) -> UVec3;

    /// Returns whether all coordinates are inside the local bounds.
    fn contains(&self, position: UVec3) -> bool {
        position.cmplt(self.dims()).all()
    }

    /// Copies a voxel value, returning `None` outside the local bounds.
    fn get(&self, position: UVec3) -> Option<Self::Voxel>
    where
        Self::Voxel: Copy;

    /// Replaces a voxel, leaving the volume unchanged for invalid coordinates.
    ///
    /// # Errors
    /// Returns [`OutOfBounds`] when `position` lies outside the local bounds.
    fn set(&mut self, position: UVec3, voxel: Self::Voxel) -> Result<(), OutOfBounds>;

    /// Visits each local voxel coordinate once, with no storage order guarantee.
    fn positions(&self) -> impl Iterator<Item = UVec3> {
        positions(self.dims())
    }

    /// Replaces every voxel with a clone of `value`, preserving dimensions.
    fn fill(&mut self, value: Self::Voxel)
    where
        Self::Voxel: Clone,
    {
        for position in positions(self.dims()) {
            self.set(position, value.clone())
                .expect("chunk coordinates are in bounds");
        }
    }
}

/// Empty volumes iterate in constant time, including shapes with a huge axis.
fn positions(dims: UVec3) -> impl Iterator<Item = UVec3> {
    let dims = if dims.min_element() == 0 {
        UVec3::ZERO
    } else {
        dims
    };
    (0..dims.z).flat_map(move |z| {
        (0..dims.y).flat_map(move |y| (0..dims.x).map(move |x| UVec3::new(x, y, z)))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Exercise the public contract through a generic bound rather than either
    /// implementation's inherent methods or storage fields.
    fn exercise_chunk<C: Chunk<Voxel = u8>>(chunk: &mut C) {
        let dims = chunk.dims();
        assert!(chunk.contains(UVec3::ZERO));
        assert!(chunk.contains(dims - UVec3::ONE));
        assert!(!chunk.contains(UVec3::new(dims.x, 0, 0)));
        assert_eq!(chunk.set(UVec3::new(dims.x, 0, 0), 9), Err(OutOfBounds));
        assert_eq!(chunk.get(UVec3::new(dims.x, 0, 0)), None);

        chunk.fill(7);
        assert_eq!(chunk.dims(), dims);
        let coordinates: std::collections::HashSet<_> = chunk.positions().collect();
        assert_eq!(coordinates.len(), (dims.x * dims.y * dims.z) as usize);
        for position in coordinates {
            assert!(chunk.contains(position));
            assert_eq!(chunk.get(position), Some(7));
        }
    }

    #[test]
    fn shared_api_operates_on_static_and_dynamic_storage() {
        exercise_chunk(&mut StaticChunk::default());
        exercise_chunk(&mut DynamicChunk::filled(UVec3::new(2, 3, 4), 0));
    }

    #[test]
    fn zero_dimensional_chunks_have_no_coordinates_or_mutations() {
        for axis in Axis::ALL {
            let mut dims = UVec3::splat(u32::MAX);
            dims[axis.index()] = 0;
            let mut chunk = DynamicChunk::filled(dims, 0_u8);
            assert_eq!(chunk.positions().next(), None);
            assert!(!chunk.contains(UVec3::ZERO));
            chunk.fill(7);
            assert_eq!(chunk.dims(), dims);
            assert_eq!(chunk.get(UVec3::ZERO), None);
        }
    }
}
