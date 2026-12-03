//! Fixed-size 32×32×32 voxel storage and its operations.

use bevy::prelude::UVec3;

use super::{Chunk, OutOfBounds};

/// The number of voxels along each axis of a [`StaticChunk`].
pub const CHUNK_SIZE: usize = 32;

/// The number of voxels stored in a [`StaticChunk`].
pub const CHUNK_VOLUME: usize = CHUNK_SIZE * CHUNK_SIZE * CHUNK_SIZE;

/// A 32×32×32 chunk with fixed-length, heap-allocated voxel storage.
pub struct StaticChunk<T> {
    voxels: Box<[T; CHUNK_VOLUME]>,
}

impl<T> StaticChunk<T> {
    /// Takes ownership of a buffer whose length is checked by its array type.
    /// Input voxels are ordered with X changing fastest, then Y, then Z.
    pub fn new(voxels: Box<[T; CHUNK_VOLUME]>) -> Self {
        Self { voxels }
    }

    /// Creates a chunk by cloning `value` into every voxel.
    pub fn filled(value: T) -> Self
    where
        T: Clone,
    {
        let voxels = vec![value; CHUNK_VOLUME]
            .into_boxed_slice()
            .try_into()
            .unwrap_or_else(|_| unreachable!("buffer was allocated with CHUNK_VOLUME elements"));
        Self::new(voxels)
    }

    // Storage order is an implementation detail, not part of the chunk API.
    fn index(position: UVec3) -> Option<usize> {
        if position.x >= CHUNK_SIZE as u32
            || position.y >= CHUNK_SIZE as u32
            || position.z >= CHUNK_SIZE as u32
        {
            return None;
        }

        Some(
            position.x as usize
                + CHUNK_SIZE * (position.y as usize + CHUNK_SIZE * position.z as usize),
        )
    }
}

impl<T: Default + Clone> Default for StaticChunk<T> {
    /// Creates a chunk filled with clones of `T::default()`.
    fn default() -> Self {
        Self::filled(T::default())
    }
}

impl<T> Chunk for StaticChunk<T> {
    type Voxel = T;

    fn dims(&self) -> UVec3 {
        UVec3::splat(CHUNK_SIZE as u32)
    }

    /// Returns a voxel by value, or `None` if any coordinate is outside `0..32`.
    fn get(&self, position: UVec3) -> Option<T>
    where
        T: Copy,
    {
        Self::index(position).map(|index| self.voxels[index])
    }

    /// Replaces a voxel, leaving the chunk unchanged if the position is out of bounds.
    ///
    /// # Errors
    /// Returns [`OutOfBounds`] if any coordinate is outside `0..32`.
    fn set(&mut self, position: UVec3, voxel: T) -> Result<(), OutOfBounds> {
        let index = Self::index(position).ok_or(OutOfBounds)?;
        self.voxels[index] = voxel;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use bevy::math::DVec3;
    use bevy::prelude::{Dir3, UVec3};

    use super::{CHUNK_VOLUME, OutOfBounds, StaticChunk};
    use crate::chunk::{Chunk, Face};

    fn empty() -> StaticChunk<u8> {
        StaticChunk::default()
    }

    #[test]
    fn new_accepts_a_fixed_length_buffer_in_coordinate_order() {
        let mut voxels = vec![0_u8; CHUNK_VOLUME].into_boxed_slice();
        voxels[1] = 4;
        voxels[CHUNK_VOLUME - 1] = 9;
        let chunk = StaticChunk::new(voxels.try_into().unwrap());
        assert_eq!(chunk.get(UVec3::X), Some(4));
        assert_eq!(chunk.get(UVec3::splat(31)), Some(9));
    }

    #[test]
    fn filled_initializes_the_entire_chunk() {
        let chunk = StaticChunk::filled(7_u8);
        assert_eq!(chunk.voxels.len(), CHUNK_VOLUME);
        assert!(chunk.voxels.iter().all(|value| *value == 7));
    }

    #[test]
    fn default_uses_the_voxel_default_value() {
        #[derive(Clone, Copy, PartialEq, Debug)]
        struct Voxel(u8);

        impl Default for Voxel {
            fn default() -> Self {
                Self(7)
            }
        }

        let chunk = StaticChunk::<Voxel>::default();
        assert!(chunk.voxels.iter().all(|value| *value == Voxel(7)));
    }

    #[test]
    fn raycast_uses_fixed_bounds_and_voxel_reads() {
        let mut chunk = empty();
        let cell = UVec3::new(31, 1, 1);
        chunk.set(cell, 7).unwrap();
        let hit = chunk
            .raycast(DVec3::new(34.0, 1.5, 1.5), Dir3::NEG_X, 2.0, |v| v == 0)
            .unwrap();
        assert_eq!(hit.ultimate.position, cell);
        assert_eq!(hit.ultimate.value, 7);
        assert_eq!(hit.penultimate, None);
        assert_eq!(hit.distance, 2.0);
        assert_eq!(hit.face, Some(Face::PosX));
    }

    #[test]
    fn get_set_check_each_coordinate_without_aliasing() {
        let mut chunk = empty();
        for position in [UVec3::ZERO, UVec3::ONE, UVec3::splat(31)] {
            chunk.set(position, 7).unwrap();
            assert_eq!(chunk.get(position), Some(7));
        }
        for position in [
            UVec3::new(32, 0, 0),
            UVec3::new(0, 32, 0),
            UVec3::new(0, 0, 32),
            UVec3::splat(u32::MAX),
        ] {
            assert_eq!(chunk.get(position), None);
            assert_eq!(chunk.set(position, 9), Err(OutOfBounds));
        }
        assert_eq!(chunk.get(UVec3::Y), Some(0));
        assert_eq!(chunk.get(UVec3::Z), Some(0));
    }
}
