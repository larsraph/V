//! Voxel storage with dimensions chosen at runtime.

use bevy::prelude::UVec3;

use super::{Chunk, OutOfBounds};

/// A chunk whose dimensions are chosen at construction and remain fixed.
///
/// The backing vector's length is exactly `dims.x * dims.y * dims.z`.
/// A zero dimension produces an empty chunk.
#[derive(Clone, Default)]
pub struct DynamicChunk<T> {
    dims: UVec3,
    voxels: Vec<T>,
}

/// A supplied buffer's length differs from the requested chunk volume.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("chunk buffer has {actual} voxels, but dimensions require {expected}")]
pub struct ChunkBufferError {
    /// The voxel count required by the dimensions.
    pub expected: usize,
    /// The supplied buffer's length.
    pub actual: usize,
}

impl<T> DynamicChunk<T> {
    /// Takes ownership of a buffer matching the given dimensions.
    /// Input voxels are ordered with X changing fastest, then Y, then Z.
    ///
    /// # Errors
    /// Returns [`ChunkBufferError`] if the buffer length does not equal the
    /// dimension product.
    ///
    /// # Panics
    /// Panics if the dimension product overflows `usize`.
    pub fn new(dims: UVec3, voxels: Vec<T>) -> Result<Self, ChunkBufferError> {
        let expected = Self::volume(dims);
        if voxels.len() != expected {
            return Err(ChunkBufferError {
                expected,
                actual: voxels.len(),
            });
        }
        Ok(Self { dims, voxels })
    }

    /// Creates a chunk with the given dimensions, cloning `value` into each cell.
    ///
    /// # Panics
    /// Panics if the dimension product overflows `usize` or the buffer would
    /// exceed Rust's allocation-size limit.
    pub fn filled(dims: UVec3, value: T) -> Self
    where
        T: Clone,
    {
        let volume = Self::volume(dims);
        Self {
            dims,
            voxels: vec![value; volume],
        }
    }

    // Check the volume before allocation or indexing. A zero axis makes the
    // volume zero even when the product of the other two axes would overflow.
    fn volume(dims: UVec3) -> usize {
        if dims.min_element() == 0 {
            return 0;
        }
        (dims.x as usize)
            .checked_mul(dims.y as usize)
            .and_then(|area| area.checked_mul(dims.z as usize))
            .expect("chunk volume exceeds the maximum buffer length")
    }

    // Storage order remains private, as with the fixed-size chunk.
    fn index(&self, position: UVec3) -> Option<usize> {
        if position.x >= self.dims.x || position.y >= self.dims.y || position.z >= self.dims.z {
            return None;
        }

        Some(self.linear_index(position))
    }

    // Construction checks the volume, so an in-bounds position cannot overflow.
    fn linear_index(&self, position: UVec3) -> usize {
        position.x as usize
            + self.dims.x as usize
                * (position.y as usize + self.dims.y as usize * position.z as usize)
    }
}

impl<T> Chunk for DynamicChunk<T> {
    type Voxel = T;

    fn dims(&self) -> UVec3 {
        self.dims
    }

    /// Returns a voxel by value, or `None` if any coordinate is out of bounds.
    fn get(&self, position: UVec3) -> Option<T>
    where
        T: Copy,
    {
        self.index(position).map(|index| self.voxels[index])
    }

    #[inline]
    unsafe fn get_unchecked(&self, position: UVec3) -> T
    where
        T: Copy,
    {
        let index = self.linear_index(position);
        // SAFETY: the caller guarantees the coordinates are in bounds, and
        // construction ensures the vector length matches the dimension product.
        unsafe { *self.voxels.get_unchecked(index) }
    }

    /// Replaces a voxel, leaving the chunk unchanged if the position is out of bounds.
    ///
    /// # Errors
    /// Returns [`OutOfBounds`] if any coordinate is outside the stored dimensions.
    fn set(&mut self, position: UVec3, voxel: T) -> Result<(), OutOfBounds> {
        let index = self.index(position).ok_or(OutOfBounds)?;
        self.voxels[index] = voxel;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use bevy::prelude::UVec3;

    use super::{ChunkBufferError, DynamicChunk};
    use crate::chunk::{Axis, Chunk, OutOfBounds};

    #[test]
    fn new_accepts_a_matching_buffer_without_requiring_clone() {
        struct Voxel(u8);

        let mut chunk = DynamicChunk::new(
            UVec3::new(2, 1, 2),
            vec![Voxel(1), Voxel(2), Voxel(3), Voxel(4)],
        )
        .unwrap();
        assert_eq!(chunk.dims(), UVec3::new(2, 1, 2));
        chunk.set(UVec3::new(1, 0, 1), Voxel(9)).unwrap();
        assert_eq!(chunk.voxels[3].0, 9);
        assert_eq!(chunk.voxels[0].0, 1);
    }

    #[test]
    fn new_rejects_short_and_long_buffers() {
        for actual in [23, 25] {
            assert!(matches!(
                DynamicChunk::new(UVec3::new(2, 3, 4), vec![0; actual]),
                Err(ChunkBufferError { expected: 24, actual: length }) if length == actual
            ));
        }
        assert!(matches!(
            DynamicChunk::new(UVec3::ZERO, vec![0]),
            Err(ChunkBufferError {
                expected: 0,
                actual: 1
            })
        ));
    }

    #[test]
    #[should_panic(expected = "chunk volume exceeds the maximum buffer length")]
    fn new_panics_on_volume_overflow_before_checking_buffer_length() {
        let _ = DynamicChunk::new(UVec3::splat(u32::MAX), Vec::<u8>::new());
    }

    #[test]
    fn default_is_an_empty_zero_dimensional_chunk() {
        let chunk = DynamicChunk::<u8>::default();
        assert_eq!(chunk.dims(), UVec3::ZERO);
        assert!(chunk.voxels.is_empty());
        assert_eq!(chunk.get(UVec3::ZERO), None);
    }

    #[test]
    fn filled_clones_the_value_into_every_cell() {
        let chunk = DynamicChunk::filled(UVec3::new(2, 3, 4), String::from("stone"));
        assert_eq!(chunk.voxels.len(), 24);
        assert!(chunk.voxels.iter().all(|voxel| voxel == "stone"));
    }

    #[test]
    fn fill_supports_clone_values_without_requiring_copy() {
        let dims = UVec3::new(2, 3, 4);
        let mut chunk = DynamicChunk::filled(dims, String::from("air"));
        chunk.fill(String::from("stone"));
        assert_eq!(chunk.dims(), dims);
        assert!(chunk.voxels.iter().all(|voxel| voxel == "stone"));
    }

    #[test]
    fn rectangular_chunk_keeps_coordinates_distinct() {
        let dims = UVec3::new(2, 3, 4);
        let mut chunk = DynamicChunk::filled(dims, 0);
        assert_eq!(chunk.dims(), dims);
        assert_eq!(chunk.voxels.len(), 24);

        for z in 0..dims.z {
            for y in 0..dims.y {
                for x in 0..dims.x {
                    let position = UVec3::new(x, y, z);
                    assert_eq!(chunk.get(position), Some(0));
                    chunk.set(position, x + 10 * y + 100 * z).unwrap();
                }
            }
        }
        for z in 0..dims.z {
            for y in 0..dims.y {
                for x in 0..dims.x {
                    let position = UVec3::new(x, y, z);
                    let expected = x + 10 * y + 100 * z;
                    assert_eq!(chunk.get(position), Some(expected));
                    // SAFETY: each loop stays strictly below its axis dimension.
                    assert_eq!(unsafe { chunk.get_unchecked(position) }, expected);
                }
            }
        }
    }

    #[test]
    fn invalid_coordinates_do_not_alias_valid_cells() {
        let mut chunk = DynamicChunk::filled(UVec3::new(2, 3, 4), 7);
        for position in [
            UVec3::new(2, 0, 0),
            UVec3::new(0, 3, 0),
            UVec3::new(0, 0, 4),
            UVec3::splat(u32::MAX),
        ] {
            assert_eq!(chunk.get(position), None);
            assert_eq!(chunk.set(position, 9), Err(OutOfBounds));
        }
        assert!(chunk.voxels.iter().all(|value| *value == 7));
    }

    #[test]
    fn zero_dimensions_create_an_empty_chunk() {
        for axis in Axis::ALL {
            let index = axis.index();
            let mut dims = UVec3::splat(u32::MAX);
            dims[index] = 0;
            let mut chunk = DynamicChunk::filled(dims, 0);
            assert_eq!(chunk.dims(), dims);
            assert!(chunk.voxels.is_empty());
            assert_eq!(chunk.get(UVec3::ZERO), None);
            assert_eq!(chunk.set(UVec3::ZERO, 1), Err(OutOfBounds));
        }
    }

    #[test]
    #[should_panic(expected = "chunk volume exceeds the maximum buffer length")]
    fn overflowing_dimensions_panic_before_allocation() {
        let _ = DynamicChunk::filled(UVec3::splat(u32::MAX), 0_u8);
    }
}
