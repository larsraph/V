//! Palette-indexed voxels and their shared rendering properties.

use bevy::prelude::*;

/// A voxel's index into the shared [`Table`].
///
/// The default index is zero; the demo reserves that entry for transparent air.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TableIndex(pub usize);

/// The world's voxel palette. Each entry stores a color including its alpha.
#[derive(Resource, Debug, Default)]
pub struct Table {
    colors: Vec<Color>,
}

impl Table {
    /// Creates a palette; each color's position is its [`TableIndex`].
    pub fn new(colors: Vec<Color>) -> Self {
        Self { colors }
    }

    /// Looks up a voxel's RGBA color, or returns `None` for an unknown index.
    pub fn get(&self, index: TableIndex) -> Option<Color> {
        self.colors.get(index.0).copied()
    }

    /// Iterates palette entries alongside their corresponding voxel indices.
    pub fn iter(&self) -> impl ExactSizeIterator<Item = (TableIndex, Color)> + '_ {
        self.colors
            .iter()
            .copied()
            .enumerate()
            .map(|(index, color)| (TableIndex(index), color))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn palette_preserves_rgba_values_and_handles_unknown_voxels() {
        let color = Color::srgba(0.2, 0.4, 0.6, 0.5);
        let table = Table::new(vec![Color::NONE, color]);
        assert_eq!(table.get(TableIndex(1)), Some(color));
        assert_eq!(table.get(TableIndex(2)), None);
        assert_eq!(table.iter().nth(1), Some((TableIndex(1), color)));
    }
}
