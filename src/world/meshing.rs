//! Binary greedy meshing of palette-indexed chunk surfaces.

use bevy::prelude::*;

use crate::chunk::{CHUNK_SIZE, Chunk, Face, StaticChunk};
use crate::voxel::{Table, TableIndex};

// Ported from larsraph/voxel_water, src/render/mesher.rs at
// f47ff145a7b21456052930823c293ab0010a910c:
// https://github.com/larsraph/voxel_water/blob/f47ff145a7b21456052930823c293ab0010a910c/src/render/mesher.rs
// The binary masks and forward/upward merge routines are retained. Local
// scratch padding replaces the source chunk's 64-cell padded storage; palette
// indices replace its block/texture indices. Reads use the public chunk API.

const PAD_LEN: usize = CHUNK_SIZE + 2;
const PAD_AREA: usize = PAD_LEN * PAD_LEN;
const _: () = assert!(PAD_LEN <= u64::BITS as usize);

/// One rectangle covering faces with the same palette index on the same plane.
/// X faces use Z/Y width/height, Y faces use X/Z, and Z faces use X/Y.
#[derive(Debug, Clone, Copy)]
pub(super) struct Quad {
    pub(super) position: UVec3,
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) face: Face,
    pub(super) index: TableIndex,
}

/// Reusable occupancy, visibility, and merge buffers for binary greedy meshing.
/// Padding is always empty: neighboring chunks can be sampled here later.
pub(super) struct Mesher {
    occupied: Box<[u64; PAD_AREA]>,
    visible_mask: Box<[u64; PAD_AREA]>,
    upward_merged: Box<[u8; PAD_LEN]>,
    forward_merged: Box<[u8; PAD_AREA]>,
}

impl Default for Mesher {
    fn default() -> Self {
        Self {
            occupied: Box::new([0; PAD_AREA]),
            visible_mask: Box::new([0; PAD_AREA]),
            upward_merged: Box::new([0; PAD_LEN]),
            forward_merged: Box::new([0; PAD_AREA]),
        }
    }
}

impl Mesher {
    pub(super) fn mesh(&mut self, chunk: &StaticChunk<TableIndex>, table: &Table) -> Vec<Quad> {
        self.occupied.fill(0);
        for z in 0..CHUNK_SIZE as u32 {
            for y in 0..CHUNK_SIZE as u32 {
                for x in 0..CHUNK_SIZE as u32 {
                    let index = chunk.get(UVec3::new(x, y, z)).expect("in-bounds voxel");
                    if table.get(index).is_some_and(|color| color.alpha() >= 1.0) {
                        self.occupied[row(y + 1, z + 1)] |= 1 << (x + 1);
                    }
                }
            }
        }

        let mut quads = Vec::new();
        for face in Face::ALL {
            self.build_visible_mask(face);
            self.upward_merged.fill(0);
            self.forward_merged.fill(0);
            match face {
                Face::PosX | Face::NegX => self.merge_x(chunk, face, &mut quads),
                Face::PosY | Face::NegY => self.merge_y(chunk, face, &mut quads),
                Face::PosZ | Face::NegZ => self.merge_z(chunk, face, &mut quads),
            }
        }
        quads
    }

    /// A set bit is an opaque voxel with no opaque neighbor along this face.
    fn build_visible_mask(&mut self, face: Face) {
        for z in 1..PAD_LEN as u32 - 1 {
            for y in 1..PAD_LEN as u32 - 1 {
                let i = row(y, z);
                let opaque = self.occupied[i];
                let adjacent = match face {
                    Face::PosX => opaque >> 1,
                    Face::NegX => opaque << 1,
                    Face::PosY => self.occupied[i + 1],
                    Face::NegY => self.occupied[i - 1],
                    Face::PosZ => self.occupied[i + PAD_LEN],
                    Face::NegZ => self.occupied[i - PAD_LEN],
                };
                self.visible_mask[i] = opaque & !adjacent;
            }
        }
    }

    fn merge_x(&mut self, chunk: &StaticChunk<TableIndex>, f: Face, quads: &mut Vec<Quad>) {
        let visible_mask = &self.visible_mask;

        for z in 1..PAD_LEN as u32 - 1 {
            for y in 1..PAD_LEN as u32 - 1 {
                let i_2d = row(y, z);
                let mut visible = visible_mask[i_2d];

                let upward_visible = visible_mask[i_2d + 1];
                let forward_visible = visible_mask[i_2d + PAD_LEN];

                while visible != 0 {
                    let x = visible.trailing_zeros();
                    visible &= visible - 1;

                    let upward_i = x as usize;
                    let forward_i = row(x, y);

                    let index = voxel(chunk, x, y, z);

                    // forward merging
                    if self.upward_merged[upward_i] == 0
                        && (forward_visible >> x) & 1 != 0
                        && index == voxel(chunk, x, y, z + 1)
                    {
                        self.forward_merged[forward_i] += 1;
                        continue;
                    }

                    // upward merging
                    if (upward_visible >> x) & 1 != 0
                        && self.forward_merged[forward_i]
                            == self.forward_merged[forward_i + PAD_LEN]
                        && index == voxel(chunk, x, y + 1, z)
                    {
                        self.forward_merged[forward_i] = 0;
                        self.upward_merged[upward_i] += 1;
                        continue;
                    }

                    // finish
                    quads.push({
                        let forward_merged = self.forward_merged[forward_i] as u32;
                        let upward_merged = self.upward_merged[upward_i] as u32;

                        let w = forward_merged + 1;
                        let h = upward_merged + 1;

                        let y = y - upward_merged;
                        let z = z - forward_merged;

                        Quad {
                            position: UVec3::new(x - 1, y - 1, z - 1),
                            width: w,
                            height: h,
                            face: f,
                            index,
                        }
                    });

                    self.forward_merged[forward_i] = 0;
                    self.upward_merged[upward_i] = 0;
                }
            }
        }
    }

    fn merge_y(&mut self, chunk: &StaticChunk<TableIndex>, f: Face, quads: &mut Vec<Quad>) {
        let visible_mask = &self.visible_mask;

        for z in 1..PAD_LEN as u32 - 1 {
            for y in 1..PAD_LEN as u32 - 1 {
                let i_2d = row(y, z);
                let mut visible = visible_mask[i_2d];

                let forward_visible = visible_mask[i_2d + PAD_LEN];

                while visible != 0 {
                    let x = visible.trailing_zeros();

                    let forward_i = row(x, y);

                    let index = voxel(chunk, x, y, z);

                    // forward merging
                    if (forward_visible >> x) & 1 != 0 && index == voxel(chunk, x, y, z + 1) {
                        self.forward_merged[forward_i] += 1;
                        visible &= visible - 1;
                        continue;
                    }

                    // rightward merging
                    let mut right_merged = 1;
                    let mut forward_next_i = forward_i;
                    for x in x + 1..PAD_LEN as u32 - 1 {
                        forward_next_i += 1;

                        if (visible >> x) & 1 == 0
                            || self.forward_merged[forward_i] != self.forward_merged[forward_next_i]
                            || index != voxel(chunk, x, y, z)
                        {
                            break;
                        }
                        self.forward_merged[forward_next_i] = 0;
                        right_merged += 1;
                    }
                    let cleared = x + right_merged;
                    visible &= !((1 << cleared) - 1);

                    // finish
                    quads.push({
                        let forward_merged = self.forward_merged[forward_i] as u32;

                        let w = right_merged;
                        let h = forward_merged + 1;

                        let z = z - forward_merged;

                        Quad {
                            position: UVec3::new(x - 1, y - 1, z - 1),
                            width: w,
                            height: h,
                            face: f,
                            index,
                        }
                    });

                    self.forward_merged[forward_i] = 0
                }
            }
        }
    }

    fn merge_z(&mut self, chunk: &StaticChunk<TableIndex>, f: Face, quads: &mut Vec<Quad>) {
        let visible_mask = &self.visible_mask;
        for z in 1..PAD_LEN as u32 - 1 {
            for y in 1..PAD_LEN as u32 - 1 {
                let i_2d = row(y, z);
                let mut visible = visible_mask[i_2d];

                let upward_visible = visible_mask[i_2d + 1];

                while visible != 0 {
                    let x = visible.trailing_zeros();

                    let upward_i = x as usize;

                    let index = voxel(chunk, x, y, z);

                    // upward merging
                    if (upward_visible >> x) & 1 != 0 && index == voxel(chunk, x, y + 1, z) {
                        self.upward_merged[upward_i] += 1;
                        visible &= visible - 1;
                        continue;
                    }

                    // rightward merging
                    let mut right_merged = 1;
                    let mut upward_next_i = upward_i;
                    for x in x + 1..PAD_LEN as u32 - 1 {
                        upward_next_i += 1;

                        if (visible >> x) & 1 == 0
                            || self.upward_merged[upward_i] != self.upward_merged[upward_next_i]
                            || index != voxel(chunk, x, y, z)
                        {
                            break;
                        }
                        self.upward_merged[upward_next_i] = 0;
                        right_merged += 1;
                    }
                    let cleared = x + right_merged;
                    visible &= !((1 << cleared) - 1);

                    // finish
                    quads.push({
                        let upward_merged = self.upward_merged[upward_i] as u32;

                        let w = right_merged;
                        let h = upward_merged + 1;

                        let y = y - upward_merged;

                        Quad {
                            position: UVec3::new(x - 1, y - 1, z - 1),
                            width: w,
                            height: h,
                            face: f,
                            index,
                        }
                    });

                    self.upward_merged[upward_i] = 0;
                }
            }
        }
    }
}

/// Linear indices are confined to mesher scratch buffers, never chunk storage.
fn row(a: u32, b: u32) -> usize {
    a as usize + b as usize * PAD_LEN
}

/// Maps the mesher's one-cell padded coordinates to the chunk's local space.
fn voxel(chunk: &StaticChunk<TableIndex>, x: u32, y: u32, z: u32) -> TableIndex {
    chunk
        .get(UVec3::new(x - 1, y - 1, z - 1))
        .expect("visible bit is inside the chunk")
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    /// Visits exposed faces using coordinate reads, preserving chunk storage independence.
    /// Unknown palette indices and colors with alpha below one are treated as empty.
    fn for_each_face(
        chunk: &StaticChunk<TableIndex>,
        table: &Table,
        mut visit: impl FnMut(UVec3, Face, TableIndex),
    ) {
        let opaque = |index| table.get(index).is_some_and(|color| color.alpha() >= 1.0);
        for z in 0..CHUNK_SIZE as u32 {
            for y in 0..CHUNK_SIZE as u32 {
                for x in 0..CHUNK_SIZE as u32 {
                    let position = UVec3::new(x, y, z);
                    let index = chunk
                        .get(position)
                        .expect("iteration stays within chunk bounds");
                    if !opaque(index) {
                        continue;
                    }
                    for face in Face::ALL {
                        let neighbor = position.as_ivec3() + face.normal();
                        let covered = neighbor.cmpge(IVec3::ZERO).all()
                            && chunk.get(neighbor.as_uvec3()).is_some_and(opaque);
                        if !covered {
                            visit(position, face, index);
                        }
                    }
                }
            }
        }
    }

    fn palette() -> Table {
        Table::new(vec![
            Color::NONE,
            Color::WHITE,
            Color::srgba(0.0, 0.5, 1.0, 0.5),
        ])
    }

    fn quad_count(chunk: &StaticChunk<TableIndex>) -> usize {
        Mesher::default().mesh(chunk, &palette()).len()
    }

    /// Compare merged rectangles against the original unit-face renderer,
    /// including palette identity, bounds, holes, and duplicate coverage.
    fn assert_surface_matches(chunk: &StaticChunk<TableIndex>, table: &Table, mesher: &mut Mesher) {
        let mut expected = HashSet::new();
        for_each_face(chunk, table, |position, face, index| {
            expected.insert((position, face, index));
        });
        let mut actual = HashSet::new();
        for quad in mesher.mesh(chunk, table) {
            assert!(quad.width > 0 && quad.height > 0);
            for v in 0..quad.height {
                for u in 0..quad.width {
                    let offset = match quad.face {
                        Face::NegX | Face::PosX => UVec3::new(0, v, u),
                        Face::NegY | Face::PosY => UVec3::new(u, 0, v),
                        Face::NegZ | Face::PosZ => UVec3::new(u, v, 0),
                    };
                    let position = quad.position + offset;
                    assert!(position.cmplt(UVec3::splat(CHUNK_SIZE as u32)).all());
                    assert!(
                        actual.insert((position, quad.face, quad.index)),
                        "overlapping quads"
                    );
                }
            }
        }
        assert_eq!(actual, expected);
    }

    #[test]
    fn palette_boundaries_prevent_merging_even_with_identical_colors() {
        let mut chunk = StaticChunk::default();
        chunk.set(UVec3::ONE, TableIndex(1)).unwrap();
        chunk.set(UVec3::new(2, 1, 1), TableIndex(2)).unwrap();
        let table = Table::new(vec![Color::NONE, Color::WHITE, Color::WHITE]);
        let mut mesher = Mesher::default();
        assert_eq!(mesher.mesh(&chunk, &table).len(), 10);
        assert_surface_matches(&chunk, &table, &mut mesher);
    }

    #[test]
    fn merged_surfaces_preserve_holes_and_unequal_run_lengths() {
        let mut chunk = StaticChunk::default();
        for z in 0..12 {
            for y in 0..9 {
                for x in 0..10 {
                    if (x + y + z) % 5 != 0 && !(3..6).contains(&x) {
                        chunk.set(UVec3::new(x, y, z), TableIndex(1)).unwrap();
                    }
                }
            }
        }
        assert_surface_matches(&chunk, &palette(), &mut Mesher::default());
    }

    #[test]
    fn reusable_mesher_matches_unit_faces_on_mixed_chunks() {
        let table = Table::new(vec![
            Color::NONE,
            Color::WHITE,
            Color::srgba(0.2, 0.5, 1.0, 0.5),
            Color::srgb(0.8, 0.2, 0.1),
        ]);
        let mut mesher = Mesher::default();
        assert_surface_matches(&StaticChunk::filled(TableIndex(1)), &table, &mut mesher);
        assert!(mesher.mesh(&StaticChunk::default(), &table).is_empty());
        for seed in 0..3 {
            let mut state = seed + 1_u32;
            let mut chunk = StaticChunk::default();
            for z in 0..CHUNK_SIZE as u32 {
                for y in 0..CHUNK_SIZE as u32 {
                    for x in 0..CHUNK_SIZE as u32 {
                        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                        let index = match state >> 29 {
                            0..=3 => 0,
                            4 => 1,
                            5 => 3,
                            6 => 2,
                            _ => 99,
                        };
                        chunk.set(UVec3::new(x, y, z), TableIndex(index)).unwrap();
                    }
                }
            }
            assert_surface_matches(&chunk, &table, &mut mesher);
        }
    }

    #[test]
    fn isolated_boundary_voxels_have_six_faces() {
        for position in [UVec3::ZERO, UVec3::splat(31)] {
            let mut chunk = StaticChunk::default();
            chunk.set(position, TableIndex(1)).unwrap();
            assert_eq!(quad_count(&chunk), 6);
        }
    }

    #[test]
    fn adjacent_opaque_voxels_merge_to_six_quads() {
        let mut chunk = StaticChunk::default();
        chunk.set(UVec3::ONE, TableIndex(1)).unwrap();
        chunk.set(UVec3::new(2, 1, 1), TableIndex(1)).unwrap();
        assert_eq!(quad_count(&chunk), 6);
    }

    #[test]
    fn filled_chunk_merges_to_six_quads() {
        assert_eq!(quad_count(&StaticChunk::filled(TableIndex(1))), 6);
    }

    #[test]
    fn transparent_and_unknown_voxels_are_empty_and_do_not_occlude() {
        let mut chunk = StaticChunk::default();
        chunk.set(UVec3::ONE, TableIndex(1)).unwrap();
        chunk.set(UVec3::new(2, 1, 1), TableIndex(2)).unwrap();
        chunk.set(UVec3::new(0, 1, 1), TableIndex(99)).unwrap();
        assert_eq!(quad_count(&chunk), 6);
    }
}
