//! Shared local-space grid traversal over coordinate-addressable voxel volumes.

use bevy::math::DVec3;
use bevy::prelude::{Dir3, IVec3, UVec3};

use super::{Axis, Chunk, Face};

/// A visited cell's local coordinate and copied voxel value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CellVisit<T> {
    /// Local voxel coordinates, independent of the storage layout.
    pub position: UVec3,
    /// The voxel value copied when this cell was visited.
    pub value: T,
}

/// The first cell that prevents a ray from continuing.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RayHit<T> {
    /// The first visited cell for which the traversal predicate returned false.
    pub ultimate: CellVisit<T>,
    /// The previous cell visited in this chunk, if any.
    pub penultimate: Option<CellVisit<T>>,
    /// Distance from the supplied origin, in voxel units.
    pub distance: f64,
    /// The face through which the ray entered the hit cell.
    /// Absent when the ray starts inside that cell. At edges/corners, the first
    /// crossed axis in X, Y, Z order determines the face.
    pub face: Option<Face>,
}

/// Shared DDA implementation used by the Chunk trait's default method.
pub(super) fn raycast<C: Chunk + ?Sized>(
    chunk: &C,
    origin: DVec3,
    direction: Dir3,
    max_distance: f64,
    mut can_pass: impl FnMut(C::Voxel) -> bool,
) -> Option<RayHit<C::Voxel>>
where
    C::Voxel: Copy,
{
    if !origin.is_finite() || max_distance.is_nan() || max_distance < 0.0 {
        return None;
    }

    // Promote the unit direction for double-precision traversal without
    // normalizing it again.
    let direction = direction.as_dvec3();
    let dims = chunk.dims();
    if dims.min_element() == 0 {
        return None;
    }
    let size = dims.as_dvec3();
    let mut distance = 0.0_f64;
    let mut exit = f64::INFINITY;
    let mut face = None;

    // Intersect the ray with the chunk before initializing the grid walk.
    for axis in Axis::ALL {
        let index = axis.index();
        if direction[index] == 0.0 {
            if origin[index] < 0.0 || origin[index] >= size[index] {
                return None;
            }
            continue;
        }

        let a = -origin[index] / direction[index];
        let b = (size[index] - origin[index]) / direction[index];
        let near = a.min(b);
        exit = exit.min(a.max(b));
        if near > distance || (near == distance && face.is_none()) {
            distance = near;
            face = Some(Face::entering(axis, direction[index] > 0.0));
        }
    }

    if distance >= exit || distance > max_distance {
        return None;
    }

    let entry = origin + direction * distance;
    let mut cell = UVec3::ZERO;
    let mut step = IVec3::ZERO;
    for axis in Axis::ALL {
        let index = axis.index();
        step[index] = if direction[index] > 0.0 {
            1
        } else if direction[index] < 0.0 {
            -1
        } else {
            0
        };
        let mut coordinate = entry[index].floor() as i64;
        if step[index] < 0 && entry[index] == entry[index].floor() {
            coordinate -= 1;
        }
        // The slab intersection established that entry is inside/on the
        // volume; clamp rounding at its outer faces. Use i64 for the
        // temporary coordinate so every u32 dimension remains representable.
        cell[index] = coordinate.clamp(0, i64::from(dims[index]) - 1) as u32;
    }

    let mut penultimate = None;
    loop {
        let visit = CellVisit {
            position: cell,
            value: chunk.get(cell)?,
        };
        if !can_pass(visit.value) {
            return Some(RayHit {
                ultimate: visit,
                penultimate,
                distance,
                face,
            });
        }
        penultimate = Some(visit);

        let mut crossings = [f64::INFINITY; 3];
        for axis in Axis::ALL {
            let index = axis.index();
            if step[index] != 0 {
                let boundary = cell[index] + u32::from(step[index] > 0);
                crossings[index] = (f64::from(boundary) - origin[index]) / direction[index];
            }
        }
        let next_distance = crossings.into_iter().fold(f64::INFINITY, f64::min);
        if next_distance >= exit || next_distance > max_distance {
            return None;
        }

        face = None;
        for axis in Axis::ALL {
            let index = axis.index();
            if crossings[index] == next_distance {
                cell[index] = cell[index].checked_add_signed(step[index])?;
                if face.is_none() {
                    face = Some(Face::entering(axis, step[index] > 0));
                }
            }
        }
        distance = next_distance;
    }
}

#[cfg(test)]
mod tests {
    use bevy::math::DVec3;
    use bevy::prelude::{Dir3, UVec3, Vec3};

    use super::{CellVisit, Chunk};
    use crate::chunk::{Axis, DynamicChunk, Face};

    fn empty() -> DynamicChunk<u8> {
        DynamicChunk::filled(UVec3::splat(32), 0)
    }

    fn pass_air(value: u8) -> bool {
        value == 0
    }

    #[test]
    fn rectangular_volumes_clip_to_each_axis_bound() {
        let dims = UVec3::new(2, 3, 4);
        for axis in Axis::ALL {
            let index = axis.index();
            for positive in [true, false] {
                let mut chunk = DynamicChunk::filled(dims, 0_u8);
                let mut cell = UVec3::ZERO;
                cell[index] = if positive { 0 } else { dims[index] - 1 };
                chunk.set(cell, 7).unwrap();
                let mut origin = DVec3::splat(0.5);
                origin[index] = if positive {
                    -2.0
                } else {
                    f64::from(dims[index]) + 2.0
                };
                let mut direction = Vec3::ZERO;
                direction[index] = if positive { 1.0 } else { -1.0 };
                let hit = chunk
                    .raycast(origin, Dir3::new(direction).unwrap(), 2.0, pass_air)
                    .unwrap();
                assert_eq!(hit.ultimate.position, cell);
                assert_eq!(hit.ultimate.value, 7);
                assert_eq!(hit.distance, 2.0);
                assert_eq!(hit.penultimate, None);
                assert_eq!(hit.face.unwrap().normal(), -direction.as_ivec3());
            }
        }
    }

    #[test]
    fn rectangular_traversal_stops_at_each_axis_bound() {
        let dims = UVec3::new(2, 3, 4);
        let chunk = DynamicChunk::filled(dims, 0_u8);
        for axis in Axis::ALL {
            let index = axis.index();
            for positive in [true, false] {
                let mut origin = DVec3::splat(0.5);
                origin[index] = if positive {
                    0.5
                } else {
                    f64::from(dims[index]) - 0.5
                };
                let mut direction = Vec3::ZERO;
                direction[index] = if positive { 1.0 } else { -1.0 };
                let mut visits = 0;
                assert!(
                    chunk
                        .raycast(origin, Dir3::new(direction).unwrap(), f64::INFINITY, |_| {
                            visits += 1;
                            true
                        })
                        .is_none()
                );
                assert_eq!(visits, dims[index]);
            }
        }
    }

    #[test]
    fn empty_volumes_never_read_voxels() {
        for axis in Axis::ALL {
            let mut dims = UVec3::splat(4);
            dims[axis.index()] = 0;
            let chunk = DynamicChunk::filled(dims, 0_u8);
            assert!(
                chunk
                    .raycast(DVec3::ZERO, Dir3::X, f64::INFINITY, |_| panic!(
                        "unexpected visit"
                    ))
                    .is_none()
            );
        }
    }

    #[test]
    fn procedural_storage_supports_coordinates_beyond_i32() {
        // Exercise the public trait with no dense allocation and no assumed
        // storage layout, including coordinates too large for signed i32 cells.
        #[derive(Default)]
        struct ProceduralVolume(std::collections::HashMap<UVec3, u8>);

        impl Chunk for ProceduralVolume {
            type Voxel = u8;

            fn dims(&self) -> UVec3 {
                UVec3::new(u32::MAX, 1, 1)
            }

            fn get(&self, position: UVec3) -> Option<u8> {
                (position.x < u32::MAX && position.y == 0 && position.z == 0).then(|| {
                    self.0
                        .get(&position)
                        .copied()
                        .unwrap_or(u8::from(position.x == u32::MAX - 1))
                })
            }

            fn set(&mut self, position: UVec3, voxel: u8) -> Result<(), crate::chunk::OutOfBounds> {
                if !self.contains(position) {
                    return Err(crate::chunk::OutOfBounds);
                }
                self.0.insert(position, voxel);
                Ok(())
            }
        }

        let hit = ProceduralVolume::default()
            .raycast(
                DVec3::new(f64::from(u32::MAX) - 1.5, 0.5, 0.5),
                Dir3::X,
                1.0,
                pass_air,
            )
            .unwrap();
        assert_eq!(hit.ultimate.position, UVec3::new(u32::MAX - 1, 0, 0));
        assert_eq!(hit.ultimate.value, 1);
        assert_eq!(
            hit.penultimate.unwrap().position,
            UVec3::new(u32::MAX - 2, 0, 0)
        );
        assert_eq!(hit.distance, 0.5);
        assert_eq!(hit.face, Some(Face::NegX));
    }

    #[test]
    fn hit_includes_both_cells_distance_and_face() {
        let mut chunk = empty();
        chunk.set(UVec3::new(3, 1, 1), 7).unwrap();
        let hit = chunk
            .raycast(DVec3::splat(1.5), Dir3::X, 10.0, pass_air)
            .unwrap();
        assert_eq!(
            hit.ultimate,
            CellVisit {
                position: UVec3::new(3, 1, 1),
                value: 7
            }
        );
        assert_eq!(
            hit.penultimate,
            Some(CellVisit {
                position: UVec3::new(2, 1, 1),
                value: 0
            })
        );
        assert_eq!(hit.distance, 1.5);
        assert_eq!(hit.face, Some(Face::NegX));
    }

    #[test]
    fn starting_inside_a_blocker_has_no_previous_cell_or_entry_face() {
        let mut chunk = empty();
        chunk.set(UVec3::ONE, 1).unwrap();
        let hit = chunk
            .raycast(DVec3::splat(1.5), Dir3::X, 0.0, pass_air)
            .unwrap();
        assert_eq!(hit.ultimate.position, UVec3::ONE);
        assert_eq!(hit.penultimate, None);
        assert_eq!(hit.distance, 0.0);
        assert_eq!(hit.face, None);
    }

    #[test]
    fn enters_from_each_face_and_measures_from_original_origin() {
        let mut chunk = empty();
        for axis in Axis::ALL {
            let index = axis.index();
            for positive in [true, false] {
                let mut origin = DVec3::splat(1.5);
                origin[index] = if positive { -2.0 } else { 34.0 };
                let mut direction = Vec3::ZERO;
                direction[index] = if positive { 1.0 } else { -1.0 };
                let mut cell = UVec3::ONE;
                cell[index] = if positive { 0 } else { 31 };
                chunk.set(cell, 1).unwrap();
                let hit = chunk
                    .raycast(origin, Dir3::new(direction).unwrap(), 10.0, pass_air)
                    .unwrap();
                assert_eq!(hit.ultimate.position, cell);
                assert_eq!(hit.distance, 2.0);
                let expected_face = if positive {
                    [Face::NegX, Face::NegY, Face::NegZ][index]
                } else {
                    [Face::PosX, Face::PosY, Face::PosZ][index]
                };
                assert_eq!(hit.face, Some(expected_face));
                assert_eq!(expected_face.normal(), -direction.as_ivec3());
                assert_eq!(hit.penultimate, None);
                chunk.set(cell, 0).unwrap();
            }
        }
    }

    #[test]
    fn walks_both_directions_on_every_axis() {
        for axis in Axis::ALL {
            let index = axis.index();
            for sign in [-1, 1] {
                let mut chunk = empty();
                let mut cell = UVec3::splat(16);
                cell[index] = (16 + sign * 3) as u32;
                chunk.set(cell, 1).unwrap();
                let mut direction = Vec3::ZERO;
                direction[index] = sign as f32;
                let hit = chunk
                    .raycast(
                        DVec3::splat(16.5),
                        Dir3::new(direction).unwrap(),
                        10.0,
                        pass_air,
                    )
                    .unwrap();
                assert_eq!(hit.ultimate.position, cell);
                assert_eq!(hit.distance, 2.5);
                let expected_face = if sign > 0 {
                    [Face::NegX, Face::NegY, Face::NegZ][index]
                } else {
                    [Face::PosX, Face::PosY, Face::PosZ][index]
                };
                assert_eq!(hit.face, Some(expected_face));
                assert_eq!(
                    hit.penultimate.unwrap().position.as_ivec3(),
                    cell.as_ivec3() - direction.as_ivec3()
                );
            }
        }
    }

    #[test]
    fn exact_boundaries_select_the_cell_in_the_travel_direction() {
        let mut chunk = empty();
        chunk.set(UVec3::ONE, 1).unwrap();
        chunk.set(UVec3::new(2, 1, 1), 2).unwrap();
        let origin = DVec3::new(2.0, 1.5, 1.5);
        assert_eq!(
            chunk
                .raycast(origin, Dir3::X, 0.0, pass_air)
                .unwrap()
                .ultimate
                .value,
            2
        );
        assert_eq!(
            chunk
                .raycast(origin, Dir3::NEG_X, 0.0, pass_air)
                .unwrap()
                .ultimate
                .value,
            1
        );

        chunk.set(UVec3::new(31, 1, 1), 3).unwrap();
        let hit = chunk
            .raycast(DVec3::new(32.0, 1.5, 1.5), Dir3::NEG_X, 0.0, pass_air)
            .unwrap();
        assert_eq!(hit.ultimate.value, 3);
        assert_eq!(hit.face, Some(Face::PosX));
        assert!(
            chunk
                .raycast(DVec3::new(32.0, 1.5, 1.5), Dir3::X, 10.0, pass_air)
                .is_none()
        );
        assert!(
            chunk
                .raycast(DVec3::new(0.0, 1.5, 1.5), Dir3::NEG_X, 10.0, pass_air)
                .is_none()
        );
    }

    #[test]
    fn corner_crossings_skip_cells_touched_only_at_the_corner() {
        let mut chunk = empty();
        chunk.set(UVec3::new(1, 0, 0), 9).unwrap();
        chunk.set(UVec3::ONE, 7).unwrap();
        let hit = chunk
            .raycast(
                DVec3::splat(0.5),
                Dir3::new(Vec3::ONE).unwrap(),
                5.0,
                pass_air,
            )
            .unwrap();
        assert_eq!(hit.ultimate.value, 7);
        assert_eq!(hit.penultimate.unwrap().position, UVec3::ZERO);
        assert_eq!(hit.face, Some(Face::NegX));
        assert!((hit.distance - 3.0_f64.sqrt() * 0.5).abs() < 1e-6);
    }

    #[test]
    fn distance_limit_is_inclusive_and_applies_before_chunk_entry() {
        let mut chunk = empty();
        chunk.set(UVec3::new(3, 1, 1), 1).unwrap();
        let origin = DVec3::splat(1.5);
        assert!(chunk.raycast(origin, Dir3::X, 1.49, pass_air).is_none());
        assert!(chunk.raycast(origin, Dir3::X, 1.5, pass_air).is_some());
        assert!(
            chunk
                .raycast(DVec3::new(-2.0, 1.5, 1.5), Dir3::X, 1.0, pass_air)
                .is_none()
        );
    }

    #[test]
    fn no_hit_visits_each_cell_once_and_accepts_a_mutable_predicate() {
        let chunk = empty();
        let mut visits = 0;
        assert!(
            chunk
                .raycast(DVec3::splat(0.5), Dir3::X, f64::INFINITY, |_| {
                    visits += 1;
                    true
                })
                .is_none()
        );
        assert_eq!(visits, 32);
    }

    #[test]
    fn missed_or_tangent_rays_do_not_visit_cells() {
        let chunk = empty();
        for (origin, direction) in [
            (DVec3::new(-1.0, 1.5, 1.5), Dir3::NEG_X),
            (DVec3::new(32.0, 1.5, 1.5), Dir3::Y),
            (
                DVec3::new(-1.0, 31.0, 1.5),
                Dir3::new(Vec3::new(1.0, 1.0, 0.0)).unwrap(),
            ),
        ] {
            assert!(
                chunk
                    .raycast(origin, direction, f64::INFINITY, |_| panic!(
                        "unexpected visit"
                    ))
                    .is_none()
            );
        }
    }

    #[test]
    fn invalid_inputs_do_not_visit_cells() {
        let chunk = empty();
        for (origin, limit) in [
            (DVec3::splat(f64::NAN), 10.0),
            (DVec3::splat(f64::INFINITY), 10.0),
            (DVec3::ONE, -1.0),
            (DVec3::ONE, f64::NAN),
        ] {
            assert!(
                chunk
                    .raycast(origin, Dir3::X, limit, |_| panic!("unexpected visit"))
                    .is_none()
            );
        }
    }

    #[test]
    fn origin_and_distances_retain_double_precision() {
        let mut chunk = empty();
        chunk.set(UVec3::new(2, 1, 1), 1).unwrap();
        let origin = DVec3::new(1.5 + 1e-10, 1.5, 1.5);
        let expected_distance = 2.0 - origin.x;
        let hit = chunk
            .raycast(origin, Dir3::X, expected_distance, pass_air)
            .unwrap();
        assert_eq!(hit.distance, expected_distance);
        assert!(
            chunk
                .raycast(origin, Dir3::X, expected_distance - 1e-11, pass_air)
                .is_none()
        );
    }
}
