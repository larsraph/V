//! Shared local-space grid traversal starting inside a voxel volume.

use bevy::math::Vec3A;
use bevy::prelude::{Dir3, IVec3, UVec3, Vec3};

use super::{Axis, Chunk, Face};

/// A visited cell's local coordinate and copied voxel value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CellVisit<T> {
    /// Local voxel coordinates, independent of the storage layout.
    pub position: UVec3,
    /// The voxel value copied when this cell was visited.
    pub value: T,
}

/// A traversal's stopping distance and guaranteed final cell data.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RaycastResult<T> {
    /// Distance traveled from the supplied origin, in voxel units.
    pub distance: f32,
    /// Why traversal stopped and the cells associated with that outcome.
    pub outcome: RaycastOutcome<T>,
}

/// Termination inside the volume or across one of its outer faces.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RaycastOutcome<T> {
    /// The predicate or distance limit stopped traversal in an in-bounds cell.
    Stopped {
        /// Which stopping condition was reached.
        reason: StopReason,
        /// The cell at the stopping point.
        cell: CellVisit<T>,
        /// The previous visit and entry data, or `None` in the starting cell.
        arrival: Option<CellArrival<T>>,
    },
    /// The ray left the volume before exhausting its distance budget.
    Exited {
        /// The last in-bounds cell visited.
        last_cell: CellVisit<T>,
        /// The outward-facing volume boundary crossed by the ray.
        exit_face: Face,
    },
}

/// A condition that stopped traversal inside the volume.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopReason {
    /// The continuation predicate returned false for the cell.
    Predicate,
    /// The inclusive distance budget was exhausted.
    DistanceLimit,
}

/// Entry data for a cell reached by stepping from a previous in-bounds cell.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CellArrival<T> {
    /// The previously visited cell.
    pub previous: CellVisit<T>,
    /// The outward normal of the face through which this cell was entered.
    pub entry_face: Face,
    /// Distance from the original origin to entry into this cell.
    pub entry_distance: f32,
}

/// Shared DDA implementation used by the Chunk trait's default method.
pub(super) fn raycast<C: Chunk + ?Sized>(
    chunk: &C,
    origin: Vec3,
    direction: Dir3,
    max_distance: f32,
    mut can_pass: impl FnMut(C::Voxel) -> bool,
) -> RaycastResult<C::Voxel>
where
    C::Voxel: Copy,
{
    let dims = chunk.dims();
    let initial_cell = origin.floor().as_uvec3();
    assert!(
        origin.is_finite() && origin.cmpge(Vec3::ZERO).all() && initial_cell.cmplt(dims).all(),
        "raycast origin must be finite and inside the volume (0 <= origin < dims)"
    );
    assert!(
        !max_distance.is_nan() && max_distance >= 0.0,
        "raycast distance limit must be nonnegative and not NaN"
    );

    // Dir3 already contains a normalized f32 direction.
    let direction = direction.as_vec3();
    let mut cell = initial_cell;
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
        // Select the travel direction at internal grid planes. At the lower
        // volume boundary, retain the boundary cell and allow a zero-distance exit.
        if step[index] < 0 && origin[index] == origin[index].floor() && cell[index] > 0 {
            cell[index] -= 1;
        }
    }

    // Pack the floating-point boundary arithmetic into SIMD lanes. Keep the
    // public Vec3/Dir3 API and integer voxel coordinates unchanged.
    let direction = Vec3A::from(direction);
    let origin = Vec3A::from(origin);
    let positive_offset = Vec3A::from(step.max(IVec3::ZERO).as_vec3());
    let moving = direction.cmpne(Vec3A::ZERO);
    let mut distance = 0.0;
    let mut arrival = None;
    loop {
        let visit = CellVisit {
            position: cell,
            // SAFETY: origin validation establishes the initial bounds. Every
            // later step is preceded by an exit check covering all crossed axes;
            // an exit returns before moving out of bounds. Chunk's contract keeps
            // coordinate validity stable during shared access and predicate calls.
            value: unsafe { chunk.get_unchecked(cell) },
        };
        if !can_pass(visit.value) {
            return RaycastResult {
                distance,
                outcome: RaycastOutcome::Stopped {
                    reason: StopReason::Predicate,
                    cell: visit,
                    arrival,
                },
            };
        }

        let boundaries = Vec3A::from(cell.as_vec3()) + positive_offset;
        // Parallel axes never win the minimum, including 0/0 at grid planes.
        let crossings = Vec3A::select(
            moving,
            (boundaries - origin) / direction,
            Vec3A::splat(f32::INFINITY),
        );
        let next_distance = crossings.min_element();
        let exit_axis = Axis::ALL.into_iter().find(|axis| {
            let index = axis.index();
            crossings[index] == next_distance
                && ((step[index] < 0 && cell[index] == 0)
                    || (step[index] > 0 && cell[index] == dims[index] - 1))
        });

        // Visit internal boundaries at the inclusive limit and test their
        // predicate. At an outer boundary, the distance limit wins an exact tie.
        if max_distance < next_distance || (exit_axis.is_some() && max_distance == next_distance) {
            return RaycastResult {
                distance: max_distance,
                outcome: RaycastOutcome::Stopped {
                    reason: StopReason::DistanceLimit,
                    cell: visit,
                    arrival,
                },
            };
        }
        if let Some(axis) = exit_axis {
            return RaycastResult {
                distance: next_distance,
                outcome: RaycastOutcome::Exited {
                    last_cell: visit,
                    exit_face: Face::exiting(axis, step[axis.index()] > 0),
                },
            };
        }

        let mut entry_face = None;
        for axis in Axis::ALL {
            let index = axis.index();
            if crossings[index] == next_distance {
                cell[index] = cell[index]
                    .checked_add_signed(step[index])
                    .expect("internal crossing stays in bounds");
                entry_face.get_or_insert(Face::entering(axis, step[index] > 0));
            }
        }
        arrival = Some(CellArrival {
            previous: visit,
            entry_face: entry_face.expect("a unit direction crosses a cell boundary"),
            entry_distance: next_distance,
        });
        distance = next_distance;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chunk::DynamicChunk;

    fn empty() -> DynamicChunk<u8> {
        DynamicChunk::filled(UVec3::splat(32), 0)
    }
    fn pass_air(value: u8) -> bool {
        value == 0
    }

    fn stopped(
        result: RaycastResult<u8>,
        expected: StopReason,
    ) -> (CellVisit<u8>, Option<CellArrival<u8>>) {
        let RaycastOutcome::Stopped {
            reason,
            cell,
            arrival,
        } = result.outcome
        else {
            panic!("expected a stopped ray")
        };
        assert_eq!(reason, expected);
        (cell, arrival)
    }

    #[test]
    fn predicate_stop_preserves_cell_previous_face_and_entry_distance() {
        let mut chunk = empty();
        chunk.set(UVec3::new(3, 1, 1), 7).unwrap();
        let result = chunk.raycast(Vec3::splat(1.5), Dir3::X, 10.0, pass_air);
        assert_eq!(result.distance, 1.5);
        let (cell, arrival) = stopped(result, StopReason::Predicate);
        assert_eq!(
            cell,
            CellVisit {
                position: UVec3::new(3, 1, 1),
                value: 7
            }
        );
        assert_eq!(
            arrival,
            Some(CellArrival {
                previous: CellVisit {
                    position: UVec3::new(2, 1, 1),
                    value: 0
                },
                entry_face: Face::NegX,
                entry_distance: 1.5,
            })
        );
    }

    #[test]
    fn starting_in_a_blocker_has_no_previous_cell() {
        let chunk = DynamicChunk::filled(UVec3::splat(2), 7);
        let result = chunk.raycast(Vec3::splat(0.5), Dir3::X, 0.0, pass_air);
        assert_eq!(result.distance, 0.0);
        let (cell, arrival) = stopped(result, StopReason::Predicate);
        assert_eq!(cell.value, 7);
        assert_eq!(arrival, None);
    }

    #[test]
    fn distance_stop_within_starting_cell() {
        let result = empty().raycast(Vec3::splat(0.5), Dir3::X, 0.25, pass_air);
        assert_eq!(result.distance, 0.25);
        let (cell, arrival) = stopped(result, StopReason::DistanceLimit);
        assert_eq!(cell.position, UVec3::ZERO);
        assert_eq!(arrival, None);
    }

    #[test]
    fn stopping_distance_is_distinct_from_cell_entry_distance() {
        let result = empty().raycast(Vec3::splat(0.5), Dir3::X, 1.75, pass_air);
        assert_eq!(result.distance, 1.75);
        let (cell, arrival) = stopped(result, StopReason::DistanceLimit);
        assert_eq!(cell.position, UVec3::new(2, 0, 0));
        assert!(matches!(
            arrival,
            Some(CellArrival {
                previous: CellVisit {
                    position: UVec3::X,
                    ..
                },
                entry_face: Face::NegX,
                entry_distance: 1.5
            })
        ));
    }

    #[test]
    fn exits_preserve_last_cell_distance_and_face_on_every_axis() {
        let dims = UVec3::new(2, 3, 4);
        let chunk = DynamicChunk::filled(dims, 0_u8);
        for axis in Axis::ALL {
            let i = axis.index();
            for positive in [true, false] {
                let mut direction = Vec3::ZERO;
                direction[i] = if positive { 1.0 } else { -1.0 };
                let mut origin = Vec3::splat(0.5);
                origin[i] = if positive {
                    0.5
                } else {
                    (dims[i] as f32) - 0.5
                };
                let mut visits = 0;
                let result =
                    chunk.raycast(origin, Dir3::new(direction).unwrap(), f32::INFINITY, |_| {
                        visits += 1;
                        true
                    });
                assert_eq!(visits, dims[i]);
                assert_eq!(result.distance, (dims[i] as f32) - 0.5);
                let RaycastOutcome::Exited {
                    last_cell,
                    exit_face,
                } = result.outcome
                else {
                    panic!("expected exit")
                };
                let mut expected = UVec3::ZERO;
                expected[i] = if positive { dims[i] - 1 } else { 0 };
                assert_eq!(
                    last_cell,
                    CellVisit {
                        position: expected,
                        value: 0
                    }
                );
                assert_eq!(exit_face.normal(), direction.as_ivec3());
            }
        }
    }

    #[test]
    fn walks_to_predicate_in_both_directions_on_every_axis() {
        for axis in Axis::ALL {
            let i = axis.index();
            for sign in [-1, 1] {
                let mut chunk = empty();
                let mut cell = UVec3::splat(16);
                cell[i] = (16 + sign * 3) as u32;
                chunk.set(cell, 7).unwrap();
                let mut direction = Vec3::ZERO;
                direction[i] = sign as f32;
                let result = chunk.raycast(
                    Vec3::splat(16.5),
                    Dir3::new(direction).unwrap(),
                    10.0,
                    pass_air,
                );
                assert_eq!(result.distance, 2.5);
                let (visit, arrival) = stopped(result, StopReason::Predicate);
                assert_eq!(visit.position, cell);
                let Some(CellArrival {
                    previous,
                    entry_face,
                    entry_distance,
                }) = arrival
                else {
                    panic!("expected a step")
                };
                assert_eq!(
                    previous.position.as_ivec3(),
                    cell.as_ivec3() - direction.as_ivec3()
                );
                assert_eq!(entry_face.normal(), -direction.as_ivec3());
                assert_eq!(entry_distance, 2.5);
            }
        }
    }

    #[test]
    fn one_cell_exit_has_a_guaranteed_last_cell() {
        let chunk = DynamicChunk::filled(UVec3::ONE, 0_u8);
        let result = chunk.raycast(Vec3::splat(0.5), Dir3::X, 10.0, pass_air);
        assert_eq!(result.distance, 0.5);
        assert_eq!(
            result.outcome,
            RaycastOutcome::Exited {
                last_cell: CellVisit {
                    position: UVec3::ZERO,
                    value: 0
                },
                exit_face: Face::PosX
            }
        );
    }

    #[test]
    fn internal_boundaries_at_the_limit_test_the_entered_cell() {
        let mut chunk = empty();
        let origin = Vec3::splat(0.5);
        let (cell, arrival) = stopped(
            chunk.raycast(origin, Dir3::X, 0.5, pass_air),
            StopReason::DistanceLimit,
        );
        assert_eq!(cell.position, UVec3::X);
        assert!(matches!(
            arrival,
            Some(CellArrival {
                entry_distance: 0.5,
                ..
            })
        ));
        chunk.set(UVec3::X, 7).unwrap();
        let (cell, _) = stopped(
            chunk.raycast(origin, Dir3::X, 0.5, pass_air),
            StopReason::Predicate,
        );
        assert_eq!(cell.value, 7);
    }

    #[test]
    fn distance_limit_wins_a_tie_with_volume_exit() {
        let result = empty().raycast(Vec3::new(31.5, 0.5, 0.5), Dir3::X, 0.5, pass_air);
        assert_eq!(result.distance, 0.5);
        let (cell, _) = stopped(result, StopReason::DistanceLimit);
        assert_eq!(cell.position, UVec3::new(31, 0, 0));
    }

    #[test]
    fn exact_internal_boundaries_select_the_travel_direction() {
        let chunk = empty();
        for (direction, expected) in [(Dir3::X, 2), (Dir3::NEG_X, 1)] {
            let (cell, arrival) = stopped(
                chunk.raycast(Vec3::new(2.0, 1.5, 1.5), direction, 0.0, pass_air),
                StopReason::DistanceLimit,
            );
            assert_eq!(cell.position, UVec3::new(expected, 1, 1));
            assert_eq!(arrival, None);
        }
    }

    #[test]
    fn outward_ray_on_lower_boundary_exits_immediately() {
        let result = empty().raycast(Vec3::new(0.0, 1.5, 1.5), Dir3::NEG_X, 1.0, pass_air);
        assert_eq!(result.distance, 0.0);
        assert_eq!(
            result.outcome,
            RaycastOutcome::Exited {
                last_cell: CellVisit {
                    position: UVec3::new(0, 1, 1),
                    value: 0
                },
                exit_face: Face::NegX
            }
        );
    }

    #[test]
    fn corner_crossings_skip_touched_cells_and_choose_x_entry_face() {
        let mut chunk = empty();
        chunk.set(UVec3::X, 9).unwrap();
        chunk.set(UVec3::ONE, 7).unwrap();
        let result = chunk.raycast(
            Vec3::splat(0.5),
            Dir3::new(Vec3::ONE).unwrap(),
            5.0,
            pass_air,
        );
        assert!((result.distance - 3.0_f32.sqrt() * 0.5).abs() < 1e-6);
        let (cell, arrival) = stopped(result, StopReason::Predicate);
        assert_eq!(cell.position, UVec3::ONE);
        assert!(matches!(
            arrival,
            Some(CellArrival {
                previous: CellVisit {
                    position: UVec3::ZERO,
                    ..
                },
                entry_face: Face::NegX,
                ..
            })
        ));
    }

    #[test]
    fn corner_exit_reports_an_actual_exit_axis() {
        let direction = Dir3::new(Vec3::ONE).unwrap();
        let result = DynamicChunk::filled(UVec3::ONE, 0_u8).raycast(
            Vec3::splat(0.5),
            direction,
            5.0,
            pass_air,
        );
        assert!(matches!(
            result.outcome,
            RaycastOutcome::Exited {
                exit_face: Face::PosX,
                ..
            }
        ));
        // X crosses internally while Y leaves the shape at the same distance.
        let direction = Dir3::new(Vec3::new(1.0, 1.0, 0.0)).unwrap();
        let result = DynamicChunk::filled(UVec3::new(2, 1, 1), 0_u8).raycast(
            Vec3::splat(0.5),
            direction,
            5.0,
            pass_air,
        );
        assert!(matches!(
            result.outcome,
            RaycastOutcome::Exited {
                last_cell: CellVisit {
                    position: UVec3::ZERO,
                    ..
                },
                exit_face: Face::PosY
            }
        ));
    }

    #[test]
    fn out_of_bounds_and_nonfinite_origins_panic_before_visiting() {
        let chunk = empty();
        for origin in [
            Vec3::new(-0.1, 1.0, 1.0),
            Vec3::new(32.0, 1.0, 1.0),
            Vec3::new(1.0, 32.0, 1.0),
            Vec3::new(1.0, 1.0, 32.0),
            Vec3::splat(f32::NAN),
            Vec3::splat(f32::INFINITY),
        ] {
            let mut visits = 0;
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                chunk.raycast(origin, Dir3::X, 1.0, |_| {
                    visits += 1;
                    true
                })
            }));
            assert!(result.is_err());
            assert_eq!(visits, 0);
        }
    }

    #[test]
    #[should_panic(expected = "raycast origin must be finite and inside the volume")]
    fn empty_volume_has_no_valid_starting_position() {
        DynamicChunk::<u8>::default().raycast(Vec3::ZERO, Dir3::X, 1.0, pass_air);
    }

    #[test]
    fn invalid_distance_limits_panic() {
        for limit in [-1.0, f32::NEG_INFINITY, f32::NAN] {
            assert!(
                std::panic::catch_unwind(|| empty().raycast(Vec3::ONE, Dir3::X, limit, pass_air))
                    .is_err()
            );
        }
    }

    #[test]
    fn single_precision_preserves_representable_origins_and_distance_limits() {
        let origin = Vec3::new(f32::from_bits(1.5_f32.to_bits() + 1), 1.5, 1.5);
        let mut chunk = empty();
        chunk.set(UVec3::new(2, 1, 1), 7).unwrap();
        let distance = 2.0 - origin.x;
        let result = chunk.raycast(origin, Dir3::X, distance, pass_air);
        assert_eq!(result.distance, distance);
        stopped(result, StopReason::Predicate);
        let result = chunk.raycast(
            origin,
            Dir3::X,
            f32::from_bits(distance.to_bits() - 1),
            pass_air,
        );
        assert_eq!(result.distance, f32::from_bits(distance.to_bits() - 1));
        stopped(result, StopReason::DistanceLimit);
    }

    #[test]
    fn nearest_f32_origin_below_upper_bound_exits_from_the_last_cell() {
        let origin = Vec3::new(f32::from_bits(32.0_f32.to_bits() - 1), 0.5, 0.5);
        let result = empty().raycast(origin, Dir3::X, 1.0, pass_air);
        assert_eq!(result.distance, 32.0 - origin.x);
        assert!(matches!(
            result.outcome,
            RaycastOutcome::Exited {
                last_cell: CellVisit {
                    position: UVec3 { x: 31, y: 0, z: 0 },
                    ..
                },
                exit_face: Face::PosX,
            }
        ));
    }

    #[test]
    fn nearby_crossings_are_distinct_from_exact_corner_ties() {
        let mut chunk = empty();
        chunk.set(UVec3::Y, 7).unwrap();
        let direction = Dir3::new(Vec3::new(1.0, 1.0, 0.0)).unwrap();
        let result = chunk.raycast(Vec3::new(0.5, 0.50001, 0.5), direction, 2.0, pass_air);
        let (cell, arrival) = stopped(result, StopReason::Predicate);
        assert_eq!(cell.position, UVec3::Y);
        assert!(matches!(
            arrival,
            Some(CellArrival {
                entry_face: Face::NegY,
                ..
            })
        ));
    }

    #[test]
    fn parallel_axes_on_grid_planes_do_not_affect_crossings() {
        let result = empty().raycast(Vec3::new(0.5, 1.0, 2.0), Dir3::X, 0.75, pass_air);
        assert_eq!(result.distance, 0.75);
        let (cell, arrival) = stopped(result, StopReason::DistanceLimit);
        assert_eq!(cell.position, UVec3::new(1, 1, 2));
        assert!(matches!(
            arrival,
            Some(CellArrival {
                entry_face: Face::NegX,
                entry_distance: 0.5,
                ..
            })
        ));
    }
    #[test]
    fn raycast_uses_unchecked_reads_for_procedural_storage() {
        // Exercise the public trait with no dense allocation and no assumed
        // storage layout. Coordinates stay local and exactly representable in f32.
        #[derive(Default)]
        struct ProceduralVolume(std::collections::HashMap<UVec3, u8>, std::cell::Cell<usize>);

        impl Chunk for ProceduralVolume {
            type Voxel = u8;

            fn dims(&self) -> UVec3 {
                UVec3::new(32, 1, 1)
            }

            fn get(&self, position: UVec3) -> Option<u8> {
                self.1.set(self.1.get() + 1);
                (position.x < 32 && position.y == 0 && position.z == 0).then(|| {
                    self.0
                        .get(&position)
                        .copied()
                        .unwrap_or(u8::from(position.x == 31))
                })
            }

            unsafe fn get_unchecked(&self, position: UVec3) -> u8 {
                self.0
                    .get(&position)
                    .copied()
                    .unwrap_or(u8::from(position.x == 31))
            }

            fn set(&mut self, position: UVec3, voxel: u8) -> Result<(), crate::chunk::OutOfBounds> {
                if !self.contains(position) {
                    return Err(crate::chunk::OutOfBounds);
                }
                self.0.insert(position, voxel);
                Ok(())
            }
        }

        let volume = ProceduralVolume::default();
        let hit = volume.raycast(Vec3::new(30.5, 0.5, 0.5), Dir3::X, 1.0, pass_air);
        assert_eq!(volume.1.get(), 0, "raycasting must bypass checked reads");
        let (cell, arrival) = stopped(hit, StopReason::Predicate);
        assert_eq!(cell.position, UVec3::new(31, 0, 0));
        assert_eq!(cell.value, 1);
        assert!(
            matches!(arrival, Some(CellArrival { previous: CellVisit { position, .. }, entry_face: Face::NegX, entry_distance: 0.5 }) if position == UVec3::new(30, 0, 0))
        );
    }
}
