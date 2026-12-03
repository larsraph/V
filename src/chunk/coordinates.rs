//! Shared coordinate axes and oriented voxel faces.

use bevy::prelude::IVec3;

/// One of the three coordinate axes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Axis {
    /// The X coordinate axis.
    X,
    /// The Y coordinate axis.
    Y,
    /// The Z coordinate axis.
    Z,
}

impl Axis {
    /// Axes in X, Y, Z order, also used to break raycast face ties.
    pub const ALL: [Self; 3] = [Self::X, Self::Y, Self::Z];

    /// Returns the component index used by Bevy vectors and axis arrays.
    pub const fn index(self) -> usize {
        match self {
            Self::X => 0,
            Self::Y => 1,
            Self::Z => 2,
        }
    }
}

/// A voxel face, named for the direction of its outward normal.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Face {
    /// The face with an outward normal along negative X.
    NegX,
    /// The face with an outward normal along positive X.
    PosX,
    /// The face with an outward normal along negative Y.
    NegY,
    /// The face with an outward normal along positive Y.
    PosY,
    /// The face with an outward normal along negative Z.
    NegZ,
    /// The face with an outward normal along positive Z.
    PosZ,
}

impl Face {
    /// All six faces, ordered by axis and then negative/positive normal.
    pub const ALL: [Self; 6] = [
        Self::NegX,
        Self::PosX,
        Self::NegY,
        Self::PosY,
        Self::NegZ,
        Self::PosZ,
    ];

    /// Returns this face's outward unit normal.
    pub const fn normal(self) -> IVec3 {
        match self {
            Self::NegX => IVec3::NEG_X,
            Self::PosX => IVec3::X,
            Self::NegY => IVec3::NEG_Y,
            Self::PosY => IVec3::Y,
            Self::NegZ => IVec3::NEG_Z,
            Self::PosZ => IVec3::Z,
        }
    }

    /// Selects the entry face, whose outward normal opposes movement.
    pub(super) const fn entering(axis: Axis, positive_direction: bool) -> Self {
        match (axis, positive_direction) {
            (Axis::X, true) => Self::NegX,
            (Axis::X, false) => Self::PosX,
            (Axis::Y, true) => Self::NegY,
            (Axis::Y, false) => Self::PosY,
            (Axis::Z, true) => Self::NegZ,
            (Axis::Z, false) => Self::PosZ,
        }
    }

    /// Selects the exit face, whose outward normal follows movement.
    pub(super) const fn exiting(axis: Axis, positive_direction: bool) -> Self {
        Self::entering(axis, !positive_direction)
    }
}
