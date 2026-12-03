//! A single-chunk prototype world and a freely movable first-person player.

use bevy::camera_controller::free_camera::{FreeCamera, FreeCameraPlugin};
use bevy::prelude::*;

use crate::chunk::{CHUNK_SIZE, Chunk, StaticChunk};
use crate::voxel::{Table, TableIndex};

mod meshing;
mod render;

/// An entity's fixed-size palette-indexed voxel data.
///
/// Mutate this component through Bevy's `Mut<VoxelChunk>` to trigger rendering.
/// The entity's transform places local chunk coordinates in the world.
#[derive(Component)]
#[require(Transform, Visibility)]
pub struct VoxelChunk(pub StaticChunk<TableIndex>);

/// The first-person player, currently controlled by Bevy's flying camera.
#[derive(Component)]
pub struct Player;

/// Sets up the dummy world, built-in movement controller, and voxel renderer.
pub struct VoxelWorldPlugin;

impl Plugin for VoxelWorldPlugin {
    fn build(&self, app: &mut App) {
        app.add_plugins(FreeCameraPlugin)
            .add_systems(Startup, setup)
            .add_systems(Update, render::render_changed_chunks);
    }
}

/// Builds a palette, one populated chunk, lighting, and a player camera.
fn setup(mut commands: Commands, mut meshes: ResMut<Assets<Mesh>>) {
    commands.insert_resource(Table::new(vec![
        Color::NONE,
        Color::srgb(0.25, 0.65, 0.28),
        Color::srgb(0.43, 0.27, 0.15),
        Color::srgb(0.48, 0.53, 0.60),
        Color::srgb(0.85, 0.28, 0.15),
        Color::srgba(0.2, 0.6, 0.9, 0.4),
    ]));
    commands.insert_resource(render::FaceAssets::new(
        meshes.add(Rectangle::new(1.0, 1.0)),
    ));
    commands.insert_resource(GlobalAmbientLight {
        brightness: 150.0,
        ..default()
    });

    commands.spawn((
        Name::new("Voxel chunk"),
        VoxelChunk(dummy_chunk()),
        Transform::from_xyz(-16.0, 0.0, -16.0),
    ));
    commands.spawn((
        Name::new("Sun"),
        DirectionalLight {
            illuminance: 15_000.0,
            shadows_enabled: true,
            ..default()
        },
        Transform::from_xyz(10.0, 30.0, 10.0).looking_at(Vec3::ZERO, Vec3::Y),
    ));
    commands.spawn((
        Name::new("Player"),
        Player,
        Camera3d::default(),
        Transform::from_xyz(28.0, 18.0, 32.0).looking_at(Vec3::new(0.0, 3.0, 0.0), Vec3::Y),
        FreeCamera {
            walk_speed: 8.0,
            run_speed: 24.0,
            ..default()
        },
    ));
    commands.spawn((
        Text::new("Voxel prototype\nWASD: move | Q/E: down/up | Shift: run\nHold left mouse: look | M: toggle mouse capture"),
        TextFont { font_size: 18.0, ..default() },
        TextColor(Color::WHITE),
        Node { position_type: PositionType::Absolute, left: px(16), top: px(16), ..default() },
    ));
}

/// Produces a stepped grass/dirt floor, a stone block, and a red tower.
fn dummy_chunk() -> StaticChunk<TableIndex> {
    let mut chunk = StaticChunk::filled(TableIndex(0));
    for z in 0..CHUNK_SIZE as u32 {
        for x in 0..CHUNK_SIZE as u32 {
            let height = 3 + (x / 8 + z / 8) % 3;
            for y in 0..height {
                let index = if y == height - 1 { 1 } else { 2 };
                chunk.set(UVec3::new(x, y, z), TableIndex(index)).unwrap();
            }
        }
    }
    for (min, max, index) in [
        (UVec3::new(7, 3, 7), UVec3::new(12, 8, 12), TableIndex(3)),
        (UVec3::new(20, 3, 19), UVec3::new(24, 13, 23), TableIndex(4)),
    ] {
        for z in min.z..max.z {
            for y in min.y..max.y {
                for x in min.x..max.x {
                    chunk.set(UVec3::new(x, y, z), index).unwrap();
                }
            }
        }
    }
    chunk
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn setup_creates_one_populated_chunk_and_a_controlled_player() {
        let mut app = App::new();
        app.init_resource::<Assets<Mesh>>()
            .add_systems(Startup, setup);
        app.update();
        let world = app.world_mut();
        assert_eq!(world.query::<&VoxelChunk>().iter(world).count(), 1);
        assert_eq!(
            world
                .query::<(&Player, &FreeCamera, &Camera3d)>()
                .iter(world)
                .count(),
            1
        );
        assert_eq!(
            world
                .resource::<Table>()
                .get(TableIndex(0))
                .unwrap()
                .alpha(),
            0.0
        );
        assert_eq!(
            world
                .query::<&VoxelChunk>()
                .single(world)
                .unwrap()
                .0
                .get(UVec3::ZERO),
            Some(TableIndex(2))
        );
    }
}
