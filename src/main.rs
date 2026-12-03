//! Interactive single-chunk voxel prototype.

use bevy::asset::AssetMetaCheck;
use bevy::prelude::*;
use v::world::VoxelWorldPlugin;

fn main() {
    App::new()
        .insert_resource(ClearColor(Color::srgb(0.08, 0.12, 0.18)))
        .add_plugins(
            DefaultPlugins
                .set(WindowPlugin {
                    primary_window: Some(Window {
                        title: "V — Voxel prototype".into(),
                        resolution: (1280, 800).into(),
                        ..default()
                    }),
                    ..default()
                })
                .set(AssetPlugin {
                    // Wasm builds will check for meta files (that don't exist) if this isn't set.
                    // This causes errors and even panics in web builds on itch.
                    // See https://github.com/bevyengine/bevy_github_ci_template/issues/48.
                    meta_check: AssetMetaCheck::Never,
                    ..default()
                }),
        )
        .add_plugins(VoxelWorldPlugin)
        .run();
}
