//! Change-driven Bevy rendering of exposed opaque voxel faces.

use bevy::prelude::*;

use super::VoxelChunk;
use crate::chunk::{CHUNK_SIZE, Chunk, Face, StaticChunk};
use crate::voxel::{Table, TableIndex};

/// Shared geometry and per-palette-entry materials, reused across chunk rebuilds.
#[derive(Resource)]
pub(super) struct FaceAssets {
    quad: Handle<Mesh>,
    materials: Vec<Handle<StandardMaterial>>,
}

impl FaceAssets {
    pub(super) fn new(quad: Handle<Mesh>) -> Self {
        Self {
            quad,
            materials: Vec::new(),
        }
    }
}

/// Tracks a dedicated child subtree so rebuilding never deletes gameplay children.
#[derive(Component)]
pub(super) struct RenderedChunk(Entity);

/// Replaces generated faces after voxel edits or palette changes. Added chunks
/// count as changed, so initial geometry is generated on the first update.
pub(super) fn render_changed_chunks(
    mut commands: Commands,
    table: Res<Table>,
    mut assets: ResMut<FaceAssets>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    chunks: Query<(Entity, Ref<VoxelChunk>, Option<&RenderedChunk>)>,
) {
    if table.is_changed() {
        assets.materials = table
            .iter()
            .map(|(_, color)| {
                materials.add(StandardMaterial {
                    base_color: color,
                    perceptual_roughness: 0.9,
                    ..default()
                })
            })
            .collect();
    }

    for (entity, chunk, rendered) in &chunks {
        if !chunk.is_changed() && !table.is_changed() {
            continue;
        }
        if let Some(rendered) = rendered {
            // Despawning the geometry root also despawns its linked face children.
            commands.entity(rendered.0).despawn();
        }
        let geometry = commands
            .spawn((
                Name::new("Chunk faces"),
                Transform::default(),
                Visibility::default(),
                ChildOf(entity),
            ))
            .with_children(|parent| {
                for_each_face(&chunk.0, &table, |position, face, index| {
                    parent.spawn((
                        Mesh3d(assets.quad.clone()),
                        MeshMaterial3d(assets.materials[index.0].clone()),
                        face_transform(position, face),
                    ));
                });
            })
            .id();
        commands.entity(entity).insert(RenderedChunk(geometry));
    }
}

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

/// Rectangle meshes face local +Z; rotate that normal onto the voxel face.
fn face_transform(position: UVec3, face: Face) -> Transform {
    let normal = face.normal().as_vec3();
    Transform {
        translation: position.as_vec3() + Vec3::splat(0.5) + normal * 0.5,
        rotation: Quat::from_rotation_arc(Vec3::Z, normal),
        ..default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chunk::{Chunk, StaticChunk};
    use crate::voxel::TableIndex;

    fn palette() -> Table {
        Table::new(vec![
            Color::NONE,
            Color::WHITE,
            Color::srgba(0.0, 0.5, 1.0, 0.5),
        ])
    }

    #[test]
    fn quad_normals_and_centers_match_each_voxel_face() {
        for face in Face::ALL {
            let transform = face_transform(UVec3::new(2, 3, 4), face);
            let normal = face.normal().as_vec3();
            assert!((transform.rotation * Vec3::Z - normal).length() < 1e-6);
            assert_eq!(
                transform.translation,
                Vec3::new(2.5, 3.5, 4.5) + normal * 0.5
            );
        }
    }

    #[test]
    fn edits_replace_geometry_and_palette_changes_rebuild_it() {
        let mut app = App::new();
        let mut meshes = Assets::<Mesh>::default();
        let quad = meshes.add(Rectangle::new(1.0, 1.0));
        app.insert_resource(meshes)
            .init_resource::<Assets<StandardMaterial>>()
            .insert_resource(palette())
            .insert_resource(FaceAssets::new(quad))
            .add_systems(Update, render_changed_chunks);
        let mut chunk = StaticChunk::default();
        chunk.set(UVec3::ONE, TableIndex(1)).unwrap();
        let entity = app.world_mut().spawn(VoxelChunk(chunk)).id();
        let gameplay_child = app.world_mut().spawn(ChildOf(entity)).id();
        app.update();
        assert_eq!(
            app.world_mut().query::<&Mesh3d>().iter(app.world()).count(),
            6
        );
        let first_geometry = app.world().get::<RenderedChunk>(entity).unwrap().0;

        app.update();
        assert_eq!(
            app.world().get::<RenderedChunk>(entity).unwrap().0,
            first_geometry
        );

        app.world_mut()
            .get_mut::<VoxelChunk>(entity)
            .unwrap()
            .0
            .set(UVec3::new(2, 1, 1), TableIndex(1))
            .unwrap();
        app.update();
        assert!(!app.world().entities().contains(first_geometry));
        assert!(app.world().entities().contains(gameplay_child));
        assert_eq!(
            app.world_mut().query::<&Mesh3d>().iter(app.world()).count(),
            10
        );
        assert_eq!(app.world().resource::<Assets<Mesh>>().len(), 1);

        // Palette edits rebuild unchanged chunk data too.
        app.insert_resource(Table::new(vec![Color::NONE, Color::NONE]));
        app.update();
        assert_eq!(
            app.world_mut().query::<&Mesh3d>().iter(app.world()).count(),
            0
        );
        assert!(app.world().entities().contains(gameplay_child));
    }
}
