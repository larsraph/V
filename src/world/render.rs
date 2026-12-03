//! Change-driven Bevy rendering of merged opaque voxel surfaces.

use bevy::prelude::*;

use super::{
    VoxelChunk,
    meshing::{Mesher, Quad},
};
use crate::chunk::Face;
use crate::voxel::Table;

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
    mut mesher: Local<Mesher>,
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
                Name::new("Greedy chunk quads"),
                Transform::default(),
                Visibility::default(),
                ChildOf(entity),
            ))
            .with_children(|parent| {
                for quad in mesher.mesh(&chunk.0, &table) {
                    parent.spawn((
                        Mesh3d(assets.quad.clone()),
                        MeshMaterial3d(assets.materials[quad.index.0].clone()),
                        face_transform(&quad),
                    ));
                }
            })
            .id();
        commands.entity(entity).insert(RenderedChunk(geometry));
    }
}

/// Centers and scales a unit rectangle on the merged voxel face.
fn face_transform(quad: &Quad) -> Transform {
    let mut center = quad.position.as_vec3();
    let width = quad.width as f32;
    let height = quad.height as f32;
    center += match quad.face {
        Face::PosX => Vec3::new(1.0, height / 2.0, width / 2.0),
        Face::NegX => Vec3::new(0.0, height / 2.0, width / 2.0),
        Face::PosY => Vec3::new(width / 2.0, 1.0, height / 2.0),
        Face::NegY => Vec3::new(width / 2.0, 0.0, height / 2.0),
        Face::PosZ => Vec3::new(width / 2.0, height / 2.0, 1.0),
        Face::NegZ => Vec3::new(width / 2.0, height / 2.0, 0.0),
    };
    Transform {
        translation: center,
        rotation: Quat::from_rotation_arc(Vec3::Z, quad.face.normal().as_vec3()),
        scale: Vec3::new(width, height, 1.0),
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
    fn merged_quad_transforms_cover_the_entire_rectangle() {
        for face in Face::ALL {
            let quad = Quad {
                position: UVec3::new(2, 3, 4),
                width: 7,
                height: 3,
                face,
                index: TableIndex(1),
            };
            let transform = face_transform(&quad);
            let corners = [
                Vec3::new(-0.5, -0.5, 0.0),
                Vec3::new(0.5, -0.5, 0.0),
                Vec3::new(0.5, 0.5, 0.0),
                Vec3::new(-0.5, 0.5, 0.0),
            ]
            .map(|corner| transform.transform_point(corner));
            let min = corners
                .into_iter()
                .fold(Vec3::splat(f32::INFINITY), Vec3::min);
            let max = corners
                .into_iter()
                .fold(Vec3::splat(f32::NEG_INFINITY), Vec3::max);
            let (extent, shift) = match face {
                Face::NegX => (Vec3::new(0.0, 3.0, 7.0), Vec3::ZERO),
                Face::PosX => (Vec3::new(0.0, 3.0, 7.0), Vec3::X),
                Face::NegY => (Vec3::new(7.0, 0.0, 3.0), Vec3::ZERO),
                Face::PosY => (Vec3::new(7.0, 0.0, 3.0), Vec3::Y),
                Face::NegZ => (Vec3::new(7.0, 3.0, 0.0), Vec3::ZERO),
                Face::PosZ => (Vec3::new(7.0, 3.0, 0.0), Vec3::Z),
            };
            assert!((min - quad.position.as_vec3() - shift).length() < 1e-5);
            assert!((max - min - extent).length() < 1e-5);
            assert!(
                (corners[1] - corners[0])
                    .cross(corners[2] - corners[0])
                    .dot(face.normal().as_vec3())
                    > 0.0
            );
        }
    }

    #[test]
    fn quad_normals_and_centers_match_each_voxel_face() {
        for face in Face::ALL {
            let transform = face_transform(&Quad {
                position: UVec3::new(2, 3, 4),
                width: 1,
                height: 1,
                face,
                index: TableIndex(1),
            });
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
            6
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
