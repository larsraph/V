# V

A voxel simulation prototype built with Rust and Bevy 0.18, based on the official
[Bevy starter template](https://github.com/bevyengine/bevy_github_ci_template).

## Run

```sh
cargo run
```

The scene contains one 32×32×32 chunk of stepped terrain and colored structures.
The first-person player uses Bevy's [FreeCamera controller](https://docs.rs/bevy/0.18.1/bevy/camera_controller/free_camera/index.html),
with free flight and no gravity or collision.

| Input | Action |
| --- | --- |
| WASD | Move |
| Q / E | Descend / ascend |
| Left Shift | Run |
| Hold left mouse | Look around |
| M | Toggle mouse capture |
| Mouse wheel | Adjust movement speed |

On Debian/Ubuntu, install the native development dependencies first:

```sh
sudo apt-get install build-essential pkg-config libx11-dev libasound2-dev libudev-dev libwayland-dev libxkbcommon-dev
```

## Source layout

```text
src/lib.rs                  Simulation library
src/main.rs                 Bevy executable configuration
src/cached_map.rs           Hash table with a cached entry for repeated reads/writes
src/chunk.rs                Shared Chunk trait and bounds error
src/chunk/coordinates.rs    Axis and Face
src/chunk/static_chunk.rs   Fixed-size StaticChunk storage
src/chunk/dynamic_chunk.rs  Runtime-sized DynamicChunk storage
src/chunk/raycast.rs        Shared DDA traversal and ray hit types
src/voxel.rs                TableIndex voxels and RGBA Table resource
src/world.rs                Scene setup, player, and chunk component
src/world/meshing.rs        Binary greedy meshing
src/world/render.rs         Change-driven Bevy rendering
```

Unit tests live inside the module they exercise. Implementation modules, storage
fields, and rendering helpers remain private. Public types are exposed through
`v::cached_map`, `v::chunk`, `v::voxel`, and `v::world`.

## Chunk API

Import `Chunk` for the shared coordinate-based interface:

```rust
use bevy::prelude::UVec3;
use v::chunk::{Chunk, DynamicChunk, StaticChunk};

let mut fixed = StaticChunk::filled(0_u8);
fixed.set(UVec3::ONE, 7).unwrap();
assert_eq!(fixed.get(UVec3::ONE), Some(7));
assert_eq!(fixed.dims(), UVec3::splat(32));

let mut dynamic = DynamicChunk::filled(UVec3::new(8, 12, 16), 0_u8);
dynamic.fill(7);
assert!(dynamic.positions().all(|position| dynamic.contains(position)));
```

The trait provides `dims`, `contains`, `get`, `set`, `positions`, `fill`, and
`raycast`, plus unsafe `get_unchecked` for positions already known to be in bounds.
Raycasting validates its origin, uses the accessor for in-bounds reads, and returns
before stepping outside the volume. Iteration has no guaranteed order, and callers
never address storage through flat indices or slices. Raycasting requires
`Voxel: Copy`, and filling requires `Voxel: Clone`.
Buffer constructors remain generic; `filled` clones its initial value.

Constructors remain specific to each storage type:

- `StaticChunk::new` takes `Box<[T; CHUNK_VOLUME]>`; its type guarantees the length.
- `DynamicChunk::new(dims, buffer)` takes `Vec<T>` and checks its length.
- Both types have `filled` constructors. The static default fills 32³ voxels;
  the dynamic default creates an empty, zero-dimensional chunk.

Input buffers use X-fastest order, then Y, then Z. Dimension-product overflow
panics. Buffer-length mismatches return `ChunkBufferError`, and invalid writes
return `OutOfBounds`; both errors derive `thiserror::Error`.

Raycasting accepts a local `Vec3` origin, a unit `Dir3` direction, an inclusive
`f32` distance limit, and a predicate returning true to continue. The origin must
be finite and inside the half-open bounds `0 <= origin < dims`; invalid origins
(including every origin in an empty chunk) panic. Negative and NaN distance
limits also panic.

Every valid call returns a `RaycastResult` with a stopping distance and an
outcome. `Stopped` distinguishes predicate and distance-limit termination, with
the current cell and an optional `CellArrival`: `None` in the starting cell, or
`Some` containing the previous cell, entry face, and entry distance after a step.
`Exited` contains the last in-bounds cell and the exit face.
`origin + direction * distance` recovers the
stopping point. The predicate is tested at an internal boundary exactly at the
distance limit; a distance stop takes precedence over an exit at the same limit.

Boundary distances are computed together with internal `Vec3A` SIMD arithmetic.
The public API retains `Vec3`/`Dir3`, while cell coordinates remain integers.
Convert world-space positions to chunk-local coordinates before calling raycast.

## Palette and rendering

`TableIndex` selects a color and alpha in the shared `Table` resource. Mutating a
`VoxelChunk` component through Bevy change detection rebuilds its geometry;
replacing the table also rebuilds geometry and materials. Translucent and unknown
entries currently behave as empty space.

The binary greedy mesher is ported from
[`voxel_water/src/render/mesher.rs`](https://github.com/larsraph/voxel_water/blob/f47ff145a7b21456052930823c293ab0010a910c/src/render/mesher.rs).
It merges exposed, coplanar faces with the same palette index into rectangles.
A solid chunk produces six rectangles instead of 6,144 unit faces. Scratch
buffers are reused, and changed chunks are rebuilt in full. The renderer shares
one unit quad mesh and scales it for each rectangle, reusing palette materials.

## Validation and releases

```sh
cargo fmt --all -- --check
cargo check --locked --all-targets
cargo test --locked --lib
cargo clippy --locked --all-targets -- -D warnings
RUSTDOCFLAGS='-D warnings' cargo doc --locked --no-deps --lib
```

[CI](.github/workflows/ci.yaml) runs tests, Clippy, and formatting checks on pushes
and pull requests to `main`. The [release workflow](.github/workflows/release.yaml)
builds Linux, Windows, macOS, and web archives when a tag is pushed. Web packaging
uses the files in `wasm/`; optional itch.io publishing is configured in that workflow.

## License and credits

The project retains the starter template's MIT, Apache-2.0, and CC0-1.0 license
options; see the `LICENSE-*` files. The included template duck sprite is CC0 by
[Caz Creates Games](https://caz-creates-games.itch.io/ducky-2).
