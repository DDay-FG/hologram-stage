# Hologram Stage

Blender extension that stages characters, cameras, and animated key scenes for Looking Glass displays, tuned on a Looking Glass Go. Blender stays stock. Every geometry, depth-budget, quilt-composition, encoding, and command-parsing step runs in a Rust core (`core/`, crate `lkgcore`), while the Python addon (`addon/hologram_stage/`) handles Blender panels, operators, and the viewport HUD.

![Sample 11x6 quilt preview rendered from demo/key_scene.blend](docs/quilt-preview.jpg)

## Capabilities

- **Rust optics and depth engine (`lkgcore`):** Computes symmetric off-axis view offsets, camera lens shifts, neighbour-view disparity, sharp and soft depth limits, single-cone shot fitting across animated frame ranges, and tile-ordered quilt PNG composition.
- **Animated quilt shots and HEVC encoding (`shot.py`, `encode.rs`):** Generator-driven shot pipeline that measures frame ranges, renders multi-view quilts with cancel-safe scene restoration, and encodes quilt videos asynchronously via `ffmpeg` (preferring software HEVC) with no shell invocation.
- **Unified command bar and viewport HUD (`command.rs`, `control.py`, `hud.py`):** Buttons, shortcuts, and typed plain-word commands (`hero selected`, `frame hero`, `fit`, `preview`, `render draft`, `more depth`, `focus nearer`, `show`) pass through one closed-grammar Rust parser and update a fixed viewport status card.
- **Direct Looking Glass Bridge link (`bridge.rs`):** Syncs connected display calibration, quilt layout, and view cone over loopback (`127.0.0.1:33334`) and casts rendered stills or quilt videos directly to the display.

## Architecture

| Path | Role |
| --- | --- |
| `core/src/math.rs` | View offsets, lens shifts, disparity factor, depth limits, multi-frame cone fitting, framing size, and depth statistics |
| `core/src/quilt.rs` | Quilt layout validation and bottom-left-to-top-right PNG tile composition |
| `core/src/bridge.rs` | Loopback HTTP client for Looking Glass Bridge on `127.0.0.1:33334` |
| `core/src/encode.rs` | Asynchronous `ffmpeg` quilt video encoder with progress polling and cancellation |
| `core/src/command.rs` | Closed-grammar plain-word command parser with bounded typed settings |
| `core/src/ffi.rs` | C ABI consumed from Blender through `ctypes` |
| `addon/hologram_stage/core.py` | Python `ctypes` bindings for `liblkgcore` |
| `addon/hologram_stage/stage.py` | Mesh vertex sampling, camera placement, depth-limit wire guides, and view rendering |
| `addon/hologram_stage/shot.py` | Resumable generator pipeline from frame-range fit through quilt video encoding and casting |
| `addon/hologram_stage/control.py` | Single action dispatcher and session activity log shared by UI controls and typed commands |
| `addon/hologram_stage/hud.py` | Fixed viewport status overlay drawn with Blender `gpu` and `blf` |
| `addon/hologram_stage/__init__.py` | Addon properties, operators, and 3D Viewport Hologram sidebar panel |

## Build, Test, and Install

Requires Rust stable (`cargo`) and Blender 5.3+ on Apple Silicon macOS. Looking Glass Bridge must be running for device sync and casting; `ffmpeg` must be installed for quilt video encoding.

```sh
./build.sh
```

`build.sh` runs `cargo test --release`, builds `liblkgcore.dylib`, and atomically installs it into `addon/hologram_stage/bin/`.

Run the headless Blender verification suite and package the extension:

```sh
B=/Applications/Blender.app/Contents/MacOS/Blender
"$B" -b --factory-startup --python tests/test_headless.py -- --render
"$B" --command extension build --source-dir addon/hologram_stage --output-dir out
"$B" --command extension install-file -r user_default --enable out/hologram_stage-0.2.0.zip
```

Pass `--cast` to `test_headless.py` to send the rendered output to a connected Looking Glass display.

## How Depth Is Judged

Neighbouring views of a point at depth `z` are displaced by `k * (1 - d / z)` tile pixels, where `d` is the camera-to-focal-plane distance and `k = tan(cone / 2) * tile_width / ((views - 1) * aspect * tan(fov / 2))`. Small displacement reads as sharp; large displacement ghosts. Default Sharp Limit (`1.0 px`) and Soft Limit (`2.5 px`) are practical starting baselines chosen for eye-tuning on hardware.

## Known Limits

- Depth is sampled from mesh vertices, so large low-polygon surfaces such as walls and floors can be under-counted and occluded vertices still enter the sample.
- Built and tested for macOS on Apple Silicon (`macos-arm64`) with Blender 5.3+.

## License

GPL-3.0-or-later, as required for Blender extensions. See [LICENSE](LICENSE).
