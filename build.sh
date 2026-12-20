#!/bin/sh
# Builds the Rust core, runs its tests, and places the library inside the extension.
set -eu
here="$(cd "$(dirname "$0")" && pwd)"
bin="$here/addon/hologram_stage/bin"
cd "$here/core"
cargo test --release
cargo build --release
mkdir -p "$bin"
# Replace by rename: overwriting a library that a running Blender has loaded can crash it.
cp target/release/liblkgcore.dylib "$bin/liblkgcore.dylib.new"
mv -f "$bin/liblkgcore.dylib.new" "$bin/liblkgcore.dylib"
echo "core ready: $bin/liblkgcore.dylib"
