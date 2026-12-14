#!/usr/bin/env sh
# Launch Open Swapface on macOS (double-click in Finder, or run from Terminal).
# GPU inference uses CoreML, which ships with macOS; ONNX Runtime is loaded from
# runtime/macos-<arch>/libonnxruntime.dylib by the app itself.
set -eu

ROOT_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
APP="$ROOT_DIR/target/release/open-swapface"

if [ ! -x "$APP" ]; then
    echo "Open Swapface was not found at: $APP"
    echo "Build it first from $ROOT_DIR with:"
    echo "  cargo build --release --workspace"
    exit 1
fi

cd "$ROOT_DIR"
exec "$APP" "$@"
