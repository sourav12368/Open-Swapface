#!/usr/bin/env sh
# Launch Open Swapface on Linux.
# Puts the bundled ONNX Runtime / CUDA libraries (runtime/linux-<arch>/) on the loader path,
# which can only be set before the process starts.
set -eu

ROOT_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
APP="$ROOT_DIR/target/release/open-swapface"

case "$(uname -m)" in
    x86_64|amd64) ARCH=x64 ;;
    aarch64|arm64) ARCH=arm64 ;;
    *) ARCH="$(uname -m)" ;;
esac
RUNTIME_DIR="$ROOT_DIR/runtime/linux-$ARCH"

if [ ! -x "$APP" ]; then
    echo "Open Swapface was not found at: $APP"
    echo "Build it first from $ROOT_DIR with:"
    echo "  cargo build --release --workspace"
    exit 1
fi

if [ -d "$RUNTIME_DIR" ]; then
    LD_LIBRARY_PATH="$RUNTIME_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    export LD_LIBRARY_PATH
fi

cd "$ROOT_DIR"
exec "$APP" "$@"
