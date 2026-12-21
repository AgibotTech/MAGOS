#!/usr/bin/env bash
set -euo pipefail
install_rust=0
for arg in "$@"; do
    case "$arg" in
        --install-rust) install_rust=1 ;;
        -h|--help) echo "Usage: envs/rtx5090/mpk/build.sh [--install-rust]" >&2; exit 0 ;;
        *) echo "Usage: envs/rtx5090/mpk/build.sh [--install-rust]" >&2; exit 2 ;;
    esac
done

if ! command -v uv >/dev/null 2>&1; then
    echo "Error: uv not found on PATH. Install uv and retry." >&2
    exit 1
fi

root=$(cd "$(dirname "$0")/../../.." && pwd)
cd "$root"
project="$root/envs/rtx5090/mpk"
python="$project/.venv/bin/python"
if [[ ! -x "$python" ]]; then
    echo "Error: $python not found. Run 'envs/setup.sh rtx5090 mpk' first." >&2
    exit 1
fi

source="$root/third_party/mpk"
if [[ ! -f "$source/setup.py" ]]; then
    if git -C "$root" rev-parse --is-inside-work-tree >/dev/null 2>&1 \
        && git -C "$root" submodule status -- third_party/mpk >/dev/null 2>&1; then
        git -C "$root" submodule update --init --recursive -- third_party/mpk
    fi
fi
if [[ ! -f "$source/setup.py" ]]; then
    echo "Error: $source/setup.py not found. Initialize the third_party/mpk submodule (https://github.com/mirage-project/mirage commit 63af900000d8928a885f7af7889a3448621e18a9, with deps/cutlass, deps/json, deps/z3) or clone with --recursive." >&2
    exit 1
fi

export TMPDIR="${TMPDIR:-$root/build/runtime}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$root/build/cache/uv}"
mkdir -p "$root/build/runtime" "$TMPDIR"

# Build in a clean scratch tree so patched headers and ABI changes reach the wheel.
scratch=$(mktemp -d "$root/build/runtime/mpk-build.XXXXXXXX")
trap 'rm -rf "$scratch"' EXIT

if git -C "$source" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    git -C "$source" archive HEAD -- . ':(exclude)deps' | tar -x -C "$scratch"
else
    tar --exclude=deps --exclude=.git -C "$source" -cf - . | tar -x -C "$scratch"
fi
mkdir -p "$scratch/deps"
for dep in cutlass json z3; do
    if [[ ! -d "$source/deps/$dep" ]]; then
        echo "Error: missing $source/deps/$dep; initialize third_party/mpk recursively." >&2
        exit 1
    fi
    rm -rf "$scratch/deps/$dep"
    ln -s "$source/deps/$dep" "$scratch/deps/$dep"
done

cd "$scratch"
patch -p1 < "$project/sm120.patch"
patch -p1 < "$project/batch8.patch"
export MIRAGE_CUDA_ARCHITECTURES=120 PYO3_PYTHON="$python"
export CARGO_HOME="${CARGO_HOME:-$root/build/cache/cargo}" CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-4}"
export RUSTUP_HOME="${RUSTUP_HOME:-$root/build/cache/rustup}"
export PATH="$CARGO_HOME/bin:$PATH"
if ! command -v cargo >/dev/null 2>&1; then
    if [[ $install_rust -eq 0 ]]; then
        echo "cargo not found; install Rust/Cargo or re-run with --install-rust" >&2
        exit 1
    fi
    curl -fLsS --retry 3 https://sh.rustup.rs -o "$scratch/rustup-init.sh"
    sh "$scratch/rustup-init.sh" -y --profile minimal --no-modify-path
fi
"$python" setup.py bdist_wheel
uv pip install --no-deps --reinstall --python "$python" dist/mirage_project-*.whl
