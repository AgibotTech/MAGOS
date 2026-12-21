#!/usr/bin/env bash
set -euo pipefail
install_rust=0
for arg in "$@"; do
    case "$arg" in
        --install-rust) install_rust=1 ;;
        -h|--help) echo "Usage: envs/rtx4090d/mpk/build.sh [--install-rust]" >&2; exit 0 ;;
        *) echo "Usage: envs/rtx4090d/mpk/build.sh [--install-rust]" >&2; exit 2 ;;
    esac
done

if ! command -v uv >/dev/null 2>&1; then
    echo "Error: uv not found on PATH. Install uv and retry." >&2
    exit 1
fi

root=$(cd "$(dirname "$0")/../../.." && pwd)
cd "$root"
project="$root/envs/rtx4090d/mpk"
src="$root/build/mpk/src"
export TMPDIR="${TMPDIR:-$root/build/runtime}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$root/build/cache/uv}"
export CARGO_HOME="${CARGO_HOME:-$root/build/cache/cargo}"
export RUSTUP_HOME="${RUSTUP_HOME:-$root/build/cache/rustup}"

if [[ -z ${CUDA_HOME:-} ]]; then
    nvcc=$(command -v nvcc) || { echo 'Set CUDA_HOME or put nvcc on PATH' >&2; exit 2; }
    export CUDA_HOME=$(dirname "$(dirname "$(readlink -f "$nvcc")")")
fi
export PATH="$CARGO_HOME/bin:$CUDA_HOME/bin:$PATH"

mkdir -p "$TMPDIR" "$root/build/mpk"
if ! command -v cargo >/dev/null 2>&1; then
    if [[ $install_rust -eq 0 ]]; then
        echo "cargo not found; install Rust/Cargo or re-run with --install-rust" >&2
        exit 1
    fi
    curl -fLsS --retry 3 https://sh.rustup.rs -o "$TMPDIR/rustup-init.sh"
    sh "$TMPDIR/rustup-init.sh" -y --profile minimal --no-modify-path
fi

[[ -x "$project/.venv/bin/python" ]] || uv sync --locked --project "$project" --python "${PYTHON310:-3.10}"
export PYO3_PYTHON="$project/.venv/bin/python"

source="$root/third_party/mpk"
if [[ ! -f "$source/setup.py" ]]; then
    if git -C "$root" rev-parse --is-inside-work-tree >/dev/null 2>&1 \
        && git -C "$root" submodule status -- third_party/mpk >/dev/null 2>&1; then
        git -C "$root" submodule update --init --recursive --depth 1 -- third_party/mpk
    fi
fi
if [[ ! -f "$source/setup.py" ]]; then
    echo "Error: $source/setup.py not found. Initialize the third_party/mpk submodule (https://github.com/mirage-project/mirage commit 63af900000d8928a885f7af7889a3448621e18a9, with deps/cutlass, deps/json, deps/z3) or clone with --recursive." >&2
    exit 1
fi

# Refresh tracked sources while keeping native compiler outputs under build/.
mkdir -p "$src/deps"
if git -C "$source" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    git -C "$source" archive HEAD -- . ':(exclude)deps' | tar -x -C "$src"
else
    tar --exclude=deps --exclude=.git -C "$source" -cf - . | tar -x -C "$src"
fi
for dep in cutlass json z3; do
    if [[ ! -d "$source/deps/$dep" ]]; then
        echo "Error: missing $source/deps/$dep; initialize third_party/mpk recursively." >&2
        exit 1
    fi
    rm -rf "$src/deps/$dep"
    ln -s "$source/deps/$dep" "$src/deps/$dep"
done

cd "$src"
# Reuse the repository's Ampere PTX port and batch-eight numerical fixes.
patch -p1 -i "$root/envs/rtx5090/mpk/sm120.patch"
patch -p1 -i "$root/envs/rtx5090/mpk/batch8.patch"
patch -p1 -i "$project/sm89.patch"
export MIRAGE_CUDA_ARCHITECTURES=89
# Force relinking the Python extension when the patched static runtime changes.
wheels=$(mktemp -d "$root/build/mpk/wheel-XXXXXX")
trap 'rm -rf "$wheels"' EXIT
"$PYO3_PYTHON" setup.py build_ext --force bdist_wheel --dist-dir "$wheels"
uv pip install --python "$PYO3_PYTHON" --no-deps --reinstall "$wheels"/mirage_project-*.whl
