#!/usr/bin/env bash
set -euo pipefail
install_rust=0
for arg in "$@"; do
  case "$arg" in
    --install-rust) install_rust=1 ;;
    -h|--help) echo "Usage: envs/h100/mpk/build.sh [--install-rust]" >&2; exit 0 ;;
    *) echo "Usage: envs/h100/mpk/build.sh [--install-rust]" >&2; exit 2 ;;
  esac
done

if ! command -v uv >/dev/null 2>&1; then
  echo "Error: uv not found on PATH. Install uv and retry." >&2
  exit 1
fi

root=$(cd "$(dirname "$0")/../../.." && pwd)
venv="$root/envs/h100/mpk/.venv"
if [[ ! -x "$venv/bin/python" ]]; then
  echo "Error: $venv/bin/python not found. Run 'envs/setup.sh h100 mpk' first." >&2
  exit 1
fi

work="$root/build/mpk"
src="$work/src"
mpk_rev=345e41322610ae6cf46801b379adcef9270e288c
patch_file="$root/megakernel_models/qwen3_8_27b/hardware/h100/baselines/mpk/hopper.patch"
mkdir -p "$work" "$root/build/runtime"
export TMPDIR="${TMPDIR:-$root/build/runtime}" CARGO_HOME="${CARGO_HOME:-$work/cargo}" RUSTUP_HOME="${RUSTUP_HOME:-$work/rustup}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$root/build/cache/uv}"
export PATH="$venv/bin:$CARGO_HOME/bin:${CUDA_HOME:+$CUDA_HOME/bin:}$PATH"
export PYO3_PYTHON="$venv/bin/python"

unpack() {
  local repo=$1 rev=$2 dir=$3 archive="$work/$2.tar.gz"
  if [[ ! -s "$archive" ]]; then
    curl -fLsS --retry 3 "https://codeload.github.com/$repo/tar.gz/$rev" -o "$archive.partial"
    mv "$archive.partial" "$archive"
  fi
  mkdir -p "$dir"
  tar -xzf "$archive" --strip-components=1 -C "$dir"
}
# Patch only the pinned source checkout under build/.
rm -rf "$src"
unpack mirage-project/mirage "$mpk_rev" "$src"
unpack NVIDIA/cutlass f3fde58372d33e9a5650ba7b80fc48b3b49d40c8 "$src/deps/cutlass"
unpack nlohmann/json 8c391e04fe4195d8be862c97f38cfe10e2a3472e "$src/deps/json"
patch --batch -d "$src" -p1 < "$patch_file"
if ! cargo --version >/dev/null 2>&1; then
  if [[ $install_rust -eq 0 ]]; then
    echo "cargo not found; install Rust/Cargo or re-run with --install-rust" >&2
    exit 1
  fi
  curl -fLsS --retry 3 https://sh.rustup.rs -o "$work/rustup-init.sh"
  sh "$work/rustup-init.sh" -y --profile minimal --no-modify-path --default-toolchain 1.89.0
fi
cd "$src"
mkdir -p "$work/wheels"
rm -f "$work"/wheels/mirage_project-*.whl
"$venv/bin/python" setup.py bdist_wheel --dist-dir "$work/wheels"
uv pip install --no-deps --reinstall --python "$venv/bin/python" "$work"/wheels/mirage_project-*.whl
