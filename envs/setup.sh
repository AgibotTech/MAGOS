#!/usr/bin/env bash
set -euo pipefail
repo=$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)
cd "$repo"

usage() {
    echo "Usage: envs/setup.sh [--strict-ngc] [--skip-toolchain] [--install-rust] [--wheel-dir DIR] GPU ENGINE" >&2
}

skip_toolchain=0
wheel_dir="${MAGOS_WHEEL_DIR:-}"
setup_flags=()
mpk_flags=()
positional=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        -h|--help)
            usage
            exit 0
            ;;
        --skip-toolchain)
            skip_toolchain=1
            shift
            ;;
        --strict-ngc)
            setup_flags+=("$1")
            shift
            ;;
        --install-rust)
            mpk_flags+=("$1")
            shift
            ;;
        --wheel-dir)
            if [[ $# -lt 2 ]]; then
                echo "Error: --wheel-dir requires a directory argument" >&2
                usage
                exit 2
            fi
            wheel_dir="$2"
            setup_flags+=("$1" "$2")
            shift 2
            ;;
        --wheel-dir=*)
            wheel_dir="${1#--wheel-dir=}"
            setup_flags+=("$1")
            shift
            ;;
        --*)
            echo "Error: unknown option: $1" >&2
            usage
            exit 2
            ;;
        *)
            positional+=("$1")
            shift
            ;;
    esac
done

if [[ ${#positional[@]} -ne 2 ]]; then
    usage
    exit 2
fi
gpu=${positional[0]}
engine=${positional[1]}
case "$gpu" in
    h100|rtx4090d|rtx5090) ;;
    *) usage; exit 2 ;;
esac

if ! command -v uv >/dev/null 2>&1; then
    echo "Error: uv not found on PATH. Install uv (e.g., 'python3 -m pip install uv' or https://docs.astral.sh/uv/getting-started/installation/) and retry." >&2
    exit 1
fi

export UV_CACHE_DIR="${UV_CACHE_DIR:-$repo/build/cache/uv}"
export TMPDIR="${TMPDIR:-$repo/build/runtime}"
export UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-$repo/build/python}"
export UV_PYTHON_BIN_DIR="${UV_PYTHON_BIN_DIR:-$repo/build/bin}"
mkdir -p "$TMPDIR"

dir="envs/$gpu/$engine"
"${MAGOS_PYTHON:-${PYTHON312:-python3}}" -m envs.setup ${setup_flags[@]+"${setup_flags[@]}"} "$gpu" "$engine"

if [[ $engine == mpk ]]; then
    bash "$dir/build.sh" ${mpk_flags[@]+"${mpk_flags[@]}"}
elif [[ $engine == hazy ]]; then
    export MEGAKERNELS_ROOT="$repo/third_party/hazy"
    export THUNDERKITTENS_ROOT="$MEGAKERNELS_ROOT/ThunderKittens"
    demo="$MEGAKERNELS_ROOT/demos/low-latency-llama"
    if [[ ! -f "$demo/Makefile" ]]; then
        if git -C "$repo" rev-parse --is-inside-work-tree >/dev/null 2>&1 \
            && git -C "$repo" submodule status -- third_party/hazy >/dev/null 2>&1; then
            git -C "$repo" submodule update --init --recursive -- third_party/hazy
        fi
    fi
    if [[ ! -f "$demo/Makefile" ]]; then
        echo "Error: $demo/Makefile not found. Initialize the third_party/hazy submodule (https://github.com/HazyResearch/Megakernels, including ThunderKittens) or clone with --recursive." >&2
        exit 1
    fi
    py_ver=$("$repo/$dir/.venv/bin/python" -c 'import sys; print(f"{sys.version_info[0]}.{sys.version_info[1]}")')
    mkdir -p build/h100/hazy
    PATH="$repo/$dir/.venv/bin:$PATH" NVCC_APPEND_FLAGS="-arch=compute_90a -code=sm_90a" \
        make -C build/h100/hazy -f "$demo/Makefile" GPU=H100 PYTHON_VERSION="$py_ver" SRC="$demo/llama.cu"
elif [[ $gpu == rtx4090d && ! -f "$dir/uv.lock" && $skip_toolchain -eq 0 ]]; then
    if command -v nvcc >/dev/null 2>&1 || [[ -n ${CUDA_HOME:-} && -x "$CUDA_HOME/bin/nvcc" ]]; then
        echo "Using existing system nvcc; skipping cu130 toolchain wheel fetch." >&2
    else
        toolchain="$repo/build/toolchains/rtx4090d/cu130"
        toolchain_source=(--default-index https://pypi.org/simple)
        if [[ -n $wheel_dir ]]; then
            toolchain_source=(--no-index --find-links "$wheel_dir")
        fi
        uv pip install --python "$dir/.venv/bin/python" --target "$toolchain" --no-deps \
            "${toolchain_source[@]}" \
            nvidia-cuda-nvcc==13.0.88 nvidia-cuda-crt==13.0.88 nvidia-nvvm==13.0.88 \
            nvidia-cuda-cccl==13.0.85 nvidia-cuda-runtime==13.0.96 nvidia-curand==10.4.0.35
        ln -sfn libcudart.so.13 "$toolchain/nvidia/cu13/lib/libcudart.so"
    fi
fi
