#!/usr/bin/env bash
set -euo pipefail
run=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$run/../../../../../.." && pwd)
cd "$root"
engine=${1:?supply megakernel or sglang}
mode=${2:-pm}
export PYTHONPATH="$root" OMP_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1
export TMPDIR="${TMPDIR:-$root/build/runtime}"
mkdir -p "$TMPDIR"

resolve_python() {
  local venv_py="$root/envs/rtx5090/$1/.venv/bin/python"
  if [[ -n ${MAGOS_PYTHON:-} ]]; then
    printf '%s\n' "$MAGOS_PYTHON"
  elif [[ -x "$venv_py" ]]; then
    printf '%s\n' "$venv_py"
  else
    command -v python3
  fi
}

case "$engine" in
  megakernel)
    python=$(resolve_python megakernel)
    app=("$python" "$run/capture_mega.py") ;;
  sglang)
    python=$(resolve_python sglang)
    venv_lib=$("$python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
    for libdir in "$venv_lib/torch/lib" "$venv_lib/nvidia/cu13/lib"; do
      if [[ -d "$libdir" ]]; then
        export LD_LIBRARY_PATH="$libdir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
      fi
    done
    export PATH="$(cd "$(dirname "$python")" && pwd):$PATH"
    export SGLANG_CACHE_DIR="${SGLANG_CACHE_DIR:-$root/build/baselines/cache/sglang}"
    export TVM_FFI_CACHE_DIR="${TVM_FFI_CACHE_DIR:-$root/build/baselines/cache/tvm-ffi}"
    export MAX_JOBS="${MAX_JOBS:-8}"
    app=("$python" "$run/capture_sglang.py") ;;
  *) exit 2 ;;
esac
case "$mode" in
  pm)
    ncu --profile-from-start off --graph-profiling graph --cache-control none --clock-control none \
      --section-folder "$run" --section DramBandwidth --pm-sampling-max-passes 1 --pm-sampling-interval 1000 \
      --export "$run/$engine-pm" "${app[@]}" 2>&1 | tee "$run/$engine-pm.log" ;;
  aggregate)
    ncu --profile-from-start off --graph-profiling graph --cache-control none --clock-control none \
      --metrics gpu__time_duration.sum,dram__bytes.sum,dram__bytes_op_read.sum,dram__bytes_op_write.sum \
      --export "$run/$engine-totals" "${app[@]}" 2>&1 | tee "$run/$engine-totals.log" ;;
  plain)
    "${app[@]}" 2>&1 | tee "$run/$engine-plain.log" ;;
  *) exit 2 ;;
esac
