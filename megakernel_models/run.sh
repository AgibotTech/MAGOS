#!/usr/bin/env bash
set -euo pipefail
asset=$(cd "$(dirname "$0")" && pwd -P)
if [[ ${asset##*/} == asset && "$asset/config.yaml" -ef "$asset/../config.yaml" ]]; then
    asset=$(dirname "$asset")
fi
root=$asset
while [[ ! -f "$root/megakernel_models/__main__.py" && "$root" != / ]]; do
    root=$(dirname "$root")
done
PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}" exec "${MAGOS_PYTHON:-${PYTHON312:-python3}}" -m megakernel_models.baselines "$asset" "$@"
