#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
if [[ ${1:-} == tablet ]]; then
    shift
    exec python3 -X utf8 -B "$here/validation/tablet.py" "$@"
fi
if [[ ${1:-} == n2 ]]; then
    shift
    for arg in "$@"; do
        case "$arg" in
            --dry-run|-h|--help) exec python3 -X utf8 -B "$here/validation/n2_suite.py" "$@" ;;
        esac
    done
    source "$here/gsq_env.sh"
    exec python3 -X utf8 -B "$here/validation/n2_suite.py" "$@"
fi
source "$here/gsq_env.sh"
root=$(dirname "$here")
bin=${EDGE0_BIN_DIR:-$root/bin}
case ${1:-} in
    run|chat)
        if [[ -n ${EDGE0_TP_PROFILE:-} ]]; then
            exec python3 "$here/validation/tp_profile.py" --exec "$bin/edge0-infer" "$@"
        fi
        exec "$bin/edge0-infer" "$@" ;;
    tune) shift; exec python3 "$here/validation/tp_profile.py" "$@" ;;
    fusion) shift; exec python3 "$here/validation/fusion_ab.py" --binary "$bin/edge0-infer" "$@" ;;
    latency) shift; exec python3 "$here/validation/slot_latency.py" --binary "$bin/edge0-infer" "$@" ;;
    assemble) shift; exec python3 "$here/assets/qwen4_gsq.py" "$@" ;;
    verify) shift; exec python3 "$here/assets/check_assets.py" check "$@" ;;
    matrix) shift; exec "$bin/edge0-matrix-bench" "$@" ;;
    benchmark)
        shift; model=${1:?missing asset directory}; shift
        out=$(mktemp -d "$TMPDIR/edge0-bench.XXXXXXXX")
        echo "Results: $out"
        exec python3 "$here/qwen4_bench.py" "$bin/edge0-infer" "$model" "$out" --split "${SPLIT:-auto}" --threads "${THREADS:-16}" "$@" ;;
    *) exec "$bin/edge0-infer" "$@" ;;
esac
