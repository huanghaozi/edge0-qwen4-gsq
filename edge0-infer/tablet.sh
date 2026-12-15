#!/usr/bin/env bash
# 平板单会话诊断、算子对照与正式测速
set -euo pipefail
root=$(cd "$(dirname "$0")" && pwd)
if [[ ${1:-} == neon ]]; then
    check="${EDGE0_BIN_DIR:-$root/bin}/neon-check"
    [[ -x $check ]] || { echo "请使用通用 aarch64 发行包运行 NEON 校验。" >&2; exit 2; }
    exec "$check" 180
fi
export EDGE0_TMPDIR=${EDGE0_TMPDIR:-/var/tmp}
case ${1:-} in
    pack-w4) shift; exec python3 -X utf8 -B "$root/tools/assets/pack_w4.py" "$@" ;;
    bandwidth|w4-check|panel-check)
        name=$1; shift
        exe="${EDGE0_BIN_DIR:-$root/bin}/$name"
        [[ -x $exe ]] || { echo "请使用 aarch64 通用发行包。" >&2; exit 2; }
        if [[ $name == bandwidth ]]; then exec "$exe" "${1:-23}"; fi
        exec "$exe" ;;
    ple-q8) shift; exec python3 -X utf8 -B "$root/tools/assets/ple_q8.py" --model "${MODEL:-/storage/models/gsq}" "$@" ;;
    full|full-*) exec python3 -X utf8 -B "$root/tools/validation/tablet_full.py" "$@" ;;
    turbo|turbo-*) exec python3 -X utf8 -B "$root/tools/validation/tablet_turbo.py" "$@" ;;
esac
exec bash "$root/tools/gsq.sh" tablet "$@"
