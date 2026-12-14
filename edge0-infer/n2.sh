#!/usr/bin/env bash
# 在解压目录执行 bash n2.sh 即可。用 bash n2.sh --help 查看分项。
set -euo pipefail
root=$(cd "$(dirname "$0")" && pwd)
if [[ ${1:-} == sync ]]; then
    shift
    exec bash "$root/tools/gsq.sh" tablet --numa "$@"
fi
exec bash "$root/tools/gsq.sh" n2 "$@"
