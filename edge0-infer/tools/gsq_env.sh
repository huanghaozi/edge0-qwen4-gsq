#!/usr/bin/env bash
# Source before launching compilers, Python or model tools. No fallback to /tmp.
scratch=${EDGE0_TMPDIR:-/storage/tmp}
if [[ $scratch != /* || ! -d $scratch || ! -w $scratch ]]; then
    echo "Set EDGE0_TMPDIR to a writable absolute directory (default /storage/tmp)." >&2
    exit 2
fi
umask 077
export TMPDIR="$scratch" TMP="$scratch" TEMP="$scratch" PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
