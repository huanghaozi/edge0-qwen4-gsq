#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
model=$(realpath "${1:?usage: bash tools/qwen4_n2.sh /storage/tmp/assets}")
shift
[[ $(uname -m) == aarch64 && -d /storage/tmp && -w /storage/tmp ]] || exit 2
for flag in sve2 asimddp i8mm bf16; do
    grep -qw "$flag" /proc/cpuinfo || { echo "missing CPU feature: $flag" >&2; exit 2; }
done
export TMPDIR=/storage/tmp PYTHONDONTWRITEBYTECODE=1
out=$(mktemp -d /storage/tmp/edge0-gsq.XXXXXXXX)
echo "Results: $out"
numactl -H | tee "$out/topology.txt"
# Keep the vendored source hash intact. Patch only an isolated build copy.
mkdir "$out/src"
cp -R "$root"/{cmake,src,tools,third_party,include,tests,examples,CMakeLists.txt} "$out/src/"
root="$out/src"
for name in gsq-n2 gsq-pair; do
    if command -v patch >/dev/null; then
        patch --batch -d "$root" -p1 < "$root/tools/$name.patch"
    else
        git -C "$root" apply "$root/tools/$name.patch"
    fi
done
ggml="$root/third_party/ggml"
cp "$root/tools/gsq-sve.h" "$ggml/src/ggml-cpu/arch/arm/"
cp "$root/tools/gsq-pair.h" "$ggml/src/ggml-cpu/arch/arm/"
cc -O3 -mcpu=neoverse-n2 -ffunction-sections -fdata-sections -Wl,--gc-sections \
    -I"$ggml/include" -I"$ggml/src" -I"$ggml/src/ggml-cpu" "$root/tools/gsq_kernel_check.c" -lm -o "$out/dot-check"
"$out/dot-check" 500 | tee "$out/kernel.txt"
cflags=-mtune=neoverse-n2
if [[ ${GSQ_PAIR_STATS:-0} == 1 ]]; then cflags+=' -DGGML_GSQ_PAIR_STATS=1'; fi
case ${GSQ_PAIR:-0} in
    0) ;;
    1|2|3) cflags+=" -DGGML_GSQ_PAIR=$GSQ_PAIR" ;;
    *) echo 'GSQ_PAIR: 0=off, 1=Q5, 2=experts, 3=both' >&2; exit 2 ;;
esac
if [[ ${GSQ_Q5:-0} == 1 ]]; then cflags+=' -DGGML_GSQ_Q5_LANES=1'; fi
if [[ ${GSQ_SVE:-0} == 1 ]]; then
    grep -q 'candidate=SVE2' "$out/kernel.txt" || exit 2
    cflags+=' -DGGML_GSQ_N2=1'
fi
cmake -S "$root" -B "$out/build" -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF \
    -DMOE_BUILD_TESTS=OFF -DMOE_BUILD_EXAMPLES=OFF -DGGML_NATIVE=OFF -DGGML_OPENMP=OFF \
    -DGGML_CCACHE=OFF -DGGML_CPU_ARM_ARCH=armv9-a+dotprod+i8mm+bf16 -DCMAKE_CXX_FLAGS=-mtune=neoverse-n2 \
    -DCMAKE_C_FLAGS="$cflags"
cmake --build "$out/build" -j "${JOBS:-8}" --target edge0-infer
bin=$out/build/bin/edge0-infer
"$bin" info --verbose --probe > "$out/info.txt"
unset EDGE0_MAP_EXPERTS EDGE0_MTP
python3 "$root/tools/qwen4_bench.py" "$bin" "$model" "$out" --split "${SPLIT:-0:1:20}" --threads "${THREADS:-16}" "$@"
