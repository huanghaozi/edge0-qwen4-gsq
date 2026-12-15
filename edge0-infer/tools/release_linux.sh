#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
source "$root/tools/gsq_env.sh"
dest=$(realpath "${1:?output directory required}")
work=$(mktemp -d "$TMPDIR/edge0-release.XXXXXXXX")
echo "Build directory: $work"
arch=$(uname -m)
args=(-DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DGGML_NATIVE=OFF -DGGML_OPENMP=OFF -DGGML_CCACHE=OFF
      -DMOE_BUILD_EXAMPLES=OFF -DMOE_BUILD_TESTS=ON '-DCMAKE_EXE_LINKER_FLAGS=-static-libgcc -static-libstdc++')
case $arch in
    aarch64) args+=(-DGGML_CPU_ARM_ARCH=armv8.2-a+dotprod+fp16) ;;
    x86_64) args+=(-DCMAKE_C_FLAGS=-march=x86-64-v3 -DCMAKE_CXX_FLAGS=-march=x86-64-v3 -DGGML_AVX512=OFF) ;;
    *) exit 2 ;;
esac
build() {
    local src=$1 dir=$2
    shift 2
    cmake -S "$src" -B "$dir" -G Ninja "${args[@]}" "$@"
    cmake --build "$dir" -j "${JOBS:-3}" --target edge0-infer edge0-matrix-bench moe_test_platform moe_test_exec_runtime moe_test_exec_rows moe_test_qwen4_mtp moe_test_qwen4_fusion moe_test_edge0_35b_slots_config moe_test_model_slots_loading moe_test_exec_budget moe_test_weights_read_batch moe_test_edge0_35b_loading
}
package() {
    local dir=$1 name=edge0-gsq-linux-$2
    local pkg="$work/$name"
    mkdir -p "$pkg"/{bin,tools/assets,tests/fixtures/bench,licenses}
    cp "$dir/bin/"{edge0-infer,edge0-matrix-bench} "$pkg/bin/"
    cp "$dir/bin/moe_test_qwen4_fusion" "$pkg/bin/fusion-check"
    local march=x86-64-v3
    if [[ $arch == aarch64 ]]; then march=armv8.2-a+dotprod+fp16; fi
    "${CC:-cc}" -std=c11 -O3 -march="$march" "$root/tools/ple_q8.c" -lm -o "$pkg/bin/ple-q8"
    if [[ -f $dir/neon-check ]]; then cp "$dir/neon-check" "$pkg/bin/"; fi
    if [[ -f $dir/dot-check ]]; then cp "$dir/dot-check" "$dir/policy-check" "$pkg/bin/"; fi
    cp "$root/tools/"{gsq.sh,gsq_env.sh,gsq_single_node.py,qwen4_bench.py,fetch_gsq.py} "$pkg/tools/"
    cp "$root/tools/assets/"{qwen4_gsq,asset_common,check_assets,format_gguf,ple_q8,pack_w4}.py "$pkg/tools/assets/"
    if [[ -f $dir/gsq-pack ]]; then cp "$dir/"{gsq-pack,bandwidth,w4-check,panel-check} "$pkg/bin/"; fi
    cp -R "$root/tools/validation" "$pkg/tools/"
    cp "$root/tests/fixtures/bench/library-report-prompt-head.txt" "$pkg/tests/fixtures/bench/"
    cp "$root/../"{README.md,LICENSE,NOTICE} "$pkg/"
    cp "$root/"{n2.sh,N2.zh-CN.md,tablet.sh,tablet.zh-CN.md} "$pkg/"
    cp "$root/third_party/GGML_LICENSE" "$root/src/app/text/LICENSE.llama.cpp" "$root/third_party/nlohmann-json/LICENSE.MIT" "$pkg/licenses/"
    cp "$root/third_party/cpp-httplib/LICENSE" "$pkg/licenses/httplib-LICENSE"
    chmod 755 "$pkg/n2.sh" "$pkg/tablet.sh" "$pkg/tools/gsq.sh" "$pkg/bin/"*
    for f in "$pkg/bin/"*; do
        # Keep function names for offline perf report, without DWARF or build paths.
        if [[ $f == */edge0-infer ]]; then
            strip --strip-debug "$f"
            readelf -SW "$f" | grep ' \.symtab '
        else
            strip "$f"
        fi
        readelf -d "$f" | grep NEEDED
    done
    git -C "$root" rev-parse HEAD > "$pkg/COMMIT"
    "$pkg/n2.sh" --dry-run
    "$pkg/n2.sh" sync --dry-run
    "$pkg/tablet.sh" --dry-run
    "$pkg/tablet.sh" turbo --dry-run
    "$pkg/tablet.sh" turbo-profile --perf --dry-run
    "$pkg/tablet.sh" turbo-quality --dry-run
    "$pkg/tablet.sh" full --w4 --runs 1 --dry-run
    "$pkg/tablet.sh" full --rapid --runs 1 --dry-run
    "$pkg/tablet.sh" full-long --rapid --bank /not-read --context 8192 --max-tokens 1536 --dry-run
    "$pkg/tablet.sh" full-long --w4 --prompt-file /not-read --no-panel --dry-run
    python3 -B -S "$pkg/tools/validation/repetition.py" --help
    "$pkg/tablet.sh" full-long --rapid --bank /not-read --cases A001 B001 C001 --max-tokens 1024 --dry-run
    "$pkg/tablet.sh" full-check --rapid --no-screen --f32-router --dry-run
    "$pkg/tablet.sh" full-bank --w4 --cases A001 B001 --dry-run
    "$pkg/tablet.sh" full --dry-run
    "$pkg/tablet.sh" full-check --dry-run
    "$pkg/tablet.sh" full-quality --dry-run
    "$pkg/tablet.sh" full-profile --perf --dry-run
    "$pkg/tablet.sh" ple-q8 --dry-run
    python3 -B -S -m unittest discover -s "$pkg/tools/validation" -p 'test_tablet*.py' -q
    python3 -B -S -m unittest discover -s "$pkg/tools/validation" -p 'test_n2*.py' -q
    python3 -B -S -m unittest discover -s "$pkg/tools/validation" -p 'test_fusion*.py' -q
    tar -czf "$dest/$name.tar.gz" -C "$work" "$name"
}
mkdir "$work/src"
cp -R "$root"/{cmake,src,tools,third_party,include,tests,examples,CMakeLists.txt} "$work/src/"
patch --batch -d "$work/src" -p1 < "$root/tools/gsq-profile.patch"
base_flags='-DGGML_GSQ_PROFILE=1'
if [[ $arch == aarch64 ]]; then
    ggml="$work/src/third_party/ggml"
    arm="$ggml/src/ggml-cpu/arch/arm"
    patch --batch -d "$work/src" -p1 < "$root/tools/gsq-n2.patch"
    patch --batch -d "$work/src" -p1 < "$root/tools/gsq-panel.patch"
    cp "$root/tools/gsq-panel.h" "$ggml/src/ggml-cpu/"
    cp "$arm/quants.c" "$work/quants.n2"
    cp "$root/tools/gsq-neon.h" "$arm/"
    printf '\n#ifdef GGML_GSQ_NEON\n#include "gsq-neon.h"\n#endif\n' >> "$arm/quants.c"
    base_flags+=' -DGGML_GSQ_NEON=1'
else
    base_flags+=' -march=x86-64-v3'
fi
build "$work/src" "$work/base" "-DCMAKE_C_FLAGS=$base_flags"
if [[ $arch == aarch64 ]]; then
    "${CC:-cc}" -O3 -march=armv8.2-a+dotprod+fp16 -ffunction-sections -fdata-sections -Wl,--gc-sections \
        -I"$ggml/include" -I"$ggml/src" -I"$ggml/src/ggml-cpu" "$root/tools/gsq_neon_check.c" -lm -o "$work/base/neon-check"
    "$work/base/neon-check"
    wflags=(-O3 -march=armv8.2-a+dotprod+fp16 -ffunction-sections -fdata-sections -Wl,--gc-sections -I"$ggml/include")
    "${CC:-cc}" -std=gnu11 "${wflags[@]}" "$root/tools/gsq_pack.c" \
        "$work/base/third_party/ggml/src/libggml-base.a" -static-libgcc -lstdc++ -pthread -lm -o "$work/base/gsq-pack"
    "${CC:-cc}" -std=gnu11 "${wflags[@]}" "$root/tools/gsq_stream.c" -pthread -lm -o "$work/base/bandwidth"
    "${CXX:-c++}" -std=c++17 "${wflags[@]}" -I"$root/src" -I"$root/include" -I"$ggml/src" \
        "$root/tools/gsq_w4_check.cpp" -static-libgcc -static-libstdc++ -o "$work/base/w4-check"
    "$work/base/w4-check"
    "${CXX:-c++}" -std=c++17 "${wflags[@]}" -I"$ggml/src" -I"$ggml/src/ggml-cpu" \
        "$root/tools/gsq_panel_check.cpp" "$work/base/third_party/ggml/src/libggml-base.a" \
        -static-libgcc -static-libstdc++ -pthread -lm -o "$work/base/panel-check"
    "$work/base/panel-check"
fi
ctest --test-dir "$work/base" -R '^(moe_test_platform|moe_test_exec_runtime|moe_test_exec_rows|moe_test_qwen4_mtp|moe_test_qwen4_fusion|moe_test_edge0_35b_slots_config|moe_test_model_slots_loading|moe_test_exec_budget|moe_test_weights_read_batch|moe_test_edge0_35b_estimate)$' --no-tests=error --output-on-failure
ctest --test-dir "$work/base" -R '^moe_test_edge0_35b_slots_config$' --repeat until-fail:5 --no-tests=error --output-on-failure
"$work/base/bin/edge0-infer" info --verbose --probe
python3 -S "$root/tools/assets/qwen4_gsq.py" --help
package "$work/base" "$arch"
if [[ $arch == aarch64 ]]; then
    cp "$work/quants.n2" "$arm/quants.c"
    patch --batch -d "$work/src" -p1 < "$root/tools/gsq-pair.patch"
    ggml="$work/src/third_party/ggml"
    cp "$root/tools/"{gsq-sve,gsq-pair}.h "$ggml/src/ggml-cpu/arch/arm/"
    flags='-mcpu=neoverse-n2 -DGGML_GSQ_PAIR=3 -DGGML_GSQ_N2=1 -DGGML_GSQ_IQ3_ONLY=1 -DGGML_GSQ_PROFILE=1'
    build "$work/src" "$work/n2" -DGGML_CPU_ARM_ARCH=armv9-a+dotprod+i8mm+bf16 "-DCMAKE_C_FLAGS=$flags" "-DCMAKE_CXX_FLAGS=$flags"
    "${CC:-cc}" -O3 -mcpu=neoverse-n2 -ffunction-sections -fdata-sections -Wl,--gc-sections -I"$ggml/include" -I"$ggml/src" -I"$ggml/src/ggml-cpu" "$root/tools/gsq_kernel_check.c" -lm -o "$work/n2/dot-check"
    "${CC:-cc}" -O3 -mcpu=neoverse-n2 -DGSQ_CHECK_POLICY -ffunction-sections -fdata-sections -Wl,--gc-sections -I"$ggml/include" -I"$ggml/src" -I"$ggml/src/ggml-cpu" "$root/tools/gsq_kernel_check.c" -lm -o "$work/n2/policy-check"
    if grep -qw sve2 /proc/cpuinfo && grep -qw i8mm /proc/cpuinfo && grep -qw bf16 /proc/cpuinfo; then
        "$work/n2/dot-check"
        "$work/n2/policy-check"
        "$work/n2/bin/moe_test_exec_rows"
        "$work/n2/bin/moe_test_qwen4_fusion"
    fi
    package "$work/n2" neoverse-n2
fi
