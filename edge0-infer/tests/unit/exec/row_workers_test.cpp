#include "exec/numa.h"
#include "exec/row_workers.h"
#include "tests/support/check.h"
#include <atomic>
#include <cmath>
#include <cstring>

using namespace edge0::exec;

static void compare(RowWorkers& workers, ggml_type type, int k, int n) {
    auto* ctx = ggml_init({8u << 20, nullptr, false});
    CHECK(ctx);
    auto* w = ggml_new_tensor_2d(ctx, type, k, 17);
    auto* a = ggml_new_tensor_2d(ctx, type, k, 7);
    auto* b = ggml_new_tensor_2d(ctx, type, k, 10);
    auto* x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
    std::vector<float> values(k*17);
    for (int i = 0; i < k*17; ++i) values[i] = std::sin(i*0.071f);
    CHECK(ggml_quantize_chunk(type, values.data(), w->data, 0, 17, k, nullptr) == ggml_nbytes(w));
    std::memcpy(a->data, w->data, ggml_nbytes(a));
    std::memcpy(b->data, static_cast<char*>(w->data) + ggml_nbytes(a), ggml_nbytes(b));
    CHECK(!parallel_mm(ctx, a, b, x, {}));
    CHECK(!workers.build(ctx, a, b, ggml_transpose(ctx, x)));
    auto* actual = workers.build(ctx, a, b, x);
    auto* expected = ggml_mul_mat(ctx, w, x);
    CHECK(actual && ggml_are_same_shape(actual, expected));
    auto* graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, actual);
    ggml_build_forward_expand(graph, expected);
    for (int pass = 0; pass < 4; ++pass) {
        for (int i = 0; i < k*n; ++i) static_cast<float*>(x->data)[i] = std::cos(i*0.011f + pass);
        CHECK(ggml_graph_compute_with_ctx(ctx, graph, pass + 1) == GGML_STATUS_SUCCESS);
        for (int i = 0; i < 17*n; ++i) {
            const float ref = static_cast<float*>(expected->data)[i];
            CHECK(std::fabs(static_cast<float*>(actual->data)[i] - ref) <= 0.001f*(1 + std::fabs(ref)));
        }
    }
    ggml_free(ctx);
}

int main() {
    ggml_cpu_init();
    auto* cpu = ggml_backend_cpu_buffer_type();
    { RowWorkers failed; CHECK(!failed.start(0, 2, cpu, [] { return false; })); }
    std::atomic<int> starts{0};
    RowWorkers workers;
    for (int side = 0; side < 2; ++side)
        CHECK(workers.start(side, 2+side, cpu, [&] { ++starts; return true; }));
    compare(workers, GGML_TYPE_Q5_K, 2048, 1);
    compare(workers, GGML_TYPE_Q5_K, 2048, 2);
    for (auto type : {GGML_TYPE_Q5_K, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0,
                      GGML_TYPE_IQ4_XS, GGML_TYPE_BF16, GGML_TYPE_F16, GGML_TYPE_F32})
        compare(workers, type, 8192, 11);
    CHECK(starts == 5);
    RowWorkers single;
    for (int side = 0; side < 2; ++side)
        CHECK(single.start(side, 1, cpu, [] { return true; }));
    compare(single, GGML_TYPE_Q5_K, 2048, 2);
    auto concurrent = std::async(std::launch::async, [&] { compare(workers, GGML_TYPE_F32, 2048, 1); });
    compare(workers, GGML_TYPE_Q5_K, 2048, 2);
    concurrent.get();
}
