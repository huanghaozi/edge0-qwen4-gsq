#include "models/edge0_35b/qwen4_fusion.h"
#include "tests/support/check.h"
#include "ggml-cpu.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <vector>

using namespace edge0::models::edge0_35b;

int main() {
    ggml_cpu_init();
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(
        ggml_init({16u << 20, nullptr, false}), ggml_free);
    auto* c = ctx.get();
    CHECK(c);
    auto tensor = [c](int cols, int rows, float scale) {
        auto* t = ggml_new_tensor_2d(c, GGML_TYPE_F32, cols, rows);
        for (int i = 0; i < cols*rows; ++i)
            ggml_set_f32_1d(t, i, scale * std::sin(i * 0.671f + scale));
        return t;
    };
    auto* x = tensor(2048, 4, 1.2f);
    auto* scores = tensor(8, 1, 0.2f);
    auto* down = tensor(2048, 8, 7.1f);
    auto* update = tensor(2048, 1, 1.1f);
    auto* inject = tensor(4, 1, 1.6f);
    auto* logits = tensor(2048, 4, 4.5f);
    auto* ones = ggml_fill(c, tensor(4096, 1, 0.f), 1.f);
    auto* z = tensor(4096, 1, 8.f);
    auto* a = tensor(512, 8, 3.9f);
    auto* b = tensor(512, 8, 5.3f);
    auto sum = [c](ggml_tensor* t) {
        auto* y = ggml_view_1d(c, t, 2048, 0);
        for (int i = 1; i < t->ne[1]; ++i)
            y = ggml_add(c, y, ggml_view_1d(c, t, 2048, i*t->nb[1]));
        return y;
    };
    auto* weights = ggml_reshape_2d(c, scores, 1, 8);
    auto* scale = ggml_reshape_2d(c, ggml_scale(c, ggml_sigmoid(c, inject), 2.f), 1, 4);
    auto* reference = ggml_scale(c, sum(ggml_mul(c, x, ggml_sigmoid(c, logits))), 0.25f);
    auto* exact = fusion::mix(c, x, logits, fusion::Mode::exact);
    auto* fast = fusion::mix(c, x, logits, fusion::Mode::fast);
    auto* approx = fusion::gate(c, ones, z, fusion::Mode::fast);
    auto* original = ggml_sigmoid(c, z);
    std::vector<std::pair<ggml_tensor*, ggml_tensor*>> pairs = {
        {reference, exact},
        {original, fusion::gate(c, ones, z, fusion::Mode::exact)},
        {sum(ggml_mul(c, down, weights)), fusion::experts(c, down, scores)},
        {ggml_add(c, x, ggml_mul(c, ggml_repeat(c, update, x), scale)), fusion::combine(c, x, update, inject)},
        {ggml_mul(c, ggml_silu(c, a), b), ggml_swiglu_split(c, a, b)},
    };
    for(int k=1;k<8;++k) {
        auto* values=tensor(2048,k,0.67f);
        auto* probs=tensor(k,1,0.32f);
        pairs.emplace_back(sum(ggml_mul(c,values,ggml_reshape_2d(c,probs,1,k))),
                           fusion::experts(c,values,probs));
    }
    auto* graph = ggml_new_graph(c);
    for (auto pair : pairs) {
        ggml_build_forward_expand(graph, pair.first);
        ggml_build_forward_expand(graph, pair.second);
    }
    ggml_build_forward_expand(graph, fast);
    ggml_build_forward_expand(graph, approx);
    auto* latin=tensor(16384,1,0.44f);
    auto* cjk=tensor(65536,1,2.4f);
    auto* special=tensor(512,1,3.12f);
    auto* combined=fusion::merge_head(c,latin,cjk,special);
    ggml_build_forward_expand(graph,combined);
    float peak = 0.f;
    for (int threads : {1, 3, 8, 16}) {
        for (int i = 0; i < 4096; ++i)
            ggml_set_f32_1d(z, i, (i-2048) * (threads == 1 ? 0.1f : 0.0007f * threads));
        CHECK(ggml_graph_compute_with_ctx(c, graph, threads) == GGML_STATUS_SUCCESS);
        for(int i=0;i<248320;++i) {
            float expected=-10000.f;
            if(i<16384) expected=ggml_get_f32_1d(latin,i);
            if(i>=90112 && i<155648) expected=ggml_get_f32_1d(cjk,i-90112);
            if(i>=247808) expected=ggml_get_f32_1d(special,i-247808);
            CHECK(ggml_get_f32_1d(combined,i)==expected);
        }
        for (auto pair : pairs) {
            CHECK(ggml_are_same_shape(pair.first, pair.second));
            CHECK(!std::memcmp(pair.first->data, pair.second->data, ggml_nbytes(pair.first)));
        }
        for (int i = 0; i < 2048; ++i)
            CHECK(std::abs(ggml_get_f32_1d(fast,i) - ggml_get_f32_1d(reference,i)) < 4e-7f);
        for (int i = 0; i < 4096; ++i) {
            const float diff = std::abs(ggml_get_f32_1d(approx,i) - ggml_get_f32_1d(original,i));
            CHECK(diff < 2e-7f);
            peak = std::max(peak, diff);
        }
    }
    std::cout << "Qwen4 fusion exact byte comparisons passed, fast sigmoid max_abs=" << peak << '\n';
}
