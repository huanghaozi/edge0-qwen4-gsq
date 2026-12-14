#include "models/edge0_35b/qwen4_fusion.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

namespace edge0::models::edge0_35b::fusion {
namespace {
// The adapter validates these dimensions before graph construction.
constexpr int width = 2048, streams = 4;

void check_vector(const ggml_tensor* t, int size) {
    GGML_ASSERT(t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) && ggml_nelements(t) == size);
}

const float* input(ggml_tensor* dst, int index) {
    return static_cast<const float*>(dst->src[index]->data);
}

// Split along the embedding dimension. Each worker reduces the selected
// experts (or four streams) in the original order, even for odd thread counts.
int boundary(int n, int i, int nth) { return 16 * ((n / 16) * i / nth); }

float sigmoid(float x) { return 1.f / (1.f + std::exp(-x)); }

// exp(-x) = 2^k exp(r), |r| <= log(2)/2. Add 1.5 * 2^23 to round to an
// integer in binary32 and reuse its low bits to construct 2^k. Split ln(2)
// so the first multiplication is exact. This is only used in fast mode.
float fast_sigmoid(float x) {
    static_assert(std::numeric_limits<float>::is_iec559 && sizeof(float) == 4);
    const float z = std::clamp(-x, -87.f, 87.f);
    const float rounded = z * 1.44269504089f + 12582912.f;
    const float k = rounded - 12582912.f;
    const float r = (z - k * 0.693145751953125f) - k * 1.42860682031e-6f;
    std::uint32_t bits;
    std::memcpy(&bits, &rounded, sizeof(bits));
    bits = (bits << 23) + 0x3f800000u;
    float scale;
    std::memcpy(&scale, &bits, sizeof(scale));
    float p = 1.f / 5040.f;
    p = p * r + 1.f / 720.f;
    p = p * r + 1.f / 120.f;
    p = p * r + 1.f / 24.f;
    p = p * r + 1.f / 6.f;
    p = p * r + 0.5f;
    p = (p * r + 1.f) * r + 1.f;
    return 1.f / (1.f + scale * p);
}

template<int count, float (*activation)(float)>
void gated_sum(ggml_tensor* dst, int ith, int nth, void*) {
    const auto* x = input(dst, 0);
    const auto* logits = input(dst, 1);
    auto* out = static_cast<float*>(dst->data);
    const int n = int(dst->ne[0]);
    const int lo = boundary(n, ith, nth), hi = boundary(n, ith + 1, nth);
    for (int i = lo; i < hi; ++i) {
        float sum = x[i] * activation(logits[i]);
        for (int j = 1; j < count; ++j)
            sum += x[j*n+i] * activation(logits[j*n+i]);
        out[i] = sum * (1.f / count);
    }
}

void add_update(ggml_tensor* dst, int ith, int nth, void*) {
    const auto* residual = input(dst, 0);
    const auto* update = input(dst, 1);
    const auto* inject = input(dst, 2);
    auto* out = static_cast<float*>(dst->data);
    const int lo = boundary(width, ith, nth), hi = boundary(width, ith + 1, nth);
    for (int j = 0; j < streams; ++j) {
        const float scale = 2.f * sigmoid(inject[j]);
        for (int i = lo; i < hi; ++i)
            out[j*width+i] = residual[j*width+i] + update[i] * scale;
    }
}

void weighted_sum(ggml_tensor* dst, int ith, int nth, void*) {
    const int top = int(dst->src[0]->ne[1]);
    const auto* down = input(dst, 0);
    const auto* scores = input(dst, 1);
    auto* out = static_cast<float*>(dst->data);
    const int lo = boundary(width, ith, nth), hi = boundary(width, ith + 1, nth);
    for (int i = lo; i < hi; ++i) {
        float sum = down[i] * scores[0];
        for (int j = 1; j < top; ++j) sum += down[j*width+i] * scores[j];
        out[i] = sum;
    }
}

// Optional approximate head for the GSQ vocabulary. Preserve the byte
// alphabet, frequent Latin pieces, the main CJK range and special tokens.
constexpr int starts[] = {0, 90112, 247808};
constexpr int ends[] = {16384, 155648, 248320};
// Keep the greedy consistency check's full-vocabulary FP32 sum finite.
constexpr float excluded = -10000.f;
void expand_vocabulary(ggml_tensor* dst, int ith, int nth, void*) {
    const int lo=boundary(ends[2],ith,nth), hi=boundary(ends[2],ith+1,nth);
    auto* out=static_cast<float*>(dst->data);
    int cursor=lo;
    for(int i=0;i<3;++i) {
        const int a=std::max(lo,starts[i]), b=std::min(hi,ends[i]);
        if(a>=b) continue;
        std::fill(out+cursor,out+a,excluded);
        std::memcpy(out+a,input(dst,i)+(a-starts[i]),(b-a)*sizeof(float));
        cursor=b;
    }
    std::fill(out+cursor,out+hi,excluded);
}

template<int count>
ggml_tensor* gated(ggml_context* c, ggml_tensor* x, ggml_tensor* logits, int n, Mode mode) {
    check_vector(x, n * count);
    check_vector(logits, n * count);
    ggml_tensor* args[] = {x, logits};
    auto op = mode == Mode::fast ? gated_sum<count, fast_sigmoid> : gated_sum<count, sigmoid>;
    auto* result = ggml_custom_4d(c, GGML_TYPE_F32, n, 1, 1, 1, args, 2, op, GGML_N_TASKS_MAX, nullptr);
    return ggml_set_name(result, "gsq.fusion");
}
}

ggml_tensor* mix(ggml_context* c, ggml_tensor* x, ggml_tensor* logits, Mode mode) {
    return gated<streams>(c, x, logits, width, mode);
}

ggml_tensor* gate(ggml_context* c, ggml_tensor* x, ggml_tensor* logits, Mode mode) {
    return gated<1>(c, x, logits, 4096, mode);
}

ggml_tensor* combine(ggml_context* c, ggml_tensor* residual, ggml_tensor* update, ggml_tensor* inject) {
    check_vector(residual, width * streams);
    check_vector(update, width);
    check_vector(inject, streams);
    ggml_tensor* args[] = {residual, update, inject};
    auto* result = ggml_custom_4d(c, GGML_TYPE_F32, width, streams, 1, 1, args, 3, add_update, GGML_N_TASKS_MAX, nullptr);
    return ggml_set_name(result, "gsq.fusion");
}

ggml_tensor* experts(ggml_context* c, ggml_tensor* down, ggml_tensor* scores) {
    const int top = int(down->ne[1]);
    GGML_ASSERT(top >= 1 && top <= 8);
    check_vector(down, width * top);
    check_vector(scores, top);
    ggml_tensor* args[] = {down, scores};
    auto* result = ggml_custom_4d(c, GGML_TYPE_F32, width, 1, 1, 1, args, 2, weighted_sum, GGML_N_TASKS_MAX, nullptr);
    return ggml_set_name(result, "gsq.fusion");
}

ggml_tensor* chinese_head(ggml_context* c, ggml_tensor* w, ggml_tensor* x) {
    check_vector(x,width);
    GGML_ASSERT(w->ne[0]==width && w->ne[1]==ends[2] && ggml_is_matrix(w));
    ggml_tensor* parts[3];
    for (int i=0;i<3;++i) {
        auto* rows=ggml_view_2d(c,w,width,ends[i]-starts[i],w->nb[1],starts[i]*w->nb[1]);
        parts[i]=ggml_mul_mat(c,rows,x);
    }
    return merge_head(c,parts[0],parts[1],parts[2]);
}

ggml_tensor* merge_head(ggml_context* c, ggml_tensor* latin, ggml_tensor* cjk, ggml_tensor* special) {
    ggml_tensor* parts[] = {latin,cjk,special};
    for (int i=0;i<3;++i) check_vector(parts[i],ends[i]-starts[i]);
    auto* y=ggml_custom_4d(c,GGML_TYPE_F32,ends[2],1,1,1,parts,3,expand_vocabulary,GGML_N_TASKS_MAX,nullptr);
    return ggml_set_name(y,"gsq.zh_head");
}
}
