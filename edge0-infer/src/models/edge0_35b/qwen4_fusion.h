#pragma once
#include "ggml.h"

namespace edge0::models::edge0_35b::fusion {
enum class Mode { off, exact, fast };

// One Qwen4 decode position. The original graph handles prefill and verification.
ggml_tensor* mix(ggml_context*, ggml_tensor* normalized, ggml_tensor* logits, Mode);
ggml_tensor* combine(ggml_context*, ggml_tensor* residual, ggml_tensor* update, ggml_tensor* inject);
ggml_tensor* experts(ggml_context*, ggml_tensor* down, ggml_tensor* scores);
ggml_tensor* gate(ggml_context*, ggml_tensor* x, ggml_tensor* logits, Mode);
ggml_tensor* chinese_head(ggml_context*, ggml_tensor* weight, ggml_tensor* x);
ggml_tensor* merge_head(ggml_context*, ggml_tensor* latin, ggml_tensor* cjk, ggml_tensor* special);
}
