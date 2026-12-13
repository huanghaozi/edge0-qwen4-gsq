#pragma once
#include "edge0/result.h"
#include "ggml.h"
#include <functional>
#include <memory>
#include <cstdint>
#include <vector>

namespace edge0::model { class LoadedModel; }
namespace edge0::exec { class Budget; }
namespace edge0::models { struct DraftState; }

namespace edge0::models::edge0_35b {
Result<std::int32_t> qwen4_mtp_draft(model::LoadedModel&, exec::Budget&,
    const std::vector<std::int32_t>& tokens, const std::vector<std::uint8_t>& previous,
    std::shared_ptr<DraftState>& state);
// Inputs are [2048,T] token embeddings and [8192,T] previous residuals.
ggml_tensor* qwen4_mtp_input(ggml_context*, ggml_tensor* embeddings, ggml_tensor* previous,
    ggml_tensor* enorm, ggml_tensor* hnorm, ggml_tensor* projection, float epsilon);

struct DraftOutput { ggml_tensor *hidden, *logits, *key_write, *value_write; };
using DraftWeights = std::function<ggml_tensor*(const std::string&)>;
using DraftHead = std::function<ggml_tensor*(ggml_tensor*)>;

struct DraftKV {
    ggml_tensor *key, *value;
    std::int64_t offset;
};
ggml_tensor* qwen4_mtp_history(ggml_context*, ggml_tensor* rows, ggml_tensor* storage, std::int64_t offset);

// Without KV, tokens/hidden cover the entire prefix. With KV, pass only new rows.
// At <=2048 tokens QSA keeps every complete pool and its tail. Longer prefixes must use the indexer.
Result<DraftOutput> qwen4_mtp_reference(ggml_context*, const DraftWeights&, ggml_tensor* tokens,
    ggml_tensor* previous, ggml_tensor* positions, const DraftKV* cache=nullptr, const DraftHead& head={});
}
