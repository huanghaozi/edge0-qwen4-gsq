// Modified for the independent Qwen4 GSQ CPU port; see repository NOTICE.
#pragma once
#include "model/adapter.h"
namespace edge0::models::edge0_35b {
const model::Adapter &adapter();
const model::Adapter &qwen4_adapter();
bool use_ahead_prefill(const model::ModelOptions&, std::int64_t block_tokens);
}
