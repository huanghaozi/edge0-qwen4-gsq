#pragma once
#include "models/edge0_35b/text.h"

namespace edge0::models::edge0_35b {
TextDescription qwen4_describe_text();
TextResult qwen4_text_format(const std::vector<Message> &, const TextOptions & = {});
}
