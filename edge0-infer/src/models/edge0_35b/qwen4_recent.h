#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <vector>

// The target's real route becomes available one segment after its head.
// Only the scratch logits change, never either route or the FFN weights.
inline void qwen4_recent_top8(std::array<float,256>& logits, float bias,
    const std::vector<std::int32_t>& actual, const std::vector<std::int32_t>& previous,
    std::vector<std::int32_t>& prediction) {
    for(auto id:actual) logits.at(id)+=bias;
    for(auto id:previous) logits.at(id)+=0.5f*bias;
    std::array<std::int32_t,256> ids;
    std::iota(ids.begin(),ids.end(),0);
    std::partial_sort(ids.begin(),ids.begin()+8,ids.end(),[&](auto a,auto b) {
        if(std::isnan(logits[a])) return false;
        if(std::isnan(logits[b])) return true;
        return logits[a]==logits[b]?a<b:logits[a]>logits[b];
    });
    prediction.assign(ids.begin(),ids.begin()+8);
}
