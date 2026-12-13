#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <cstdint>
#include <optional>
#include <string_view>
#include <vector>

namespace edge0::app {
// A two-row forward is speculative even when the first argmax matches: a
// different kernel can leave a different recurrent state for later tokens.
struct DraftBatch {
    std::vector<float> logits;
    std::array<std::int32_t,2> choices{};
    std::size_t row=0;

    bool read(std::vector<float> values, std::size_t vocabulary) {
        if (!vocabulary || values.size()%2 || values.size()/2!=vocabulary ||
            !std::all_of(values.begin(),values.end(),[](float x){return std::isfinite(x);})) return false;
        for (std::size_t i=0;i<2;++i) {
            auto first=values.begin()+i*vocabulary;
            // GGML CPU argmax resolves equal maxima to the last index.
            auto best=first;
            double sum=0;
            for(auto it=first;it!=first+vocabulary;++it) {
                if(*it>=*best) best=it;
                sum+=*it;
            }
            if(!std::isfinite(static_cast<float>(sum))) return false;
            choices[i]=static_cast<std::int32_t>(best-first);
        }
        logits=std::move(values);
        return true;
    }
    bool matches(const std::vector<float>& serial, std::int32_t token) const {
        return row<2 && choices[row]==token && !serial.empty() && serial.size()==logits.size()/2 &&
            std::memcmp(serial.data(),logits.data()+row*serial.size(),serial.size()*sizeof(float))==0;
    }
};

inline bool enable_draft(const char* flag, bool host_sampling, std::size_t reused, std::size_t prompt) {
    return flag && std::string_view(flag)=="1" && !host_sampling && !reused && prompt>0 && prompt<2048;
}

// The draft pairs token i with the target residual at i-1. Only the first row is zero.
struct DraftPrefix {
    static constexpr std::size_t row_bytes=8192*sizeof(float);
    std::vector<std::int32_t> tokens;
    std::vector<std::uint8_t> previous;

    bool append(std::size_t offset, const std::vector<std::int32_t>& block,
                const std::vector<std::uint8_t>& hidden) {
        if (offset!=tokens.size() || block.empty() || offset>=2048 || block.size()>=2048-offset ||
            hidden.size()!=row_bytes*block.size()) return false;
        if (!offset) previous.resize(row_bytes,0);
        previous.insert(previous.end(),hidden.begin(),hidden.end());
        tokens.insert(tokens.end(),block.begin(),block.end());
        return true;
    }
};

inline std::int32_t verify_draft(std::optional<std::int32_t> proposal, std::int32_t target,
                                 std::size_t& verified, std::size_t& accepted) {
    if (!proposal) return target;
    ++verified;
    if (*proposal!=target) return target;
    ++accepted;
    return *proposal;
}
}
