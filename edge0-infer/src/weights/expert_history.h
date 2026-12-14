#pragma once
#include "edge0/weight_activity.h"
#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

struct ggml_tensor;
namespace edge0::weights {
// Session-local, single decode stream. No scores, bindings or expert IDs are
// returned to the executor: demand routing always comes from the model.
class ExpertHistory {
    static constexpr std::size_t max_ids = 8;
    struct Layer {
        std::int64_t observed = -1, issued = -1;
        std::array<std::int32_t,max_ids> last{}, forecast{};
        std::size_t count = 0, predicted = 0;
    };
public:
    ExpertHistory(std::size_t layers, std::size_t experts, std::size_t guesses=2,
                     std::size_t bytes_per_layer=65536)
        : layers_(layers), experts_(experts), guesses_(std::min(guesses,max_ids)),
          bytes_(std::min<std::size_t>(bytes_per_layer,256*1024)) {}

    template<class Hint> void prefetch(std::size_t index, std::int64_t pos, Hint&& hint) {
        if(index>=layers_.size() || pos<=0 || !bytes_ || !guesses_) return;
        auto& layer=layers_[index];
        if(layer.observed!=pos-1 || layer.issued==pos) return;
        layer.issued=pos;
        const auto count=std::min({guesses_,layer.count,bytes_});
        std::size_t remaining=bytes_;
        for(std::size_t i=0; i<count && remaining; ++i) {
            const auto allowance=remaining/(count-i);
            const auto id=layer.forecast[i];
            ++delta_.predicted_ids; ++layer.predicted;
            const auto used=std::min<std::size_t>(allowance,hint(id,allowance));
            if(used) { ++delta_.hinted_ids; delta_.hint_bytes+=used; remaining-=used; }
        }
    }
    void observe(std::size_t index, std::int64_t pos, const std::int32_t* ids, std::size_t count);
    void reset() { std::fill(layers_.begin(),layers_.end(),Layer{}); delta_={}; }
    PrefetchActivity take_activity() { const auto value=delta_; delta_={}; return value; }
private:
    std::vector<Layer> layers_;
    std::size_t experts_, guesses_, bytes_;
    PrefetchActivity delta_;
};

// Each contiguous CPU tensor packs experts along dimension 2. Device-only or
// incompatible projections are skipped rather than read back to the CPU.
std::size_t hint_host_expert(const std::array<ggml_tensor*,3>& projections,
                             std::int32_t expert,std::size_t budget);
void advise_host_expert(const ggml_tensor* bank,std::int32_t expert);
}
