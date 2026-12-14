#include "weights/expert_history.h"
#include "platform/memory.h"
#include "platform/mapping.h"
#include "ggml-backend.h"

namespace edge0::weights {
void advise_host_expert(const ggml_tensor* bank,std::int32_t expert) {
    if (!bank || !bank->data || !bank->buffer || !ggml_backend_buffer_is_host(bank->buffer) ||
        expert<0 || expert>=bank->ne[2] || bank->ne[3]!=1 || !ggml_is_contiguous(bank)) return;
    platform::advise_read(static_cast<const char*>(bank->data)+std::size_t(expert)*bank->nb[2],bank->nb[2]);
}
void ExpertHistory::observe(std::size_t index, std::int64_t pos, const std::int32_t* ids, std::size_t count) {
    if(index>=layers_.size()) return;
    auto& layer=layers_[index];
    if(pos<0 || !ids || !count || count>experts_) { layer={}; return; }
    if(layer.observed==pos) return;
    for(std::size_t i=0;i<count;++i) if(ids[i]<0 || std::size_t(ids[i])>=experts_) { layer={}; return; }
    ++delta_.history_routes;
    if(layer.issued==pos) for(std::size_t i=0;i<layer.predicted;++i)
        delta_.matched_ids+=std::find(ids,ids+count,layer.forecast[i])!=ids+count;

    // Promote experts selected on both consecutive steps; break ties by the
    // authoritative router's rank. Keep only a bounded prefix per layer.
    Layer next; next.observed=pos;
    for(std::size_t i=0;i<count && next.count<max_ids;++i) {
        auto end=next.last.begin()+next.count;
        if(std::find(next.last.begin(),end,ids[i])==end) next.last[next.count++]=ids[i];
    }
    std::size_t n=0;
    for(bool repeated : {true,false}) for(std::size_t i=0;i<next.count;++i) {
        auto end=layer.last.begin()+layer.count;
        const bool seen=pos>0 && layer.observed==pos-1 && std::find(layer.last.begin(),end,next.last[i])!=end;
        if(seen==repeated) next.forecast[n++]=next.last[i];
    }
    layer=next;
}

std::size_t hint_host_expert(const std::array<ggml_tensor*,3>& projections,std::int32_t expert,std::size_t budget) {
    std::size_t used=0;
    for(std::size_t p=0;p<projections.size();++p) {
        const auto* t=projections[p];
        if(!t || !t->data || !t->buffer || !ggml_backend_buffer_is_host(t->buffer) ||
           expert<0 || expert>=t->ne[2] || t->ne[3]!=1 || !ggml_is_contiguous(t)) continue;
        const auto size=std::min(t->nb[2],(budget-used)/(projections.size()-p));
        const auto* start=static_cast<const char*>(t->data)+std::size_t(expert)*t->nb[2];
        used+=platform::hint_memory(start,size);
    }
    return used;
}
}
