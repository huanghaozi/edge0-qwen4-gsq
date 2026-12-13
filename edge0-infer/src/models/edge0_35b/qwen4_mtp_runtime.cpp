#include "models/edge0_35b/qwen4_mtp.h"
#include "models/api/compute.h"
#include "model/loading.h"
#include "exec/numa.h"
#include <cmath>
#include <numeric>

namespace edge0::models {
struct DraftState {
    std::shared_ptr<exec::StateStorage> key, value;
    std::size_t length=0;
};
}

namespace edge0::models::edge0_35b {
namespace {
template<class T> T take(Result<T> result) {
    if (!result) throw result.error();
    return std::move(result.value());
}
void check(exec::Status error) { if (error) throw *error; }
}

Result<std::int32_t> qwen4_mtp_draft(model::LoadedModel& model, exec::Budget& budget,
    const std::vector<std::int32_t>& tokens, const std::vector<std::uint8_t>& previous,
    std::shared_ptr<DraftState>& state) {
    // Publish only a completed append. Any failure drops the private cache before target fallback.
    auto next=std::move(state);
    constexpr std::size_t row_bytes=8192*sizeof(float);
    const auto offset=next?next->length:0;
    if (tokens.size()<=offset || tokens.size()>2048 || previous.size()!=tokens.size()*row_bytes)
        return Error{ErrorCategory::invalid_argument,"Invalid MTP history"};
    try {
        const auto backend=model.stages.decode;
        exec::NumaAllocation placement(model.numa,39);
        if (!next) {
            next=std::make_shared<DraftState>();
            for (auto* slot:{&next->key,&next->value})
                *slot=take(exec::allocate_state_storage(budget,backend,{GGML_TYPE_F16,{256,2048,2}},exec::Purpose::session_state));
        }
        const auto n=static_cast<std::int64_t>(tokens.size()-offset);
        auto graph=take(exec::create_graph(budget,backend,exec::Phase::decode,1024));
        check(graph->set_token_count(n));
        auto* ids=take(graph->input("tokens",{GGML_TYPE_I32,{n}}));
        auto* pos=take(graph->input("positions",{GGML_TYPE_I32,{n}}));
        auto* hidden=take(graph->input("previous",{GGML_TYPE_F32,{8192,n}}));
        const auto& resident=model.resident_on(backend);
        auto weight=[&](const std::string& name)->ggml_tensor* {
            auto it=resident.find("base:"+name);
            if (it==resident.end()) return nullptr;
            const auto& entry=it->second;
            auto view=take(model.weights.acquire_views(entry.storage,entry.binding,backend));
            check(graph->bind_weights(view.tensor,backend,view.use));
            return view.tensor;
        };
        DraftKV cache{take(graph->bind_states(next->key)),take(graph->bind_states(next->value)),
                      static_cast<std::int64_t>(offset)};
        DraftHead head;
        if(model.numa && resident.count("base:output.weight:left")) head=[&](ggml_tensor* x) {
            auto* left=weight("output.weight:left");
            auto* right=weight("output.weight:right");
            if(!left || !right) throw Error{ErrorCategory::incompatible,"Missing MTP output shard"};
            return exec::parallel_mm(graph->context(),left,right,x,model.numa);
        };
        auto draft=take(qwen4_mtp_reference(graph->context(),weight,ids,hidden,pos,&cache,head));
        take(graph->bind_state_write(next->key,draft.key_write));
        take(graph->bind_state_write(next->value,draft.value_write));
        auto choice=take(append_greedy(*graph,draft.logits));
        auto plan=take(exec::build_plan(graph));
        std::vector<std::int32_t> positions(tokens.size()-offset);
        std::iota(positions.begin(),positions.end(),static_cast<std::int32_t>(offset));
        check(plan->set_inputs("positions",positions.data(),positions.size()*sizeof(std::int32_t)));
        check(plan->set_inputs("tokens",tokens.data()+offset,positions.size()*sizeof(std::int32_t)));
        check(plan->set_inputs("previous",previous.data()+offset*row_bytes,positions.size()*row_bytes));
        check(plan->submit());
        if (!take(plan->collect_completion()).success)
            return Error{ErrorCategory::backend_error,"MTP compute failed"};
        GreedyOutput out{};
        check(plan->read_output(choice.token,&out.token,0,sizeof(out.token)));
        check(plan->read_output(choice.sum,&out.sum,0,sizeof(out.sum)));
        check(plan->end_observation());
        check(plan->release_plan());
        if (!std::isfinite(out.sum) || out.token<0 || out.token>=248320)
            return Error{ErrorCategory::backend_error,"Invalid MTP output"};
        next->length=tokens.size();
        state=std::move(next);
        return out.token;
    } catch (const Error& error) { return error; }
}
}
