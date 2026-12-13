#include "weights/expert_history.h"
#include "weights/expert_slots.h"
#include "tests/support/check.h"
#include <chrono>
#include <filesystem>
#include <fstream>

using namespace edge0;
using namespace edge0::weights;
int main() {
    ExpertHistory history(2,16,2,128);
    std::vector<std::int32_t> guesses;
    const auto hint=[&](std::int32_t id,std::size_t budget) {
        guesses.push_back(id); CHECK(budget==64); return budget;
    };
    const std::int32_t a[]{3,5,7}, b[]{9,7,5}, c[]{8,6,1};
    history.prefetch(0,10,hint); CHECK(guesses.empty());
    history.observe(0,10,a,3);
    history.prefetch(1,11,hint); CHECK(guesses.empty());
    history.prefetch(0,11,hint); history.prefetch(0,11,hint);
    CHECK((guesses==std::vector<std::int32_t>{3,5}));
    history.observe(0,11,b,3);
    guesses.clear(); history.prefetch(0,12,hint);
    CHECK((guesses==std::vector<std::int32_t>{7,5}));
    history.observe(0,12,c,3);
    const auto totals=history.take_activity();
    CHECK(totals.history_routes==3 && totals.predicted_ids==4 && totals.matched_ids==1);
    CHECK(totals.hinted_ids==4 && totals.hint_bytes==256 && !totals.bytes);
    CHECK(!history.take_activity().history_routes);
    guesses.clear(); history.prefetch(0,14,hint); CHECK(guesses.empty());
    history.reset(); history.prefetch(0,13,hint); CHECK(guesses.empty());
    ExpertHistory bounded(1,16,999,999999999);
    const std::int32_t many[]{0,1,2,3,4,5,6,7,8,9};
    bounded.observe(0,0,many,10);
    bounded.prefetch(0,1,[](auto,auto budget) { CHECK(budget==32768); return budget; });
    const auto cap=bounded.take_activity(); CHECK(cap.predicted_ids==8 && cap.hint_bytes==256*1024);
    ExpertHistory tiny(1,16,8,1);
    tiny.observe(0,0,many,10); tiny.prefetch(0,1,[](auto id,auto budget) { CHECK(id==0 && budget==1); return 0; });
    tiny.observe(0,1,many,10); const auto failed=tiny.take_activity();
    CHECK(failed.predicted_ids==1 && failed.matched_ids==1 && !failed.hinted_ids && !failed.hint_bytes);

    // Hint one expert in a one-slot pool, then demand a completely different
    // expert. A wrong prediction must not return a stale slot or its weights.
    const auto file=std::filesystem::temp_directory_path()/("edge0-history-"+
        std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    const float values[]{1,2,3,4,5,6};
    { std::ofstream out(file,std::ios::binary); out.write(reinterpret_cast<const char*>(values),sizeof(values)); CHECK(out); }
    auto created=platform::BackendFacility::create("CPU");
    auto facility=std::make_shared<platform::BackendFacility>(std::move(created.first));
    auto backend=exec::resolve_stages("CPU","CPU",facility).value().decode;
    Weights weights(exec::Budget(16*1024*1024));
    PoolDescription desc; desc.slots=1; desc.experts.resize(2);
    for(std::size_t p=0;p<3;++p) {
        desc.projections[p]={GGML_TYPE_F32,{1,1}};
        for(std::size_t e=0;e<2;++e) desc.experts[e][p]={file.u8string(),(3*e+p)*sizeof(float),sizeof(float),desc.projections[p]};
    }
    auto pool=ExpertPool::create_pools(weights,backend,desc).value();
    auto bytes=pool->hint_expert(0,12);
    CHECK(bytes<=12 && !weights.read_count() && pool->activity().demand==0);
    CHECK(!pool->hint_expert(2,12) && !pool->hint_expert(1,0));
    auto pending=pool->prepare({1}).value(); CHECK(!pool->hint_expert(0,12));
    auto ready=pool->await_ready(pending).value(); pending.reset();
    CHECK(ready.mapping.count(1) && !ready.mapping.count(0) && ready.activity.loads==1);
    const auto reads=weights.read_count();
    CHECK(pool->hint_expert(1,12)==12 && weights.read_count()==reads);
    for(std::size_t p=0;p<3;++p) {
        float v=0; ggml_backend_tensor_get(pool->storage()->tensor(p),&v,0,sizeof(v)); CHECK(v==values[3+p]);
    }
    CHECK(!pool->close()); pool.reset();

    exec::Budget budget(16*1024*1024);
    auto resident=weights.create_storage(backend,{{{GGML_TYPE_F32,{2,1,3}},1}},exec::Purpose::resident_weights).value();
    auto write=weights.begin_write(resident,{{0,"packed",{file.u8string(),0,sizeof(values),{GGML_TYPE_F32,{2,1,3}}}}}).value();
    CHECK(!weights.fill_regions(write));
    const auto binding=weights.complete(write).value().front();
    const auto run=[&](bool enabled) {
        std::array<float,4> outputs{};
        ExpertHistory forecast(1,3,1);
        auto graph=exec::create_graph(budget,backend,exec::Phase::decode).value();
        auto view=weights.acquire_views(resident,binding).value();
        CHECK(!graph->bind_weights(view.tensor,backend,view.use));
        auto* x=graph->input("x",{GGML_TYPE_F32,{2,1,1}}).value();
        auto* logits=graph->input("router_logits",{GGML_TYPE_F32,{3,1}}).value();
        auto* ids=ggml_top_k(graph->context(),logits,1);
        auto* y=ggml_mul_mat_id(graph->context(),view.tensor,x,ids);
        CHECK(!graph->output(y)); CHECK(!graph->output(ids));
        auto plan=exec::build_plan(graph).value();
        const std::array<ggml_tensor*,3> projections{view.tensor,nullptr,nullptr};
        CHECK(!hint_host_expert(projections,3,65536));
        const std::array<int,4> route{0,2,2,1};
        const float input[]{1,2};
        for(std::size_t i=0;i<route.size();++i) {
            if(i) { auto current=weights.acquire_views(resident,binding).value(); CHECK(!plan->bind_weights(current.tensor,current.use)); }
            float scores[3]{}; scores[route[i]]=7;
            CHECK(!plan->set_inputs("x",input,sizeof(input))); CHECK(!plan->set_inputs("router_logits",scores,sizeof(scores)));
            if(enabled) forecast.prefetch(0,i,[&](auto id,auto cap) { return hint_host_expert(projections,id,cap); });
            CHECK(!plan->submit()); CHECK(plan->collect_completion().value().success);
            std::int32_t actual=-1; CHECK(!plan->read_output(ids,&actual,0,sizeof(actual)) && actual==route[i]);
            if(enabled) forecast.observe(0,i,&actual,1);
            CHECK(!plan->read_output(y,&outputs[i],0,sizeof(float)));
            CHECK(outputs[i]==values[2*actual]+2*values[2*actual+1]); CHECK(!plan->end_observation());
        }
        if(enabled) { const auto p=forecast.take_activity(); CHECK(p.predicted_ids==3 && p.matched_ids==1 && p.hinted_ids==3 && p.hint_bytes==24); }
        CHECK(!plan->release_plan()); return outputs;
    };
    CHECK(run(false)==run(true)); CHECK(!weights.release_storage(resident)); CHECK(std::filesystem::remove(file));
}
