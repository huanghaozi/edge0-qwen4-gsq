// Modified for the independent Qwen4 GSQ CPU port; see repository NOTICE.
#include "model/loading.h"
#include "models/edge0_35b/assets.h"
#include "models/edge0_35b/compute.h"
#include "tests/support/model_fixture.h"
#include "tests/support/runtime.h"
#include "models/edge0_35b/qwen4_recent.h"
#include <chrono>
#include <future>
using namespace edge0;
using test::take;
int main(int argc,char** argv) {
    auto backend=test::backend(argc,argv); const auto& adapter=models::edge0_35b::adapter();
    {
        const auto& qwen=models::edge0_35b::qwen4_adapter();
        auto assets=fixture::metadata(2,16,2);
        for(const model::ModelOptions& options:std::vector<model::ModelOptions>{
            {{"decode_experts","4"}},{{"experts","slots"},{"decode_experts","0"}},
            {{"experts","slots"},{"decode_experts","9"}},
            {{"experts","slots"},{"prompt_experts","33"}},{{"experts","slots"},{"prompt_experts","7"}},
            {{"experts","slots"},{"decode_vocab","bad"}},
            {{"experts","slots"},{"routing","learned"},{"decode_experts","4"}},
            {{"tensor_parallel","bad"}},{{"tensor_parallel","dense"},{"numa_split","off"}},
            {{"tensor_parallel","head"},{"numa_split","0:0:20"}},{{"tensor_parallel","dense"},{"numa_split","0:1:40"}},
            {{"slot_policy","scan"}},{{"experts","slots"},{"slot_policy","bad"}},
            {{"experts","slots"},{"recent_bias","1"}},
            {{"experts","slots"},{"routing","learned"},{"recent_bias","1001"}},
            {{"experts","slots"},{"routing","learned"},{"recent_bias","-1"}}}) {
            auto rejected=qwen.describe_weight_storage(assets,options);
            CHECK(!rejected && rejected.error().category==ErrorCategory::invalid_argument);
        }
        for(int layer=0;layer<40;++layer) for(auto projection:{"gate","up","down"}) {
            const auto name="blk."+std::to_string(layer)+".ffn_"+projection+"_exps.weight";
            assets["base"].tensors[name]={name,"base","dummy","f32",{1,1,256,1},{4,4,4,1024},0,1024};
        }
        model::ModelOptions opts{{"experts","slots"},{"routing","learned"}};
        auto no_lora=assets;
        no_lora.erase("lora");
        CHECK(qwen.describe_weight_storage(no_lora,{{"experts","slots"},{"expert_slots","96"},
            {"prompt_experts","96"},{"decode_experts","4"},{"decode_vocab","zh"}}));
        {
            session::StateStore s;
            using namespace models::edge0_35b;
            CHECK(!s.put("aux.checkpoint",std::make_shared<CheckpointState>()));
            CHECK(!s.put("aux.block_snapshot",std::make_shared<CheckpointState>()));
            auto first=std::make_shared<PromptExperts>();
            first->next=32;
            CHECK(!s.put("aux.qwen4_prompt_experts",first));
            CHECK(!save_state(s));
            first->next=48;
            CHECK(!copy_block_snapshot(s,false));
            s.remove("aux.qwen4_prompt_experts");
            CHECK(!s.put("aux.qwen4_prompt_experts",std::make_shared<PromptExperts>()));
            CHECK(!restore_state(s));
            CHECK(take(s.get<PromptExperts>("aux.qwen4_prompt_experts"))==first && first->next==32);
            CHECK(!copy_block_snapshot(s,true) && first->next==48);
            CHECK(!restore_state(s) && first->next==32);
        }
        auto defaults=take(qwen.describe_weight_storage(assets,opts));
        CHECK(defaults.pools.size()==40);
        CHECK(std::any_of(defaults.configuration.begin(),defaults.configuration.end(),[](const auto& item) {
            return item.name=="numa_split" && item.default_value=="auto";
        }));
        for(const auto& pool:defaults.pools) CHECK(!pool.scan_resistant);
        opts["slot_policy"]="scan"; opts["recent_bias"]="100";
        auto scan=take(qwen.describe_weight_storage(assets,opts));
        CHECK(scan.pools.size()==40);
        for(const auto& pool:scan.pools) CHECK(pool.scan_resistant);
        for(const std::string name:{"output.weight","blk.0.attn_qkv_gate.weight","blk.39.attn_k.weight",
                                    "blk.39.hc_ffn_down_inject.weight","output_hc_up.weight","blk.40.attn_q.weight"})
            assets["base"].tensors[name]={name,"base","dummy","q8_0",{64,6,1,1},{34,68,408,408},128,408,32};
        CHECK(qwen.describe_weight_storage(assets,{{"tensor_parallel","head"}}));
        CHECK(!qwen.describe_weight_storage(assets,{{"experts","slots"},{"prompt_experts","12"},{"tensor_parallel","experts"}}));
        CHECK(!qwen.describe_weight_storage(assets,{{"tensor_parallel","experts"}}));
        CHECK(qwen.describe_weight_storage(assets,{{"tensor_parallel","experts"},{"experts","slots"},{"tp_threads","8"}}));
        CHECK(!qwen.describe_weight_storage(assets,{{"tp_threads","8"}}));
        CHECK(!qwen.describe_weight_storage(assets,{{"tensor_parallel","head"},{"tp_threads","0"}}));
        CHECK(!qwen.describe_weight_storage(assets,{{"tensor_parallel","auto"},{"tp_threads","8"}}));
        model::ModelOptions measured={{"tensor_parallel","auto"},{"tp_threads","8"},{"tp_select","output_hc_up.weight"}};
        const auto chosen=take(qwen.describe_weight_storage(assets,measured));
        CHECK(std::count_if(chosen.resident.begin(),chosen.resident.end(),[](const auto& w){return w.name=="output_hc_up.weight";})==2);
        CHECK(std::count_if(chosen.resident.begin(),chosen.resident.end(),[](const auto& w){return w.name=="output.weight";})==1);
        for(const char* bad:{"","output.weight,output.weight","blk.40.attn_q.weight","blk.0.ffn_gate_exps.weight","nonexistent"}) {
            measured["tp_select"]=bad;
            CHECK(!qwen.describe_weight_storage(assets,measured));
        }
        CHECK(qwen.describe_weight_storage(assets,{{"tensor_parallel","dense"},{"numa_split","auto"}}));
        for(const std::string mode:{"resident","slots"}) for(const std::string tp:{"off","head","dense"}) {
            auto desc=take(qwen.describe_weight_storage(assets,{{"experts",mode},{"tensor_parallel",tp},{"numa_split","1:0:20"}}));
            CHECK(desc.pools.size()==(mode=="slots"?40u:0u));
            size_t shards=0,bytes=0;
            for(const auto& w:desc.resident) {
                if(w.source.layout.type!=GGML_TYPE_Q8_0) continue;
                bytes+=w.source.bytes;
                const bool split=w.name=="output.weight"?tp!="off":tp=="dense" && w.name!="blk.40.attn_q.weight";
                using Placement=model::ResidentWeight::Placement;
                if(!split) {
                    CHECK(w.id=="base:"+w.name && w.placement==Placement::layer && w.source.bytes==408);
                    continue;
                }
                const bool right=shards++%2;
                CHECK(w.id=="base:"+w.name+(right?":right":":left"));
                CHECK(w.placement==(right?Placement::second:Placement::first));
                CHECK(w.source.bytes==204 && w.source.offset==(right?332u:128u));
                CHECK(w.source.layout.dimensions==std::vector<std::int64_t>({64,3}));
            }
            CHECK(bytes==6*408 && shards==(tp=="dense"?10u:tp=="head"?2u:0u));
        }
        assets["base"].tensors.at("output.weight").ne[1]=5;
        CHECK(!qwen.describe_weight_storage(assets,{{"tensor_parallel","head"},{"numa_split","0:1:20"}}));
        std::array<float,256> logits{};
        std::fill_n(logits.begin(),8,0.75f);
        const std::vector<std::int32_t> actual{255,11}, previous{255,10};
        std::vector<std::int32_t> predicted;
        qwen4_recent_top8(logits,1.f,actual,previous,predicted);
        CHECK(predicted==std::vector<std::int32_t>({255,11,0,1,2,3,4,5}));
        CHECK(logits[255]==1.5f && logits[10]==0.5f && logits[11]==1.f);
        logits.fill(0.f);
        qwen4_recent_top8(logits,1.f,actual,{},predicted);
        CHECK(predicted[0]==11 && predicted[1]==255 && logits[10]==0.f);
    }
    for (const auto threshold:{1,2,3000,4096}) {
        model::ModelOptions options={{"prefill_read","auto"},{"prefill_ahead_min_tokens",std::to_string(threshold)}};
        CHECK(!models::edge0_35b::use_ahead_prefill(options,threshold-1));
        CHECK(models::edge0_35b::use_ahead_prefill(options,threshold)==(threshold>1));
        CHECK(models::edge0_35b::use_ahead_prefill(options,threshold+1));
        CHECK(!models::edge0_35b::use_ahead_prefill(options,1));
    }
    fixture::Temp temp; auto assets=fixture::metadata(2,16,2);
    assets["base"].metadata["qwen3next.expert_used_count"]=std::uint32_t(4);
    assets["lora"].metadata["adapter.lora.alpha"]=4.0f;
    assets["prerouter"].metadata["prerouter.top_k"]=std::uint32_t(4);
    auto definition=take(adapter.describe_assets(assets));
    for(const auto* role:{"base","lora","prerouter"}) {
        std::vector<model::TensorRequirement> tensors;
        for(const auto& tensor:definition.tensors)if(tensor.role==role)tensors.push_back(tensor);
        fixture::gguf(temp.path/(std::string(role)+".gguf"),assets.at(role).metadata,tensors);
    }
    fixture::write(temp.path/"model.json","{\"format_version\":1,\"architecture\":\"edge0_35b\"}");
    fixture::write(temp.path/"generation.json","{}");fixture::write(temp.path/"tokenizer.json","{}");
    fixture::write(temp.path/"template",fixture::read(std::filesystem::path(MOE_SOURCE_ROOT)/"tests/fixtures/models/edge0_35b/chat_template.jinja"));
    fixture::catalog(temp.path,{{"base","base.gguf"},{"lora","lora.gguf"},{"prerouter","prerouter.gguf"},{"model","model.json"},{"generation_config","generation.json"},{"tokenizer","tokenizer.json"},{"chat_template","template"}});
    exec::Budget budget(64*1024*1024);std::atomic<std::size_t> reads{0};
    model::LoadRequest request;request.directory=temp.path.string();request.device="CPU";request.before_read=[&](std::size_t){++reads;};
    for(const model::ModelOptions& options:std::vector<model::ModelOptions>{
        {{"prefill_ahead_min_tokens","0"}},{{"prefill_ahead_min_tokens","4097"}},
        {{"prefill_ahead_min_tokens","-1"}},{{"prefill_ahead_min_tokens","1.5"}},{{"prefill_ahead_min_tokens","184467440737095516160"}},
        {{"expert_slots","3"}},{{"expert_slots","17"}},{{"expert_slots","abc"}},{{"expert_slots","4.5"}},
        {{"experts","resident"},{"expert_slots","4"}},{{"experts","bad"}},{{"prefill_read","bad"}},{{"expert_read","bad"}}}) {
        request.options=options;auto rejected=model::load(request,{&adapter},budget,{{"CPU",backend}});
        CHECK(!rejected && rejected.error().category==ErrorCategory::invalid_argument);CHECK(reads==0 && budget.current()==0);
    }
    request.context=64;request.options={{"prefill_ahead_min_tokens","65"}};
    auto outside_context=model::load(request,{&adapter},budget,{{"CPU",backend}});
    CHECK(!outside_context && outside_context.error().category==ErrorCategory::invalid_argument && reads==0);
    request.context=4096;
    platform::file_testing::disable_direct_read=true;
    request.options={{"expert_read","direct"}};
    { auto unsupported=model::load(request,{&adapter},budget,{{"CPU",backend}});
      CHECK(!unsupported && unsupported.error().category==ErrorCategory::unsupported && reads==0 && budget.current()==0); }
    platform::file_testing::disable_direct_read=false;
    request.options={{"prefill_read","used"}};std::size_t required=0;
    {auto loaded=take(model::load(request,{&adapter},budget,{{"CPU",backend}}));required=loaded->estimate.total_bytes;CHECK(required==budget.current());}
    std::size_t single_temporary=0;
    {
        auto loaded=take(model::load(request,{&adapter},budget,{{"CPU",backend}}));
        CHECK(loaded->temporary && !loaded->temporary_next);
        single_temporary=loaded->estimate.temporary_bytes;
    }
    for (const auto* read:{"auto","ahead"}) {
        request.options={{"prefill_read",read},{"prefill_ahead_min_tokens","2"}};
        {
            auto loaded=take(model::load(request,{&adapter},budget,{{"CPU",backend}}));
            CHECK(loaded->temporary && loaded->temporary_next && loaded->temporary!=loaded->temporary_next);
            CHECK(loaded->estimate.temporary_bytes==2*single_temporary);
            CHECK(loaded->estimate.total_bytes==required+single_temporary);
            const auto source=loaded->pool_descriptions[0].experts[0][0];
            auto write=take(loaded->weights.begin_write(loaded->temporary,{{0,"bank0",source}}));
            CHECK(!loaded->weights.fill_regions(write));
            auto bindings=take(loaded->weights.complete(write));
            auto view=take(loaded->weights.acquire_views(loaded->temporary,bindings[0]));
            auto blocked=loaded->weights.begin_write(loaded->temporary,{{1,"protected",source}});
            CHECK(!blocked);
            auto other=take(loaded->weights.begin_write(loaded->temporary_next,{{0,"bank1",source}}));
            CHECK(!loaded->weights.fill_regions(other));CHECK(loaded->weights.complete(other));
            CHECK(!loaded->weights.release_use(view.use));
            std::atomic<std::size_t> maximum_writing{0}, observed_reads{0};
            std::atomic<bool> overlap{false}, violation{false};
            std::promise<void> saw_overlap;
            auto overlap_event=saw_overlap.get_future();
            loaded->weights.before_read=[&](std::size_t) {
                std::size_t writing=0;
                bool computing=false;
                for(const auto& bank:{loaded->temporary,loaded->temporary_next}) {
                    const auto state=take(loaded->weights.query_state(bank,0));
                    writing+=state.state==weights::RegionState::writing?1:0;
                    computing|=state.uses>0;
                    if(state.state==weights::RegionState::writing && state.uses>0) violation=true;
                }
                auto previous=maximum_writing.load();
                while(previous<writing && !maximum_writing.compare_exchange_weak(previous,writing)) {}
                if(writing && computing && !overlap.exchange(true)) saw_overlap.set_value();
                ++observed_reads;
            };
            auto states_description=take(models::edge0_35b::describe_states(loaded->assets.definition));
            auto kv=take(session::KVCache::create(budget,backend,64,states_description.kv));
            session::StateStore states;
            CHECK(!models::edge0_35b::initialize_session(loaded,*kv,states,budget, exec::Stages{backend, backend}));
            models::ForwardRequest forward{{1,2},{0,2},exec::Phase::prefill,{1},{}};
            // Keep the current bank leased until the asynchronous reader has had
            // a chance to observe it. The tiny fixture may finish in one timeslice.
            const auto confirm=backend->confirm;
            backend->confirm=[&](ggml_backend_t handle,ggml_cgraph* empty) {
                if(!overlap) {
                    const auto a=take(loaded->weights.query_state(loaded->temporary,0));
                    const auto b=take(loaded->weights.query_state(loaded->temporary_next,0));
                    if ((a.uses && b.state==weights::RegionState::writing) ||
                        (b.uses && a.state==weights::RegionState::writing))
                        CHECK(overlap_event.wait_for(std::chrono::seconds(5))==std::future_status::ready);
                }
                return confirm(handle,empty);
            };
            auto result=models::edge0_35b::forward(loaded,forward,*kv,states,budget);
            backend->confirm=confirm;
            if(!result) std::cerr<<result.error().message<<"\n";
            CHECK(result); auto& output=result.value();
            CHECK(output->completion().success);
            CHECK(!output->end_observation());
            CHECK(observed_reads>0 && maximum_writing==1 && overlap && !violation);
            loaded->weights.before_read={};
            models::edge0_35b::release_session(loaded,*kv,states);
            std::cout<<read<<": maximum writing banks=1; active compute bank never written\n";
        }
        reads=0;exec::Budget ahead_short(required+single_temporary-1);
        auto ahead_rejected=model::load(request,{&adapter},ahead_short,{{"CPU",backend}});
        CHECK(!ahead_rejected && ahead_rejected.error().category==ErrorCategory::budget_exceeded && reads==0);
    }
    request.options={{"prefill_read","used"}};
    reads=0;exec::Budget insufficient(required-1);
    auto rejected=model::load(request,{&adapter},insufficient,{{"CPU",backend}});
    CHECK(!rejected && rejected.error().category==ErrorCategory::budget_exceeded && reads==0 && insufficient.current()==0);
    std::cout<<"T8: all invalid options rejected before payload reads; one-byte admission rejection\n";
}
