// Modified for the independent Qwen4 GSQ CPU port; see repository NOTICE.
#include "model/loading.h"
#include "model/numa.h"
#include "tests/support/model_fixture.h"
#include "tests/support/runtime.h"
using namespace edge0;
using test::take;
struct Fake final:model::Adapter {
    bool slots=true, split_weights=false, automatic=false;
    Fake():Adapter({"base"}){}
    std::string id()const override{return "fake";}
    model::TextDescription describe_text()const override { model::Sha256 hash;hash.update("template");return {hash.finish(),"gpt2","qwen35",false,false}; }
    model::TextResult text_format(const std::vector<model::Message>&,const model::TextOptions&)const override{return {};}
    Result<model::ModelDefinition> describe_assets(const model::AssetView&)const override {
        model::ModelDefinition d;
        d.vocabulary_size=4;d.context_length=4096;d.layer_count=2;d.expert_count=1;d.experts_per_token=1;d.required_roles={"base","chat_template"};d.tensors={{"base","a","f32",{{4,1,1,1}}}};return d;
    }
    Result<model::WeightDescription> describe_weight_storage(const model::AssetView& assets,const model::ModelOptions&)const override {
        const auto& tensor=assets.at("base").tensors.at("a");
        weights::Source source{tensor.path,tensor.offset,16,{GGML_TYPE_F32,{4}}};
        model::WeightDescription d;d.resident.push_back({"a","base","a",source});
        d.configuration={{"numa_split",{},automatic?"auto":"off"},{"tensor_parallel",{},"off"},{"tp_threads",{},"auto"}};
        if(split_weights) {
            d.resident.push_back({"b","base","blk.1.weight",source});
            using Placement=model::ResidentWeight::Placement;
            weights::Source half{tensor.path,tensor.offset,8,{GGML_TYPE_F32,{2,1}}};
            d.resident.push_back({"left","base","output.weight",half,Placement::first});
            half.offset+=half.bytes;
            d.resident.push_back({"right","base","output.weight",half,Placement::second});
        }
        if(slots) {
            weights::PoolDescription pool;pool.slots=2;
            for(auto& layout:pool.projections)layout=source.layout;
            pool.experts.resize(4);for(auto& expert:pool.experts)expert.fill(source);
            d.pools.push_back(pool);for(const auto& layout:pool.projections)d.temporary.push_back({layout,4});
        }
        return d;
    }
};
int main(int argc,char** argv) {
    auto backend=test::backend(argc,argv);Fake fake;fixture::Temp temp;
    model::Metadata metadata;metadata["tokenizer.ggml.model"]=std::string("gpt2");metadata["tokenizer.ggml.pre"]=std::string("qwen35");
    fixture::gguf(temp.path/"base.gguf",metadata,{{"base","a","f32",{{4,1,1,1}}}});
    fixture::write(temp.path/"template","template");fixture::write(temp.path/"generation.json","{}");
    fixture::write(temp.path/"model.json","{\"format_version\":1,\"architecture\":\"fake\"}");
    fixture::catalog(temp.path,{{"base","base.gguf"},{"chat_template","template"},{"generation_config","generation.json"},{"model","model.json"}});
    model::LoadRequest request;request.directory=temp.path.string();request.device="CPU";
    std::size_t reads=0;request.before_read=[&](std::size_t){++reads;};
    {
        exec::Budget budget(1024*1024);
        auto unknown=request;unknown.options["unknown-option"]="value";
        auto rejected=model::load(unknown,{&fake},budget,{{"CPU",backend}});
        CHECK(!rejected && rejected.error().category==ErrorCategory::invalid_argument);
        CHECK(rejected.error().message.find("unknown-option")!=std::string::npos);
        auto explicit_threads=request;
        explicit_threads.options["tp_threads"]="2";
        rejected=model::load(explicit_threads,{&fake},budget,{{"CPU",backend}});
        CHECK(!rejected && rejected.error().category==ErrorCategory::invalid_argument);
        CHECK(rejected.error().message.find("tp_threads")!=std::string::npos);
        CHECK(reads==0 && budget.current()==0);
    }
    {
        CHECK(take(model::numa_weight_layer("token_embd.weight",40))==0);
        CHECK(take(model::numa_weight_layer("blk.20.attn_q.weight",40))==20);
        CHECK(take(model::numa_weight_layer("output_hc_up.weight",40))==39);
        CHECK(take(model::numa_weight_layer("output.weight",40))==39);
        CHECK(take(model::numa_weight_layer("blk.40.nextn.eh_proj.weight",40,true))==39);
        CHECK(!model::numa_weight_layer("blk.40.invalid",40));
        CHECK(!model::numa_weight_layer("blk..invalid",40));
        exec::Budget budget(1024*1024);
        auto strict=request;
        for(const auto& text:{"0:1:2","0:1:1","2147483647:0:1"}) {
            fake.slots=std::string(text)=="0:1:1";
            strict.options["numa_split"]=text;
            auto rejected=model::load(strict,{&fake},budget,{{"CPU",backend}});
            CHECK(!rejected && rejected.error().category==(std::string(text)=="0:1:2" ? ErrorCategory::invalid_argument : ErrorCategory::unsupported));
            CHECK(reads==0 && budget.current()==0);
        }
        fake.slots=false;fake.split_weights=true;
        strict.options["numa_split"]="0:1:1";
        strict.options["tensor_parallel"]="head";
        strict.options["tp_threads"]="257";
        {
            auto rejected=model::load(strict,{&fake},budget,{{"CPU",backend}});
            CHECK(!rejected && reads==0 && budget.current()==0);
            CHECK(rejected.error().category==ErrorCategory::unsupported ||
                  (rejected.error().category==ErrorCategory::invalid_argument && rejected.error().message.find("tp_threads")!=std::string::npos));
        }
        strict.options["tp_threads"]="1";
        {
            auto loaded=model::load(strict,{&fake},budget,{{"CPU",backend}});
            if(loaded) {
                const auto& model=*loaded.value();
                CHECK(model.numa && model.numa==model.stages.numa);
                CHECK(model.stages.tp_threads=="1");
                CHECK(model.resident.at("a").storage!=model.resident.at("b").storage);
                CHECK(model.resident.at("left").storage==model.resident.at("a").storage);
                CHECK(model.resident.at("right").storage==model.resident.at("b").storage);
                CHECK(reads==4);
            } else {
                CHECK(loaded.error().category==ErrorCategory::unsupported && reads==0);
            }
        }
        CHECK(budget.current()==0 && !exec::NumaAllocation::current());
        fake.split_weights=false;reads=0;
    }
    {
        fake.automatic=true;
        exec::Budget budget(1024*1024);
        auto automatic=request;
        const auto detected=exec::automatic_numa_split(2,{backend,backend});
        std::cout << "Detected NUMA split: " << detected << '\n';
        if (detected=="off") {
            for (const auto& tp:{"head","dense"}) {
                automatic.options["tensor_parallel"]=tp;
                auto rejected=model::load(automatic,{&fake},budget,{{"CPU",backend}});
                CHECK(!rejected && rejected.error().category==ErrorCategory::unsupported);
                CHECK(reads==0 && budget.current()==0);
                automatic.options["numa_split"]="auto";
            }
            for (auto options:{model::ModelOptions{},model::ModelOptions{{"numa_split","auto"}}}) {
                automatic.options=options;
                auto loaded=take(model::load(automatic,{&fake},budget,{{"CPU",backend}}));
                CHECK(!loaded->numa && loaded->options.at("numa_split")=="off");
                CHECK(loaded->options.at("tp_threads")=="auto");
            }
        }
        automatic.options={{"numa_split","off"}};
        auto loaded=take(model::load(automatic,{&fake},budget,{{"CPU",backend}}));
        CHECK(!loaded->numa && loaded->options.at("numa_split")=="off");
        fake.automatic=false;reads=0;
    }
    for(bool slots:{false,true}) {
        fake.slots=slots;exec::Budget budget(1024*1024);std::size_t required=0;
        {
            auto loaded=take(model::load(request,{&fake},budget,{{"CPU",backend}})); required=loaded->estimate.total_bytes;
            CHECK(!loaded->numa && loaded->options.at("numa_split")=="off");
            CHECK(required==budget.current());CHECK(loaded->estimate.resident_bytes>0);
            CHECK((loaded->estimate.pool_bytes>0)==slots && (loaded->estimate.temporary_bytes>0)==slots);
            CHECK(loaded->pools.size()==std::size_t(slots));CHECK(bool(loaded->temporary)==slots);
            if(slots)CHECK(loaded->pools[0]->storage()->state(0)==weights::RegionState::empty);
        }
        CHECK(budget.current()==0);reads=0;exec::Budget insufficient(required-1);
        auto rejected=model::load(request,{&fake},insufficient,{{"CPU",backend}});
        CHECK(!rejected && rejected.error().category==ErrorCategory::budget_exceeded);
        CHECK(reads==0 && insufficient.current()==0);
    }
    std::cout<<"three-part admission, actual allocation and one-byte rejection passed\n";
}
