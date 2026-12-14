#pragma once
#include "exec/numa.h"
#include "model/loading.h"

namespace edge0::model {
inline Result<std::size_t> numa_weight_layer(const std::string& name,std::size_t layers,bool nextn=false) {
    if (!layers) return Error{ErrorCategory::incompatible,"Strict NUMA requires layers"};
    if (name.compare(0,4,"blk.") != 0)
        return name.compare(0,7,"output.")==0 || name.compare(0,7,"output_")==0 ? layers-1 : std::size_t{0};
    const auto end=name.find('.',4);
    if (end!=std::string::npos && end+1<name.size()) {
        auto layer=parse_count(name.substr(4,end-4));
        if (layer && layer.value()<layers) return static_cast<std::size_t>(layer.value());
        // The auxiliary prediction block follows the base layers and shares the output lane.
        if (nextn && layer && layer.value()==layers) return layers-1;
    }
    return Error{ErrorCategory::incompatible,"Invalid NUMA layer for tensor: "+name};
}

inline exec::Status load_numa_weights(LoadedModel& model,const WeightDescription& description) {
    if (!description.temporary.empty())
        return Error{ErrorCategory::unsupported,"Strict NUMA does not support a shared cross-layer temporary expert bank"};
    const auto layers=model.assets.definition.layer_count;
    auto split=exec::NumaSplit::create(model.options.at("numa_split"),layers,model.stages);
    if (!split) return split.error();
    if (!split.value()) return Error{ErrorCategory::invalid_argument,"Missing NUMA split"};
    model.numa=split.value();
    model.stages.numa=model.numa;
    const auto& backend=model.stages.prefill;
    const auto boundary=model.numa->layout().split;
    const auto& parameters=model.assets.definition.parameters;
    const bool nextn=parameters.count("nextn") && parameters.at("nextn")==1;
    std::map<std::pair<std::string,std::size_t>,std::vector<const ResidentWeight*>> groups;
    for (const auto& weight:description.resident) {
        auto layer=numa_weight_layer(weight.name,layers,nextn); if (!layer) return layer.error();
        using Placement=ResidentWeight::Placement;
        const bool first=weight.placement==Placement::first ||
            (weight.placement==Placement::layer && layer.value()<boundary);
        groups[{weight.role,first ? 0 : boundary}].push_back(&weight);
    }
    struct Pending { std::shared_ptr<weights::Storage> storage; std::vector<weights::LoadItem> items; };
    std::vector<Pending> pending;
    const auto bound=buffer_bound({backend},model.stages.consumption);
    for (const auto& group:groups) {
        exec::NumaAllocation scope(model.numa,group.first.second);
        auto parts=split_resident_group(group.second,bound); if (!parts) return parts.error();
        for (const auto& part:parts.value()) {
            std::vector<weights::Array> arrays;
            for (auto* weight:part) arrays.push_back({weight->source.layout,1});
            auto storage=model.weights.create_storage(backend,arrays,exec::Purpose::resident_weights);
            if (!storage) return storage.error();
            model.storages.push_back(storage.value());
            Pending load{storage.value(),{}};
            for (std::size_t i=0;i<part.size();++i) load.items.push_back({i,part[i]->id,part[i]->source});
            pending.push_back(std::move(load));
        }
    }
    model.pool_descriptions=description.pools;
    for (const auto& pool:description.pools) {
        if (pool.layer>=layers) return Error{ErrorCategory::incompatible,"Invalid NUMA layer for expert pool"};
        const bool paired=model.options.count("tensor_parallel") && model.options.at("tensor_parallel")=="experts";
        exec::NumaAllocation scope(model.numa,pool.layer,paired);
        auto created=weights::ExpertPool::create_pools(model.weights,backend,pool);
        if (!created) return created.error();
        model.pools.push_back(created.value());
    }
    // Every destination, including initially empty pools, is physically placed before I/O starts.
    for (const auto& load:pending) {
        auto planned=model.weights.plan_resident_load(load.storage,load.items); if (!planned) return planned.error();
        auto write=model.weights.begin_write(load.storage,planned.value()); if (!write) return write.error();
        if (auto e=model.weights.fill_regions(write.value())) return *e;
        auto bindings=model.weights.complete(write.value()); if (!bindings) return bindings.error();
        for (const auto& binding:bindings.value()) model.resident.emplace(binding.id,LoadedWeight{load.storage,binding});
    }
    return {};
}
}
