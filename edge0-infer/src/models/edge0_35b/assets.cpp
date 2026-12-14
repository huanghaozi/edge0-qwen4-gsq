// Modified for the independent Qwen4 GSQ CPU port; see repository NOTICE.
#include "models/edge0_35b/assets.h"
#include "exec/numa.h"
#include "models/edge0_35b/text.h"
#include "models/edge0_35b/qwen4_text.h"
#include "models/edge0_35b/output.h"
#include <cmath>
#include <cstdlib>
#include <algorithm>
#include <limits>
#include <stdexcept>
#include <set>
namespace edge0::models::edge0_35b {
bool use_ahead_prefill(const model::ModelOptions& options, std::int64_t block_tokens) {
    const auto& read=options.at("prefill_read");
    return block_tokens>1 && (read=="ahead" ||
        (read=="auto" && std::uint64_t(block_tokens)>=std::stoull(options.at("prefill_ahead_min_tokens"))));
}
namespace {
using namespace model;
struct Rejected : std::runtime_error {
    using std::runtime_error::runtime_error;
};
template <class T> const T &get(const Metadata &m, const std::string &key) {
    auto value = read_metadata<T>(m, key);
    if (!value)
        throw Rejected(value.error().message);
    return *value.value();
}
class Edge0Adapter final : public Adapter {
  public:
    Edge0Adapter() : Adapter({"base", "lora", "prerouter"}) {}
    std::string id() const override {
        return "edge0_35b";
    }
    TextDescription describe_text() const override { return edge0::models::edge0_35b::describe_text(); }
    std::unique_ptr<OutputParser> output_parser(const TextOptions& options) const override {
        return edge0::models::edge0_35b::output_parser(options);
    }
    TextResult text_format(const std::vector<Message> &messages, const TextOptions &options) const override {
        return edge0::models::edge0_35b::text_format(messages, options);
    }
    Result<WeightDescription> describe_weight_storage(const AssetView& assets,
                                                      const ModelOptions& options) const override {
        for (const auto& item : options) {
            if (item.first == "routing" && item.second != "actual" && item.second != "predicted") {
                return Error{ErrorCategory::invalid_argument, "Invalid routing mode"};
            }
            if (item.first == "lora" && item.second != "on" && item.second != "off")
                return Error{ErrorCategory::invalid_argument, "LoRA must be on or off"};
        }
        const auto option = [&](const std::string& name,const std::string& fallback) { auto it=options.find(name); return it==options.end()?fallback:it->second; };
        const auto expert_read=option("expert_read","cached");
        if(expert_read!="cached" && expert_read!="direct") return Error{ErrorCategory::invalid_argument,"Invalid expert_read option"};
        if(expert_read=="direct" && !weights::supports_direct_read()) return Error{ErrorCategory::unsupported,"Direct expert reads are unavailable"};
        const auto read_mode=expert_read=="direct"?weights::ReadMode::direct:weights::ReadMode::cached;
        const auto mode=option("experts","slots"), read=option("prefill_read","auto");
        if ((mode!="slots" && mode!="resident") || (read!="used" && read!="layer" && read!="ahead" && read!="auto"))
            return Error{ErrorCategory::invalid_argument,"Invalid experts or prefill_read option"};
        if (mode=="resident" && options.count("expert_slots"))
            return Error{ErrorCategory::invalid_argument,"expert_slots is invalid with resident experts"};
        std::size_t capacity=0, expert_count=0;
        std::optional<ModelDefinition> definition;
        auto base=assets.find("base");
        if(base==assets.end()) return Error{ErrorCategory::incompatible,"Missing weight role: base"};
        auto layers=read_metadata<std::uint32_t>(base->second.metadata,"qwen3next.block_count");
        if(!layers) return layers.error();
        if(!*layers.value()) return Error{ErrorCategory::incompatible,"Invalid block count"};
        // Android CPU has cheap segment boundaries and waits mainly for late-layer experts.
        // Metal submits and waits for each extra graph, slowing decode by 24-37%. Mac CPU
        // boundaries are cheap, but its waits occur elsewhere and splitting has no measurable effect.
#if defined(__ANDROID__)
        constexpr auto default_tail_segment="4";
#else
        constexpr auto default_tail_segment="0";
#endif
        const auto tail_segment=parse_count(option("tail_segment",default_tail_segment));
        if(!tail_segment || tail_segment.value()>*layers.value())
            return Error{ErrorCategory::invalid_argument,"tail_segment must be an integer from zero to the block count"};
        if(options.count("tail_segment") && option("routing","predicted")=="actual")
            return Error{ErrorCategory::invalid_argument,"tail_segment is invalid with actual routing"};
        if (mode=="slots") {
            definition=ModelDefinition{};
            definition->parameters["n_layer"]=*layers.value();
            for(const auto& entry:std::vector<std::pair<std::string,std::string>>{{"n_expert","expert_count"},{"top_k","expert_used_count"}}) {
                auto value=read_metadata<std::uint32_t>(base->second.metadata,"qwen3next."+entry.second);
                if(!value) return value.error();
                if(!*value.value()) return Error{ErrorCategory::incompatible,"Invalid expert metadata"};
                definition->parameters[entry.first]=*value.value();
            }
            for(std::uint32_t layer=0;layer<definition->parameters.at("n_layer");++layer)
                for(const auto* projection:{"gate","up","down"}) definition->expert_tensors.push_back({layer,projection,"blk."+std::to_string(layer)+".ffn_"+projection+"_exps.weight"});
            expert_count=definition->parameters.at("n_expert");
            const auto text=option("expert_slots",std::to_string(definition->parameters.at("top_k")));
            auto parsed=parse_count(text);
            if(!parsed || parsed.value()<definition->parameters.at("top_k") || parsed.value()>expert_count)
                return Error{ErrorCategory::invalid_argument,"expert_slots must be an integer from top_k to expert count"};
            capacity=static_cast<std::size_t>(parsed.value());
        }
        const bool lora = !options.count("lora") || options.at("lora") == "on";
        const auto routing=option("routing","predicted");
        if(routing=="predicted" && !lora)
            return Error{ErrorCategory::invalid_argument,"predicted requires lora=on"};
        WeightDescription result;
        result.resident_stages=StorageStages::both;
        result.pool_stages=StorageStages::decode;
        result.temporary_stages=StorageStages::prefill;
        result.temporary_copies=(read=="ahead" || read=="auto")?2:1;
        result.configuration = {{"routing", {"actual", "predicted"}, "predicted", false, "actual"},
                                {"lora", {"on", "off"}, "on"}, {"experts", {"slots","resident"}, "slots"},
                                {"prefill_read", {"used","layer","ahead","auto"}, "auto"},
                                {"prefill_ahead_min_tokens", {}, "3000", true},
                                {"expert_read", {"cached","direct"}, "cached"}};
        if(routing=="predicted") result.configuration.push_back({"tail_segment",{},default_tail_segment});
        if (mode=="slots") {
            result.configuration.push_back({"expert_slots",{},std::to_string(definition->parameters.at("top_k"))});
            result.pools.resize(definition->parameters.at("n_layer"));
            for (std::size_t layer=0;layer<result.pools.size();++layer) {
                auto& pool=result.pools[layer]; pool.layer=static_cast<std::uint32_t>(layer); pool.slots=capacity; pool.experts.resize(expert_count);
            }
        }
        for (const auto* role : {"base", "lora", "prerouter"}) {
            if (std::string(role) == "prerouter" && routing == "actual") continue;
            if (std::string(role) == "lora" && !lora) continue;
            auto index = assets.find(role);
            if (index == assets.end())
                return Error{ErrorCategory::incompatible, std::string("Missing weight role: ") + role};
            for (const auto& item : index->second.tensors) {
                const auto& tensor = item.second;
                ggml_type type = GGML_TYPE_COUNT;
                for (int candidate = 0; candidate < GGML_TYPE_COUNT; ++candidate) {
                    const auto t = static_cast<ggml_type>(candidate);
                    if (tensor.type == ggml_type_name(t)) { type = t; break; }
                }
                if (type == GGML_TYPE_COUNT)
                    return Error{ErrorCategory::incompatible, "Unknown tensor type: " + tensor.type};
                std::size_t dimensions = 4;
                while (dimensions > 1 && tensor.ne[dimensions - 1] == 1) --dimensions;
                if (dimensions > 3)
                    return Error{ErrorCategory::incompatible, "Resident tensor has more than three dimensions"};
                auto slice = locate_slice(tensor, 0, static_cast<std::uint64_t>(tensor.ne[dimensions - 1]));
                if (!slice) return slice.error();
                exec::Layout layout{type, {tensor.ne.begin(), tensor.ne.begin() + dimensions}};
                if (mode=="slots" && std::string(role)=="base") {
                    const auto found=std::find_if(definition->expert_tensors.begin(),definition->expert_tensors.end(),[&](const ExpertTensor& e) { return e.name==tensor.name; });
                    if(found!=definition->expert_tensors.end()) {
                        const std::size_t projection=found->projection=="gate"?0:found->projection=="up"?1:2;
                        auto& pool=result.pools.at(found->layer);
                        exec::Layout single{type,{tensor.ne[0],tensor.ne[1]}};
                        pool.projections[projection]=single;
                        for(std::size_t expert=0;expert<expert_count;++expert) {
                            auto part=locate_slice(tensor,expert,1); if(!part) return part.error();
                            auto source=part.value();
                            pool.experts[expert][projection]={source.path,source.offset,static_cast<std::size_t>(source.bytes),single,read_mode};
                        }
                        continue;
                    }
                }
                result.resident.push_back({std::string(role) + ":" + tensor.name, role, tensor.name,
                    {slice.value().path, slice.value().offset, static_cast<std::size_t>(slice.value().bytes), layout}});
            }
        }
        if (mode=="slots") for(const auto& layout:result.pools.front().projections) result.temporary.push_back({layout,expert_count});
        return result;
    }
    Result<ModelDefinition> describe_assets(const AssetView &assets) const override {
        try {
            if (!assets.count("base") || !assets.count("lora") || !assets.count("prerouter"))
                throw Rejected("missing role base, lora or prerouter");
            const auto &b = assets.at("base").metadata;
            const auto &l = assets.at("lora");
            if (get<std::string>(b, "general.architecture") != "qwen3next")
                throw Rejected("general.architecture: expected qwen3next");
            if (get<std::string>(l.metadata, "adapter.type") != "lora")
                throw Rejected("adapter.type: expected lora");
            ModelDefinition d;
            d.required_roles = {"base", "lora", "prerouter", "tokenizer", "chat_template", "generation_config"};
            auto u = [&](const char *short_name, const char *suffix) {
                std::string key = "qwen3next.";
                key += suffix;
                auto n = get<std::uint32_t>(b, key);
                if (!n)
                    throw Rejected(key + ": expected positive value");
                d.parameters[short_name] = n;
                return std::int64_t(n);
            };
            auto n_layer = u("n_layer", "block_count"), n_embd = u("n_embd", "embedding_length"),
                 n_head = u("n_head", "attention.head_count"),
                 n_head_kv = u("n_head_kv", "attention.head_count_kv"),
                 head_dim = u("head_dim", "attention.key_length"),
                 rope_dim = u("rope_dim", "rope.dimension_count"),
                 n_key_head = u("n_key_head", "ssm.group_count"),
                 n_value_head = u("n_value_head", "ssm.time_step_rank"),
                 state_dim = u("state_dim", "ssm.state_size"),
                 conv_kernel = u("conv_kernel", "ssm.conv_kernel"), n_expert = u("n_expert", "expert_count"),
                 top_k = u("top_k", "expert_used_count"), n_ff = u("n_ff", "expert_feed_forward_length"),
                 n_shared = u("n_shared", "expert_shared_feed_forward_length"),
                 interval = u("full_attention_interval", "full_attention_interval");
            auto value_length = u("value_length", "attention.value_length");
            u("inner_size", "ssm.inner_size");
            u("context_length", "context_length");
            for (const auto *key :
                 {"qwen3next.rope.freq_base", "qwen3next.attention.layer_norm_rms_epsilon"}) {
                auto v = get<float>(b, key);
                if (!std::isfinite(v) || v <= 0)
                    throw Rejected(std::string(key) + ": expected finite positive value");
                d.numeric_parameters[key] = v;
            }
            if (value_length != head_dim)
                throw Rejected("qwen3next.attention.value_length: must equal key_length");
            if (n_value_head != 2 * n_key_head)
                throw Rejected("qwen3next.ssm.time_step_rank: must equal twice group_count");
            if (top_k > n_expert)
                throw Rejected("qwen3next.expert_used_count: exceeds expert_count");
            if (rope_dim > head_dim)
                throw Rejected("qwen3next.rope.dimension_count: exceeds key_length");
            auto n_vocab =
                static_cast<std::int64_t>(get<std::vector<std::string>>(b, "tokenizer.ggml.tokens").size());
            if (!n_vocab)
                throw Rejected("tokenizer.ggml.tokens: empty vocabulary");
            d.parameters["n_vocab"] = static_cast<std::uint64_t>(n_vocab);
            auto rank_tensor = l.tensors.find("blk.0.ffn_gate_shexp.weight.lora_a");
            if (rank_tensor == l.tensors.end())
                throw Rejected("blk.0.ffn_gate_shexp.weight.lora_a: missing LoRA rank tensor");
            auto lora_rank = rank_tensor->second.ne[1];
            if (lora_rank <= 0)
                throw Rejected("lora_rank: expected positive");
            d.parameters["lora_rank"] = static_cast<std::uint64_t>(lora_rank);
            auto product = [](std::initializer_list<std::int64_t> values, const char *key) {
                std::int64_t value = 1;
                for (auto n : values) {
                    if (n <= 0 || value > std::numeric_limits<std::int64_t>::max() / n)
                        throw Rejected(std::string(key) + ": shape product overflow");
                    value *= n;
                }
                return value;
            };
            product({head_dim, n_head, 2}, "qwen3next.attention.head_count");
            product({head_dim, n_head_kv}, "qwen3next.attention.head_count_kv");
            product({state_dim, 2 * n_key_head + n_value_head}, "qwen3next.ssm.state_size");
            product({state_dim, n_value_head}, "qwen3next.ssm.time_step_rank");
            product({2, lora_rank}, "lora_rank");
            auto recurrent = b.find("qwen3next.attention.recurrent_layers");
            const std::vector<bool> *flags = nullptr;
            if (recurrent != b.end()) {
                flags = &get<std::vector<bool>>(b, recurrent->first);
                if (flags->size() != static_cast<std::size_t>(n_layer))
                    throw Rejected(recurrent->first + ": length mismatch");
            }
            auto add = [&](const std::string &role, const std::string &name, const std::string &type,
                           std::initializer_list<std::int64_t> shape) {
                TensorRequirement req{role, name, type, {{1, 1, 1, 1}}};
                product(shape, name.c_str());
                std::copy(shape.begin(), shape.end(), req.shape.begin());
                d.tensors.push_back(std::move(req));
            };
            add("base", "token_embd.weight", "q4_1", {n_embd, n_vocab});
            add("base", "output.weight", "q4_1", {n_embd, n_vocab});
            add("base", "output_norm.weight", "f32", {n_embd});
            for (std::int64_t i = 0; i < n_layer; ++i) {
                bool attn = (i + 1) % interval == 0;
                if (flags && (*flags)[static_cast<std::size_t>(i)] == attn)
                    throw Rejected(
                        "qwen3next.attention.recurrent_layers: inconsistent with full_attention_interval");
                d.layer_groups[attn ? "attention" : "deltanet"].push_back(static_cast<std::uint32_t>(i));
                auto prefix = "blk." + std::to_string(i) + ".";
                auto a = [&](const std::string &name, const std::string &type,
                             std::initializer_list<std::int64_t> dims) {
                    add("base", prefix + name, type, dims);
                };
                auto paired = [&](const std::string &name, std::int64_t in, std::int64_t out,
                                  std::int64_t rank) {
                    a(name, "q4_1", {in, out});
                    add("lora", prefix + name + ".lora_a", "f16", {in, rank});
                    add("lora", prefix + name + ".lora_b", "f16", {rank, out});
                };
                a("attn_norm.weight", "f32", {n_embd});
                a("post_attention_norm.weight", "f32", {n_embd});
                if (attn) {
                    paired("attn_q.weight", n_embd, head_dim * n_head * 2, lora_rank);
                    paired("attn_k.weight", n_embd, head_dim * n_head_kv, lora_rank);
                    paired("attn_v.weight", n_embd, head_dim * n_head_kv, lora_rank);
                    paired("attn_output.weight", head_dim * n_head, n_embd, lora_rank);
                    a("attn_q_norm.weight", "f32", {head_dim});
                    a("attn_k_norm.weight", "f32", {head_dim});
                } else {
                    paired("attn_qkv.weight", n_embd, state_dim * (2 * n_key_head + n_value_head), lora_rank);
                    paired("attn_gate.weight", n_embd, state_dim * n_value_head, lora_rank);
                    paired("ssm_ba.weight", n_embd, 2 * n_value_head, 2 * lora_rank);
                    paired("ssm_out.weight", state_dim * n_value_head, n_embd, lora_rank);
                    a("ssm_conv1d.weight", "f32", {conv_kernel, state_dim * (2 * n_key_head + n_value_head)});
                    a("ssm_dt.bias", "f32", {n_value_head});
                    a("ssm_a", "f32", {n_value_head});
                    a("ssm_norm.weight", "f32", {state_dim});
                }
                a("ffn_gate_inp.weight", "f32", {n_embd, n_expert});
                for (const auto *projection : {"gate", "up", "down"}) {
                    auto name = std::string("ffn_") + projection + "_exps.weight";
                    bool down = std::string(projection) == "down";
                    a(name, "q4_1", {down ? n_ff : n_embd, down ? n_embd : n_ff, n_expert});
                    d.expert_tensors.push_back({static_cast<std::uint32_t>(i), projection, prefix + name});
                }
                paired("ffn_gate_shexp.weight", n_embd, n_shared, lora_rank);
                paired("ffn_up_shexp.weight", n_embd, n_shared, lora_rank);
                paired("ffn_down_shexp.weight", n_shared, n_embd, lora_rank);
                a("ffn_gate_inp_shexp.weight", "f32", {n_embd});
            }
            const auto& pr=assets.at("prerouter").metadata;
            const auto& owners=get<std::vector<std::uint32_t>>(pr,"prerouter.owners");
            const auto hidden=get<std::uint32_t>(pr,"prerouter.feed_forward_length");
            if(get<std::uint32_t>(pr,"prerouter.top_k")!=top_k)
                throw Rejected("prerouter.top_k: must equal expert_used_count");
            if(owners.empty() || owners.front()>=n_layer-1 || owners.size()!=std::size_t(n_layer-1-owners.front()))
                throw Rejected("prerouter.owners: expected contiguous owners ending at n_layer-2");
            if(!hidden) throw Rejected("prerouter.feed_forward_length: expected positive");
            // Fixed published profiles; synthetic shapes retain explicit metadata.
            if((n_layer==40 && (owners.front()!=6 || hidden!=512)) ||
               (n_layer==8 && (owners.front()!=1 || hidden!=16)))
                throw Rejected("prerouter.owners/feed_forward_length: profile mismatch");
            d.parameters["prerouter_first_owner"]=owners.front();
            d.parameters["prerouter_hidden"]=hidden;
            for(std::size_t j=0;j<owners.size();++j) {
                if(owners[j]!=owners.front()+j) throw Rejected("prerouter.owners: noncontiguous owners");
                const auto prefix="blk."+std::to_string(owners[j])+".prerouter_";
                add("prerouter",prefix+"fc1.weight","f16",{n_embd+2*n_expert,hidden});
                add("prerouter",prefix+"fc2.weight","f16",{hidden,n_expert});
                add("prerouter",prefix+"linear_init.weight","f16",{n_embd+2*n_expert,n_expert});
            }
            d.vocabulary_size=d.parameters.at("n_vocab");
            d.context_length=d.parameters.at("context_length");
            d.layer_count=d.parameters.at("n_layer");
            d.expert_count=d.parameters.at("n_expert");
            d.experts_per_token=d.parameters.at("top_k");
            d.layer_groups.try_emplace("attention");
            d.layer_groups.try_emplace("deltanet");
            for (auto& tensor : d.expert_tensors) tensor.experts=d.expert_count;
            return d;
        } catch (const Rejected &e) {
            return Error{ErrorCategory::incompatible, e.what()};
        }
    }
};
// The published GSQ profile has a merged GDN projection and heterogeneous expert types.
// Check each dimension independently of the file rather than treating the GGUF as its own schema.
class Qwen4Adapter final : public Adapter {
public:
    Qwen4Adapter() : Adapter({"base", "ple", "prerouter?"}) {}
    std::string id() const override { return "qwen4_gsq"; }
    TextDescription describe_text() const override { return qwen4_describe_text(); }
    TextResult text_format(const std::vector<Message>& m,const TextOptions& o) const override { return qwen4_text_format(m,o); }
    std::unique_ptr<OutputParser> output_parser(const TextOptions& o) const override { return edge0_35b::output_parser(o); }
    Result<ModelDefinition> describe_assets(const AssetView& assets) const override {
        try {
            const auto& b=assets.at("base").metadata;
            if(get<std::string>(b,"general.architecture")!="qwen4exp") throw Rejected("expected qwen4exp base");
            const std::string arch="qwen4exp.";
            ModelDefinition d;
            d.required_roles={"base","ple","model","provenance","chat_template"};
            auto scalar=[&](const char* key, const char* parameter, uint32_t expected) {
                const auto v=get<uint32_t>(b,arch+key);
                if(v!=expected) throw Rejected("unsupported GSQ profile: "+arch+key);
                d.parameters[parameter]=v;
            };
            scalar("block_count","all_layers",41); scalar("nextn_predict_layers","nextn",1);
            scalar("hyper_connection.count","hc",4); scalar("hyper_connection.low_rank","hc_low_rank",256);
            scalar("embedding_length","n_embd",2048); scalar("attention.head_count","n_head",16);
            scalar("attention.head_count_kv","n_head_kv",2); scalar("attention.key_length","head_dim",256);
            scalar("attention.value_length","value_length",256); scalar("rope.dimension_count","rope_dim",64);
            scalar("ssm.group_count","n_key_head",16); scalar("ssm.time_step_rank","n_value_head",32);
            scalar("ssm.state_size","state_dim",128); scalar("ssm.inner_size","inner_size",4096);
            scalar("ssm.conv_kernel","conv_kernel",4); scalar("expert_count","n_expert",256);
            scalar("expert_used_count","top_k",8); scalar("expert_feed_forward_length","n_ff",512);
            scalar("expert_shared_feed_forward_length","n_shared",512); scalar("full_attention_interval","interval",4);
            scalar("ple.conv_kernel","ple_kernel",4); scalar("ple.ngram_size","ple_gram",3);
            scalar("ple.heads_per_ngram","ple_per_gram",8); scalar("embedding_length_per_layer_input","ple_dim",128);
            scalar("attention.indexer.head_count","idx_heads",4); scalar("attention.indexer.key_length","idx_dim",128);
            scalar("attention.indexer.top_k","idx_budget",2048);
            d.parameters["n_layer"]=d.layer_count=40; d.expert_count=256; d.experts_per_token=8;
            d.parameters["context_length"]=d.context_length=get<uint32_t>(b,arch+"context_length");
            d.parameters["n_vocab"]=d.vocabulary_size=get<std::vector<std::string>>(b,"tokenizer.ggml.tokens").size();
            d.parameters["ple_eos"]=get<uint32_t>(b,arch+"ple.eos_token_id");
            if(!d.context_length || d.context_length>INT32_MAX || d.vocabulary_size!=248320 || d.parameters.at("ple_eos")>=d.vocabulary_size)
                throw Rejected("invalid context, vocabulary or PLE EOS");
            for(const char* k:{"rope.freq_base","attention.layer_norm_rms_epsilon"}) {
                const auto v=get<float>(b,arch+k); if(!(v>0 && std::isfinite(v))) throw Rejected(arch+k);
                d.numeric_parameters[arch+k]=v;
            }
            if(get<std::vector<int32_t>>(b,arch+"ple.layers")!=std::vector<int32_t>{1} ||
               get<std::vector<int32_t>>(b,arch+"rope.dimension_sections")!=std::vector<int32_t>{11,11,10,0}) throw Rejected("unsupported PLE layers or mRoPE sections");
            const auto offsets=get<std::vector<uint64_t>>(b,arch+"ple.head_offsets");
            const auto vocabs=get<std::vector<uint64_t>>(b,arch+"ple.head_vocab_sizes");
            if(offsets.size()!=16 || vocabs.size()!=16 || get<std::vector<uint64_t>>(b,arch+"ple.layer_multipliers").size()!=3) throw Rejected("invalid PLE hash metadata");
            auto table=assets.at("ple").tensors.find("per_layer_token_embd.weight");
            if(table==assets.at("ple").tensors.end() || assets.at("ple").tensors.size()!=1 ||
               (table->second.type!="f16" && table->second.type!="q8_0") ||
               table->second.ne!=std::array<int64_t,4>{128,160003584,1,1})
                throw Rejected("expected a complete external F16 or Q8_0 per_layer_token_embd.weight");
            for(size_t h=0;h<16;h++) if(!vocabs[h] || vocabs[h]>INT32_MAX || offsets[h]>INT32_MAX-vocabs[h] || offsets[h]+vocabs[h]>uint64_t(table->second.ne[1])) throw Rejected("invalid PLE row range");
            d.tensors.push_back({"ple",table->first,table->second.type,table->second.ne});
            std::string prefix;
            auto add=[&](std::string name, std::array<int64_t,4> dims, const char* required=nullptr) {
                name=prefix+name;
                const auto it=assets.at("base").tensors.find(name);
                if(it==assets.at("base").tensors.end()) throw Rejected("missing base:"+name);
                const auto& t=it->second;
                static const std::vector<std::string> supported={"f32","f16","bf16","iq1_m","iq1_s","iq2_s","iq2_xs","iq2_xxs","iq3_s","iq3_xxs","iq4_xs","q4_K","q5_K","q6_K","q8_0"};
                if((required && t.type!=required) || std::find(supported.begin(),supported.end(),t.type)==supported.end()) throw Rejected("unsupported "+name+" type: "+t.type);
                if(t.ne!=dims) throw Rejected("unexpected dimensions: "+name);
                d.tensors.push_back({"base",name,t.type,dims});
            };
            add("token_embd.weight",{2048,248320,1,1},"bf16"); add("output.weight",{2048,248320,1,1});
            add("output_hc_norm.weight",{8192,1,1,1},"f32"); add("output_hc_down.weight",{8192,256,1,1}); add("output_hc_up.weight",{256,8192,1,1});
            const auto rec=get<std::vector<bool>>(b,arch+"attention.recurrent_layers");
            const auto ratio=get<std::vector<int32_t>>(b,arch+"attention.compress_ratios");
            if(rec.size()!=41 || ratio.size()!=41) throw Rejected("invalid layer flags");
            for(int l=0;l<=40;l++) {
                prefix="blk."+std::to_string(l)+".";
                const bool linear=l<40 && (l+1)%4!=0;
                if(linear!=rec[l] || ratio[l]!=(linear?0:4)) throw Rejected("unsupported recurrent/compression schedule");
                if(l<40) d.layer_groups[linear?"deltanet":"attention"].push_back(l);
                for(std::string m:{"hc_attn_","hc_ffn_"}) { add(m+"norm.weight",{8192,1,1,1},"f32"); add(m+"down_inject.weight",{8192,260,1,1}); add(m+"up.weight",{256,8192,1,1}); }
                if(linear) {
                    add("attn_qkv_gate.weight",{2048,12288,1,1}); add("ssm_beta_alpha.weight",{2048,64,1,1}); add("ssm_out.weight",{4096,2048,1,1});
                    add("ssm_conv1d.weight",{4,8192,1,1},"f32"); add("ssm_a",{32,1,1,1},"f32"); add("ssm_dt.bias",{32,1,1,1},"f32"); add("ssm_norm.weight",{128,1,1,1},"f32");
                } else {
                    add("attn_q.weight",{2048,8192,1,1}); add("attn_k.weight",{2048,512,1,1}); add("attn_v.weight",{2048,512,1,1}); add("attn_output.weight",{4096,2048,1,1});
                    for(std::string s:{"q","k"}) { add("attn_"+s+"_norm.weight",{256,1,1,1},"f32"); add("indexer."+s+"_norm.weight",{128,1,1,1},"f32"); add("indexer."+s+"_proj.weight",{2048,s=="k"?128:512,1,1}); }
                }
                if(l==1) {
                    for(std::string s:{"conv","key","query"}) add("ple_norm_"+s+".weight",{8192,1,1,1},"f32");
                    add("ple_conv1d.weight",{4,8192,1,1},"bf16"); add("ple_key.weight",{2048,8192,1,1}); add("ple_value.weight",{2048,2048,1,1});
                }
                add("ffn_gate_inp.weight",{2048,256,1,1},"f32"); add("ffn_gate_inp_shexp.weight",{2048,1,1,1},"f32");
                for(std::string s:{"gate","up","down"}) {
                    const int a=s=="down"?512:2048, z=s=="down"?2048:512;
                    add("ffn_"+s+"_shexp.weight",{a,z,1,1}); add("ffn_"+s+"_exps.weight",{a,z,256,1});
                    if(l<40) d.expert_tensors.push_back({uint32_t(l),s,prefix+"ffn_"+s+"_exps.weight",256});
                }
            }
            add("nextn.eh_proj.weight",{4096,2048,1,1}); add("nextn.enorm.weight",{2048,1,1,1},"f32"); add("nextn.hnorm.weight",{8192,1,1,1},"f32");
            add("nextn.hc_head_norm.weight",{8192,1,1,1},"f32"); add("nextn.hc_head_down.weight",{8192,256,1,1}); add("nextn.hc_head_up.weight",{256,8192,1,1});
            if(assets.count("prerouter")) {
                const auto& head=assets.at("prerouter");
                const auto& meta=head.metadata;
                if(head.file.filename!="prerouter.gguf" || get<std::string>(meta,"general.architecture")!="qwen4exp" ||
                   get<std::string>(meta,"general.type")!="prerouter" ||
                   get<std::string>(meta,"prerouter.base_sha256")!=assets.at("base").file.sha256)
                    throw Rejected("prerouter.gguf: incompatible architecture, type or base SHA-256");
                const auto owners=get<std::vector<uint32_t>>(meta,"prerouter.owners");
                const auto previous=get<std::string>(meta,"prerouter.previous_layer");
                if(previous!="owner" && previous!="target") throw Rejected("invalid prerouter.previous_layer");
                if(owners.size()!=33 || get<uint32_t>(meta,"prerouter.top_k")!=8 ||
                   get<uint32_t>(meta,"prerouter.feed_forward_length")!=512 ||
                   get<uint32_t>(meta,"prerouter.lora_rank")!=0 || get<float>(meta,"prerouter.lora_alpha")!=0)
                    throw Rejected("unsupported Qwen4 prerouter profile");
                d.required_roles.push_back("prerouter");
                d.parameters["prerouter_first_owner"]=6;
                d.parameters["prerouter_previous_target"]=previous=="target";
                d.parameters["prerouter_hidden"]=512;
                for(uint32_t owner=6;owner<=38;++owner) {
                    if(owners[owner-6]!=owner) throw Rejected("prerouter.owners: expected layers 6..38");
                    const auto p="blk."+std::to_string(owner)+".prerouter_";
                    d.tensors.push_back({"prerouter",p+"fc1.weight","f16",{2560,512,1,1}});
                    d.tensors.push_back({"prerouter",p+"fc2.weight","f16",{512,256,1,1}});
                    d.tensors.push_back({"prerouter",p+"linear_init.weight","f16",{2560,256,1,1}});
                }
            }
            return d;
        } catch(const std::exception& e) { return Error{ErrorCategory::incompatible,e.what()}; }
    }
    static bool dense_projection(const std::string& name) {
        if(name=="output_hc_down.weight" || name=="output_hc_up.weight") return true;
        // NextN uses its own unsharded block, but shares the vocabulary projection.
        if(name.rfind("blk.",0)!=0 || name.rfind("blk.40.",0)==0) return false;
        const auto dot=name.find('.',4);
        if(dot==std::string::npos) return false;
        const auto op=name.substr(dot+1);
        return op=="attn_qkv_gate.weight" || op=="attn_q.weight" || op=="attn_k.weight" || op=="attn_v.weight" ||
               op=="attn_output.weight" || op=="ssm_out.weight" || op=="hc_attn_down_inject.weight" ||
               op=="hc_ffn_down_inject.weight" || op=="hc_attn_up.weight" || op=="hc_ffn_up.weight";
    }
    Result<WeightDescription> describe_weight_storage(const AssetView& assets,const ModelOptions& opts) const override {
        const auto tp=opts.count("tensor_parallel")?opts.at("tensor_parallel"):"off";
        const auto threads=opts.count("tp_threads")?opts.at("tp_threads"):"auto";
        if(threads!="auto") {
            const auto count=parse_count(threads);
            if(tp=="off" || !count || count.value()<1 || count.value()>256)
                return Error{ErrorCategory::invalid_argument,"tp_threads requires TP and a count from 1 to 256"};
        }
        std::set<std::string> selected;
        if(tp=="auto") {
            if(!opts.count("tp_select") || threads=="auto")
                return Error{ErrorCategory::invalid_argument,"tensor_parallel=auto requires a measured tp_select list and tp_threads"};
            const auto& names=opts.at("tp_select");
            size_t start=0;
            for(;;) {
                const auto end=names.find(',',start);
                const auto name=names.substr(start,end-start);
                if((name!="output.weight" && !dense_projection(name)) || !assets.at("base").tensors.count(name) || !selected.insert(name).second)
                    return Error{ErrorCategory::invalid_argument,"Unknown, duplicate or unsupported TP projection: "+name};
                if(end==std::string::npos) break;
                start=end+1;
            }
        } else if(opts.count("tp_select")) return Error{ErrorCategory::invalid_argument,"tp_select requires tensor_parallel=auto"};
        if(tp!="off") {
            if(tp!="head" && tp!="dense" && tp!="auto" && tp!="experts")
                return Error{ErrorCategory::invalid_argument,"tensor_parallel must be off, head, dense, experts or auto"};
            const auto numa=opts.count("numa_split")?opts.at("numa_split"):"auto";
            if(numa=="off")
                return Error{ErrorCategory::invalid_argument,"tensor_parallel requires strict numa_split"};
            if(numa!="auto") {
                auto split=exec::parse_numa_split(numa,40);
                if(!split) return split.error();
            }
            if(!assets.at("base").tensors.count("output.weight")) return Error{ErrorCategory::incompatible,"Missing output.weight"};
        }
        const auto mode=opts.count("experts")?opts.at("experts"):"resident";
        const auto routing=opts.count("routing")?opts.at("routing"):"actual";
        const bool slots=mode=="slots";
        if(tp=="experts" && !slots)
            return Error{ErrorCategory::invalid_argument,"tensor_parallel=experts requires experts=slots"};
        if(!slots && mode!="resident") return Error{ErrorCategory::invalid_argument,"experts must be resident or slots"};
        if(routing!="actual" && routing!=(slots?"learned":"history"))
            return Error{ErrorCategory::invalid_argument,"Qwen4 routing must be actual, history (resident only) or learned (slots only)"};
        if(!slots && opts.count("expert_slots")) return Error{ErrorCategory::invalid_argument,"expert_slots requires experts=slots"};
        if(!slots && opts.count("slot_policy")) return Error{ErrorCategory::invalid_argument,"slot_policy requires experts=slots"};
        if(routing!="learned" && opts.count("recent_bias")) return Error{ErrorCategory::invalid_argument,"recent_bias requires routing=learned"};
        if(routing=="learned" && !assets.count("prerouter"))
            return Error{ErrorCategory::incompatible,"routing=learned requires catalog role prerouter (prerouter.gguf)"};
        WeightDescription result;
        result.configuration={{"routing",{"actual","history","learned"},"actual"},{"experts",{"resident","slots"},"resident"},{"numa_split",{},"auto"},
                              {"tensor_parallel",{"off","head","dense","experts","auto"},"off"}};
        if(tp!="off") result.configuration.push_back({"tp_threads",{},"auto"});
        if(tp=="auto") result.configuration.push_back({"tp_select",{},""});
        if(opts.count("decode_experts")) {
            const auto k=parse_count(opts.at("decode_experts"));
            if(!k || k.value()<1 || k.value()>8 || !slots || routing!="actual" || tp!="off")
                return Error{ErrorCategory::invalid_argument,"decode_experts=1..8 needs slots, actual routing and tensor_parallel=off"};
            result.configuration.push_back({"decode_experts",{},"8"});
        }
        if(opts.count("prompt_experts")) {
            const auto cap=parse_count(opts.at("prompt_experts"));
            const auto slots_n=parse_count(opts.count("expert_slots")?opts.at("expert_slots"):"32");
            if(!slots || routing!="actual" || tp!="off" || !cap || !slots_n ||
               cap.value()<8 || cap.value()>slots_n.value())
                return Error{ErrorCategory::invalid_argument,"prompt_experts=8..expert_slots needs slots, actual routing and tensor_parallel=off"};
            result.configuration.push_back({"prompt_experts",{},"32"});
        }
        if(opts.count("decode_vocab")) {
            if(!slots || routing!="actual" || tp!="off" || assets.count("lora") ||
               (opts.at("decode_vocab")!="full" && opts.at("decode_vocab")!="zh"))
                return Error{ErrorCategory::invalid_argument,"decode_vocab=zh requires slots, actual routing, no LoRA and tensor_parallel=off"};
            result.configuration.push_back({"decode_vocab",{"full","zh"},"full"});
        }
        if(routing=="learned") {
            auto limit=parse_count(opts.count("prefetch_k")?opts.at("prefetch_k"):"2");
            if(!limit || limit.value()<1 || limit.value()>8)
                return Error{ErrorCategory::invalid_argument,"prefetch_k must be between 1 and 8"};
            result.configuration.push_back({"prefetch_k",{},"2"});
            auto bias=parse_count(opts.count("recent_bias")?opts.at("recent_bias"):"0");
            if(!bias || bias.value()>1000)
                return Error{ErrorCategory::invalid_argument,"recent_bias must be 0..1000 hundredths of a logit"};
            result.configuration.push_back({"recent_bias",{},"0"});
        }
        std::map<std::string,std::pair<uint32_t,size_t>> pooled;
        if(slots) {
            const auto* mapping=std::getenv("EDGE0_MAP_EXPERTS");
            if(mapping && std::string(mapping)=="1") return Error{ErrorCategory::invalid_argument,"EDGE0_MAP_EXPERTS=1 conflicts with experts=slots"};
            auto count=parse_count(opts.count("expert_slots")?opts.at("expert_slots"):"32");
            if(!count || count.value()<8 || count.value()>256)
                return Error{ErrorCategory::invalid_argument,"expert_slots must be an integer from 8 to 256"};
            result.configuration.push_back({"expert_slots",{},"32"});
            const auto policy=opts.count("slot_policy")?opts.at("slot_policy"):"lru";
            if(policy!="lru" && policy!="scan") return Error{ErrorCategory::invalid_argument,"slot_policy must be lru or scan"};
            result.configuration.push_back({"slot_policy",{"lru","scan"},"lru"});
            result.pools.resize(40);
            for(uint32_t layer=0;layer<result.pools.size();++layer) {
                auto& pool=result.pools[layer];
                pool.layer=layer;
                pool.slots=size_t(count.value());
                pool.scan_resistant=policy=="scan";
                pool.experts.resize(256);
                size_t projection=0;
                for(const auto* name:{"gate","up","down"})
                    pooled["blk."+std::to_string(layer)+".ffn_"+name+"_exps.weight"]={layer,projection++};
            }
        }
        for(const std::string role:{"base","prerouter"}) {
          if(role=="prerouter" && routing!="learned") continue;
          for(const auto& item:assets.at(role).tensors) {
            const auto& t=item.second;
            ggml_type type=GGML_TYPE_COUNT;
            for(int i=0;i<GGML_TYPE_COUNT;i++) if(t.type==ggml_type_name(static_cast<ggml_type>(i))) { type=static_cast<ggml_type>(i); break; }
            if(type==GGML_TYPE_COUNT) return Error{ErrorCategory::unsupported,"Unsupported weight type: "+t.type};
            auto found=pooled.find(t.name);
            if(role=="base" && found!=pooled.end()) {
                const auto [layer,projection]=found->second;
                auto& pool=result.pools[layer];
                auto& layout=pool.projections[projection];
                layout={type,{t.ne[0],t.ne[1]}};
                for(size_t id=0;id<pool.experts.size();++id) {
                    auto s=locate_slice(t,id,1); if(!s) return s.error();
                    pool.experts[id][projection]={s.value().path,s.value().offset,size_t(s.value().bytes),layout};
                }
                pooled.erase(found);
                continue;
            }
            size_t nd=4; while(nd>1 && t.ne[nd-1]==1) --nd;
            const bool shard=tp=="auto" ? selected.count(t.name)!=0 :
                tp!="off" && (t.name=="output.weight" || (tp=="dense" && dense_projection(t.name)));
            if(role=="base" && shard) {
                if(nd!=2 || t.ne[1]<=0 || t.ne[1]%2) return Error{ErrorCategory::incompatible,"Invalid row split: "+t.name};
                const auto rows=t.ne[1]/2;
                for(int lane=0;lane<2;++lane) {
                    auto part=locate_slice(t,lane*rows,rows); if(!part) return part.error();
                    const auto& s=part.value();
                    result.resident.push_back({role+":"+t.name+(lane?":right":":left"),role,t.name,
                        {s.path,s.offset,size_t(s.bytes),{type,{t.ne[0],rows}}},
                        lane?ResidentWeight::Placement::second:ResidentWeight::Placement::first});
                }
                continue;
            }
            auto s=locate_slice(t,0,t.ne[nd-1]); if(!s) return s.error();
            result.resident.push_back({role+":"+t.name,role,t.name,{s.value().path,s.value().offset,size_t(s.value().bytes),{type,{t.ne.begin(),t.ne.begin()+nd}}}});
          }
        }
        if(!pooled.empty()) return Error{ErrorCategory::incompatible,"Missing expert tensor: "+pooled.begin()->first};
        return result;
    }
};
} // namespace
const model::Adapter &qwen4_adapter() { static const Qwen4Adapter value; return value; }
const model::Adapter &adapter() {
    static const Edge0Adapter value;
    return value;
}
} // namespace edge0::models::edge0_35b
