// Included inside forward.cpp's anonymous namespace after Builder.
#include "models/edge0_35b/qwen4_predict.h"

struct Qwen4Inputs {
    std::shared_ptr<exec::Backend> backend;
    int64_t n,e;
    std::vector<int32_t> outputs,pos;
    std::vector<ggml_fp16_t> mask;
    int64_t length,groups;
    std::vector<int32_t> starts;
    std::vector<ggml_fp16_t> pool_mask;
    std::vector<float> tail,embeddings;
    std::array<int32_t,2> last;
    bool decode,cancel;

    Qwen4Inputs(const std::shared_ptr<model::LoadedModel>& model,const ForwardRequest& r,
        session::KVCache& kv,session::StateStore& states) : n(r.step.n),e(r.step.e) {
        check(model->require_active());
        backend=execution_backend(model,r);
        if(model->stages.mixed() || ggml_backend_dev_type(backend->facility->device())!=GGML_BACKEND_DEVICE_TYPE_CPU)
            throw Error{ErrorCategory::unsupported,"Qwen4 GSQ requires one CPU backend"};
        const auto& d=model->assets.definition;
        if(n<=0 || size_t(n)!=r.tokens.size() || r.output_positions.empty() || e<0 || n>kv.capacity() || e>kv.capacity()-n)
            throw Error{ErrorCategory::invalid_argument,"Invalid Qwen4 forward range"};
        for(auto id:r.tokens) if(id<0 || uint64_t(id)>=d.vocabulary_size) throw Error{ErrorCategory::invalid_argument,"Token outside vocabulary"};
        pos.resize(n); std::iota(pos.begin(),pos.end(),int32_t(e));
        for(auto i:r.output_positions) { if(i>=size_t(n)) throw Error{ErrorCategory::invalid_argument,"Output position outside block"}; outputs.push_back(int32_t(i)); }
        mask=take(kv.causal_mask("attn.3.k",r.step));
        length=int64_t(mask.size()/n); groups=(e+n)/4;
        if(groups>512) {
            starts.resize(groups); pool_mask.resize(groups*n); tail.resize(length*n,0.f);
            for(int64_t g=0;g<groups;++g) starts[g]=int32_t(4*g);
            for(int64_t i=0;i<n;i++) {
                const auto live=e+i+1;
                for(int64_t g=0;g<groups;++g) pool_mask[i*groups+g]=ggml_fp32_to_fp16(g<live/4?0.f:-INFINITY);
                for(auto j=(live/4)*4;j<live;j++) tail[i*length+j]=1.f;
            }
        }
        // EOS cuts predecessors, not the current token. Previous IDs are checkpointed
        // with the dilated conv state. Read only the 16 selected PLE rows per token.
        const auto& metadata=model->assets.indexes.at("base").metadata;
        const auto& offsets=*take(model::read_metadata<std::vector<uint64_t>>(metadata,"qwen4exp.ple.head_offsets"));
        const auto& sizes=*take(model::read_metadata<std::vector<uint64_t>>(metadata,"qwen4exp.ple.head_vocab_sizes"));
        const auto& mult=*take(model::read_metadata<std::vector<uint64_t>>(metadata,"qwen4exp.ple.layer_multipliers"));
        const auto eos=int32_t(d.parameters.at("ple_eos"));
        auto st=take(states.get<DeltaState>("deltanet.41")); if(!st) throw Error{ErrorCategory::conflict,"Missing PLE state"};
        last={eos,eos};
        if(e) ggml_backend_tensor_get(st->recurrent->tensor(),last.data(),0,sizeof(last));
        const auto& t=model->assets.indexes.at("ple").tensors.at("per_layer_token_embd.weight");
        auto file=take(model->weights.indexed_rows(t.path));
        const auto identity=take(file->identity());
        const auto type=t.type=="q8_0"?GGML_TYPE_Q8_0:GGML_TYPE_F16;
        const auto unpack=ggml_get_type_traits(type)->to_float;
        alignas(64) std::array<unsigned char,256> packed;
        if(!unpack || t.nb[1]!=ggml_row_size(type,128) || t.nb[1]>packed.size())
            throw Error{ErrorCategory::incompatible,"Invalid PLE row layout"};
        embeddings.resize(size_t(n)*2048);
        // Queue independent, scattered pages ahead of exact reads. No speculative
        // embedding values are used; preserve the original head and token order.
        std::array<uint64_t,128> pending{};
        size_t used=0;
        for(int64_t i=0;i<n;i++) {
            const auto tok=r.tokens[i]; uint64_t hash=uint64_t(tok)*mult[0];
            for(size_t g=0;g<2;g++) {
                const auto prev=g==0?last[0]:(last[0]==eos?eos:last[1]); hash^=uint64_t(prev)*mult[g+1];
                for(size_t j=0;j<8;j++) { const auto h=g*8+j,row=hash%sizes[h]+offsets[h];
                    if(row>=uint64_t(t.ne[1])) throw Error{ErrorCategory::incompatible,"Invalid PLE index"};
                    pending[used++]=t.offset+row*t.nb[1];
                }
            }
            last={tok,last[0]};
            if(used==pending.size() || i+1==n) {
                if(const char* flag=std::getenv("EDGE0_GSQ_PLE");
                   flag && flag[0]=='1' && !flag[1] && n==1 && r.phase==exec::Phase::decode && !model->numa) {
                    alignas(64) std::array<unsigned char,16*256> slab;
                    check(model->weights.read_scattered(file,identity,pending.data(),used,slab.data(),t.nb[1]));
                    for(size_t j=0;j<used;++j)
                        unpack(slab.data()+j*t.nb[1],embeddings.data()+j*128,128);
                    used=0;
                    continue;
                }
#ifdef __linux__
                for(size_t j=0;j<used;++j) file->hint(pending[j],t.nb[1]);
#endif
                const size_t start=size_t(i+1)*16-used;
                for(size_t j=0;j<used;++j) {
                    check(file->read_exact(pending[j],packed.data(),t.nb[1],&identity));
                    unpack(packed.data(),embeddings.data()+(start+j)*128,128);
                }
                used=0;
            }
        }
        decode=n==1 && r.phase==exec::Phase::decode;
        cancel=n>1 && r.phase==exec::Phase::prefill && bool(r.cancel_block);
        if(cancel) check(copy_block_snapshot(states,false));
    }
};

// Projection layouts can differ by layer. Pack just the distinct experts in this
// block, leaving the decode pool and its replacement history untouched.
std::shared_ptr<weights::Storage> qwen4_prefill_bank(model::LoadedModel& model,
    const std::shared_ptr<exec::Backend>& backend,int layer,const std::vector<int32_t>& ids,
    weights::Prepared& prepared) {
    const auto& desc=model.pool_descriptions.at(layer);
    const std::set<int32_t> selected(ids.begin(),ids.end());
    const auto count=selected.size();
    std::vector<weights::Array> arrays;
    for(const auto& layout:desc.projections) arrays.push_back({layout,count});
    auto bank=take(model.weights.create_storage(backend,arrays,exec::Purpose::experts,weights::Protection::group));
    std::vector<weights::LoadItem> items;
    const auto prefix="prefill/"+std::to_string(bank->identity())+"/";
    prepared.activity.demand=prepared.activity.loads=count;
    for(auto id:selected) {
        const auto slot=prepared.mapping.size();
        prepared.mapping.emplace(id,slot);
        for(size_t p=0;p<3;++p) {
            const auto& source=desc.experts.at(id)[p];
            const auto region=p*count+slot;
            items.push_back({region,prefix+std::to_string(region),source});
            prepared.activity.bytes+=source.bytes;
        }
    }
    auto write=take(model.weights.begin_write(bank,items));
    if(auto err=model.weights.fill_regions(write)) { model.weights.abandon(write); throw *err; }
    for(auto& binding:take(model.weights.complete(write))) prepared.bindings.at(binding.region/count).push_back(std::move(binding));
    return bank;
}

// An optional, prompt-dependent shortlist for the decode router. Scores
// depend on the input routes only, never on LRU contents or future tokens.
std::vector<int32_t> learn_prompt(PromptExperts& prompt, int layer, const std::vector<int32_t>& ids, size_t cap) {
    auto& seen=prompt.counts.at(layer);
    for (size_t j=0; j<ids.size(); ++j) seen.at(ids[j])+=uint32_t(8-j%8);
    std::vector<int32_t> order(256);
    std::iota(order.begin(),order.end(),0);
    std::stable_sort(order.begin(),order.end(),[&](int a,int b){return seen[a]>seen[b];});
    auto& mask=prompt.bias.at(layer);
    mask.fill(-INFINITY);
    order.resize(cap);
    for (int id:order) mask[id]=0.f;
    return order;
}

Result<std::unique_ptr<ForwardResult>> forward_qwen4_slots(const std::shared_ptr<model::LoadedModel>& model,
    const ForwardRequest& r,session::KVCache& kv,session::StateStore& states,exec::Budget& budget,fusion::Mode fuse) {
    Timing timing(r);
    auto result=std::make_unique<ResultOwner>();
    result->model=model; result->allow_logits=r.retain_logits; result->completed.success=true;
    auto& activity=result->activity;
    activity.applicable=true;
    int layer=-1;
    const char* segment="inputs";
    const auto split=model->numa ? int(model->numa->layout().split) : -1;
    const auto diagnostic=[&](const std::string& reason) {
        return std::string("Qwen4 slots ")+(r.phase==exec::Phase::decode?"decode":"prefill")+
            " layer="+std::to_string(layer)+" segment="+segment+" pos="+std::to_string(r.step.e)+
            " tokens="+std::to_string(r.step.n)+" split="+(split<0?"off":std::to_string(split))+": "+reason;
    };
    try {
        const Qwen4Inputs in(model,r,kv,states);
        timing.add(timing.values.input_seconds,timing.started);
        const auto& backend=in.backend;
        const auto n=in.n;
        // One named node per slot graph. A one-position prefill tail and most
        // DeltaNet segments cannot be classified from input shapes alone.
        const char* phase_name=in.decode ? "gsq.decode" : "gsq.prefill";
        const auto eps=float(model->assets.definition.numeric_parameters.at("qwen4exp.attention.layer_norm_rms_epsilon"));
        std::shared_ptr<PrerouterState> state;
        std::optional<Qwen4Predict> pred;
        size_t prefetch_k=0;
        if(model->options.at("routing")=="learned") {
            prefetch_k=std::stoul(model->options.at("prefetch_k"));
            state=take(states.get<PrerouterState>("aux.prerouter"));
            if(!state) {
                state=std::make_shared<PrerouterState>();
                state->pending.resize(40);
                check(states.put("aux.prerouter",state));
            }
            if(!in.decode || state->position+1!=in.e) {
                activity+=take(finish_pending_weights(model,states,FinishReason::normal));
                if(state->position>=0) ++activity.prefetch.discarded;
                state->position=-1;
            }
            if(in.decode) pred.emplace(*state,in.e,float(std::stoul(model->options.at("recent_bias")))*0.01f,activity);
        }
        using Transfer=std::shared_ptr<exec::StateStorage>;
        const auto builder=[&](size_t nodes=1024) {
            auto graph=take(exec::create_graph(budget,backend,r.phase,nodes));
            check(graph->set_token_count(n));
            Builder b{model,graph,graph->context(),r,kv,states,{}, {},n,eps,nullptr,nullptr,nullptr,{}, {}};
            b.fuse=fuse;
            return b;
        };
        const auto retain=[&](Builder& b,ggml_tensor* t,Transfer& out) {
            if(!out) out=take(exec::allocate_state_storage(budget,backend,{t->type,{t->ne[0],t->ne[1],t->ne[2]}},exec::Purpose::transfer));
            check(b.graph->retain_output(t,out));
        };
        const auto run=[&](Builder& b,exec::Plan& plan,std::initializer_list<Transfer> transfers) {
            const auto start=timing.stamp();
            check(plan.submit()); if(r.progress) r.progress->submitted=true;
            const auto completed=take(plan.collect_completion());
            timing.add(timing.values.submit_seconds,start); ++timing.values.segments;
            if(!completed.success || completed.writes_may_be_partial) throw Error{ErrorCategory::backend_error,"Qwen4 slot segment failed"};
            for(const auto& w:completed.written) {
                if(std::none_of(transfers.begin(),transfers.end(),[&](const Transfer& t){return t->allocation==w;}))
                    result->completed.written.push_back(w);
            }
            result->updated.insert(result->updated.end(),b.updated.begin(),b.updated.end());
            result->registrations+=b.bound.size();
            for(auto& obs:b.observed) {
                auto* v=obs.second;
                ObservedTensor o{obs.first,{v->type,{v->ne[0],v->ne[1],v->ne[2],v->ne[3]}},{}};
                o.data.resize(ggml_nbytes(v)); check(plan.read_output(v,o.data.data(),0,o.data.size()));
                result->captured.push_back(std::move(o));
            }
        };
        // A Plan owns its workspace. Cache only the fully overwritten one-token
        // transfers, never a graph, a projection use, or a mapped expert ID.
        const char* reuse=std::getenv("EDGE0_QWEN4_SLOT_TRANSFERS");
        auto cache=take(slot_transfers(states,in.decode && r.plan_mode==PlanMode::automatic &&
            reuse && reuse[0]=='1' && !reuse[1],backend,model->numa));
        SlotTransfers::Lane transient;
        Transfer residual;
        // The prompt and normal decode retain their original top-8 routing.
        // Only explicitly requested one-token approximation changes the
        // router width. Normalize the selected scores before the transfer.
        const int64_t top=in.decode && model->options.count("decode_experts")?
            std::stoll(model->options.at("decode_experts")):8;
        const size_t cap=model->options.count("prompt_experts")?std::stoul(model->options.at("prompt_experts")):0;
        std::shared_ptr<PromptExperts> prompt;
        if(cap) {
            const char* key="aux.qwen4_prompt_experts";
            if(in.e) prompt=take(states.get<PromptExperts>(key));
            if((prompt && prompt->next!=in.e) || (!prompt && (in.decode || in.e)))
                throw Error{ErrorCategory::conflict,"Prompt shortlist needs continuous execution from prefill"};
            if(!in.decode) {
                auto previous=prompt;
                prompt=std::make_shared<PromptExperts>();
                prompt->charge=take(budget.reserve(sizeof(PromptExperts),exec::Purpose::metadata,"host"));
                if(previous) prompt->counts=previous->counts;
            }
        }
        std::vector<int32_t> actual(size_t(n)*top);
        std::vector<std::vector<int32_t>> traced;
        for(int l=0;l<40;++l) {
            layer=l;
            segment="attention+router";
            const bool crossing=!cache && l==split;
            auto& lane=cache?cache->lanes[split>=0 && l>=split]:transient;
            auto& attended=lane.attended;
            auto& input=lane.input;
            auto& inject=lane.inject;
            auto& scores=lane.scores;
            exec::NumaAllocation placement(model->numa,l);
            const auto pre="blk."+std::to_string(l)+".";
            {
                auto b=builder(); auto* c=b.c;
                const bool attn=(l+1)%4==0;
                if(attn) {
                    b.positions=take(b.graph->input("positions",{GGML_TYPE_I32,{n}}));
                    b.mask=take(b.graph->input("mask",{GGML_TYPE_F16,{in.length,n}}));
                }
                ggml_tensor* x;
                if(!l) {
                    auto* tokens=take(b.graph->input("tokens",{GGML_TYPE_I32,{n}}));
                    x=ggml_get_rows(c,b.weight("token_embd.weight"),tokens);
                    x=ggml_repeat_4d(c,ggml_reshape_3d(c,x,2048,1,n),2048,4,n,1);
                } else x=take(b.graph->bind_states(residual));
                // bind_states pins the allocation but only weakly references its owner.
                // Release only the previous router outputs before computing new ones.
                if(crossing) {
                    attended.reset(); input.reset(); inject.reset(); scores.reset();
                }
                if(l==1) x=b.ple(x);
                auto mix=b.hc_mix(x,pre+"hc_attn"); b.observe(mix.first,"attn_norm",l);
                x=b.observe(b.hc_combine(x,attn?b.attention(mix.first,l):b.delta(mix.first,l),mix.second),"attn_residual",l);
                mix=b.hc_mix(x,pre+"hc_ffn");
                auto* bias=prompt && in.decode ? take(b.graph->input("expert_bias",{GGML_TYPE_F32,{256,1}})) : nullptr;
                const auto route=b.route(mix.first,l,top,bias);
                auto* ids=ggml_cont(c,route.first); check(b.graph->output(ids));
                ggml_set_name(ids,phase_name);
                auto* head=pred?pred->build(b,l,mix.first,ids):nullptr;
                retain(b,x,attended); retain(b,mix.first,input);
                retain(b,mix.second,inject); retain(b,route.second,scores);
                auto plan=take(exec::build_plan(b.graph));
                if(!l) check(plan->set_inputs("tokens",r.tokens.data(),n*sizeof(int32_t)));
                if(l==1) {
                    check(plan->set_inputs("ple",in.embeddings.data(),in.embeddings.size()*sizeof(float)));
                    check(plan->set_inputs("ple_last",in.last.data(),sizeof(in.last)));
                }
                if(attn) {
                    check(plan->set_inputs("positions",in.pos.data(),n*sizeof(int32_t)));
                    check(plan->set_inputs("mask",in.mask.data(),in.mask.size()*sizeof(ggml_fp16_t)));
                    if(in.groups>512) {
                        check(plan->set_inputs("pool_pos",in.starts.data(),in.starts.size()*sizeof(int32_t)));
                        check(plan->set_inputs("pool_mask",in.pool_mask.data(),in.pool_mask.size()*sizeof(ggml_fp16_t)));
                        check(plan->set_inputs("pool_tail",in.tail.data(),in.tail.size()*sizeof(float)));
                    }
                }
                if(head) pred->bind(*plan,l);
                if(bias) check(plan->set_inputs("expert_bias",prompt->bias[l].data(),256*sizeof(float)));
                run(b,*plan,{attended,input,inject,scores});
                check(plan->read_output(ids,actual.data(),0,actual.size()*sizeof(int32_t)));
                result->bytes_read+=actual.size()*sizeof(int32_t);
                if(pred) result->bytes_read+=pred->finish(*plan,l,head,actual);
                if(in.decode && !r.route_trace.empty()) traced.push_back(actual);
                check(plan->end_observation()); check(plan->release_plan());
            }
            // Keep the incoming owner through attention even at the lane boundary.
            // The next FFN always writes to its own lane's residual.
            if(crossing) { residual.reset(); lane.residual.reset(); }
            segment="expert-load";
            const auto& pool=model->pools.at(l);
            weights::Prepared prepared;
            std::shared_ptr<weights::Storage> bank;
            if(in.decode) {
                // Publish the speculative transfer first. Always resolve the true route
                // again, protecting hits and filling misses even with just eight slots.
                if(state && state->pending[l]) {
                    auto& pending=state->pending[l];
                    if(!pool->ready(pending)) ++activity.prefetch.late;
                    const auto start=timing.stamp();
                    auto staged=take(pool->await_ready(pending)); pending.reset();
                    timing.add(timing.values.wait_seconds,start);
                    activity.decode+=staged.activity; activity.prefetch.bytes+=staged.activity.bytes;
                }
                const auto start=timing.stamp();
                auto demand=take(pool->prepare(actual));
                timing.add(timing.values.prepare_seconds,start);
                const auto wait=timing.stamp();
                prepared=take(pool->await_ready(demand));
                timing.add(timing.values.wait_seconds,wait);
                activity.prefetch.foreground+=prepared.activity;
                activity.decode+=prepared.activity; bank=pool->storage();
            } else {
                const auto start=timing.stamp();
                bank=qwen4_prefill_bank(*model,backend,l,actual,prepared);
                if(prompt) {
                    auto hot=learn_prompt(*prompt,l,actual,cap);
                    auto primed=take(pool->await_ready(take(pool->prepare(hot))));
                    activity.prefill+=primed.activity;
                }
                timing.add(timing.values.wait_seconds,start);
                activity.prefill+=prepared.activity;
            }
            for(auto& id:actual) id=int32_t(prepared.mapping.at(id));
            segment="ffn";
            {
                // FFN and HC combine, with room for LoRA and observations.
                auto b=builder(128);
                const char* names[]={"ffn_gate_exps.weight","ffn_up_exps.weight","ffn_down_exps.weight"};
                for(size_t p=0;p<3;++p) {
                    auto view=take(model->weights.acquire_views(bank,backend,p,prepared.bindings[p]));
                    check(b.graph->bind_weights(view.tensor,backend,view.use));
                    b.bound.emplace("base:"+pre+names[p],view.tensor);
                }
                auto* mapped=take(b.graph->input("slots",{GGML_TYPE_I32,{top,n}}));
                auto* ffn=b.ffn(take(b.graph->bind_states(input)),l,mapped,take(b.graph->bind_states(scores)));
                ggml_set_name(ffn,phase_name);
                auto* x=b.hc_combine(take(b.graph->bind_states(attended)),ffn,take(b.graph->bind_states(inject)));
                retain(b,b.observe(x,"l_out",l),lane.residual);
                residual=lane.residual;
                auto plan=take(exec::build_plan(b.graph));
                check(plan->set_inputs("slots",actual.data(),actual.size()*sizeof(int32_t)));
                run(b,*plan,{residual});
                check(plan->end_observation()); check(plan->release_plan());
            }
            // Owner l-1 forecast layer l for the next token. The pool is writable
            // only now, after this token's FFN has released its projection views.
            if(pred && !pred->next[l].ids.empty()) {
                auto stage=pred->next[l].ids;
                stage.resize(std::min(stage.size(),prefetch_k));
                state->pending[l]=take(pool->prepare(stage,weights::Priority::background));
                activity.prefetch.initiated+=stage.size();
            }
            if(in.cancel && r.cancel_block(l+1)) {
                if(!r.skip_block_rollback) check(copy_block_snapshot(states,true));
                if(r.progress) { r.progress->cancelled=true; r.progress->rolled_back_tokens=n; }
                throw Error{ErrorCategory::invalid_argument,"Prefill block cancelled"};
            }
        }
        segment="output";
        exec::NumaAllocation placement(model->numa,39);
        auto b=builder(); auto* c=b.c;
        auto* flat=b.observe(ggml_reshape_2d(c,take(b.graph->bind_states(residual)),8192,n),"h_nextn");
        ggml_set_name(flat,phase_name);
        auto* idx=take(b.graph->input("outputs",{GGML_TYPE_I32,{int64_t(in.outputs.size())}}));
        auto* x=ggml_reshape_3d(c,ggml_get_rows(c,flat,idx),2048,4,in.outputs.size());
        auto* out=b.observe(b.hc_mix(x,"output_hc",true).first,"result_norm");
        const bool zh=in.decode && model->options.count("decode_vocab") && model->options.at("decode_vocab")=="zh";
        auto* projection=zh?fusion::chinese_head(c,b.weight("output.weight"),out):b.mm("output.weight",out);
        result->output=b.observe(projection,"result_output"); check(b.graph->output(result->output));
        if(r.greedy || in.decode) result->greedy=take(append_greedy(*b.graph,result->output));
        result->plan=take(exec::build_plan(b.graph));
        check(result->plan->set_inputs("outputs",in.outputs.data(),in.outputs.size()*sizeof(int32_t)));
        run(b,*result->plan,{});
        if(!traced.empty()) {
            std::ofstream trace(std::filesystem::u8path(r.route_trace),std::ios::app);
            trace<<"{\"position\":"<<in.e<<",\"source_position\":"<<(pred && pred->sequential?state->position:-1)<<",\"top_k\":"<<top<<",\"layers\":[";
            for(size_t l=0;l<traced.size();++l) {
                if(l) trace<<',';
                trace<<"{\"layer\":"<<l;
                const auto emit=[&](const char* key,const std::vector<int32_t>& ids) {
                    trace<<",\""<<key<<"\":[";
                    for(size_t j=0;j<ids.size();++j) { if(j) trace<<','; trace<<ids[j]; }
                    trace<<']';
                };
                emit("actual",traced[l]); emit("executed",traced[l]);
                if(pred && l+1<traced.size()) emit("head",pred->next[l+1].ids); else emit("head",{});
                auto staged=pred?pred->next[l].ids:std::vector<int32_t>{};
                staged.resize(std::min(staged.size(),prefetch_k));
                emit("prepared",staged);
                trace<<'}';
            }
            trace<<"]}\n"; if(!trace) throw Error{ErrorCategory::backend_error,"Cannot write Qwen4 route trace"};
        }
        if(pred) pred->commit();
        if(prompt) {
            prompt->next=in.e+in.n;
            if(!in.decode) {
                states.remove("aux.qwen4_prompt_experts");
                check(states.put("aux.qwen4_prompt_experts",prompt));
            }
        }
        result->timing=timing.finish(); return std::unique_ptr<ForwardResult>(std::move(result));
    } catch(const Error& err) {
        finish_pending_weights(model,states,FinishReason::failure);
        if(r.progress) r.progress->activity=activity;
        return Error{err.category,diagnostic(err.message)};
    } catch(const std::exception& err) {
        finish_pending_weights(model,states,FinishReason::failure);
        if(r.progress) r.progress->activity=activity;
        return Error{ErrorCategory::incompatible,diagnostic(err.what())};
    }
}
