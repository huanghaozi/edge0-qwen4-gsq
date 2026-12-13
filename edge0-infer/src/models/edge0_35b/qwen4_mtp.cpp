#include "models/edge0_35b/qwen4_mtp.h"
#include <array>

namespace edge0::models::edge0_35b {
ggml_tensor* qwen4_mtp_input(ggml_context* c, ggml_tensor* e, ggml_tensor* h, ggml_tensor* en,
    ggml_tensor* hn, ggml_tensor* proj, float eps) {
    const auto width=e->ne[0], n=e->ne[1], streams=h->ne[0]/width;
    auto* embedding=ggml_mul(c,ggml_rms_norm(c,e,eps),en);
    embedding=ggml_repeat_4d(c,ggml_reshape_3d(c,embedding,width,1,n),width,streams,n,1);
    // One RMS over the whole residual, not four independent stream normalizations.
    auto* hidden=ggml_reshape_3d(c,ggml_mul(c,ggml_rms_norm(c,h,eps),hn),width,streams,n);
    auto* eh=ggml_reshape_2d(c,ggml_concat(c,embedding,hidden,0),2*width,streams*n);
    return ggml_reshape_3d(c,ggml_mul_mat(c,proj,eh),width,streams,n);
}

ggml_tensor* qwen4_mtp_history(ggml_context* c, ggml_tensor* rows, ggml_tensor* storage, std::int64_t offset) {
    const auto n=rows->ne[2];
    auto view=[&](std::int64_t start, std::int64_t length) {
        return ggml_view_3d(c,storage,storage->ne[0],length,storage->ne[2],storage->nb[1],storage->nb[2],start*storage->nb[1]);
    };
    auto* write=ggml_cpy(c,ggml_permute(c,rows,0,2,1,3),view(offset,n));
    auto* history=view(0,offset+n);
    // Depend on the slice write, but read from the base of the persistent allocation.
    history->src[0]=write;
    return history;
}

Result<DraftOutput> qwen4_mtp_reference(ggml_context* c, const DraftWeights& weights, ggml_tensor* tokens,
    ggml_tensor* previous, ggml_tensor* positions, const DraftKV* cache, const DraftHead& head) {
    constexpr int d=2048, hc=4, wide=hc*d, heads=16, kvheads=2, hd=256, top=8, experts=256;
    constexpr float eps=1e-6f;
    if (!c || !weights || !tokens || !previous || !positions || !ggml_is_vector(tokens) ||
        tokens->type!=GGML_TYPE_I32 || !ggml_is_vector(positions) || positions->type!=GGML_TYPE_I32 ||
        positions->ne[0]!=tokens->ne[0] || previous->type!=GGML_TYPE_F32 || !ggml_is_matrix(previous) ||
        previous->ne[0]!=wide || previous->ne[1]!=tokens->ne[0] || !ggml_is_contiguous(previous) ||
        !ggml_is_contiguous(tokens) || !ggml_is_contiguous(positions) || tokens->ne[0]<1)
        return Error{ErrorCategory::invalid_argument,"Invalid MTP prefix inputs"};
    const auto n=tokens->ne[0];
    if (n>2048) return Error{ErrorCategory::unsupported,"MTP reference prefix exceeds dense QSA coverage"};
    if (cache) {
        for (auto* t:{cache->key,cache->value}) {
            if (!t || t->type!=GGML_TYPE_F16 || t->ne[0]!=hd || t->ne[2]!=kvheads || t->ne[3]!=1 ||
                cache->offset<0 || cache->offset>2048-n || cache->offset>t->ne[1]-n || !ggml_is_contiguous(t))
                return Error{ErrorCategory::invalid_argument,"Invalid MTP cache range"};
        }
    }
    auto weight=[&](const std::string& name, int w, int rows=1, int banks=1, bool norm=false) {
        const std::string key=(name=="output" || name=="token_embd" ? "" : "blk.40.")+name+".weight";
        auto* t=weights(key);
        if (!t || !ggml_is_contiguous(t) || t->ne[0]*t->ne[1]!=(int64_t)w*rows || t->ne[2]!=banks || t->ne[3]!=1 ||
            (!norm && t->ne[0]!=w) || (norm && t->type!=GGML_TYPE_F32))
            throw Error{ErrorCategory::incompatible,"Invalid MTP weight: "+key};
        return norm ? ggml_reshape_2d(c,t,w,rows) : t;
    };
    auto mm=[&](const std::string& name, ggml_tensor* x, int rows) {
        return ggml_mul_mat(c,weight(name,int(x->ne[0]),rows),x);
    };
    auto mix=[&](const std::string& name, ggml_tensor* x, ggml_tensor** scatter) {
        const auto count=x->ne[2];
        auto* z=ggml_mul(c,ggml_rms_norm(c,x,eps),weight(name+"_norm",d,hc,1,true));
        auto* low=ggml_scale(c,mm(name+(scatter?"_down_inject":"_down"),ggml_reshape_2d(c,z,wide,count),256+(scatter?hc:0)),0.25f);
        if (scatter) {
            auto* s=ggml_view_2d(c,low,hc,count,low->nb[1],256*sizeof(float));
            *scatter=ggml_reshape_3d(c,ggml_scale(c,ggml_sigmoid(c,s),2),1,hc,count);
            low=ggml_view_2d(c,low,256,count,low->nb[1],0);
        }
        auto* gate=ggml_reshape_3d(c,ggml_sigmoid(c,mm(name+"_up",ggml_silu(c,low),wide)),d,hc,count);
        auto* gated=ggml_mul(c,z,gate);
        auto* sum=ggml_cont(c,ggml_view_2d(c,gated,d,count,gated->nb[2],0));
        for(int s=1;s<hc;++s) sum=ggml_add(c,sum,ggml_view_2d(c,gated,d,count,gated->nb[2],s*gated->nb[1]));
        return ggml_scale(c,sum,0.25f);
    };
    try {
        auto* e=ggml_get_rows(c,weight("token_embd",d,248320),tokens);
        auto* x=qwen4_mtp_input(c,e,previous,weight("nextn.enorm",d,1,1,true),weight("nextn.hnorm",wide,1,1,true),weight("nextn.eh_proj",2*d,d),eps);
        ggml_tensor* inject=nullptr;
        auto* a=mix("hc_attn",x,&inject);
        auto* last=ggml_view_1d(c,a,d,(n-1)*a->nb[1]);
        auto* qg=mm("attn_q",last,2*hd*heads);
        auto* q=ggml_view_2d(c,qg,hd,heads,2*hd*sizeof(float),0);
        auto* gate=ggml_cont_1d(c,ggml_view_2d(c,qg,hd,heads,2*hd*sizeof(float),hd*sizeof(float)),hd*heads);
        auto* k=ggml_reshape_3d(c,mm("attn_k",a,hd*kvheads),hd,kvheads,n);
        auto* v=ggml_reshape_3d(c,mm("attn_v",a,hd*kvheads),hd,kvheads,n);
        auto rotate=[&](ggml_tensor* t, const char* norm, ggml_tensor* pos) {
            return ggml_rope_ext(c,ggml_mul(c,ggml_rms_norm(c,t,eps),weight(norm,hd,1,1,true)),pos,nullptr,
                64,GGML_ROPE_TYPE_NEOX,1048576,1e7f,1,0,1,32,1);
        };
        q=rotate(q,"attn_q_norm",ggml_view_1d(c,positions,1,(n-1)*positions->nb[0]));
        k=rotate(k,"attn_k_norm",positions);
        auto kv=[&](ggml_tensor* t) {return ggml_cont(c,ggml_permute(c,ggml_cast(c,t,GGML_TYPE_F16),0,2,1,3));};
        k=cache?qwen4_mtp_history(c,k,cache->key,cache->offset):kv(k);
        v=cache?qwen4_mtp_history(c,v,cache->value,cache->offset):kv(v);
        auto* att=ggml_flash_attn_ext(c,ggml_permute(c,q,0,2,1,3),k,v,nullptr,1.f/16,0,0);
        ggml_prec_set_acc(att,GGML_PREC_F32);
        auto* out=mm("attn_output",ggml_mul(c,ggml_reshape_1d(c,att,hd*heads),ggml_sigmoid(c,gate)),d);
        auto combine=[&](ggml_tensor* state,ggml_tensor* block,ggml_tensor* scales) {
            auto* repeated=ggml_repeat_4d(c,block,d,hc,1,1);
            return ggml_add(c,state,ggml_mul(c,repeated,scales));
        };
        x=combine(ggml_view_2d(c,x,d,hc,x->nb[1],(n-1)*x->nb[2]),out,ggml_view_2d(c,inject,1,hc,inject->nb[1],(n-1)*inject->nb[2]));
        auto* f=mix("hc_ffn",x,&inject);
        auto* scores=mm("ffn_gate_inp",f,experts);
        auto* ids=ggml_argsort_top_k(c,scores,top);
        auto* picked=ggml_reshape_1d(c,ggml_get_rows(c,ggml_reshape_2d(c,scores,1,experts),ids),top);
        auto* probs=ggml_reshape_2d(c,ggml_soft_max(c,picked),1,top);
        auto expert=[&](const char* name,ggml_tensor* in,int rows) {
            return ggml_mul_mat_id(c,weight(name,int(in->ne[0]),rows,experts),in,ids);
        };
        auto* routed=expert("ffn_down_exps",ggml_mul(c,ggml_silu(c,expert("ffn_gate_exps",f,512)),expert("ffn_up_exps",f,512)),d);
        routed=ggml_mul(c,routed,probs);
        auto* sum=ggml_view_1d(c,routed,d,0);
        for(int i=1;i<top;++i) sum=ggml_add(c,sum,ggml_view_1d(c,routed,d,i*routed->nb[1]));
        auto* shared=mm("ffn_down_shexp",ggml_mul(c,ggml_silu(c,mm("ffn_gate_shexp",f,512)),mm("ffn_up_shexp",f,512)),d);
        shared=ggml_mul(c,shared,ggml_sigmoid(c,mm("ffn_gate_inp_shexp",f,1)));
        x=combine(x,ggml_add(c,sum,shared),inject);
        auto* mixed=mix("nextn.hc_head",x,nullptr);
        auto* logits=head?head(mixed):mm("output",mixed,248320);
        if(!logits || logits->ne[0]!=248320 || !ggml_is_vector(logits))
            return Error{ErrorCategory::incompatible,"Invalid MTP output projection"};
        return DraftOutput{ggml_reshape_1d(c,x,wide),logits,
                           cache?k->src[0]:nullptr,cache?v->src[0]:nullptr};
    } catch(const Error& err) { return err; }
}
}
