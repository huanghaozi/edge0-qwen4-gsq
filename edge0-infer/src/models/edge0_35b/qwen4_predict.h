#pragma once
#include "models/edge0_35b/qwen4_recent.h"

// Included inside forward.cpp's anonymous namespace, after Builder. Forecasts
// are for staging only; neither the current IDs nor the FFN scores are replaced.
struct Qwen4Predict {
    using Route = std::vector<std::int32_t>;
    PrerouterState& state;
    const std::int64_t position;
    const bool sequential;
    const float bias;
    int target=-1;
    std::array<float,256> logits_buffer;
    bool previous_target = false;
    WeightActivity& activity;
    std::vector<Route> routes;
    std::vector<Prediction> next;
    Route empty;

    Qwen4Predict(PrerouterState& s, std::int64_t e, float recent_bias, WeightActivity& a)
        : state(s), position(e),
          sequential(e>0 && s.position==e-1 && s.previous.size()==40 && s.predictions.size()==40), bias(recent_bias),
          activity(a), routes(40), next(40) {}

    ggml_tensor* build(Builder& b, int layer, ggml_tensor* input, ggml_tensor* actual) {
        if(layer<b.p("prerouter_first_owner") || layer>=39) return nullptr;
        previous_target=b.p("prerouter_previous_target")!=0;
        auto* c=b.c;
        auto* previous=take(b.graph->input("prerouter_previous_"+std::to_string(layer),{GGML_TYPE_F32,{256,1}}));
        // Scatter into scratch, not the previous-route input. This avoids an
        // identity matrix upload and keeps the true top-k on the route graph.
        auto* zeros=ggml_reshape_2d(c,ggml_fill(c,previous,0.f),1,256);
        auto* ones=ggml_reshape_2d(c,ggml_fill(c,ggml_view_1d(c,previous,8,0),1.f),1,8);
        auto* current=ggml_reshape_2d(c,ggml_set_rows(c,zeros,ones,actual),256,1);
        auto* x=ggml_concat(c,ggml_rms_norm(c,input,1e-6f),ggml_concat(c,current,previous,0),0);
        b.observe(x,"prerouter_in",layer);
        const auto prefix="blk."+std::to_string(layer)+".prerouter_";
        auto* hidden=ggml_mul_mat(c,b.weight(prefix+"fc1.weight","prerouter"),x);
        auto* logits=ggml_add(c,
            ggml_mul_mat(c,b.weight(prefix+"fc2.weight","prerouter"),ggml_gelu_erf(c,hidden)),
            ggml_mul_mat(c,b.weight(prefix+"linear_init.weight","prerouter"),x));
        b.observe(logits,"prerouter_out",layer);
        if(bias) {
            check(b.graph->output(logits));
            if(!b.request.observe.empty()) b.observe(ggml_cont(c,ggml_argsort_top_k(c,logits,8)),"prerouter_ids",layer);
            return logits;
        }
        auto* ids=ggml_cont(c,ggml_argsort_top_k(c,logits,8));
        check(b.graph->output(ids));
        return b.observe(ids,"prerouter_ids",layer);
    }

    void bind(exec::Plan& plan, int layer) const {
        std::array<float,256> previous{};
        if(sequential) for(auto id:state.previous[layer+previous_target]) previous.at(id)=1.f;
        check(plan.set_inputs("prerouter_previous_"+std::to_string(layer),previous.data(),sizeof(previous)));
    }

    size_t finish(exec::Plan& plan, int layer, ggml_tensor* head, const Route& actual) {
        if(sequential) {
            const auto& forecast=state.predictions[layer].ids;
            activity.prefetch.predicted_ids+=forecast.size();
            for(auto id:forecast) if(std::find(actual.begin(),actual.end(),id)!=actual.end())
                ++activity.prefetch.matched_ids;
        }
        routes[layer]=actual;
        if(target==layer)
            qwen4_recent_top8(logits_buffer,bias,actual,sequential?state.previous[layer]:empty,next[layer].ids);
        if(!head) return 0;
        if(bias) {
            check(plan.read_output(head,logits_buffer.data(),0,sizeof(logits_buffer)));
            target=layer+1;
            return sizeof(logits_buffer);
        }
        auto& predicted=next[layer+1].ids;
        predicted.resize(8);
        check(plan.read_output(head,predicted.data(),0,predicted.size()*sizeof(std::int32_t)));
        return predicted.size()*sizeof(std::int32_t);
    }

    // Publish all layers together only after a successful token. Pending slot
    // transfers remain owned by the session throughout the forward pass.
    void commit() {
        state.previous=std::move(routes);
        state.predictions=std::move(next);
        state.position=position;
    }
};
