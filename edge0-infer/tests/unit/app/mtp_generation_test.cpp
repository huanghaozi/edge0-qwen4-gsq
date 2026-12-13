#include "edge0/generation_check.h"
#include "tests/support/check.h"
#include <algorithm>
#include <cstdlib>
#include <iostream>

using namespace edge0;

template<class T> T take(Result<T> value) {
    if (!value) std::cerr<<value.error().message<<'\n';
    CHECK(value);
    return std::move(value.value());
}

int main() {
    const auto* directory=std::getenv("MOE_ASSETS_QWEN4");
    if (!directory || !*directory) { std::cout<<"SKIP: missing MOE_ASSETS_QWEN4\n"; return 77; }
    DeviceCapability cpu{};
    for (const auto& device:query_capabilities().devices)
        if (device.backend=="cpu") { cpu=device; break; }
    CHECK(!cpu.name.empty());
    auto runtime=take(open_runtime({{cpu.name},{},cpu.memory_total_bytes/10*9,4,4}));
    LoadOverrides options;
    options.context=64;
    options.prefill_chunk=2;
    auto model=take(load_model(runtime,take(resolve_load_configuration(runtime,directory,options))));
    auto run=[&](const char* flag, std::optional<std::int32_t> proposal={},bool cancel=false,bool commit=false) {
#ifdef _WIN32
        CHECK(_putenv_s("EDGE0_MTP",flag)==0);
        CHECK(_putenv_s("EDGE0_MTP_BATCH",proposal?"1":"0")==0);
        CHECK(_putenv_s("EDGE0_MTP_COMMIT",commit?"1":"0")==0);
#else
        CHECK(setenv("EDGE0_MTP",flag,1)==0);
        CHECK(setenv("EDGE0_MTP_BATCH",proposal?"1":"0",1)==0);
        CHECK(setenv("EDGE0_MTP_COMMIT",commit?"1":"0",1)==0);
#endif
        auto session=take(create_session(model));
        GenerationConfiguration config;
        config.max_tokens=4;
        GenerationCheckOptions checks;
        checks.retain_logits=true;
        checks.ignore_end_of_generation=true;
        checks.first_mtp_proposal=proposal;
        if(cancel) checks.cancel_probe=[](const CancelPoint& p) {
            return p.kind==CancelPointKind::in_block && p.token==1 && p.segment>=8;
        };
        auto output=take(generate_tokens_check(session,{42,55,68},config,{},checks));
        if (output.result.error) std::cerr<<output.result.error->message<<'\n';
        if(cancel) {
            CHECK(output.result.stop_reason==StopReason::cancelled && output.result.generated.size()==1);
            CHECK(output.mtp_batches==1 && output.mtp_rollbacks==1 && !output.mtp_compared);
            CHECK(output.result.rolled_back_tokens==2 && output.result.tail_token==output.result.generated.front());
            const auto state=take(query_session_check(session));
            CHECK(state.valid && state.e==3 && state.tokens==output.result.input && state.checkpoint_boundary==2);
            checks.cancel_probe={};
            // Extend rather than repeat the prompt: restoring the older prompt
            // checkpoint would hide damage to the live state after cancellation.
            config.max_tokens=3;
            output=take(generate_tokens_check(session,{42,55,68,output.result.generated.front()},config,{},checks));
            CHECK(output.result.reused_tokens==3 && output.result.reuse_method==ReuseMethod::keep);
        }
        CHECK(output.result.stop_reason==StopReason::length && output.result.generated.size()==std::size_t(config.max_tokens));
        auto state=take(query_session_check(session));
        CHECK(state.valid && state.e==6 && state.tokens==output.replay.tokens);
        take(release_session(session));
        return output;
    };
    const auto serial=run("0"), verified=run("1");
    CHECK(serial.mtp_verified==0 && verified.mtp_verified==3);
    CHECK(verified.mtp_accepted<=verified.mtp_verified);
    CHECK(verified.result.generated==serial.result.generated && verified.replay.tokens==serial.replay.tokens);
    CHECK(!serial.logits.empty() && verified.logits==serial.logits);
    const auto hit=serial.result.generated[1];
    const auto miss=hit==0?1:0;
    const auto accepted=run("1",hit), rejected=run("1",miss), resumed=run("1",hit,true,true);
    CHECK(resumed.replay.tokens==serial.replay.tokens && resumed.logits.size()+serial.vocabulary==serial.logits.size());
    CHECK(std::equal(resumed.logits.begin(),resumed.logits.end(),serial.logits.begin()+serial.vocabulary));
    for(const auto* out:{&accepted,&rejected}) {
        CHECK(out->result.generated==serial.result.generated && out->replay.tokens==serial.replay.tokens);
        CHECK(out->logits==serial.logits && out->result.checkpoint_boundary==serial.result.checkpoint_boundary);
    }
    CHECK(accepted.mtp_accepted>=1 && rejected.mtp_verified>rejected.mtp_accepted);
    for(const auto* out:{&accepted,&rejected}) {
        CHECK(!out->mtp_commits);
        CHECK(out->mtp_batches>0 && out->mtp_rollbacks==out->mtp_batches);
        CHECK(out->mtp_compared>=out->mtp_batches && out->mtp_compared<=2*out->mtp_batches);
        std::cout<<"batches="<<out->mtp_batches<<" compared="<<out->mtp_compared<<" drift="<<out->mtp_drift<<'\n';
    }
    const auto fast=run("1",hit,false,true);
    CHECK(fast.mtp_commits==1 && fast.mtp_batches==1 && fast.mtp_rollbacks==0);
    CHECK(fast.result.generated==serial.result.generated && fast.replay.tokens==serial.replay.tokens);
    CHECK(fast.logits.size()==serial.logits.size() && fast.replay.blocks.at(2).verified_pair);
    auto replay_session=take(create_session(model));
    auto replayed=take(replay_check(replay_session,fast.replay));
    // replay_check also samples the unsampled first prompt block.
    CHECK(replayed.logits.size()==fast.logits.size()+fast.vocabulary);
    CHECK(std::equal(fast.logits.begin(),fast.logits.end(),replayed.logits.begin()+fast.vocabulary));
    take(release_session(replay_session));
    const auto fallback=run("1",miss,false,true);
    CHECK(fallback.mtp_rollbacks>=1 && !fallback.replay.blocks.at(2).verified_pair);
    CHECK(fallback.result.generated==serial.result.generated && fallback.replay.tokens==serial.replay.tokens);
    std::cout<<"verified="<<verified.mtp_verified<<" accepted="<<verified.mtp_accepted<<'\n';
    take(unload_model(model));
    take(finish_runtime_use(runtime));
}
