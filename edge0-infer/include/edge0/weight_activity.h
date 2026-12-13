// Modified for the independent Qwen4 GSQ CPU port; see repository NOTICE.
#pragma once
#include <cstddef>
namespace edge0 {
struct ExpertActivity {
    std::size_t demand = 0, hits = 0, loads = 0, bytes = 0;
    ExpertActivity& operator+=(const ExpertActivity& other) {
        demand+=other.demand; hits+=other.hits; loads+=other.loads; bytes+=other.bytes; return *this;
    }
};
struct PrefetchActivity {
    std::size_t initiated = 0, late = 0, bytes = 0, tail_bytes = 0, discarded = 0;
    // History hints are advisory; these bytes are not measured transfers.
    std::size_t history_routes = 0, predicted_ids = 0, matched_ids = 0, hinted_ids = 0, hint_bytes = 0;
    ExpertActivity foreground{};
    PrefetchActivity& operator+=(const PrefetchActivity& o) {
        initiated+=o.initiated; late+=o.late;
        bytes+=o.bytes; tail_bytes+=o.tail_bytes; discarded+=o.discarded;
        history_routes+=o.history_routes; predicted_ids+=o.predicted_ids; matched_ids+=o.matched_ids;
        foreground+=o.foreground;
        hinted_ids+=o.hinted_ids; hint_bytes+=o.hint_bytes; return *this;
    }
};
struct WeightActivity {
    ExpertActivity decode, prefill;
    bool applicable = false;
    PrefetchActivity prefetch = {};
    WeightActivity& operator+=(const WeightActivity& other) {
        prefetch+=other.prefetch; decode+=other.decode; prefill+=other.prefill; applicable=applicable||other.applicable; return *this;
    }
};
}
