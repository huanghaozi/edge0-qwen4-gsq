#pragma once
#include "exec/execution.h"

namespace edge0::exec {
struct NumaLayout {
    int first, second;
    std::size_t split;
    int node(std::size_t layer) const { return layer < split ? first : second; }
};
Result<NumaLayout> parse_numa_split(const std::string&, std::size_t layers);
Result<int> resolve_tp_threads(const std::string&, int ggml_threads, int allowed_cpus);
std::string automatic_numa_split(std::size_t layers, const Stages&);

// Contiguous [K,M0], [K,M1] and F32 [K,N] -> F32 [M0+M1,N].
// With slots: two [2048,512,S] banks and one input -> [512,8,2] in node order.
// Returns nullptr on unsupported inputs or worker setup failure. Keep split alive through compute.
ggml_tensor* parallel_mm(ggml_context*, ggml_tensor* left, ggml_tensor* right, ggml_tensor* x,
                         const std::shared_ptr<NumaSplit>&, ggml_tensor* slots=nullptr);
class RowWorkers;

#if defined(__linux__) && !defined(__ANDROID__)
Result<std::shared_ptr<NumaWorkspace>> allocate_cached_graph(Budget&, const std::string&, ggml_cgraph*,
    ggml_gallocr_t&, ggml_backend_buffer_type_t, const std::shared_ptr<Budget::WorkspaceCache>&, const NumaLane*);
#endif

class NumaLane {
public:
    ~NumaLane();
    Status bind_loader_thread() const;
    ggml_backend_buffer_type_t buffer_type() const;
    ggml_backend_buffer_t allocate_experts(std::size_t bytes, std::size_t gate_bytes, const NumaLane& peer) const;
    Error allocation_error() const;
    Result<std::shared_ptr<NumaWorkspace>> allocate_graph(Budget&, const std::string& device,
                                                         ggml_cgraph*, ggml_gallocr_t&);
    Result<ggml_status> compute(const Backend&, ggml_cgraph*, ggml_cgraph* empty);
    bool matches(const std::shared_ptr<Backend>&) const;
private:
    friend class NumaSplit;
    struct Impl;
    NumaLane();
    std::unique_ptr<Impl> impl_;
};
class NumaSplit {
public:
    static Result<std::shared_ptr<NumaSplit>> create(const std::string&, std::size_t layers, const Stages&);
    const NumaLayout& layout() const { return layout_; }
private:
    friend class NumaAllocation;
    friend ggml_tensor* parallel_mm(ggml_context*, ggml_tensor*, ggml_tensor*, ggml_tensor*,
                                    const std::shared_ptr<NumaSplit>&, ggml_tensor*);
    explicit NumaSplit(NumaLayout layout) : layout_(layout) {}
    void start_rows();
    NumaLayout layout_;
    std::array<std::shared_ptr<NumaLane>, 2> lanes_;
    std::once_flag start_rows_;
    std::shared_ptr<RowWorkers> rows_;
};
// Lexical allocation context; never changes the caller's CPU affinity or memory policy.
class NumaAllocation {
public:
    NumaAllocation(const std::shared_ptr<NumaSplit>&, std::size_t layer, bool remote_gate=false);
    ~NumaAllocation();
    NumaAllocation(const NumaAllocation&) = delete;
    NumaAllocation& operator=(const NumaAllocation&) = delete;
    static const std::shared_ptr<NumaLane>& current();
    static const std::shared_ptr<NumaLane>& gate_lane();
private:
    std::shared_ptr<NumaLane> previous_, previous_gate_;
};
}
