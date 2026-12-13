#pragma once
#include "exec/execution.h"

namespace edge0::exec {
struct NumaLayout {
    int first, second;
    std::size_t split;
    int node(std::size_t layer) const { return layer < split ? first : second; }
};
Result<NumaLayout> parse_numa_split(const std::string&, std::size_t layers);

class NumaLane {
public:
    ~NumaLane();
    Status bind_loader_thread() const;
    ggml_backend_buffer_type_t buffer_type() const;
    Error allocation_error() const;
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
    explicit NumaSplit(NumaLayout layout) : layout_(layout) {}
    NumaLayout layout_;
    std::array<std::shared_ptr<NumaLane>, 2> lanes_;
};
// Lexical allocation context; never changes the caller's CPU affinity or memory policy.
class NumaAllocation {
public:
    NumaAllocation(const std::shared_ptr<NumaSplit>&, std::size_t layer);
    ~NumaAllocation();
    NumaAllocation(const NumaAllocation&) = delete;
    NumaAllocation& operator=(const NumaAllocation&) = delete;
    static const std::shared_ptr<NumaLane>& current();
private:
    std::shared_ptr<NumaLane> previous_;
};
}
