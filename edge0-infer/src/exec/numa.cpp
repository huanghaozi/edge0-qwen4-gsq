#include "exec/numa.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string_view>
#if defined(__linux__) && !defined(__ANDROID__)
#include "ggml-backend-impl.h"
#include "platform/numa.h"
#ifndef EDGE0_NO_LINKED_CPU
#include "exec/row_workers.h"
#endif
#include <condition_variable>
#include <future>
#include <thread>
#endif

namespace edge0::exec {
namespace {
thread_local std::shared_ptr<NumaLane> active;
thread_local std::shared_ptr<NumaLane> gate;
Error unsupported(std::string why) { return {ErrorCategory::unsupported, "Strict NUMA: " + why}; }
template<typename T> bool number(std::string_view s, T& value) {
    if (s.empty()) return false;
    value = 0;
    for (char c : s) {
        if (c < '0' || c > '9' || value > (std::numeric_limits<T>::max()-(c-'0'))/10) return false;
        value = value*10+(c-'0');
    }
    return true;
}
}
#if defined(__linux__) && !defined(__ANDROID__)
static bool single_cpu(const Stages& stages) {
    return stages.prefill && !stages.mixed() && stages.prefill->facility && *stages.prefill->facility &&
        ggml_backend_get_default_buffer_type(stages.prefill->handle())==ggml_backend_cpu_buffer_type() &&
        std::string_view(ggml_backend_dev_name(stages.prefill->facility->device()))=="CPU";
}
#endif
std::string automatic_numa_split(std::size_t layers, const Stages& stages) {
#if defined(__linux__) && !defined(__ANDROID__)
    if (layers<2 || !single_cpu(stages)) return "off";
    using platform::NumaTopology;
    const auto nodes=NumaTopology::discover().select(
        NumaTopology::read_list("/sys/devices/system/node/has_memory"),NumaTopology::cpulist);
    if (nodes.size()==2)
        return std::to_string(nodes[0])+":"+std::to_string(nodes[1])+":"+std::to_string(layers/2);
#else
    (void)layers; (void)stages;
#endif
    return "off";
}
Result<int> resolve_tp_threads(const std::string& text, int ggml_threads, int allowed_cpus) {
    if (text == "auto") return std::min(ggml_threads, allowed_cpus);
    int count;
    if (!number(text, count) || count < 1 || count > 256)
        return Error{ErrorCategory::invalid_argument, "tp_threads must be auto or an integer from 1 to 256"};
    if (count > allowed_cpus)
        return Error{ErrorCategory::invalid_argument, "tp_threads=" + text + " exceeds " + std::to_string(allowed_cpus) + " allowed CPUs"};
    return count;
}
Result<NumaLayout> parse_numa_split(const std::string& text, std::size_t layers) {
    std::string_view s(text);
    auto a = s.find(':'), b = a == s.npos ? s.npos : s.find(':', a + 1);
    NumaLayout layout{};
    if (b == s.npos || !number(s.substr(0,a), layout.first) || !number(s.substr(a+1,b-a-1), layout.second) ||
        !number(s.substr(b+1), layout.split) || layout.first == layout.second || layout.split == 0 || layout.split >= layers)
        return Error{ErrorCategory::invalid_argument,"numa_split expects auto, off or FIRST_NODE:SECOND_NODE:SPLIT with distinct nodes and 0 < SPLIT < layer count"};
    return layout;
}
NumaAllocation::NumaAllocation(const std::shared_ptr<NumaSplit>& split, std::size_t layer, bool remote_gate)
        : previous_(std::move(active)), previous_gate_(std::move(gate)) {
    active = split ? split->lanes_[layer >= split->layout_.split] : nullptr;
    gate = split && remote_gate ? split->lanes_[layer < split->layout_.split] : nullptr;
}
NumaAllocation::~NumaAllocation() { active = std::move(previous_); gate = std::move(previous_gate_); }
const std::shared_ptr<NumaLane>& NumaAllocation::current() { return active; }
const std::shared_ptr<NumaLane>& NumaAllocation::gate_lane() { return gate; }

#if defined(__linux__) && !defined(__ANDROID__)
namespace {
thread_local std::string alloc_failure;
}
struct NumaWorkspace {
    std::shared_ptr<Budget::WorkspaceCache> cache;
    Budget::Workspace storage;
    ggml_backend_buffer_type type{};
    bool issued = false;
    ~NumaWorkspace() { if (cache) cache->put(std::move(storage)); }
    static ggml_backend_buffer_t borrow(ggml_backend_buffer_type_t type, std::size_t size) {
        auto& lease = *static_cast<NumaWorkspace*>(type->context);
        auto buffer = static_cast<ggml_backend_buffer_t>(lease.storage.buffer.get());
        // CPU has one unbounded chunk. Never alias a second allocation to it.
        if (!buffer || lease.issued || size > buffer->size) return nullptr;
        lease.issued = true;
        return ggml_backend_cpu_buffer_from_ptr(ggml_backend_buffer_get_base(buffer), buffer->size);
    }
};
struct NumaLane::Impl {
    platform::NumaNode node;
    bool pin=false;
    int node_id=-1;
    int row_threads = 0;
    std::weak_ptr<Backend> owner;
    ggml_backend_buffer_type type{};
    std::once_flag init_cache;
    std::shared_ptr<Budget::WorkspaceCache> cache;
    std::thread worker;
    std::mutex mutex;
    std::condition_variable ready;
    std::function<void()> pending;
    bool stop = false;
    std::map<int, platform::BackendFacility> facilities;

    ~Impl() {
        if (!worker.joinable()) return;
        { std::lock_guard<std::mutex> lock(mutex); stop = true; }
        ready.notify_one(); worker.join();
    }
    template<class F> auto invoke(F fn) {
        auto task = std::make_shared<std::packaged_task<decltype(fn())()>>(std::move(fn));
        auto result = task->get_future();
        // Initialization is single-threaded; all later calls hold the logical backend's mutex.
        { std::lock_guard<std::mutex> lock(mutex); pending = [task] { (*task)(); }; }
        ready.notify_one(); return result.get();
    }
    Status start(const std::shared_ptr<Backend>& backend, int id, const std::string& tp_threads) {
        owner = backend;
        if (auto why=node.discover(id); !why.empty()) return unsupported(why);
        node_id=id;
        if (const auto* flag=std::getenv("EDGE0_NUMA_PIN")) {
            if (std::string_view(flag)!="0" && std::string_view(flag)!="1")
                return unsupported("EDGE0_NUMA_PIN expects 0 or 1");
            pin=flag[0]=='1';
        }
        auto count = resolve_tp_threads(tp_threads, backend->facility->cpu_threads(), node.cpu_count());
        if (!count) return Error{count.error().category, count.error().message + " on NUMA node " + std::to_string(id)};
        row_threads = count.value();
        type = *ggml_backend_cpu_buffer_type();
        type.context = this; type.device = backend->facility->device();
        type.iface.alloc_buffer = allocate;
        worker = std::thread([this] {
            for (;;) {
                std::function<void()> job;
                { std::unique_lock<std::mutex> lock(mutex);
                  ready.wait(lock,[&]{ return stop || pending; });
                  if (stop) return;
                  job.swap(pending); }
                job();
            }
        });
        return invoke([&]() -> Status {
            if (auto why=node.bind_thread(); !why.empty()) return unsupported(why);
            // Probe page binding and residency before the loader starts reading weights.
            auto* probe = allocate(&type, 1);
            if (!probe) return unsupported(alloc_failure);
            ggml_backend_buffer_free(probe); return {};
        });
    }
    static ggml_backend_buffer_t allocate(ggml_backend_buffer_type_t buft, std::size_t size) {
        auto& lane = *static_cast<Impl*>(buft->context);
        std::size_t bytes=0;
        auto* ptr=lane.node.allocate(size,bytes,alloc_failure);
        return wrap(ptr,bytes);
    }
    static ggml_backend_buffer_t wrap(void* ptr, std::size_t bytes) {
        if (!ptr) return nullptr;
        auto* buffer=ggml_backend_cpu_buffer_from_ptr(ptr,bytes);
        buffer->iface.free_buffer=[](ggml_backend_buffer_t b){ platform::NumaNode::release(b->context,b->size); };
        return buffer;
    }
};
NumaLane::NumaLane() : impl_(new Impl) {}
Result<std::shared_ptr<NumaWorkspace>> NumaLane::allocate_graph(Budget& budget, const std::string& device,
                                                              ggml_cgraph* graph, ggml_gallocr_t& out) {
    std::call_once(impl_->init_cache, [&] { impl_->cache = std::make_shared<Budget::WorkspaceCache>(budget); });
    return allocate_cached_graph(budget,device,graph,out,buffer_type(),impl_->cache,this);
}

Result<std::shared_ptr<NumaWorkspace>> allocate_cached_graph(Budget& budget, const std::string& device,
    ggml_cgraph* graph, ggml_gallocr_t& out, ggml_backend_buffer_type_t type,
    const std::shared_ptr<Budget::WorkspaceCache>& cache, const NumaLane* lane) {
    auto lease = std::make_shared<NumaWorkspace>();
    lease->type = *type;
    lease->type.context = lease.get();
    lease->type.iface.alloc_buffer = NumaWorkspace::borrow;
    std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)> allocator(
        ggml_gallocr_new(&lease->type), ggml_gallocr_free);
    std::size_t bytes = 0;
    ggml_gallocr_reserve_n_size(allocator.get(), graph, nullptr, nullptr, &bytes);
    if (bytes) {
        static const long page = sysconf(_SC_PAGESIZE);
        if (page <= 0 || bytes > std::numeric_limits<std::size_t>::max() - (page - 1))
            return Error{ErrorCategory::backend_error, "Invalid CPU workspace size"};
        bytes = (bytes + page - 1) / page * page;
        lease->storage = cache->take(budget, bytes);
        if (!lease->storage.buffer) {
            auto charge = budget.reserve(bytes, Purpose::workspace, device);
            if (!charge) return charge.error();
            lease->storage.charge = charge.value();
            auto buffer = ggml_backend_buft_alloc_buffer(type, bytes);
            if (!buffer) return lane ? lane->allocation_error() : Error{ErrorCategory::backend_error, "CPU workspace allocation failed"};
            lease->storage.buffer = {buffer, [](void* p) { ggml_backend_buffer_free(static_cast<ggml_backend_buffer_t>(p)); }};
        }
    }
    if (!ggml_gallocr_reserve(allocator.get(), graph) || !ggml_gallocr_alloc_graph(allocator.get(), graph))
        return Error{ErrorCategory::backend_error, "CPU graph workspace binding failed"};
    lease->cache = cache;
    out = allocator.release();
    return lease;
}
#ifndef EDGE0_NO_LINKED_CPU
void NumaSplit::start_rows() {
    auto rows = std::make_shared<RowWorkers>();
    for (int i = 0; i < 2; ++i) {
        auto* lane = lanes_[i].get();
        if (!rows->start(i, lane->impl_->row_threads, lane->buffer_type(),
                         [lane] { return !lane->bind_loader_thread(); })) return;
    }
    rows_ = std::move(rows);
    std::fprintf(stderr, "NUMA: TP worker pools node %d=%d, node %d=%d\n",
                 layout_.first, lanes_[0]->impl_->row_threads, layout_.second, lanes_[1]->impl_->row_threads);
}
ggml_tensor* parallel_mm(ggml_context* ctx, ggml_tensor* a, ggml_tensor* b, ggml_tensor* x,
                         const std::shared_ptr<NumaSplit>& split, ggml_tensor* slots) {
    if (!split) return nullptr;
    try {
        std::call_once(split->start_rows_, &NumaSplit::start_rows, split.get());
    } catch (const std::system_error&) { return nullptr; }
      catch (const std::bad_alloc&) { return nullptr; }
    if (!split->rows_) return nullptr;
    return slots ? split->rows_->expert_pair(ctx,a,b,x,slots) : split->rows_->build(ctx,a,b,x);
}
#endif
Status NumaLane::bind_loader_thread() const {
    if (auto why = impl_->node.bind_thread(); !why.empty()) return unsupported(why);
    return {};
}
ggml_backend_buffer_type_t NumaLane::buffer_type() const { return &impl_->type; }
ggml_backend_buffer_t NumaLane::allocate_experts(std::size_t size, std::size_t prefix, const NumaLane& peer) const {
    std::size_t bytes=0;
    auto* ptr=impl_->node.allocate(size,bytes,alloc_failure,&peer.impl_->node,prefix);
    return Impl::wrap(ptr,bytes);
}
Error NumaLane::allocation_error() const { return {ErrorCategory::backend_error,"Strict NUMA: " + (alloc_failure.empty() ? "workspace allocation failed" : alloc_failure)}; }
bool NumaLane::matches(const std::shared_ptr<Backend>& b) const { return b == impl_->owner.lock(); }
Result<ggml_status> NumaLane::compute(const Backend& logical, ggml_cgraph* graph, ggml_cgraph* empty) {
    const int threads = logical.facility->cpu_threads();
    return impl_->invoke([&]() -> Result<ggml_status> {
        auto& facility=impl_->facilities[threads];
        if (!facility) {
            // Newly created pthread workers inherit this dispatcher's affinity and memory policy.
            auto cpus=impl_->pin ? impl_->node.worker_cpus(threads) : std::vector<int>{};
            if (impl_->pin && cpus.empty()) return unsupported("Not enough CPUs for one pinned worker per thread");
            auto made=platform::BackendFacility::create("CPU",{threads,threads},cpus);
            if (!made.first) return unsupported(made.second);
            facility=std::move(made.first);
            if (impl_->pin) std::fprintf(stderr,"NUMA: pinned graph pool node %d threads=%d leader=%d\n",
                                         impl_->node_id,threads,cpus.back());
        }
        auto status=ggml_backend_graph_compute_async(facility.handle(),graph);
        return logical.confirm(facility.handle(),empty) ? status : GGML_STATUS_FAILED;
    });
}
#else
struct NumaLane::Impl {};
NumaLane::NumaLane() = default;
Result<std::shared_ptr<NumaWorkspace>> NumaLane::allocate_graph(Budget&, const std::string&, ggml_cgraph*, ggml_gallocr_t&) {
    return allocation_error();
}
Status NumaLane::bind_loader_thread() const { return unsupported("requires Linux"); }
ggml_backend_buffer_type_t NumaLane::buffer_type() const { return nullptr; }
ggml_backend_buffer_t NumaLane::allocate_experts(std::size_t,std::size_t,const NumaLane&) const { return nullptr; }
Error NumaLane::allocation_error() const { return unsupported("requires Linux"); }
bool NumaLane::matches(const std::shared_ptr<Backend>&) const { return false; }
Result<ggml_status> NumaLane::compute(const Backend&,ggml_cgraph*,ggml_cgraph*) { return allocation_error(); }
#endif
#if !defined(__linux__) || defined(__ANDROID__) || defined(EDGE0_NO_LINKED_CPU)
ggml_tensor* parallel_mm(ggml_context*, ggml_tensor*, ggml_tensor*, ggml_tensor*,
                         const std::shared_ptr<NumaSplit>&, ggml_tensor*) { return nullptr; }
#endif
NumaLane::~NumaLane() = default;
Result<std::shared_ptr<NumaSplit>> NumaSplit::create(const std::string& text,std::size_t layers,const Stages& stages) {
    const auto& tp_threads = stages.tp_threads;
    if (text == "off") {
        if (tp_threads != "auto") return Error{ErrorCategory::invalid_argument, "Explicit tp_threads requires strict NUMA"};
        return std::shared_ptr<NumaSplit>{};
    }
    auto parsed=parse_numa_split(text,layers); if (!parsed) return parsed.error();
#if defined(__linux__) && !defined(__ANDROID__)
    if (!single_cpu(stages))
        return unsupported("requires the same CPU backend for both stages");
    auto reg=ggml_backend_dev_backend_reg(stages.prefill->facility->device());
    auto features=reinterpret_cast<ggml_backend_get_features_t>(ggml_backend_reg_get_proc_address(reg,"ggml_backend_get_features"));
    auto is_numa=reinterpret_cast<bool(*)()>(ggml_backend_reg_get_proc_address(reg,"ggml_backend_cpu_is_numa"));
    if (!features || !is_numa || is_numa()) return unsupported("requires GGML without global NUMA scheduling");
    for (auto* f=features(reg); f && f->name; ++f) if (std::string_view(f->name)=="OPENMP") return unsupported("requires GGML_OPENMP=OFF");
    auto result=std::shared_ptr<NumaSplit>(new NumaSplit(parsed.value()));
    try {
        for (int i=0;i<2;++i) {
            auto& lane=result->lanes_[i]; lane=std::shared_ptr<NumaLane>(new NumaLane);
            if (auto e=lane->impl_->start(stages.prefill,i ? parsed.value().second : parsed.value().first,tp_threads)) return *e;
        }
    } catch (const std::system_error& e) { return unsupported(e.what()); }
    std::fprintf(stderr,"NUMA: selected nodes %d,%d (split layer %zu, strict)\n",
                 parsed.value().first,parsed.value().second,parsed.value().split);
    return result;
#else
    (void)stages; return unsupported("requires Linux");
#endif
}
}
