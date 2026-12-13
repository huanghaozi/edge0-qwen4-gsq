#include "exec/row_workers.h"
#include "platform/numa.h"
#include "gguf.h"

#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <sys/stat.h>

namespace {
using Node = edge0::platform::NumaNode;
using Error = std::runtime_error;

struct Options {
    std::string model;
    std::vector<std::string> tensors;
    int nodes[2] = {-1, -1};
    int threads = 0, expert = 0, warmup = 3, iters = 20;
    bool list = false, dense = false;
};

int number(const std::string& s, int minimum = 0) {
    int n = 0;
    auto end = s.data() + s.size();
    auto result = std::from_chars(s.data(), end, n);
    if (result.ec != std::errc{} || result.ptr != end || n < minimum) throw Error("invalid number: " + s);
    return n;
}

Options parse(int argc, char** argv) {
    Options opt;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--list") { opt.list = true; continue; }
        if (arg == "--all-dense") { opt.dense = true; continue; }
        if (++i == argc) throw Error("missing value for " + arg);
        std::string value = argv[i];
        if (arg == "--model") opt.model = value;
        else if (arg == "--tensor") opt.tensors.push_back(value);
        else if (arg == "--threads") opt.threads = number(value, 2);
        else if (arg == "--expert") opt.expert = number(value);
        else if (arg == "--warmup") opt.warmup = number(value);
        else if (arg == "--iters") opt.iters = number(value, 1);
        else if (arg == "--nodes") {
            auto comma = value.find(',');
            if (comma == std::string::npos) throw Error("expected --nodes A,B");
            opt.nodes[0] = number(value.substr(0, comma));
            opt.nodes[1] = number(value.substr(comma + 1));
            if (opt.nodes[0] == opt.nodes[1]) throw Error("two distinct nodes required");
        } else throw Error("unknown argument: " + arg);
    }
    if (opt.model.empty() || int(opt.list)+int(opt.dense)+int(!opt.tensors.empty())!=1) throw Error("use --model FILE and --list, --all-dense or --tensor NAME");
    return opt;
}

std::string csv(const std::string& name) {
    std::string result = "\"";
    for (char c : name) {
        if (c == '"') result += '"';
        result += c;
    }
    return result + '"';
}

bool supported(gguf_context* file, int64_t id) {
    const auto* ne = gguf_get_tensor_ne(file, id);
    const auto* traits = ggml_get_type_traits_cpu(gguf_get_tensor_type(file, id));
    if (!traits->vec_dot || ne[0] <= 0 || ne[0] > std::numeric_limits<int>::max() ||
        ne[1] < 2 || ne[2] < 1 || ne[3] != 1) return false;
    const auto dot = traits->vec_dot_type;
    // RowWorkers has a fixed 16 KiB conversion buffer per group.
    return dot == GGML_TYPE_F32 || (ggml_get_type_traits_cpu(dot)->from_float &&
        ne[0] % ggml_blck_size(dot) == 0 && ggml_row_size(dot, ne[0]) <= 16384);
}

struct Mapping {
    void* data = nullptr;
    size_t length = 0;
    ~Mapping() { if (data) Node::release(data, length); }
};

struct Result {
    double ns = 0;
    double max_error = 0;
    std::vector<float> values;
};

Result measure(const Options& opt, const Node* nodes, int mode, FILE* input, size_t offset,
               ggml_type type, int64_t k, int64_t rows, const std::vector<float>& reference) {
    const bool dual=mode!=0;
    const size_t stride = ggml_row_size(type, k);
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(ggml_init({1024 * 1024, nullptr, true}), ggml_free);
    if (!ctx) throw Error("GGML context allocation failed");
    Mapping memory[2];
    ggml_tensor* w[2];
    edge0::exec::RowWorkers workers;
    for (int side = 0; side < 2; ++side) {
        const Node& node = nodes[dual ? side : 0];
        const int64_t count = side ? rows - rows/2 : rows/2;
        const size_t bytes = stride * count;
        std::string failure;
        auto& map = memory[side];
        map.data = node.allocate(bytes, map.length, failure);
        if (!map.data) throw Error(failure);
        if (fseeko(input, offset, SEEK_SET) || fread(map.data, 1, bytes, input) != bytes)
            throw Error("cannot read GGUF matrix rows");
        offset += bytes;
        w[side] = ggml_new_tensor_2d(ctx.get(), type, k, count);
        w[side]->data = map.data;
        const int threads = mode==2 ? opt.threads : (side ? opt.threads - opt.threads/2 : opt.threads/2);
        if (!workers.start(side, threads, ggml_backend_cpu_buffer_type(), [&node] {
            auto error = node.bind_thread();
            if (!error.empty()) throw Error(error);
            return true;
        })) throw Error("worker setup failed");
    }

    auto* x = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, k, 1);
    std::vector<float> activation(k);
    uint32_t seed = 42;
    for (auto& f : activation) {
        seed = seed * 1664525u + 1013904223u;
        f = static_cast<float>(seed >> 8) / 8388608.f - 1.f;
    }
    x->data = activation.data();
    Result result;
    result.values.resize(rows);
    auto* y = workers.build(ctx.get(), w[0], w[1], x);
    if (!y) throw Error("matrix unsupported by RowWorkers");
    y->data = result.values.data();

    // Untimed single-thread GGML reference, independent of custom dispatch and output offsets.
    std::vector<float> expected;
    if (!dual) {
        expected.resize(rows, std::numeric_limits<float>::quiet_NaN());
        auto* graph = ggml_new_graph(ctx.get());
        for (int side = 0; side < 2; ++side) {
            auto* ref = ggml_mul_mat(ctx.get(), w[side], x);
            ref->data = expected.data() + (side ? rows/2 : 0);
            ggml_build_forward_expand(graph, ref);
        }
        auto plan = ggml_graph_plan(graph, 1, nullptr);
        std::vector<uint8_t> scratch(plan.work_size);
        plan.work_data = scratch.data();
        if (ggml_graph_compute(graph, &plan) != GGML_STATUS_SUCCESS) throw Error("GGML reference failed");
    }
    auto* graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, y);
    auto plan = ggml_graph_plan(graph, 1, nullptr);
    std::vector<uint8_t> scratch(plan.work_size);
    plan.work_data = scratch.data();
    auto run = [&] {
        if (ggml_graph_compute(graph, &plan) != GGML_STATUS_SUCCESS) throw Error("GGML dispatch failed");
    };
    for (int i = 0; i < opt.warmup; ++i) run();
    std::fill(result.values.begin(), result.values.end(), std::numeric_limits<float>::quiet_NaN());
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    for (int i = 0; i < opt.iters; ++i) run();
    result.ns = std::chrono::duration<double, std::nano>(Clock::now() - start).count() / opt.iters;
    if (!(result.ns > 0)) throw Error("invalid timing");
    const auto& baseline = dual ? reference : expected;
    for (size_t i = 0; i < baseline.size(); ++i) {
        double ref = baseline[i], actual = result.values[i], error = std::abs(actual - ref);
        if (!std::isfinite(actual) || !std::isfinite(ref) || error > (dual ? 0 : 1e-4 + 1e-4 * std::abs(ref)))
            throw Error(std::string(dual ? "A/B" : "GGML reference") + " mismatch at row " + std::to_string(i) +
                        ": expected " + std::to_string(ref) + ", got " + std::to_string(actual));
        result.max_error = std::max(result.max_error, error);
    }
    return result;
}
} // namespace

int main(int argc, char** argv) try {
    if (argc == 2 && std::string(argv[1]) == "--help") {
        std::cout << "edge0-matrix-bench --model FILE.gguf (--list | --all-dense | --tensor NAME [--tensor NAME ...])\n"
                     "  [--nodes 0,1] [--threads N] [--expert 0] [--warmup 3] [--iters 20]\n"
                     "N per node (default smaller allowed CPU count, minimum 2). A: N on first node;\n"
                     "B: N on each node. Expert selects one 3D slice. CSV to stdout. Effective GB/s\n"
                     "counts stored weight bytes per GEMV, including cache hits, not measured DRAM traffic.\n";
        return 0;
    }
    auto opt = parse(argc, argv);
    std::unique_ptr<FILE, decltype(&fclose)> input(fopen(opt.model.c_str(), "rb"), fclose);
    struct stat st{};
    if (!input || fstat(fileno(input.get()), &st) || st.st_size <= 0) throw Error("cannot open model: " + opt.model);
    std::unique_ptr<gguf_context, decltype(&gguf_free)> file(
        gguf_init_from_file_ptr(input.get(), {true, nullptr}), gguf_free);
    if (!file) throw Error("invalid GGUF metadata");
    auto* gguf = file.get();
    ggml_cpu_init();
    if(opt.dense) {
        for(int64_t id=0;id<gguf_get_n_tensors(gguf);++id) {
            const std::string name=gguf_get_tensor_name(gguf,id);
            bool include=name=="output.weight" || name=="output_hc_down.weight" || name=="output_hc_up.weight";
            if(name.rfind("blk.",0)==0 && name.rfind("blk.40.",0)!=0) {
                const auto dot=name.find('.',4);
                const auto op=name.substr(dot+1);
                for(auto family:{"attn_qkv_gate","attn_q","attn_k","attn_v","attn_output","ssm_out","hc_attn_down_inject","hc_ffn_down_inject","hc_attn_up","hc_ffn_up"})
                    if(op==std::string(family)+".weight") include=true;
            }
            if(include) opt.tensors.push_back(name);
        }
        if(opt.tensors.empty()) throw Error("no dense Qwen4 matrices found");
    }
    if (opt.list) {
        std::cout << "tensor,type,cols,rows,experts,row_bytes\n";
        for (int64_t id = 0; id < gguf_get_n_tensors(gguf); ++id) {
            if (!supported(gguf, id)) continue;
            auto* ne = gguf_get_tensor_ne(gguf, id);
            auto type = gguf_get_tensor_type(gguf, id);
            std::cout << csv(gguf_get_tensor_name(gguf, id)) << ',' << ggml_type_name(type) << ',' << ne[0]
                      << ',' << ne[1] << ',' << ne[2] << ',' << ggml_row_size(type, ne[0]) << '\n';
        }
        return 0;
    }
    Node nodes[2];
    if(opt.nodes[0]<0) {
        using edge0::platform::NumaTopology;
        auto selected=NumaTopology::discover().select(NumaTopology::read_list("/sys/devices/system/node/has_memory"),NumaTopology::cpulist);
        if(selected.size()!=2) throw Error("need two allowed NUMA nodes with CPUs and memory");
        std::copy(selected.begin(),selected.end(),opt.nodes);
    }
    for (int i = 0; i < 2; ++i) {
        auto error = nodes[i].discover(opt.nodes[i]);
        if (!error.empty()) throw Error(error);
    }
    const int available = std::min(nodes[0].cpu_count(), nodes[1].cpu_count());
    if (!opt.threads) opt.threads = available;
    if (opt.threads < 2 || opt.threads > available) throw Error("need at least --threads allowed CPUs on each node (minimum 2)");
    std::cout << "tensor,type,cols,rows,expert,row_bytes,matrix_bytes,node_a,node_b,threads_per_node,warmup,iters,"
                 "one_us,both_us,one_GB_s,both_GB_s,speedup,ref_max_abs,ab_max_abs,equal_threads_us,equal_threads_speedup\n" << std::setprecision(10);
    for (const auto& name : opt.tensors) {
        const auto id = gguf_find_tensor(gguf, name.c_str());
        if (id < 0 || !supported(gguf, id)) throw Error("missing or unsupported tensor: " + name);
        const auto* ne = gguf_get_tensor_ne(gguf, id);
        const auto type = gguf_get_tensor_type(gguf, id);
        const int expert = ne[2] > 1 ? opt.expert : 0;
        if (expert >= ne[2]) throw Error("expert out of range: " + name);
        const size_t stride = ggml_row_size(type, ne[0]);
        const size_t size = st.st_size, data = gguf_get_data_offset(gguf), pos = gguf_get_tensor_offset(gguf, id);
        if (data > size || pos > size - data || size_t(ne[1]) > (size - data - pos) / stride / size_t(ne[2]))
            throw Error("truncated GGUF tensor: " + name);
        const size_t bytes = stride * ne[1], offset = data + pos + bytes * expert;
        auto a = measure(opt, nodes, 0, input.get(), offset, type, ne[0], ne[1], {});
        auto equal = measure(opt, nodes, 1, input.get(), offset, type, ne[0], ne[1], a.values);
        auto b = measure(opt, nodes, 2, input.get(), offset, type, ne[0], ne[1], a.values);
        std::cout << csv(name) << ',' << ggml_type_name(type) << ',' << ne[0] << ',' << ne[1] << ',' << expert
                  << ',' << stride << ',' << bytes << ',' << opt.nodes[0] << ',' << opt.nodes[1] << ',' << opt.threads
                  << ',' << opt.warmup << ',' << opt.iters << ',' << a.ns/1000 << ',' << b.ns/1000 << ','
                  << bytes/a.ns << ',' << bytes/b.ns << ',' << a.ns/b.ns << ',' << a.max_error << ',' << b.max_error
                  << ',' << equal.ns/1000 << ',' << a.ns/equal.ns << std::endl;
        if (!std::cout) throw Error("CSV output failed");
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << "edge0-matrix-bench: " << e.what() << '\n';
    return 1;
}
