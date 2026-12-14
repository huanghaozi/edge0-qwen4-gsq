#include "platform/backend.h"
#include "platform/numa.h"
#include "tests/support/check.h"
#include <type_traits>
#include <utility>
#include <thread>

int main() {
    using edge0::platform::BackendFacility;
    static_assert(!std::is_copy_constructible_v<BackendFacility>);
    CHECK(!edge0::platform::compiled_backends().empty());
    CHECK(!edge0::platform::devices().empty());
    for (int i = 0; i < 2; ++i) {
        auto created = BackendFacility::create("CPU");
        CHECK(created.first);
        CHECK(created.second.empty());
        BackendFacility moved(std::move(created.first));
        CHECK(moved);
        CHECK(!created.first);
        BackendFacility assigned;
        assigned = std::move(moved);
        CHECK(assigned);
        CHECK(!moved);
    }
    auto invalid = BackendFacility::create("nonexistent-device");
    CHECK(!invalid.first);
    CHECK(invalid.second.find("does not exist or backend was not compiled") != std::string::npos);
    CHECK(edge0::platform::probe("CPU").first);
    CHECK(!edge0::platform::probe("nonexistent-device").first);
    using namespace edge0::platform;
    CHECK(!BackendFacility::create("CPU",{2,2},{0,0}).first);
    CHECK(!BackendFacility::create("CPU",{1,1},{-1}).first);
    CHECK(!BackendFacility::create("CPU",{1,2},{0}).first);
#if defined(__linux__) && !defined(__ANDROID__)
    NumaTopology topology;
    topology.memory=numa_ids("0,2-4,7,9");
    CPU_SET(4,&topology.allowed);
    CPU_SET(11,&topology.allowed);
    CPU_SET(21,&topology.allowed);
    CPU_SET(31,&topology.allowed);
    auto cpus=[](int node) {
        switch (node) {
            case 0: return "0-2"; // No allowed CPU.
            case 1: return "4";   // Outside Mems_allowed_list.
            case 2: return "";    // Memory only.
            case 3: return "8-10,11";
            case 4: return "12-16,21";
            case 7: return "30-31";
            default: return "";
        }
    };
    CHECK(topology.select("0-3,7,9",cpus)==std::vector<int>({3,7}));
    CHECK(topology.select("0-4,7,9",cpus)==std::vector<int>({3,4}));
    CPU_CLR(11,&topology.allowed);
    CHECK(topology.select("0-3,7,9",cpus)==std::vector<int>({7}));
    topology.memory=numa_ids("0,7-");
    CHECK(topology.select("0-3,7,9",cpus).empty());
    // A NUMA dispatcher lives on its own thread. Check actual CPU masks inside
    // a multi-task GGML op without changing affinity on the test's caller.
    std::thread([] {
        cpu_set_t allowed;
        CHECK(sched_getaffinity(0,sizeof(allowed),&allowed)==0);
        std::vector<int> list;
        for (int i=0;i<GGML_MAX_N_THREADS && list.size()<2;++i)
            if (CPU_ISSET(i,&allowed)) list.push_back(i);
        if (list.size()!=2) return;
        auto made=BackendFacility::create("CPU",{2,2},list);
        CHECK(made.first);
        auto* ctx=ggml_init({2u<<20,nullptr,false});
        CHECK(ctx);
        auto* x=ggml_new_tensor_1d(ctx,GGML_TYPE_F32,2);
        int observed[2]={-1,-1};
        auto* out=ggml_custom_4d(ctx,GGML_TYPE_F32,2,1,1,1,&x,1,
            [](ggml_tensor*,int ith,int nth,void* ptr) {
                cpu_set_t local;
                CHECK(nth==2 && sched_getaffinity(0,sizeof(local),&local)==0 && CPU_COUNT(&local)==1);
                static_cast<int*>(ptr)[ith]=sched_getcpu();
            },2,observed);
        auto* graph=ggml_new_graph(ctx);
        ggml_build_forward_expand(graph,out);
        CHECK(ggml_backend_graph_compute(made.first.handle(),graph)==GGML_STATUS_SUCCESS);
        CHECK(observed[0]==list[1] && observed[1]==list[0]);
        ggml_free(ctx);
    }).join();
#endif
    CHECK(consumption({true, false, false}) == Consumption::direct);
    CHECK(consumption({true, true, true}) == Consumption::direct);
    CHECK(consumption({false, true, true}) == Consumption::wrap);
    CHECK(consumption({false, false, true}) == Consumption::copy);
    CHECK(consumption({false, true, false}) == Consumption::copy);
    auto first = BackendFacility::create("CPU"), second = BackendFacility::create("CPU");
    CHECK(first.first && second.first);
    CHECK(first.first.handle() != second.first.handle());
    const auto type = ggml_backend_get_default_buffer_type(first.first.handle());
    CHECK(consumption(type, second.first.handle()) == Consumption::direct);
    const std::vector<ggml_backend_t> consumers{first.first.handle(), second.first.handle()};
    CHECK(choose_storage_home(consumers) == type);
    CHECK(choose_storage_home(consumers) == choose_storage_home(consumers));
    std::vector<ggml_backend_t> visited;
    CHECK(choose_storage_home(consumers, [&](auto home, auto consumer) {
        CHECK(home == type); visited.push_back(consumer); return Consumption::wrap;
    }) == type);
    CHECK(visited == consumers);
    CHECK(!choose_storage_home(consumers, [](auto, auto) { return Consumption::copy; }));
    CHECK(!choose_storage_home({}));
    CHECK(!choose_storage_home({nullptr}));
    CHECK(!wrap_host_buffer(nullptr, first.first.handle(), 1));

    using edge0::platform::default_cpu_threads;
    const auto generic = default_cpu_threads(12, false);
    CHECK(generic.decode == 4 && generic.prefill == 4);
    const std::pair<unsigned, int> generic_cases[] = {{0, 1}, {1, 1}, {2, 2}, {3, 3}, {4, 4}, {128, 4}};
    for (const auto& [logical, expected] : generic_cases) {
        const auto limited = default_cpu_threads(logical, false);
        CHECK(limited.decode == expected && limited.prefill == expected);
    }
    const auto android = default_cpu_threads(8, true);
    CHECK(android.decode == 6 && android.prefill == 8);
    const auto sm8975 = default_cpu_threads(8, true, false, "SM8975");
    CHECK(sm8975.decode == 4 && sm8975.prefill == 8);
    const auto sm8750 = default_cpu_threads(8, true, false, "SM8750");
    CHECK(sm8750.decode == 6 && sm8750.prefill == 8);
    // Windows rule: physical = logical / 2; decode = max(1, physical - 2),
    // prefill = min(logical, physical + 2). i5-12400 (logical 12, physical 6).
    const auto windows = default_cpu_threads(12, false, true);
    CHECK(windows.decode == 4 && windows.prefill == 8);
    const auto windows8 = default_cpu_threads(8, false, true);
    CHECK(windows8.decode == 2 && windows8.prefill == 6);
    const auto windows4 = default_cpu_threads(4, false, true);
    CHECK(windows4.decode == 1 && windows4.prefill == 4);

    std::cout << "platform: 2 create/release cycles, move construction/assignment, invalid device, probes, "
                 "default CPU thread rules passed\n";
}
