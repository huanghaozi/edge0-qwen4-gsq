#include "weights/runtime.h"
#include "weights/expert_slots.h"
#include "exec/numa.h"
#include "tests/support/model_fixture.h"
#include "tests/support/runtime.h"
#include <fstream>
#include <cstdlib>
using namespace edge0;
using namespace edge0::weights;
using test::take;
using namespace std::chrono_literals;

int main(int argc, char** argv) {
    CHECK(Weights::model_loader_threads(false) == 4);
#ifdef __linux__
    const char* key = "EDGE0_NUMA_READERS_PER_NODE";
    CHECK(unsetenv(key) == 0 && Weights::model_loader_threads(true) == 8);
    for (const char* invalid : {"", "0", "9", "12", "2x", "-1"}) {
        CHECK(setenv(key, invalid, 1) == 0 && Weights::model_loader_threads(true) == 8);
    }
    CHECK(setenv(key, "1", 1) == 0 && Weights::model_loader_threads(true) == 2);
    CHECK(setenv(key, "8", 1) == 0 && Weights::model_loader_threads(true) == 16);
    CHECK(Weights::model_loader_threads(false) == 4);
    {
        exec::Budget small(32 * 1024 * 1024);
        Weights configured(small, Weights::model_loader_threads(true), true);
        CHECK(configured.staging_bytes() == 64 * 1024 * 1024);
        CHECK(configured.ensure_staging() && !small.current() && !configured.read_count());
    }
    CHECK(unsetenv(key) == 0);
#endif
    // Exercise the production scheduler even on single-node or restricted hosts.
    {
        int initialized = 0;
        LoaderLane partial(nullptr);
        auto error = partial.start(3, [&]() -> exec::Status {
            if (++initialized == 2) return Error{ErrorCategory::unsupported, "affinity denied"};
            return {};
        });
        CHECK(error && error->message == "affinity denied" && initialized == 2);
    }
    {
        std::promise<void> blocked, release, done;
        auto gate = release.get_future();
        std::thread::id first, second;
        LoaderLane a(nullptr), b(nullptr);
        CHECK(!a.start(1, [&] { first = std::this_thread::get_id(); return exec::Status{}; }));
        CHECK(!b.start(1, [&] { second = std::this_thread::get_id(); return exec::Status{}; }));
        CHECK(first != second && first != std::this_thread::get_id());
        a.submit(Priority::background, {{nullptr, [&] {
            CHECK(std::this_thread::get_id() == first);
            blocked.set_value(); gate.wait();
        }}});
        CHECK(blocked.get_future().wait_for(5s) == std::future_status::ready);
        b.submit(Priority::urgent, {{nullptr, [&] {
            CHECK(std::this_thread::get_id() == second); done.set_value();
        }}});
        CHECK(done.get_future().wait_for(5s) == std::future_status::ready);
        release.set_value();
    }
    auto backend = test::backend(argc, argv);
    exec::Budget budget(32 * 1024 * 1024);
    fixture::Temp temp;
    auto path = temp.path / "slice";
    const float values[4] = {1,2,3,4};
    { std::ofstream out(path, std::ios::binary); out.write(reinterpret_cast<const char*>(values), sizeof(values)); }
    Source source{path.string(), 0, sizeof(values), {GGML_TYPE_F32, {4}}};
    {
        // Six independent projections on one lane. No worker may finish before four enter.
        Weights local(budget, 4);
        PoolDescription desc;
        desc.slots = 2; desc.projections.fill(source.layout);
        desc.experts.assign(2, {source,source,source});
        auto pool = take(ExpertPool::create_pools(local, backend, desc));
        std::promise<void> entered, release;
        auto gate = release.get_future().share();
        std::atomic<int> started{0};
        local.before_read = [&](std::size_t) {
            if (++started == 4) entered.set_value();
            gate.wait();
        };
        auto pending = take(pool->prepare({0,1}, Priority::urgent));
        CHECK(entered.get_future().wait_for(5s) == std::future_status::ready);
        CHECK(started == 4 && !pool->ready(pending));
        release.set_value();
        CHECK(take(pool->await_ready(pending)).activity.loads == 2);
        CHECK(started == 6 && local.read_count() == 6);
        CHECK(!pool->close());
    }
    Weights weights(budget, 1, true);
    CHECK(!weights.create_storage(backend, {{{GGML_TYPE_F32, {4}}, 1}}, exec::Purpose::experts));
    CHECK(weights.read_count() == 0 && budget.current() == 0);
    auto split = exec::NumaSplit::create("0:1:1", 2, {backend, backend});
    if (!split) {
        CHECK(split.error().category == ErrorCategory::unsupported);
        std::cout << "Scheduler passed; dual-node path unavailable: " << split.error().message << '\n';
        return 0;
    }
    PoolDescription desc;
    desc.slots = 1; desc.projections.fill(source.layout); desc.experts.push_back({source,source,source});
    std::array<std::shared_ptr<ExpertPool>, 2> pools;
    for (std::uint32_t i = 0; i < 2; ++i) {
        exec::NumaAllocation placement(split.value(), i);
        desc.layer = i;
        pools[i] = take(ExpertPool::create_pools(weights, backend, desc));
    }
    weights.direct = [](ggml_backend_t, ggml_backend_buffer_t) { return false; };
    std::promise<void> blocked, release;
    auto gate = release.get_future();
    std::atomic<bool> first{true};
    weights.before_read = [&](std::size_t) {
        if (first.exchange(false)) { blocked.set_value(); gate.wait(); }
    };
    auto pending = take(pools[0]->prepare({0}, Priority::background));
    CHECK(blocked.get_future().wait_for(5s) == std::future_status::ready);
    auto other = std::async(std::launch::async, [&] {
        return pools[1]->await_ready(take(pools[1]->prepare({0}, Priority::urgent)));
    });
    CHECK(other.wait_for(5s) == std::future_status::ready && other.get());
    release.set_value();
    CHECK(pools[0]->await_ready(pending));
    CHECK(budget.current(exec::Purpose::staging) == 8 * 1024 * 1024);
    for (auto& pool : pools) CHECK(!pool->close());
}
