#include "weights/runtime.h"
#include "weights/expert_slots.h"
#include "exec/numa.h"
#include "tests/support/model_fixture.h"
#include "tests/support/runtime.h"
#include <fstream>
using namespace edge0;
using namespace edge0::weights;
using test::take;
using namespace std::chrono_literals;

int main(int argc, char** argv) {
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
        a.submit(nullptr, Priority::background, [&] {
            CHECK(std::this_thread::get_id() == first);
            blocked.set_value(); gate.wait();
        });
        CHECK(blocked.get_future().wait_for(5s) == std::future_status::ready);
        b.submit(nullptr, Priority::urgent, [&] {
            CHECK(std::this_thread::get_id() == second); done.set_value();
        });
        CHECK(done.get_future().wait_for(5s) == std::future_status::ready);
        release.set_value();
    }
    auto backend = test::backend(argc, argv);
    exec::Budget budget(32 * 1024 * 1024);
    Weights weights(budget, 1, true);
    CHECK(!weights.create_storage(backend, {{{GGML_TYPE_F32, {4}}, 1}}, exec::Purpose::experts));
    CHECK(weights.read_count() == 0 && budget.current() == 0);
    auto split = exec::NumaSplit::create("0:1:1", 2, {backend, backend});
    if (!split) {
        CHECK(split.error().category == ErrorCategory::unsupported);
        std::cout << "Scheduler passed; dual-node path unavailable: " << split.error().message << '\n';
        return 0;
    }
    fixture::Temp temp;
    auto path = temp.path / "slice";
    const float values[4] = {1,2,3,4};
    { std::ofstream out(path, std::ios::binary); out.write(reinterpret_cast<const char*>(values), sizeof(values)); }
    Source source{path.string(), 0, sizeof(values), {GGML_TYPE_F32, {4}}};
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
