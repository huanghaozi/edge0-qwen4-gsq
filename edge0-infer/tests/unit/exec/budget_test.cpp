#include "exec/budget.h"
#include "tests/support/check.h"
#include <random>
#include <thread>
using edge0::exec::Purpose;
using edge0::exec::Budget;
#include <vector>
static Budget::Workspace workspace(Budget& budget, std::size_t bytes) {
    Budget::Workspace item;
    item.charge = budget.reserve(bytes, Purpose::workspace, "CPU").value();
    item.buffer = {new int(7), [](void* p) { delete static_cast<int*>(p); }};
    return item;
}
static void workspace_cache() {
    Budget budget(100), other(100);
    {
        Budget::WorkspaceCache a(budget), b(budget);
        a.put(workspace(budget, 60));
        CHECK(budget.current(Purpose::workspace) == 60 && budget.snapshot().by_device.at("CPU").current == 60);
        CHECK(!a.take(other, 60).buffer && !b.take(budget, 60).buffer && !a.take(budget, 59).buffer);
        auto active = a.take(budget, 60);
        CHECK(active.buffer && !a.take(budget, 60).buffer);
        CHECK(!budget.reserve(41, Purpose::metadata, "host"));
        a.put(std::move(active));
        auto state = budget.reserve(40, Purpose::session_state, "CPU").value();
        CHECK(state->resize(101) && budget.current() == 100);
        CHECK(!state->resize(90) && budget.current() == 90 && !a.take(budget, 60).buffer);
        state.reset();
        a.put(workspace(budget, 40));
        b.put(workspace(budget, 40));
        CHECK(!budget.reserve({{90, Purpose::workspace, "CPU"}, {11, Purpose::metadata, "host"}}));
        CHECK(budget.current() == 80);
        CHECK(budget.reserve({{90, Purpose::workspace, "CPU"}, {10, Purpose::metadata, "host"}}));
        CHECK(budget.current() == 0 && budget.peak() == 100);
        for (std::size_t i = 1; i <= 5; ++i) a.put(workspace(budget, i));
        a.put(workspace(budget, 5));
        CHECK(budget.current() == 14);
    }
    CHECK(budget.current() == 0);
}
int main() {
    workspace_cache();
    edge0::exec::Budget budget(100);
    {
        auto a = budget.reserve(40, Purpose::session_state, "CPU"); CHECK(a);
        CHECK(budget.current() == 40 && budget.peak() == 40 && budget.current(edge0::exec::Purpose::session_state) == 40);
        auto rejected = budget.reserve(61, Purpose::metadata, "host");
        CHECK(!rejected && rejected.error().category == edge0::ErrorCategory::budget_exceeded);
        CHECK(budget.current() == 40 && budget.peak() == 40);
        CHECK(a.value()->resize(101));
        CHECK(a.value()->size() == 40 && budget.peak() == 40);
        CHECK(!a.value()->resize(60));
        CHECK(budget.current() == 60 && budget.peak() == 60);
        CHECK(!a.value()->resize(20));
        CHECK(budget.current() == 20 && budget.peak() == 60);
        auto group = budget.reserve(std::vector<edge0::exec::Budget::Charge>{{30, Purpose::session_state, "CPU"}, {51, Purpose::metadata, "host"}});
        CHECK(!group && budget.current() == 20 && budget.peak() == 60);
    }
    CHECK(budget.current() == 0);
    std::mt19937 random(731);
    std::vector<edge0::exec::Budget::Ticket> tickets;
    std::map<Purpose, std::size_t> expected;
    std::map<std::string, std::size_t> peaks;
    for (int step = 0; step < 3000; ++step) {
        const auto before = budget.snapshot();
        if (tickets.empty() || random() % 3 == 0) {
            const auto purpose = edge0::exec::purposes[random() % 7];
            const std::string device = random() % 2 ? "CPU" : "MTL0";
            const auto bytes = random() % 80;
            auto ticket = budget.reserve(bytes, purpose, device);
            if (ticket) tickets.push_back(ticket.value());
            else {
                const auto after = budget.snapshot();
                CHECK(after.current == before.current && after.peak == before.peak);
                CHECK(after.by_purpose == before.by_purpose);
                CHECK(after.by_device.size() == before.by_device.size());
                for (const auto& item : before.by_device) {
                    CHECK(after.by_device.at(item.first).current == item.second.current);
                    CHECK(after.by_device.at(item.first).peak == item.second.peak);
                }
            }
        } else {
            auto index = random() % tickets.size();
            if (random() % 2) tickets.erase(tickets.begin() + index);
            else {
                const auto old = tickets[index]->size();
                if (tickets[index]->resize(random() % 120)) CHECK(tickets[index]->size() == old);
            }
        }
        const auto now = budget.snapshot();
        std::size_t sum = 0, devices = 0;
        expected.clear();
        for (const auto& ticket : tickets) expected[ticket->purpose()] += ticket->size();
        CHECK(now.by_purpose.size() == 7);
        for (auto purpose : edge0::exec::purposes) {
            CHECK(now.by_purpose.at(purpose) == expected[purpose]);
            sum += now.by_purpose.at(purpose);
        }
        for (const auto& item : now.by_device) {
            devices += item.second.current;
            peaks[item.first] = std::max(peaks[item.first], item.second.current);
            // CPU already reached 60 during the deterministic resize sequence.
            if (item.first == "CPU") peaks[item.first] = std::max(peaks[item.first], std::size_t(60));
            CHECK(item.second.peak == peaks[item.first]);
        }
        CHECK(sum == now.current && devices == now.current);
    }
    tickets.clear();
    std::vector<std::thread> workers;
    for (int i = 0; i < 8; ++i) workers.emplace_back([&] {
        for (int j = 0; j < 1000; ++j) { auto ticket = budget.reserve(10, Purpose::workspace, "CPU"); CHECK(ticket); }
    });
    for (auto& worker : workers) worker.join();
    CHECK(budget.current() == 0 && budget.current(Purpose::workspace) == 0);
    CHECK(budget.peak() <= budget.limit());
    std::cout << "budget: lifetime, per-purpose counts, atomic rejection, resize, peak and 8000 concurrent reservations passed\n";
}
