#pragma once
#include "weights/storage.h"

namespace edge0::weights {
// A lane owns its workers exclusively. Neither demand nor speculation steals
// work from another node, even if all local workers are busy.
class LoaderLane {
public:
    explicit LoaderLane(std::shared_ptr<exec::NumaLane> placement) : node(std::move(placement)) {}
    ~LoaderLane();
    exec::Status start(std::size_t count, const std::function<exec::Status()>& initialize);
    void submit(const Write* owner, Priority priority, std::function<void()> run);
    void promote(const Write* owner);
    const std::shared_ptr<exec::NumaLane> node;
private:
    struct Job { const Write* owner; std::function<void()> run; };
    std::mutex mutex_;
    std::condition_variable ready_;
    std::deque<Job> urgent_, background_;
    std::vector<std::thread> workers_;
    bool stopping_ = false;
};
}
