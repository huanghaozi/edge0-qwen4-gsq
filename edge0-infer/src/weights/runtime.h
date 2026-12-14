#pragma once
#include "weights/storage.h"
#include <list>

namespace edge0::weights {
// A lane owns its workers exclusively. Neither demand nor speculation steals
// work from another node, even if all local workers are busy.
class LoaderLane {
public:
    explicit LoaderLane(std::shared_ptr<exec::NumaLane> placement) : node(std::move(placement)) {}
    ~LoaderLane();
    exec::Status start(std::size_t count, const std::function<exec::Status()>& initialize);
    struct Job { const Write* owner; std::function<void()> run; };
    void submit(Priority priority, std::list<Job>&& jobs);
    void promote(const Write* owner);
    const std::shared_ptr<exec::NumaLane> node;
private:
    std::mutex mutex_;
    std::condition_variable ready_;
    std::list<Job> urgent_, background_;
    std::vector<std::thread> workers_;
    bool stopping_ = false;
};
}
