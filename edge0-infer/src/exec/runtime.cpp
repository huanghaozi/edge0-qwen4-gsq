#include "exec/budget.h"
#include <algorithm>

namespace edge0::exec {
const char* purpose_name(Purpose purpose) {
    switch (purpose) {
    case Purpose::resident_weights: return "resident_weights";
    case Purpose::experts: return "experts";
    case Purpose::session_state: return "session_state";
    case Purpose::workspace: return "workspace";
    case Purpose::transfer: return "transfer";
    case Purpose::staging: return "staging";
    case Purpose::metadata: return "metadata";
    }
    return "unknown";
}

struct Budget::State {
    explicit State(std::size_t maximum) : limit(maximum) {}
    std::mutex mutex;
    std::size_t limit, current = 0, peak = 0;
    std::map<Purpose, std::size_t> purposes;
    std::map<std::string, DeviceMemory> devices;
    // Lane caches register and unregister under this same lock. Never take a
    // backend lock here: a reservation can already be inside a backend call.
    std::vector<WorkspaceCache*> caches;
    std::size_t reclaimable = 0;
    void discard(Workspace& slot) {
        if (!slot.charge) return;
        slot.buffer.reset();
        auto& ticket = *slot.charge;
        reclaimable -= ticket.bytes_;
        current -= ticket.bytes_;
        purposes[ticket.purpose_] -= ticket.bytes_;
        devices[ticket.device_].current -= ticket.bytes_;
        ticket.bytes_ = 0; // Destructor must not re-enter mutex.
        slot.charge.reset();
    }
    void make_room(std::size_t bytes) {
        if (bytes <= limit - current) return;
        for (auto* cache : caches) for (auto& slot : cache->idle_) {
            discard(slot);
            if (bytes <= limit - current) return;
        }
    }
};
Budget::WorkspaceCache::WorkspaceCache(const Budget& budget) : state_(budget.state_) {
    std::lock_guard<std::mutex> lock(state_->mutex);
    state_->caches.push_back(this);
}
Budget::WorkspaceCache::~WorkspaceCache() {
    std::lock_guard<std::mutex> lock(state_->mutex);
    auto& caches = state_->caches;
    caches.erase(std::find(caches.begin(), caches.end(), this));
    for (auto& slot : idle_) state_->discard(slot);
}
Budget::Workspace Budget::WorkspaceCache::take(const Budget& budget, std::size_t bytes) {
    if (state_ != budget.state_) return {};
    std::lock_guard<std::mutex> lock(state_->mutex);
    for (auto& slot : idle_) if (slot.charge && slot.charge->bytes_ == bytes) {
        state_->reclaimable -= bytes;
        return std::move(slot);
    }
    return {};
}
void Budget::WorkspaceCache::put(Workspace workspace) {
    if (!workspace.buffer || !workspace.charge || workspace.charge->state_ != state_ ||
        workspace.charge->purpose_ != Purpose::workspace || workspace.charge.use_count() != 1 ||
        workspace.charge->bytes_ > 16 * 1024 * 1024) return;
    std::lock_guard<std::mutex> lock(state_->mutex);
    for (const auto& slot : idle_) if (slot.charge && slot.charge->bytes_ == workspace.charge->bytes_) return;
    auto empty = std::find_if(idle_.begin(), idle_.end(), [](const auto& item) { return !item.charge; });
    auto& slot = empty != idle_.end() ? *empty : idle_[next_++ % idle_.size()];
    state_->discard(slot);
    state_->reclaimable += workspace.charge->bytes_;
    slot = std::move(workspace);
}
Budget::Budget(std::size_t limit) : state_(std::make_shared<State>(limit)) {}
Budget::Reservation::Reservation(std::shared_ptr<State> state, std::size_t bytes, Purpose purpose, std::string device)
    : state_(std::move(state)), bytes_(bytes), purpose_(purpose), device_(std::move(device)) {}
Budget::Reservation::~Reservation() {
    if (bytes_ == 0) return;
    std::lock_guard<std::mutex> lock(state_->mutex);
    state_->current -= bytes_;
    state_->purposes[purpose_] -= bytes_;
    state_->devices[device_].current -= bytes_;
}
std::optional<Error> Budget::Reservation::resize(std::size_t bytes) {
    std::lock_guard<std::mutex> lock(state_->mutex);
    if (bytes > bytes_ && bytes - bytes_ > state_->limit - state_->current + state_->reclaimable)
        return Error{ErrorCategory::budget_exceeded, std::string("Budget exceeded: ") + purpose_name(purpose_)};
    if (bytes > bytes_) state_->make_room(bytes - bytes_);
    state_->current = state_->current - bytes_ + bytes;
    state_->purposes[purpose_] = state_->purposes[purpose_] - bytes_ + bytes;
    state_->peak = std::max(state_->peak, state_->current);
    auto& device = state_->devices[device_];
    device.current = device.current - bytes_ + bytes;
    device.peak = std::max(device.peak, device.current);
    bytes_ = bytes;
    return {};
}
std::size_t Budget::Reservation::size() const {
    std::lock_guard<std::mutex> lock(state_->mutex);
    return bytes_;
}
Result<std::vector<Budget::Ticket>> Budget::reserve(const std::vector<Charge>& charges) {
    std::unique_lock<std::mutex> lock(state_->mutex);
    std::size_t total = 0;
    for (const auto& charge : charges) {
        if (charge.bytes > state_->limit - state_->current + state_->reclaimable - total)
            return Error{ErrorCategory::budget_exceeded, std::string("Budget exceeded: ") + purpose_name(charge.purpose)};
        total += charge.bytes;
    }
    // Publish all charges atomically, so an insufficient compound request never
    // raises the historical peak or leaves a partial metadata reservation.
    std::vector<Ticket> tickets;
    tickets.reserve(charges.size());
    for (const auto& charge : charges) {
        state_->purposes.try_emplace(charge.purpose, 0);
        state_->devices.try_emplace(charge.device);
        tickets.push_back(Ticket(new Reservation(state_, 0, charge.purpose, charge.device)));
    }
    state_->make_room(total);
    for (std::size_t i = 0; i < charges.size(); ++i) {
        tickets[i]->bytes_ = charges[i].bytes;
        state_->purposes[charges[i].purpose] += charges[i].bytes;
        auto& device = state_->devices[charges[i].device];
        device.current += charges[i].bytes;
        device.peak = std::max(device.peak, device.current);
    }
    state_->current += total;
    state_->peak = std::max(state_->peak, state_->current);
    return tickets;
}
Result<Budget::Ticket> Budget::reserve(std::size_t bytes, Purpose purpose, const std::string& device) {
    auto result = reserve(std::vector<Charge>{{bytes, purpose, device}});
    if (!result) return result.error();
    return result.value().front();
}
std::size_t Budget::limit() const { return state_->limit; }
std::size_t Budget::current() const {
    std::lock_guard<std::mutex> lock(state_->mutex); return state_->current;
}
std::size_t Budget::current(Purpose purpose) const {
    std::lock_guard<std::mutex> lock(state_->mutex);
    const auto it = state_->purposes.find(purpose);
    return it == state_->purposes.end() ? 0 : it->second;
}
std::size_t Budget::peak() const {
    std::lock_guard<std::mutex> lock(state_->mutex); return state_->peak;
}
}

namespace edge0::exec {
BudgetSnapshot Budget::snapshot() const {
    std::lock_guard<std::mutex> lock(state_->mutex);
    BudgetSnapshot result{state_->limit, state_->current, state_->peak, state_->purposes, state_->devices};
    for (auto purpose : purposes) result.by_purpose.try_emplace(purpose, 0);
    return result;
}
}
