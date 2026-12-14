#pragma once

#include "ggml-cpu.h"
#include <algorithm>
#include <condition_variable>
#include <functional>
#include <future>
#include <limits>
#include <memory>
#include <thread>
#include <vector>

#if defined(GGML_GSQ_PAIR) && (GGML_GSQ_PAIR & 1)
extern "C" bool gsq_pair_rows(int,int,int,const char*,size_t,const void*,const void*,float*,float*);
#endif

namespace edge0::exec {
// Independent of the graph dispatchers: either dispatcher can be blocked inside GGML.
class RowWorkers {
    static constexpr size_t capacity = 16384;
    struct Group {
        std::vector<std::thread> threads;
        std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> scratch{nullptr, ggml_backend_buffer_free};
        std::mutex mutex;
        std::condition_variable launch, ready, done;
        ggml_tensor* dst = nullptr;
        int64_t first = 0, end = 0;
        size_t generation = 0, prepared = 0, remaining = 0;
        bool stop = false;

        ~Group() {
            { std::lock_guard<std::mutex> lock(mutex); stop = true; }
            launch.notify_one();
            ready.notify_all();
            for (auto& thread : threads) thread.join();
        }
        void run(int side, int index, int count) {
            auto* storage = static_cast<char*>(ggml_backend_buffer_get_base(scratch.get()));
            std::unique_lock<std::mutex> lock(mutex);
            size_t seen = 0;
            for (;;) {
                (index ? ready : launch).wait(lock, [&] { return stop || (index ? prepared : generation) != seen; });
                if (stop) return;
                seen = generation;
                lock.unlock();
                const auto* w = dst->src[side];
                const auto* x = dst->src[2];
                const auto* traits = ggml_get_type_traits_cpu(w->type);
                const auto dot_type = traits->vec_dot_type;
                const int k = static_cast<int>(w->ne[0]);
                const size_t stride = ggml_row_size(dot_type, k);
                if (!index && dot_type != GGML_TYPE_F32) {
                    auto convert = ggml_get_type_traits_cpu(dot_type)->from_float;
                    for (auto n = first; n < end; ++n)
                        convert(static_cast<const float*>(x->data) + n*k, storage + (n-first)*stride, k);
                    if (count > 1) {
                        lock.lock(); prepared = seen; lock.unlock();
                        ready.notify_all();
                    }
                }
                const int64_t offset = side ? dst->src[0]->ne[1] : 0;
                const int64_t begin = w->ne[1]*index/count, limit = w->ne[1]*(index+1)/count;
                auto m=begin;
#if defined(GGML_GSQ_PAIR) && (GGML_GSQ_PAIR & 1)
                // This custom op bypasses the normal GGML mul_mat dispatcher.
                if (w->type==GGML_TYPE_Q5_K && k==2048 && dst->ne[1]==2 && end-first==2 && limit>begin) {
                    auto* out=static_cast<float*>(dst->data)+offset+begin;
                    if (gsq_pair_rows(w->type,k,static_cast<int>(limit-begin),
                                      static_cast<const char*>(w->data)+begin*w->nb[1],w->nb[1],
                                      storage,storage+stride,out,out+dst->ne[0])) m=limit;
                }
#endif
                for (; m < limit; ++m) {
                    auto* row = static_cast<const char*>(w->data) + m*w->nb[1];
                    for (auto n = first; n < end; ++n) {
                        auto* input = dot_type == GGML_TYPE_F32 ? static_cast<const char*>(x->data) + n*stride
                                                               : storage + (n-first)*stride;
                        auto* out = static_cast<float*>(dst->data) + n*dst->ne[0] + offset + m;
                        traits->vec_dot(k, out, 0, row, 0, input, 0, 1);
                    }
                }
                lock.lock();
                if (!--remaining) done.notify_one();
            }
        }
    } groups_[2];
    std::mutex dispatch_;
    std::condition_variable available_;
    ggml_tensor* completed_ = nullptr;
    int followers_ = 0;

    void compute(ggml_tensor* dst, int nth) {
        // GGML calls every graph thread even for a one-task custom op. Let the first
        // arrival dispatch; the others block here instead of spinning at its barrier.
        std::unique_lock<std::mutex> serial(dispatch_);
        available_.wait(serial, [&] { return !completed_ || completed_ == dst; });
        if (completed_) {
            if (!--followers_) {
                completed_ = nullptr;
                available_.notify_all();
            }
            return;
        }
        const auto* w = dst->src[0];
        const auto type = ggml_get_type_traits_cpu(w->type)->vec_dot_type;
        const int64_t tile = type == GGML_TYPE_F32 ? 8 : std::min<size_t>(8, capacity/ggml_row_size(type, w->ne[0]));
        for (int64_t n = 0; n < dst->ne[1]; n += tile) {
            for (auto& group : groups_) {
                std::lock_guard<std::mutex> lock(group.mutex);
                group.dst = dst;
                group.first = n;
                group.end = std::min(n+tile, dst->ne[1]);
                group.remaining = group.threads.size();
                ++group.generation;
                if (type == GGML_TYPE_F32) {
                    group.prepared = group.generation;
                    group.ready.notify_all();
                }
                group.launch.notify_one();
            }
            for (auto& group : groups_) {
                std::unique_lock<std::mutex> lock(group.mutex);
                group.done.wait(lock, [&] { return !group.remaining; });
            }
        }
        if (nth > 1) {
            completed_ = dst;
            followers_ = nth - 1;
        }
    }
public:
    bool start(int side, int count, ggml_backend_buffer_type_t type, const std::function<bool()>& bind) {
        auto& group = groups_[side];
        group.scratch.reset(ggml_backend_buft_alloc_buffer(type, capacity));
        if (!group.scratch || count <= 0) return false;
        group.threads.reserve(count);
        for (int i = 0; i < count; ++i) {
            std::packaged_task<bool()> init(bind);
            auto result = init.get_future();
            group.threads.emplace_back([&group, side, i, count, init = std::move(init)]() mutable {
                init();
                group.run(side, i, count);
            });
            if (!result.get()) return false;
        }
        return true;
    }
    ggml_tensor* build(ggml_context* ctx, ggml_tensor* a, ggml_tensor* b, ggml_tensor* x) {
        if (!ctx || !a || !b || !x || a->type != b->type || x->type != GGML_TYPE_F32 ||
            a->ne[0] != b->ne[0] || a->ne[0] != x->ne[0] || a->ne[0] > std::numeric_limits<int>::max()) return nullptr;
        ggml_tensor* args[] = {a,b,x};
        for (auto* t : args)
            if (!ggml_is_matrix(t) || !ggml_is_contiguous(t) || t->ne[0] <= 0 || t->ne[1] <= 0) return nullptr;
        const auto* traits = ggml_get_type_traits_cpu(a->type);
        if (!traits->vec_dot) return nullptr;
        const auto type = traits->vec_dot_type;
        if (type != GGML_TYPE_F32 && (!ggml_get_type_traits_cpu(type)->from_float ||
            a->ne[0] % ggml_blck_size(type) || ggml_row_size(type, a->ne[0]) > capacity)) return nullptr;
        return ggml_custom_4d(ctx, GGML_TYPE_F32, a->ne[1]+b->ne[1], x->ne[1], 1, 1, args, 3,
            [](ggml_tensor* dst, int, int nth, void* data) {
                static_cast<RowWorkers*>(data)->compute(dst, nth);
            }, 1, this);
    }
};
}
