#pragma once
#if defined(__linux__) && !defined(__ANDROID__)
#include <algorithm>
#include <cerrno>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <string_view>
#include <vector>
#include <sched.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

namespace edge0::platform {
// Linux sysfs and procfs use ascending comma-separated IDs and inclusive ranges.
inline std::vector<int> numa_ids(std::string_view list) {
    std::vector<int> ids;
    auto number=[&]() {
        int value=0;
        if (list.empty() || list.front()<'0' || list.front()>'9') return -1;
        do {
            value=value*10+(list.front()-'0');
            if (value>=65536) return -1;
            list.remove_prefix(1);
        } while (!list.empty() && list.front()>='0' && list.front()<='9');
        return value;
    };
    for (;;) {
        const int first=number();
        if (first<0 || (!ids.empty() && first<=ids.back())) return {};
        int last=first;
        if (!list.empty() && list.front()=='-') {
            list.remove_prefix(1);
            last=number();
            if (last<first) return {};
        }
        for (int id=first;id<=last;++id) ids.push_back(id);
        if (list.empty()) return ids;
        if (list.front()!=',') return {};
        list.remove_prefix(1);
    }
}

struct NumaTopology {
    cpu_set_t allowed{};
    std::vector<int> memory;
    static std::string read_list(const std::string& path) {
        std::ifstream file(path);
        std::string list;
        file >> list;
        return list;
    }
    static NumaTopology discover() {
        NumaTopology topology;
        if (sched_getaffinity(0,sizeof(topology.allowed),&topology.allowed)!=0) return {};
        std::ifstream status("/proc/thread-self/status");
        std::string field;
        while (status >> field) {
            if (field=="Mems_allowed_list:") {
                if (status >> field) topology.memory=numa_ids(field);
                break;
            }
            status.ignore(std::numeric_limits<std::streamsize>::max(),'\n');
        }
        return topology;
    }
    static std::string cpulist(int id) {
        return read_list("/sys/devices/system/node/node"+std::to_string(id)+"/cpulist");
    }
    cpu_set_t cpus(int id, const std::string& list) const {
        cpu_set_t result{};
        if (std::binary_search(memory.begin(),memory.end(),id))
            for (int cpu:numa_ids(list))
                if (cpu<CPU_SETSIZE && CPU_ISSET(cpu,&allowed)) CPU_SET(cpu,&result);
        return result;
    }
    template<class ReadCpus> std::vector<int> select(const std::string& has_memory, ReadCpus read_cpus) const {
        std::vector<int> nodes;
        for (int id:numa_ids(has_memory)) {
            auto mask=cpus(id,read_cpus(id));
            if (CPU_COUNT(&mask)) nodes.push_back(id);
            if (nodes.size()==2) break;
        }
        return nodes;
    }
};

// Linux UAPI MPOL_BIND | MPOL_F_STATIC_NODES. Some libc sysroots ship the
// syscall interface but not linux/mempolicy.h. No libnuma dependency.
class NumaNode {
    static constexpr int policy = 2 | (1 << 15);
    static constexpr std::size_t bits = 8 * sizeof(unsigned long);
    int id_ = 0;
    cpu_set_t cpus_{};
    std::vector<unsigned long> mask_;
    std::string error(const char* call, int code) const {
        return std::string(call) + " for NUMA node " + std::to_string(id_) + ": " + std::strerror(code);
    }
public:
    std::string discover(int id) {
        id_ = id;
        cpus_=NumaTopology::discover().cpus(id,NumaTopology::cpulist(id));
        if (!CPU_COUNT(&cpus_)) return "no allowed CPUs or memory on node " + std::to_string(id);
        mask_.assign(static_cast<std::size_t>(id)/bits+1,0); mask_.back() = 1UL << (id%bits);
        return {};
    }
    int cpu_count() const { return CPU_COUNT(&cpus_); }
    std::vector<int> worker_cpus(int count) const {
        std::vector<int> ids;
        for (int i=0;i<CPU_SETSIZE;++i) if (CPU_ISSET(i,&cpus_)) ids.push_back(i);
        if (count<1 || count>int(ids.size())) return {};
        // GGML assigns worker zero last. Keep the same dispatcher CPU when
        // prefill and decode use different pools on the same NUMA lane.
        ids[count-1]=ids.back();
        ids.resize(count);
        return ids;
    }
    std::string bind_thread() const {
        if (sched_setaffinity(0,sizeof(cpus_),&cpus_) != 0) return error("sched_setaffinity",errno);
        // The kernel subtracts one from maxnode before copying the mask.
        if (syscall(SYS_set_mempolicy,policy,mask_.data(),mask_.size()*bits+1) != 0) return error("set_mempolicy",errno);
        return {};
    }
    static void release(void* ptr, std::size_t bytes) { munmap(ptr,bytes); }
    // Dedicated mappings never share a malloc page with an unrelated allocation.
    void* allocate(std::size_t size, std::size_t& bytes, std::string& failure,
                   const NumaNode* peer=nullptr, std::size_t prefix=0) const {
        failure.clear();
        const long page = sysconf(_SC_PAGESIZE);
        if (page <= 0 || !size || size > std::numeric_limits<std::size_t>::max() - (static_cast<std::size_t>(page)-1)) {
            failure="invalid NUMA allocation size"; return nullptr;
        }
        if (peer && (!prefix || prefix>=size || prefix%page || peer==this)) {
            failure="expert gate allocation must end on a page boundary"; return nullptr;
        }
        bytes = (size + page - 1) / page * page;
        void* ptr = mmap(nullptr,bytes,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
        if (ptr == MAP_FAILED) { failure = error("mmap",errno); return nullptr; }
        auto fail = [&](const char* what,int code) -> void* { release(ptr,bytes); failure=error(what,code); return nullptr; };
        if (syscall(SYS_mbind,ptr,bytes,policy,mask_.data(),mask_.size()*bits+1,0) != 0) return fail("mbind",errno);
        if (peer && syscall(SYS_mbind,ptr,prefix,policy,peer->mask_.data(),peer->mask_.size()*bits+1,0)!=0) {
            failure=peer->error("mbind(gate)",errno); release(ptr,bytes); return nullptr;
        }
        // Fault writable pages before asynchronous pool fills. A successful policy
        // installation alone does not prove the physical location of any page.
        void* pages[512]; int locations[512];
        for (std::size_t offset=0; offset<bytes;) {
            std::size_t count=0;
            while (count<512 && offset<bytes) {
                auto* p=static_cast<unsigned char*>(ptr)+offset;
                *static_cast<volatile unsigned char*>(p)=0;
                pages[count++]=p; offset+=page;
            }
            const auto rc=syscall(SYS_move_pages,0,count,pages,nullptr,locations,0);
            if (rc!=0) return fail("move_pages(query)",rc<0 ? errno : EIO);
            for (std::size_t i=0;i<count;++i) {
                const auto at=offset-(count-i)*page;
                const int wanted=peer && at<prefix ? peer->id_ : id_;
                if (locations[i]!=wanted)
                    return fail("wrong physical page location",locations[i]<0 ? -locations[i] : EXDEV);
            }
        }
        return ptr;
    }
};
}
#endif
