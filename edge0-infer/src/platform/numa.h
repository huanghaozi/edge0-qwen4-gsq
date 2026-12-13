#pragma once
#if defined(__linux__) && !defined(__ANDROID__)
#include <cerrno>
#include <cstring>
#include <limits>
#include <string>
#include <vector>
#include <sched.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

namespace edge0::platform {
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
        std::string dir = "/sys/devices/system/node/node" + std::to_string(id);
        if (access(dir.c_str(), F_OK) != 0) return error("node topology",errno);
        cpu_set_t allowed{};
        if (sched_getaffinity(0,sizeof(allowed),&allowed) != 0) return error("sched_getaffinity",errno);
        CPU_ZERO(&cpus_);
        for (int cpu=0; cpu<CPU_SETSIZE; ++cpu)
            if (CPU_ISSET(cpu,&allowed) && access((dir+"/cpu"+std::to_string(cpu)).c_str(),F_OK)==0) CPU_SET(cpu,&cpus_);
        if (!CPU_COUNT(&cpus_)) return "no allowed CPUs on node " + std::to_string(id);
        mask_.assign(static_cast<std::size_t>(id)/bits+1,0); mask_.back() = 1UL << (id%bits);
        return {};
    }
    int cpu_count() const { return CPU_COUNT(&cpus_); }
    std::string bind_thread() const {
        if (sched_setaffinity(0,sizeof(cpus_),&cpus_) != 0) return error("sched_setaffinity",errno);
        // The kernel subtracts one from maxnode before copying the mask.
        if (syscall(SYS_set_mempolicy,policy,mask_.data(),mask_.size()*bits+1) != 0) return error("set_mempolicy",errno);
        return {};
    }
    static void release(void* ptr, std::size_t bytes) { munmap(ptr,bytes); }
    // Dedicated mappings never share a malloc page with an unrelated allocation.
    void* allocate(std::size_t size, std::size_t& bytes, std::string& failure) const {
        failure.clear();
        const long page = sysconf(_SC_PAGESIZE);
        if (page <= 0 || !size || size > std::numeric_limits<std::size_t>::max() - (static_cast<std::size_t>(page)-1)) {
            failure="invalid NUMA allocation size"; return nullptr;
        }
        bytes = (size + page - 1) / page * page;
        void* ptr = mmap(nullptr,bytes,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
        if (ptr == MAP_FAILED) { failure = error("mmap",errno); return nullptr; }
        auto fail = [&](const char* what,int code) -> void* { release(ptr,bytes); failure=error(what,code); return nullptr; };
        if (syscall(SYS_mbind,ptr,bytes,policy,mask_.data(),mask_.size()*bits+1,0) != 0) return fail("mbind",errno);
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
            if (syscall(SYS_move_pages,0,count,pages,nullptr,locations,0) < 0) return fail("move_pages(query)",errno);
            for (std::size_t i=0;i<count;++i) if (locations[i]!=id_)
                return fail("wrong physical page location",locations[i]<0 ? -locations[i] : EXDEV);
        }
        return ptr;
    }
};
}
#endif
