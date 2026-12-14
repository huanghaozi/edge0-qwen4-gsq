#include "platform/mapping.h"
#include "ggml-backend-impl.h"
#include <limits>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace edge0::platform {
void advise_read(const void* first, std::size_t bytes) {
#if defined(__linux__)
    static const long page=sysconf(_SC_PAGESIZE);
    if (!first || !bytes || page<=0) return;
    const auto address=reinterpret_cast<std::uintptr_t>(first);
    const auto prefix=address%static_cast<std::uintptr_t>(page);
    if (bytes<=std::numeric_limits<std::size_t>::max()-prefix)
        (void)madvise(reinterpret_cast<void*>(address-prefix),bytes+prefix,MADV_WILLNEED);
#else
    (void)first;
    (void)bytes;
#endif
}
namespace {
struct FileView {
    void* base = nullptr;
    void* data = nullptr;
    std::size_t length = 0;
#ifdef _WIN32
    HANDLE file = INVALID_HANDLE_VALUE;
    ~FileView() {
        if (base) UnmapViewOfFile(base);
        if (file != INVALID_HANDLE_VALUE) CloseHandle(file);
    }
#else
    int file = -1;
    ~FileView() {
        if (base) munmap(base, length);
        if (file != -1) close(file);
    }
#endif
};
}

MappedSource::MappedSource(const std::string& path, std::uint64_t offset, std::size_t bytes)
    : type_(new ggml_backend_buffer_type(*ggml_backend_cpu_buffer_type())), path_(path), offset_(offset), bytes_(bytes) {
    type_->device = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    type_->context = this;
    type_->iface.alloc_buffer = [](ggml_backend_buffer_type_t type, std::size_t size) {
        return static_cast<MappedSource*>(type->context)->allocate(size);
    };
}
MappedSource::~MappedSource() = default;

ggml_backend_buffer_t MappedSource::allocate(std::size_t size) {
    auto fail = [&](const std::string& message) -> ggml_backend_buffer_t {
        error = Error{ErrorCategory::backend_error, "Mapped weight: " + message};
        return nullptr;
    };
    if (!size || size != bytes_ || offset_ % ggml_backend_buft_get_alignment(type()) ||
        path_.empty() || path_.find('\0') != std::string::npos) return fail("invalid size, alignment or path");
    auto view = std::make_unique<FileView>();
#ifdef _WIN32
    auto io = [&] { return fail("Windows error " + std::to_string(GetLastError())); };
    const int count = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path_.c_str(), -1, nullptr, 0);
    if (!count) return io();
    std::wstring wide(count, L'\0');
    if (!MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path_.c_str(), -1, wide.data(), count)) return io();
    view->file = CreateFileW(wide.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (view->file == INVALID_HANDLE_VALUE) return io();
    LARGE_INTEGER end;
    if (!GetFileSizeEx(view->file, &end)) return io();
    const auto length = static_cast<std::uint64_t>(end.QuadPart);
    SYSTEM_INFO info;
    GetSystemInfo(&info);
    const auto granularity = info.dwAllocationGranularity;
#else
    auto io = [&] { return fail("OS error " + std::to_string(errno)); };
    view->file = open(path_.c_str(), O_RDONLY | O_CLOEXEC);
    if (view->file == -1) return io();
    struct stat st{};
    if (fstat(view->file, &st) != 0) return io();
    if (!S_ISREG(st.st_mode) || st.st_size < 0) return fail("not a regular file");
    const auto length = static_cast<std::uint64_t>(st.st_size);
    const long granularity = sysconf(_SC_PAGESIZE);
    if (granularity <= 0) return io();
#endif
    const auto prefix = static_cast<std::size_t>(offset_ % granularity);
    if (offset_ > length || size > length - offset_ || size > std::numeric_limits<std::size_t>::max() - prefix)
        return fail("range outside file");
    const auto start = offset_ - prefix;
    view->length = prefix + size;
#ifdef _WIN32
    HANDLE section = CreateFileMappingW(view->file, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!section) return io();
    view->base = MapViewOfFile(section, FILE_MAP_READ, static_cast<DWORD>(start >> 32), static_cast<DWORD>(start), view->length);
    const auto code = GetLastError();
    CloseHandle(section);
    if (!view->base) return fail("MapViewOfFile error " + std::to_string(code));
#else
    view->base = mmap(nullptr, view->length, PROT_READ, MAP_PRIVATE, view->file, static_cast<off_t>(start));
    if (view->base == MAP_FAILED) { view->base = nullptr; return io(); }
#endif
    view->data = static_cast<char*>(view->base) + prefix;
    auto* buffer = ggml_backend_cpu_buffer_from_ptr(view->data, size);
    // The stock CPU clear callback treats context as writable payload, not a FileView.
    buffer->iface.clear = [](ggml_backend_buffer_t, uint8_t) { GGML_ABORT("Cannot clear a read-only weight mapping"); };
    buffer->context = view.release();
    buffer->iface.get_base = [](ggml_backend_buffer_t b) { return static_cast<FileView*>(b->context)->data; };
    buffer->iface.free_buffer = [](ggml_backend_buffer_t b) { delete static_cast<FileView*>(b->context); };
    return buffer;
}
}
