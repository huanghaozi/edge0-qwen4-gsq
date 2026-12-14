#pragma once
#include "edge0/result.h"
#include "ggml-backend.h"
#include <cstdint>
#include <memory>
#include <optional>
#include <string>

namespace edge0::platform {
void advise_read(const void* first, std::size_t bytes);
// Allocation is synchronous. The resulting CPU buffer owns its view independently.
class MappedSource {
public:
    MappedSource(const std::string& path, std::uint64_t offset, std::size_t bytes);
    ~MappedSource();
    ggml_backend_buffer_type_t type() const { return type_.get(); }
    std::optional<Error> error;
private:
    std::unique_ptr<ggml_backend_buffer_type> type_;
    std::string path_;
    std::uint64_t offset_;
    std::size_t bytes_;
    ggml_backend_buffer_t allocate(std::size_t size);
};
}
