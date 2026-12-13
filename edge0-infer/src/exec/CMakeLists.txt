# Modified for the independent Qwen4 GSQ CPU port; see repository NOTICE.
add_library(moe_exec STATIC)
target_sources(moe_exec PRIVATE runtime.cpp execution.cpp mixed.cpp numa.cpp)
target_include_directories(moe_exec PRIVATE "${PROJECT_SOURCE_DIR}/third_party/ggml/src")
target_include_directories(moe_exec PUBLIC "${PROJECT_SOURCE_DIR}/src" "${PROJECT_SOURCE_DIR}/include")
target_link_libraries(moe_exec PUBLIC moe_platform PRIVATE ggml)
moe_warnings(moe_exec)
