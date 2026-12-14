# Modified for the independent Qwen4 GSQ CPU port; see repository NOTICE.
add_library(moe_models_edge0_35b STATIC)
target_sources(moe_models_edge0_35b PRIVATE text.cpp qwen4_text.cpp output.cpp)
target_sources(moe_models_edge0_35b PRIVATE assets.cpp)
target_include_directories(moe_models_edge0_35b PUBLIC "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(moe_models_edge0_35b PUBLIC moe_models_api moe_model moe_session moe_weights moe_exec)
moe_warnings(moe_models_edge0_35b)

target_sources(moe_models_edge0_35b PRIVATE compute.cpp)
target_sources(moe_models_edge0_35b PRIVATE forward.cpp)
target_sources(moe_models_edge0_35b PRIVATE qwen4_fusion.cpp)
# Match GGML's separate MUL and ADD rounding, including on AArch64.
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    # Non-trapping FP permits vectorizing the clamped polynomial without
    # enabling reassociation or reciprocal approximations.
    set_source_files_properties(qwen4_fusion.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off;-fno-trapping-math")
endif()
target_sources(moe_models_edge0_35b PRIVATE qwen4_mtp.cpp qwen4_mtp_runtime.cpp)
