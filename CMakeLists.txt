cmake_minimum_required(VERSION 3.20)
project(dynamic_engram_engine LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(OpenMP REQUIRED)

# ---- dee-avx2-port: target-ISA selection --------------------------------
# DEE_ISA_TARGET picks the instruction-set baseline for all targets:
#   gracemont (default) : upstream behaviour, requires AVX2 + AVX-VNNI + GFNI
#                         (Intel 12th gen+ / Gracemont / AMD Zen 5+)
#   znver3, native, ... : AVX2-only CPUs (e.g. Zen 3) — activates the
#                         bit-exact AVX2 shims in src/dee_isa_compat.hpp
set(DEE_ISA_TARGET "gracemont" CACHE STRING "Target ISA: gracemont | znver3 | native | <gcc -march value>")

if(DEE_ISA_TARGET STREQUAL "gracemont")
    set(DEE_ARCH_FLAGS -march=gracemont)
    set(DEE_NEED_COMPAT 0)
else()
    set(DEE_ARCH_FLAGS -march=${DEE_ISA_TARGET})
    set(DEE_NEED_COMPAT 1)
endif()

set(GRACEMONT_FLAGS -O3 ${DEE_ARCH_FLAGS} -Wall -Wextra -Wpedantic)

if(DEE_NEED_COMPAT)
    add_compile_options(
        -DDEE_ISA_COMPAT=1
        -include ${CMAKE_CURRENT_SOURCE_DIR}/src/dee_isa_compat.hpp)
endif()

add_executable(dynamic_engram_cli
    tools/dynamic_engram_cli.cpp
)
target_include_directories(dynamic_engram_cli PRIVATE src)
target_compile_options(dynamic_engram_cli PRIVATE ${GRACEMONT_FLAGS})
target_link_libraries(dynamic_engram_cli PRIVATE OpenMP::OpenMP_CXX ${CMAKE_DL_LIBS} pthread)

add_executable(dynamic_engram_smoke_test
    tests/dynamic_engram_smoke.test.cpp
)
target_include_directories(dynamic_engram_smoke_test PRIVATE src)
target_compile_options(dynamic_engram_smoke_test PRIVATE ${GRACEMONT_FLAGS})
target_link_libraries(dynamic_engram_smoke_test PRIVATE OpenMP::OpenMP_CXX ${CMAKE_DL_LIBS} pthread)

# PM ticket DEE-102: numeric regression tests for the quantized GEMV path (no model file needed).
add_executable(dynamic_engram_kernel_numeric
    tests/kernel_numeric.test.cpp
)
target_include_directories(dynamic_engram_kernel_numeric PRIVATE src)
target_compile_options(dynamic_engram_kernel_numeric PRIVATE ${GRACEMONT_FLAGS})
target_link_libraries(dynamic_engram_kernel_numeric PRIVATE OpenMP::OpenMP_CXX ${CMAKE_DL_LIBS} pthread)

add_executable(io_engine_stress_test
    tests/io_engine_stress.cpp
)
target_include_directories(io_engine_stress_test PRIVATE src)
target_compile_options(io_engine_stress_test PRIVATE ${GRACEMONT_FLAGS})
target_link_libraries(io_engine_stress_test PRIVATE OpenMP::OpenMP_CXX ${CMAKE_DL_LIBS} pthread)

add_executable(exp5_deltanet_state_arith
    tools/exp5_deltanet_state_arith.cpp
)
target_include_directories(exp5_deltanet_state_arith PRIVATE src)
target_compile_options(exp5_deltanet_state_arith PRIVATE ${GRACEMONT_FLAGS})
target_link_libraries(exp5_deltanet_state_arith PRIVATE OpenMP::OpenMP_CXX ${CMAKE_DL_LIBS} pthread)

add_executable(exp5b_qsa_kv_splice
    tools/exp5b_qsa_kv_splice.cpp
)
target_include_directories(exp5b_qsa_kv_splice PRIVATE src)
target_compile_options(exp5b_qsa_kv_splice PRIVATE ${GRACEMONT_FLAGS})
target_link_libraries(exp5b_qsa_kv_splice PRIVATE OpenMP::OpenMP_CXX ${CMAKE_DL_LIBS} pthread)

add_executable(dee_compat_test
    tests/dee_compat_test.cpp
)
target_include_directories(dee_compat_test PRIVATE src)
target_compile_options(dee_compat_test PRIVATE ${GRACEMONT_FLAGS})

enable_testing()
add_test(NAME dynamic_engram_smoke COMMAND dynamic_engram_smoke_test)
add_test(NAME dynamic_engram_check_failure COMMAND dynamic_engram_smoke_test --check-failure)
set_tests_properties(dynamic_engram_check_failure PROPERTIES WILL_FAIL TRUE)
add_test(NAME dynamic_engram_io_status COMMAND dynamic_engram_smoke_test --io-status)
add_test(NAME dynamic_engram_snapshot_validation COMMAND dynamic_engram_smoke_test --snapshot-validation)
add_test(NAME io_engine_stress COMMAND io_engine_stress_test)
add_test(NAME dynamic_engram_kernel_numeric COMMAND dynamic_engram_kernel_numeric)
add_test(NAME dee_compat COMMAND dee_compat_test)
