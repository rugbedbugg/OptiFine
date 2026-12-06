cmake_minimum_required(VERSION 3.16)
project(optifine C)

# Strict ISO C11: no GNU extensions, so the tree cannot silently depend on
# POSIX names such as M_PI (the sources that need it define a fallback) or on
# gnu11-only syntax.
set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Debug)
endif()

# Off by default so a newer compiler's new warning does not break a user's
# build; CI turns it on to keep the tree warning-clean.
option(OPTIFINE_WARNINGS_AS_ERRORS "Treat compiler warnings as errors" OFF)

# Settings every target in this tree shares: the public include directory,
# warnings, and the platform definitions. Production and test code both link
# it, so they are compiled under the same rules.
add_library(optifine_build_settings INTERFACE)
target_include_directories(optifine_build_settings INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(optifine_build_settings INTERFACE -Wall -Wextra -Wpedantic)
    if(OPTIFINE_WARNINGS_AS_ERRORS)
        target_compile_options(optifine_build_settings INTERFACE -Werror)
    endif()
endif()
if(MSVC OR CMAKE_C_SIMULATE_ID STREQUAL "MSVC")
    target_compile_definitions(optifine_build_settings INTERFACE _CRT_SECURE_NO_WARNINGS)
    if(OPTIFINE_WARNINGS_AS_ERRORS)
        target_compile_options(optifine_build_settings INTERFACE /WX)
    endif()
endif()

# The generic AVR backend: MIR, its verifier, AVR selection from MIR,
# instruction pricing and assembly emission. It knows nothing of the workload
# graph (ir.h) or its lowering, and a frontend that builds MIR links this
# alone (tests/test_backend_link checks that it stays so).
add_library(optifine_backend STATIC
    src/backend/avr_instr.c
    src/backend/avr_mir_branch.c
    src/backend/avr_mir_layout.c
    src/backend/avr_mir_program.c
    src/backend/avr_mir_select.c
    src/backend/cost_category.c
    src/backend/cost_model.c
    src/backend/emit.c
    src/backend/instr_buf.c
    src/backend/invariant.c
    src/backend/mir.c
    src/backend/mir_verify.c
)
target_link_libraries(optifine_backend PUBLIC optifine_build_settings)

# The workload compiler, everything except the command-line driver: the ONNX
# and DSP frontends, the workload graph, its lowering and translation to MIR,
# and program assembly, on top of the backend. A static library rather than
# an object library: a test that substitutes one of its own definitions for a
# library function (test_periodic) links only the archive members it actually
# needs.
add_library(optifine_core STATIC
    src/workload/candidates.c
    src/workload/dsp32.c
    src/workload/dsp_build.c
    src/workload/hir_to_mir.c
    src/workload/ingest.c
    src/workload/ir.c
    src/workload/ir_verify.c
    src/workload/lower.c
    src/workload/lower_dsp.c
    src/workload/lower_fft.c
    src/workload/lower_magnitude.c
    src/workload/lower_ml.c
    src/workload/lower_peak.c
    src/workload/lower_requantize.c
    src/workload/pb_reader.c
    src/workload/periodic.c
    src/workload/program.c
    src/workload/registers.c
    src/workload/reuse_analysis.c
    src/workload/select.c
    src/workload/sram_layout.c
)
target_link_libraries(optifine_core PUBLIC optifine_backend)
if(UNIX)
    # glibc/musl keep cos/lround/llround in libm; MSVC's CRT provides them
    # without a separate library.
    target_link_libraries(optifine_core PUBLIC m)
endif()

add_executable(optifine src/main.c)
target_link_libraries(optifine PRIVATE optifine_core)

enable_testing()
add_subdirectory(tests)
