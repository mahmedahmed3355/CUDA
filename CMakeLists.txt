# =============================================================================
# One build for every lab.
#   cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
#   cmake --build build -j                       # everything
#   cmake --build build --target stencil3d_7pt_optimized   # one program
#   ./build/bin/stencil3d_7pt_optimized
# GPU architecture: "native" = the GPU in this machine (CMake >= 3.24).
#   Override, e.g. -DCMAKE_CUDA_ARCHITECTURES="75;80;86;89;90"
# =============================================================================
cmake_minimum_required(VERSION 3.24)
project(cuda_kernel_labs LANGUAGES CXX CUDA)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES native)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

find_package(CUDAToolkit REQUIRED)

# -O3 and -lineinfo (source lines in Nsight Compute) for every CUDA file
set(LAB_CUDA_FLAGS -O3 -lineinfo)

# Every .cu under labs/ becomes one executable named after the file
# (main.cu files are named after their folder: challenge-08-data-layout, ...).
file(GLOB_RECURSE LAB_SOURCES CONFIGURE_DEPENDS "${CMAKE_SOURCE_DIR}/labs/*.cu")
list(SORT LAB_SOURCES)
set(_seen "")
foreach(src IN LISTS LAB_SOURCES)
  get_filename_component(stem "${src}" NAME_WE)
  if(stem STREQUAL "main")
    get_filename_component(dir "${src}" DIRECTORY)
    get_filename_component(stem "${dir}" NAME)
  endif()
  string(REGEX REPLACE "[^A-Za-z0-9_\\-]" "_" target "${stem}")
  if(target IN_LIST _seen)
    message(WARNING "Duplicate target name '${target}' for ${src}; skipped")
    continue()
  endif()
  list(APPEND _seen "${target}")
  add_executable(${target} "${src}")
  target_compile_options(${target} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${LAB_CUDA_FLAGS}>)
  # a few labs call cuBLAS / cuSPARSE as the reference baseline
  target_link_libraries(${target} PRIVATE CUDA::cudart CUDA::cublas CUDA::cusparse)
endforeach()

# Host-only C++ examples
add_executable(cpp_basics labs/00-cpp-basics/main.cpp)
if(EXISTS "${CMAKE_SOURCE_DIR}/labs/01-map/vector-add/benchmarks/vector_add_benchmark.cpp")
  add_executable(vector_add_benchmark_cpu labs/01-map/vector-add/benchmarks/vector_add_benchmark.cpp)
endif()

list(LENGTH _seen n_targets)
message(STATUS "CUDA labs: ${n_targets} programs, architectures: ${CMAKE_CUDA_ARCHITECTURES}")
