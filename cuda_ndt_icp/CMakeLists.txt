cmake_minimum_required(VERSION 3.18)
project(cuda_icp_ndt LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 14)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

option(CUDA_ICP_NDT_BUILD_EXAMPLES "Build example binaries" ON)

find_package(Eigen3 REQUIRED)
find_package(PCL REQUIRED COMPONENTS common io registration)
find_package(CUDAToolkit REQUIRED)

add_library(cuda_icp_ndt
    src/points_soa.cu
    src/voxel_grid.cpp
    src/voxel_grid_gpu.cu
    src/icp_cuda.cu
    src/gicp_cuda.cu
    src/ndt_cuda.cu
    src/ndt_gpu_registration.cpp
    src/ndt_gpu_icp.cpp
    src/ndt_gpu_gicp.cpp
    src/ndt_gpu_ndt.cpp
)

target_include_directories(cuda_icp_ndt
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${EIGEN3_INCLUDE_DIR}
        ${PCL_INCLUDE_DIRS}
        ${CUDAToolkit_INCLUDE_DIRS}
)

set_target_properties(cuda_icp_ndt PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    POSITION_INDEPENDENT_CODE ON
)

target_compile_options(cuda_icp_ndt PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>
)

target_link_libraries(cuda_icp_ndt PUBLIC ${PCL_LIBRARIES})

if (CUDA_ICP_NDT_BUILD_EXAMPLES)
    add_executable(cuda_icp_ndt_example examples/example_pipeline.cpp)
    target_link_libraries(cuda_icp_ndt_example PRIVATE cuda_icp_ndt)
endif()

add_executable(cuda_icp_ndt_test tests/test_gpu_registration.cpp)
target_link_libraries(cuda_icp_ndt_test PRIVATE cuda_icp_ndt)
