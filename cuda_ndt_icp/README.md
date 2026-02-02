# cuda_ndt_icp Shared Library Build and API Guide

This document explains how to build `cuda_ndt_icp` as a shared library (.so), how to link it in another project (e.g., `online`), and the available public interfaces.

## 1) Build the shared library (.so)

From the `cuda_ndt_icp` root:

```bash
cd /media/auto/新加卷/cuda_icp_ndt/cuda_ndt_icp
mkdir -p build_shared
cmake -S . -B build_shared -DBUILD_SHARED_LIBS=ON
cmake --build build_shared -j
```

Output:
- `build_shared/libcuda_icp_ndt.so`

Optional CUDA arch pinning:

```bash
cmake -S . -B build_shared -DBUILD_SHARED_LIBS=ON -DCMAKE_CUDA_ARCHITECTURES=75
```

Runtime search path:

```bash
export LD_LIBRARY_PATH=/media/auto/新加卷/cuda_icp_ndt/cuda_ndt_icp/build_shared:$LD_LIBRARY_PATH
```

## 2) Link in another project

### Option A: Link the existing .so

```cmake
include_directories(/media/auto/新加卷/cuda_icp_ndt/cuda_ndt_icp/include)

add_library(cuda_icp_ndt SHARED IMPORTED)
set_target_properties(cuda_icp_ndt PROPERTIES
  IMPORTED_LOCATION /media/auto/新加卷/cuda_icp_ndt/cuda_ndt_icp/build_shared/libcuda_icp_ndt.so
)

target_link_libraries(online_target PRIVATE cuda_icp_ndt ${PCL_LIBRARIES})
```

### Option B: Build from source inside the superproject

```cmake
add_subdirectory(/media/auto/新加卷/cuda_icp_ndt/cuda_ndt_icp cuda_icp_ndt_build)
target_link_libraries(online_target PRIVATE cuda_icp_ndt)
```

Notes:
- PCL is a required dependency for the high-level API.
- Ensure the CUDA runtime version is compatible with the target machine.

## 3) Public APIs

### 3.1 High-level PCL API (recommended)

Headers:
- `include/ndt_gpu/Registration.h`
- `include/ndt_gpu/IterativeClosestPoint.h`
- `include/ndt_gpu/GeneralizedIterativeClosestPoint.h`
- `include/ndt_gpu/NormalDistributionsTransform.h`

#### Common base: `gpu::GRegistration`

Core methods:
- `void align(const Eigen::Matrix<float, 4, 4>& guess)`
- `void setTransformationEpsilon(double eps)`
- `void setMaximumIterations(int iters)`
- `void setUseCudaGraph(bool enable)`
- `void setUseMultiPassGraph(bool enable)`
- `void setUseVoxelLikelihood(bool enable)`
- `Eigen::Matrix<float, 4, 4> getFinalTransformation() const`
- `int getFinalNumIteration() const`
- `bool hasConverged() const`

Point cloud input:
- `setInputTarget(pcl::PointCloud<pcl::PointXYZI>::Ptr&)`
- `setInputSource(pcl::PointCloud<pcl::PointXYZI>::Ptr&)`
- (also supports `pcl::PointXYZ`)

#### ICP: `gpu::GIterativeClosestPoint`

Extra methods:
- `void setResolution(float resolution)`
- `float getResolution() const`
- `float getFitnessScore() const`

#### GICP: `gpu::GGeneralizedIterativeClosestPoint`

Extra methods:
- `void setResolution(float resolution)`
- `float getResolution() const`
- `float getFitnessScore() const`

#### NDT: `gpu::GNormalDistributionsTransform`

Extra methods:
- `void setResolution(float resolution)`
- `void setStepSize(double step_size)`
- `void setOutlierRatio(double olr)`
- `double getTransformationProbability() const`
- `int getRealIterations() const`

#### Example (GICP)

```cpp
#include "ndt_gpu/GeneralizedIterativeClosestPoint.h"

// target, source: pcl::PointCloud<pcl::PointXYZI>::Ptr

gpu::GGeneralizedIterativeClosestPoint gicp;
gicp.setResolution(0.5f);
gicp.setMaximumIterations(20);
gicp.setUseCudaGraph(true);
gicp.setUseMultiPassGraph(true);

gicp.setInputTarget(target);
gicp.setInputSource(source);
gicp.align(Eigen::Matrix4f::Identity());

Eigen::Matrix4f T = gicp.getFinalTransformation();
float fitness = gicp.getFitnessScore();
```

### 3.2 Low-level CUDA API (no PCL dependency)

Headers:
- `include/cuda_icp_ndt/icp_cuda.h`
- `include/cuda_icp_ndt/gicp_cuda.h`
- `include/cuda_icp_ndt/ndt_cuda.h`
- `include/cuda_icp_ndt/points_soa.h`

SoA input format:

```cpp
struct PointsSoAHost {
  std::vector<float> x;
  std::vector<float> y;
  std::vector<float> z;
  int n = 0;
};
```

#### `cuda_icp_ndt::CudaICP`
- `setInputTarget(const PointsSoAHost&, float voxel_size)`
- `setInputSource(const PointsSoAHost&)`
- `setMaxCorrespondenceDistance(float distance)`
- `setUseVoxelLikelihood(bool enable)`
- `align(const Eigen::Matrix4f& guess)`
- `getFinalTransformation() / getFinalNumIteration() / hasConverged()`
- `getFitnessScore()`

#### `cuda_icp_ndt::CudaGICP`
- Same shape as ICP, but uses per-voxel covariances for GICP.

#### `cuda_icp_ndt::CudaNDT`
- `setInputTarget(const PointsSoAHost&, float voxel_size, int min_points_per_voxel)`
- `setInputSource(const PointsSoAHost&)`
- `setMaxCorrespondenceDistance(float distance)`
- `setSearchRadius(int radius)`
- `align(const Eigen::Matrix4f& guess)`
- `getTransformationProbability()`

#### Example (low-level GICP)

```cpp
#include "cuda_icp_ndt/gicp_cuda.h"

cuda_icp_ndt::PointsSoAHost target, source;
// Fill target/source x/y/z and set n

cuda_icp_ndt::CudaGICP gicp;
gicp.setInputTarget(target, 0.5f);
gicp.setInputSource(source);
gicp.setMaxCorrespondenceDistance(3.0f);
gicp.setUseVoxelLikelihood(true);
gicp.setUseCudaGraph(true);
gicp.setUseMultiPassGraph(true);
gicp.align(Eigen::Matrix4f::Identity());

Eigen::Matrix4f T = gicp.getFinalTransformation();
```

## 4) Runtime notes

- First `align()` in CUDA Graph mode includes capture/instantiate overhead; steady calls are faster.
- For multi-process GPUs, prefer long-lived instances to avoid repeated allocations.
- Ensure `LD_LIBRARY_PATH` includes the `.so` directory on the target machine.
