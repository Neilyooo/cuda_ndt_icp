#pragma once

#include <vector>
#include <cuda_runtime.h>
#include "cuda_icp_ndt/cuda_check.h"
#include "cuda_icp_ndt/points_soa.h"

namespace cuda_icp_ndt {

constexpr int kMaxVoxelsLimit = 20000000;

struct VoxelGridIndexMeta {
  float voxel_size = 1.0f;
  float3 min_bound = {0.f, 0.f, 0.f};
  int3 dims = {0, 0, 0};
  int num_voxels = 0;
  int num_points = 0;
};

struct VoxelGridIndexHost {
  float voxel_size = 1.0f;
  float3 min_bound = {0.f, 0.f, 0.f};
  int3 dims = {0, 0, 0};
  std::vector<int> voxel_offsets;  // size: num_voxels + 1
  std::vector<int> point_indices;  // size: num_points
};

struct VoxelGridStatsHost {
  float voxel_size = 1.0f;
  float3 min_bound = {0.f, 0.f, 0.f};
  int3 dims = {0, 0, 0};
  std::vector<int> count;
  std::vector<float> mean_x;
  std::vector<float> mean_y;
  std::vector<float> mean_z;
  std::vector<float> normal_x;
  std::vector<float> normal_y;
  std::vector<float> normal_z;
  std::vector<float> cov_xx;
  std::vector<float> cov_xy;
  std::vector<float> cov_xz;
  std::vector<float> cov_yy;
  std::vector<float> cov_yz;
  std::vector<float> cov_zz;
  std::vector<float> inv_xx;
  std::vector<float> inv_xy;
  std::vector<float> inv_xz;
  std::vector<float> inv_yy;
  std::vector<float> inv_yz;
  std::vector<float> inv_zz;
};

struct VoxelGridIndexDevice {
  float voxel_size = 1.0f;
  float3 min_bound = {0.f, 0.f, 0.f};
  int3 dims = {0, 0, 0};
  int* voxel_offsets = nullptr;
  int* point_indices = nullptr;
  float* sorted_x = nullptr;
  float* sorted_y = nullptr;
  float* sorted_z = nullptr;

  void upload(const VoxelGridIndexHost& host, cudaStream_t stream);
  void free();
};

struct VoxelGridStatsDevice {
  float voxel_size = 1.0f;
  float3 min_bound = {0.f, 0.f, 0.f};
  int3 dims = {0, 0, 0};
  int* count = nullptr;
  float* mean_x = nullptr;
  float* mean_y = nullptr;
  float* mean_z = nullptr;
  float* normal_x = nullptr;
  float* normal_y = nullptr;
  float* normal_z = nullptr;
  float* cov_xx = nullptr;
  float* cov_xy = nullptr;
  float* cov_xz = nullptr;
  float* cov_yy = nullptr;
  float* cov_yz = nullptr;
  float* cov_zz = nullptr;
  float* inv_xx = nullptr;
  float* inv_xy = nullptr;
  float* inv_xz = nullptr;
  float* inv_yy = nullptr;
  float* inv_yz = nullptr;
  float* inv_zz = nullptr;

  void upload(const VoxelGridStatsHost& host, cudaStream_t stream);
  void free();
};

bool buildVoxelGridIndex(const PointsSoAHost& points, float voxel_size, VoxelGridIndexHost* out);
bool buildVoxelGridStats(const PointsSoAHost& points,
                         float voxel_size,
                         int min_points_per_voxel,
                         float regularization,
                         VoxelGridStatsHost* out);

bool buildVoxelGridIndexGPU(const PointsSoADevice& points,
                            float voxel_size,
                            float margin,
                            int max_voxels,
                            VoxelGridIndexDevice* out,
                            VoxelGridIndexMeta* meta,
                            cudaStream_t stream,
                            bool build_sorted_points = false);

bool buildVoxelGridStatsGPU(const PointsSoADevice& points,
                            float voxel_size,
                            int min_points_per_voxel,
                            float regularization,
                            float margin,
                            int max_voxels,
                            VoxelGridStatsDevice* out,
                            VoxelGridIndexMeta* meta,
                            cudaStream_t stream);

}  // namespace cuda_icp_ndt
