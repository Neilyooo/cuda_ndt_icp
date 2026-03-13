#pragma once

#include <Eigen/Core>
#include "cuda_icp_ndt/points_soa.h"
#include "cuda_icp_ndt/registration_base.h"
#include "cuda_icp_ndt/voxel_grid.h"

namespace cuda_icp_ndt {

class CudaICP : public RegistrationBase {
public:
  explicit CudaICP(cudaStream_t stream = nullptr);
  ~CudaICP();

  void setInputTarget(const PointsSoAHost& target, float voxel_size);
  void setInputSource(const PointsSoAHost& source);

  void setMaxCorrespondenceDistance(float distance);
  void setUseVoxelLikelihood(bool enable);

  void align(const Eigen::Matrix4f& guess);

  float getFitnessScore() const { return fitness_score_; }

private:
  PointsSoADevice d_target_;
  PointsSoADevice d_source_;
  VoxelGridIndexMeta grid_meta_;
  VoxelGridIndexDevice grid_dev_;
  bool grid_ready_ = false;
  VoxelGridIndexMeta stats_meta_;
  VoxelGridStatsDevice stats_dev_;
  bool stats_ready_ = false;
  const float* last_target_x_ = nullptr;
  const float* last_target_y_ = nullptr;
  const float* last_target_z_ = nullptr;
  int last_target_n_ = -1;
  const float* last_source_x_ = nullptr;
  const float* last_source_y_ = nullptr;
  const float* last_source_z_ = nullptr;
  int last_source_n_ = -1;

  float max_corr_distance_ = -1.0f;
  float max_corr_distance2_ = -1.0f;
  bool max_corr_set_ = false;
  int search_radius_ = 1;
  float voxel_size_ = 1.0f;
  bool use_voxel_likelihood_ = false;
  int min_points_per_voxel_ = 3;
  bool stats_rebuild_ = false;

  double* d_A_ = nullptr;
  double* d_b_ = nullptr;
  int* d_inliers_ = nullptr;
  double* d_error_ = nullptr;
  float* d_transform_ = nullptr;
  float* d_step_norm_ = nullptr;
  int* d_status_ = nullptr;
  int* d_final_iter_ = nullptr;
  int* d_final_inliers_ = nullptr;
  double* d_final_error_ = nullptr;

  float fitness_score_ = 0.0f;
  bool own_stream_ = false;
  cudaGraph_t graph_ = nullptr;
  cudaGraphExec_t graph_exec_ = nullptr;
  bool graph_dirty_ = true;
  int graph_iterations_ = -1;
  cudaGraph_t graph_coarse_ = nullptr;
  cudaGraphExec_t graph_exec_coarse_ = nullptr;
  int graph_iterations_coarse_ = -1;
  bool last_multi_pass_ = false;
};

}  // namespace cuda_icp_ndt
