#pragma once

#include <Eigen/Core>
#include "cuda_icp_ndt/points_soa.h"
#include "cuda_icp_ndt/registration_base.h"
#include "cuda_icp_ndt/voxel_grid.h"

namespace cuda_icp_ndt {

class CudaNDT : public RegistrationBase {
public:
  explicit CudaNDT(cudaStream_t stream = nullptr);
  ~CudaNDT();

  void setInputTarget(const PointsSoAHost& target,
                      float voxel_size,
                      int min_points_per_voxel = 6);
  void setInputSource(const PointsSoAHost& source);

  void setMaxCorrespondenceDistance(float distance);
  void setSearchRadius(int radius);

  void align(const Eigen::Matrix4f& guess);

  float getTransformationProbability() const { return transformation_probability_; }
  float getMaxCorrespondenceDistance() const { return max_corr_distance_; }
  int getSearchRadius() const { return search_radius_; }
  int getSourcePointCount() const { return d_source_.n; }
  int getTargetPointCount() const { return d_target_.n; }
  bool wasGraphRebuilt() const { return last_graph_rebuilt_; }

private:
  PointsSoADevice d_target_;
  PointsSoADevice d_source_;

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

  int min_points_per_voxel_ = 6;
  float transformation_probability_ = 0.0f;
  bool own_stream_ = false;
  cudaGraph_t graph_ = nullptr;
  cudaGraphExec_t graph_exec_ = nullptr;
  bool graph_dirty_ = true;
  int graph_iterations_ = -1;
  cudaGraph_t graph_coarse_ = nullptr;
  cudaGraphExec_t graph_exec_coarse_ = nullptr;
  int graph_iterations_coarse_ = -1;
  bool last_multi_pass_ = false;
  bool last_graph_rebuilt_ = false;
};

}  // namespace cuda_icp_ndt
