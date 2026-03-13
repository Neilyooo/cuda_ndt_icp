#pragma once

#include <array>
#include <Eigen/Core>
#include "cuda_icp_ndt/points_soa.h"
#include "cuda_icp_ndt/registration_base.h"
#include "cuda_icp_ndt/voxel_grid.h"

namespace cuda_icp_ndt {

class CudaGICP : public RegistrationBase {
public:
  explicit CudaGICP(cudaStream_t stream = nullptr);
  ~CudaGICP();

  void setInputTarget(const PointsSoAHost& target, float voxel_size);
  void setInputSource(const PointsSoAHost& source);

  void setMaxCorrespondenceDistance(float distance);
  void setUseVoxelLikelihood(bool enable);
  void setUsePointToPlane(bool enable);
  void setNormalConsistencyMinDot(float min_dot);
  void setUseDCReg(bool enable);
  void setDCRegKappaTarget(float kappa_target);
  void setDCRegPCGIterations(int iters);

  void align(const Eigen::Matrix4f& guess);

  float getFitnessScore() const { return fitness_score_; }
  const std::array<double, 21>& getLastNormalEquationsUpper() const { return last_A_upper_; }
  const std::array<double, 6>& getLastNormalEquationsB() const { return last_b_; }
  int getLastInliers() const { return last_inliers_; }
  double getLastError() const { return last_error_; }
  bool hasLastNormalEquations() const { return last_normal_valid_; }

	private:
  PointsSoADevice d_target_;
  PointsSoADevice d_source_;

  VoxelGridIndexMeta grid_meta_;
  VoxelGridIndexDevice grid_dev_;
  bool grid_ready_ = false;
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
  bool use_voxel_likelihood_ = false;
  bool use_point_to_plane_ = false;
  float normal_consistency_min_dot_ = 0.0f;
  bool use_dc_reg_ = false;
  float dc_reg_kappa_target_ = 10.0f;
  int dc_reg_pcg_iters_ = 8;

  VoxelGridIndexMeta target_stats_meta_;
  VoxelGridIndexMeta source_stats_meta_;
  VoxelGridStatsDevice target_stats_dev_;
  VoxelGridStatsDevice source_stats_dev_;
  bool target_stats_ready_ = false;
  bool source_stats_ready_ = false;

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
  std::array<double, 21> last_A_upper_{};
  std::array<double, 6> last_b_{};
  int last_inliers_ = 0;
  double last_error_ = 0.0;
  bool last_normal_valid_ = false;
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
