#pragma once

#include <cuda_runtime.h>
#include <Eigen/Core>

namespace cuda_icp_ndt {

class alignas(16) RegistrationBase {
public:
  explicit RegistrationBase(cudaStream_t stream = nullptr)
      : stream_(stream) {}

  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  void setMaximumIterations(int iters) { max_iterations_ = iters; }
  int getMaximumIterations() const { return max_iterations_; }

  void setTransformationEpsilon(float eps) { transformation_epsilon_ = eps; }
  float getTransformationEpsilon() const { return transformation_epsilon_; }

  void setUseCudaGraph(bool enable) { use_cuda_graph_ = enable; }
  bool getUseCudaGraph() const { return use_cuda_graph_; }

  void setUseMultiPassGraph(bool enable) { use_multi_pass_graph_ = enable; }
  bool getUseMultiPassGraph() const { return use_multi_pass_graph_; }

  Eigen::Matrix4f getFinalTransformation() const { return final_transform_; }
  int getFinalNumIteration() const { return final_num_iterations_; }
  bool hasConverged() const { return converged_; }

  cudaStream_t stream() const { return stream_; }

protected:
  cudaStream_t stream_ = nullptr;
  int max_iterations_ = 20;
  float transformation_epsilon_ = 1e-3f;
  bool use_cuda_graph_ = false;
  bool use_multi_pass_graph_ = false;
  bool converged_ = false;
  int final_num_iterations_ = 0;
  Eigen::Matrix<float, 4, 4, Eigen::DontAlign> final_transform_ =
      Eigen::Matrix<float, 4, 4, Eigen::DontAlign>::Identity();
};

}  // namespace cuda_icp_ndt
