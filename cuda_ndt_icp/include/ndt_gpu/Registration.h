#pragma once

#include <cuda_runtime.h>
#include <Eigen/Core>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>

namespace gpu {

class alignas(16) GRegistration {
public:
  GRegistration();
  explicit GRegistration(cudaStream_t stream);
  GRegistration(const GRegistration& other) = delete;
  GRegistration& operator=(const GRegistration& other) = delete;
  virtual ~GRegistration();

  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  void align(const Eigen::Matrix<float, 4, 4>& guess);

  void setTransformationEpsilon(double trans_eps);
  double getTransformationEpsilon() const;

  void setMaximumIterations(int max_itr);
  int getMaximumIterations() const;

  void setUseCudaGraph(bool enable);
  bool getUseCudaGraph() const;
  void setUseMultiPassGraph(bool enable);
  bool getUseMultiPassGraph() const;
  void setUseVoxelLikelihood(bool enable);
  bool getUseVoxelLikelihood() const;

  Eigen::Matrix<float, 4, 4> getFinalTransformation() const;
  int getFinalNumIteration() const;
  bool hasConverged() const;

  void setInputSource(pcl::PointCloud<pcl::PointXYZI>::Ptr& input);
  void setInputSource(pcl::PointCloud<pcl::PointXYZ>::Ptr& input);

  void setInputTarget(pcl::PointCloud<pcl::PointXYZI>::Ptr& input);
  void setInputTarget(pcl::PointCloud<pcl::PointXYZ>::Ptr& input);

  struct PointsSoAHost {
    std::vector<float> x;
    std::vector<float> y;
    std::vector<float> z;
    int n = 0;
  };

protected:
  virtual void computeTransformation(const Eigen::Matrix<float, 4, 4>& guess) = 0;

  cudaStream_t stream_ = nullptr;
  double transformation_epsilon_ = 1e-4;
  int max_iterations_ = 20;
  bool use_cuda_graph_ = false;
  bool use_multi_pass_graph_ = false;
  bool use_voxel_likelihood_ = false;
  bool converged_ = false;
  int nr_iterations_ = 0;
  Eigen::Matrix<float, 4, 4, Eigen::DontAlign> final_transformation_ =
      Eigen::Matrix<float, 4, 4, Eigen::DontAlign>::Identity();

  PointsSoAHost source_;
  PointsSoAHost target_;

  static PointsSoAHost toSoA(pcl::PointCloud<pcl::PointXYZI>::Ptr& cloud);
  static PointsSoAHost toSoA(pcl::PointCloud<pcl::PointXYZ>::Ptr& cloud);
};

}  // namespace gpu
