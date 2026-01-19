#pragma once

#include <memory>

#include "ndt_gpu/Registration.h"

namespace cuda_icp_ndt {
class CudaNDT;
}

namespace gpu {

class GNormalDistributionsTransform : public GRegistration {
public:
  GNormalDistributionsTransform();
  explicit GNormalDistributionsTransform(cudaStream_t stream);
  GNormalDistributionsTransform(const GNormalDistributionsTransform& other) = delete;
  GNormalDistributionsTransform& operator=(const GNormalDistributionsTransform& other) = delete;
  ~GNormalDistributionsTransform() override;

  void setStepSize(double step_size);
  void setResolution(float resolution);
  void setOutlierRatio(double olr);

  double getStepSize() const;
  float getResolution() const;
  double getOutlierRatio() const;
  double getTransformationProbability() const;
  int getRealIterations() const;

  void setInputTarget(pcl::PointCloud<pcl::PointXYZI>::Ptr& input);
  void setInputTarget(pcl::PointCloud<pcl::PointXYZ>::Ptr& input);

protected:
  void computeTransformation(const Eigen::Matrix<float, 4, 4>& guess) override;

private:
  double step_size_ = 0.1;
  float resolution_ = 1.0f;
  double outlier_ratio_ = 0.55;
  double transformation_probability_ = 0.0;
  std::unique_ptr<cuda_icp_ndt::CudaNDT> ndt_;
};

}  // namespace gpu
