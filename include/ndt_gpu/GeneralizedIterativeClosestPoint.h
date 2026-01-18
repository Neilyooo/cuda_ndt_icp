#pragma once

#include "ndt_gpu/Registration.h"

namespace gpu {

class GGeneralizedIterativeClosestPoint : public GRegistration {
public:
  GGeneralizedIterativeClosestPoint();
  explicit GGeneralizedIterativeClosestPoint(cudaStream_t stream);
  GGeneralizedIterativeClosestPoint(const GGeneralizedIterativeClosestPoint& other) = delete;
  GGeneralizedIterativeClosestPoint& operator=(const GGeneralizedIterativeClosestPoint& other) = delete;
  ~GGeneralizedIterativeClosestPoint() override;

  void setResolution(float resolution);
  float getResolution() const;
  float getFitnessScore() const;

  void setInputTarget(pcl::PointCloud<pcl::PointXYZI>::Ptr& input);
  void setInputTarget(pcl::PointCloud<pcl::PointXYZ>::Ptr& input);

protected:
  void computeTransformation(const Eigen::Matrix<float, 4, 4>& guess) override;

private:
  float resolution_ = 1.0f;
  float fitness_score_ = 0.0f;
};

}  // namespace gpu
