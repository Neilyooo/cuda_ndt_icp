#pragma once

#include "ndt_gpu/Registration.h"

namespace gpu {

class GIterativeClosestPoint : public GRegistration {
public:
  GIterativeClosestPoint();
  explicit GIterativeClosestPoint(cudaStream_t stream);
  GIterativeClosestPoint(const GIterativeClosestPoint& other) = delete;
  GIterativeClosestPoint& operator=(const GIterativeClosestPoint& other) = delete;
  ~GIterativeClosestPoint() override;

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
