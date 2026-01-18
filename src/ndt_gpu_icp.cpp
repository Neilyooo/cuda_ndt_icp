#include "ndt_gpu/IterativeClosestPoint.h"

#include <iostream>
#include "cuda_icp_ndt/icp_cuda.h"

namespace gpu {

namespace {

cuda_icp_ndt::PointsSoAHost convertSoA(const GRegistration::PointsSoAHost& in) {
  cuda_icp_ndt::PointsSoAHost out;
  out.n = in.n;
  out.x = in.x;
  out.y = in.y;
  out.z = in.z;
  return out;
}

}  // namespace

GIterativeClosestPoint::GIterativeClosestPoint() = default;

GIterativeClosestPoint::GIterativeClosestPoint(cudaStream_t stream)
    : GRegistration(stream) {}

GIterativeClosestPoint::~GIterativeClosestPoint() = default;

void GIterativeClosestPoint::setResolution(float resolution) {
  resolution_ = resolution;
}

float GIterativeClosestPoint::getResolution() const {
  return resolution_;
}

float GIterativeClosestPoint::getFitnessScore() const {
  return fitness_score_;
}

void GIterativeClosestPoint::setInputTarget(pcl::PointCloud<pcl::PointXYZI>::Ptr& input) {
  GRegistration::setInputTarget(input);
}

void GIterativeClosestPoint::setInputTarget(pcl::PointCloud<pcl::PointXYZ>::Ptr& input) {
  GRegistration::setInputTarget(input);
}

void GIterativeClosestPoint::computeTransformation(const Eigen::Matrix<float, 4, 4>& guess) {
  cuda_icp_ndt::CudaICP icp(stream_);
  icp.setMaximumIterations(max_iterations_);
  icp.setTransformationEpsilon(static_cast<float>(transformation_epsilon_));
  const auto target_soa = convertSoA(target_);
  const auto source_soa = convertSoA(source_);
  Eigen::Matrix4f current_guess = guess;
  const float scales[3] = {4.0f, 2.0f, 1.0f};
  for (float scale : scales) {
    const float res = resolution_ * scale;
    const float max_corr = res * 2.5f;
    if (target_.n > 0) {
      icp.setMaxCorrespondenceDistance(max_corr);
      icp.setInputTarget(target_soa, res);
    }
    if (source_.n > 0) {
      icp.setInputSource(source_soa);
    }
    icp.align(current_guess);
    if (icp.getFinalNumIteration() == 0) {
      continue;
    }
    current_guess = icp.getFinalTransformation();
  }

  final_transformation_ = icp.getFinalTransformation();
  nr_iterations_ = icp.getFinalNumIteration();
  converged_ = icp.hasConverged();
  fitness_score_ = icp.getFitnessScore();
}

}  // namespace gpu
