#include "ndt_gpu/GeneralizedIterativeClosestPoint.h"

#include "cuda_icp_ndt/gicp_cuda.h"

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

GGeneralizedIterativeClosestPoint::GGeneralizedIterativeClosestPoint() = default;

GGeneralizedIterativeClosestPoint::GGeneralizedIterativeClosestPoint(cudaStream_t stream)
    : GRegistration(stream) {}

GGeneralizedIterativeClosestPoint::~GGeneralizedIterativeClosestPoint() = default;

void GGeneralizedIterativeClosestPoint::setResolution(float resolution) {
  resolution_ = resolution;
}

float GGeneralizedIterativeClosestPoint::getResolution() const {
  return resolution_;
}

float GGeneralizedIterativeClosestPoint::getFitnessScore() const {
  return fitness_score_;
}

void GGeneralizedIterativeClosestPoint::setInputTarget(pcl::PointCloud<pcl::PointXYZI>::Ptr& input) {
  GRegistration::setInputTarget(input);
}

void GGeneralizedIterativeClosestPoint::setInputTarget(pcl::PointCloud<pcl::PointXYZ>::Ptr& input) {
  GRegistration::setInputTarget(input);
}

void GGeneralizedIterativeClosestPoint::computeTransformation(const Eigen::Matrix<float, 4, 4>& guess) {
  cuda_icp_ndt::CudaGICP gicp(stream_);
  gicp.setMaximumIterations(max_iterations_);
  gicp.setTransformationEpsilon(static_cast<float>(transformation_epsilon_));
  const auto target_soa = convertSoA(target_);
  const auto source_soa = convertSoA(source_);
  Eigen::Matrix4f current_guess = guess;
  const float scales[3] = {4.0f, 2.0f, 1.0f};
  for (float scale : scales) {
    const float res = resolution_ * scale;
    const float max_corr = res * 2.5f;
    if (target_.n > 0) {
      gicp.setMaxCorrespondenceDistance(max_corr);
      gicp.setInputTarget(target_soa, res);
    }
    if (source_.n > 0) {
      gicp.setInputSource(source_soa);
    }
    gicp.align(current_guess);
    if (gicp.getFinalNumIteration() == 0) {
      continue;
    }
    current_guess = gicp.getFinalTransformation();
  }

  final_transformation_ = gicp.getFinalTransformation();
  nr_iterations_ = gicp.getFinalNumIteration();
  converged_ = gicp.hasConverged();
  fitness_score_ = gicp.getFitnessScore();
}

}  // namespace gpu
