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
  if (!icp_) {
    icp_ = std::make_unique<cuda_icp_ndt::CudaICP>(stream_);
  }
  icp_->setMaximumIterations(max_iterations_);
  icp_->setTransformationEpsilon(static_cast<float>(transformation_epsilon_));
  icp_->setUseCudaGraph(use_cuda_graph_);
  icp_->setUseMultiPassGraph(use_multi_pass_graph_);
  icp_->setUseVoxelLikelihood(use_voxel_likelihood_);
  const auto target_soa = convertSoA(target_);
  const auto source_soa = convertSoA(source_);
  Eigen::Matrix4f current_guess = guess;
  const float scales[4] = {8.0f, 4.0f, 2.0f, 1.0f};
  for (float scale : scales) {
    const float res = resolution_ * scale;
    const float max_corr = std::max(res * 2.5f, 3.0f);
    if (target_.n > 0) {
      icp_->setMaxCorrespondenceDistance(max_corr);
      icp_->setInputTarget(target_soa, res);
    }
    if (source_.n > 0) {
      icp_->setInputSource(source_soa);
    }
    icp_->align(current_guess);
    if (icp_->getFinalNumIteration() == 0) {
      continue;
    }
    current_guess = icp_->getFinalTransformation();
    if (use_cuda_graph_) {
      break;
    }
  }

  final_transformation_ = icp_->getFinalTransformation();
  nr_iterations_ = icp_->getFinalNumIteration();
  converged_ = icp_->hasConverged();
  fitness_score_ = icp_->getFitnessScore();
}

}  // namespace gpu
