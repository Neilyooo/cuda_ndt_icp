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
  if (!gicp_) {
    gicp_ = std::make_unique<cuda_icp_ndt::CudaGICP>(stream_);
  }
  gicp_->setMaximumIterations(max_iterations_);
  gicp_->setTransformationEpsilon(static_cast<float>(transformation_epsilon_));
  gicp_->setUseCudaGraph(use_cuda_graph_);
  gicp_->setUseMultiPassGraph(use_multi_pass_graph_);
  gicp_->setUseVoxelLikelihood(use_voxel_likelihood_);
  const auto target_soa = convertSoA(target_);
  const auto source_soa = convertSoA(source_);
  Eigen::Matrix4f current_guess = guess;
  const float scales[4] = {8.0f, 4.0f, 2.0f, 1.0f};
  for (float scale : scales) {
    const float res = resolution_ * scale;
    const float max_corr = std::max(res * 2.5f, 3.0f);
    if (target_.n > 0) {
      gicp_->setMaxCorrespondenceDistance(max_corr);
      gicp_->setInputTarget(target_soa, res);
    }
    if (source_.n > 0) {
      gicp_->setInputSource(source_soa);
    }
    gicp_->align(current_guess);
    if (gicp_->getFinalNumIteration() == 0) {
      continue;
    }
    current_guess = gicp_->getFinalTransformation();
    if (use_cuda_graph_) {
      break;
    }
  }

  final_transformation_ = gicp_->getFinalTransformation();
  nr_iterations_ = gicp_->getFinalNumIteration();
  converged_ = gicp_->hasConverged();
  fitness_score_ = gicp_->getFitnessScore();
}

}  // namespace gpu
