#include "ndt_gpu/NormalDistributionsTransform.h"

#include <cmath>
#include "cuda_icp_ndt/ndt_cuda.h"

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

GNormalDistributionsTransform::GNormalDistributionsTransform() = default;

GNormalDistributionsTransform::GNormalDistributionsTransform(cudaStream_t stream)
    : GRegistration(stream) {}

GNormalDistributionsTransform::~GNormalDistributionsTransform() = default;

void GNormalDistributionsTransform::setStepSize(double step_size) {
  step_size_ = step_size;
}

void GNormalDistributionsTransform::setResolution(float resolution) {
  resolution_ = resolution;
}

void GNormalDistributionsTransform::setOutlierRatio(double olr) {
  outlier_ratio_ = olr;
}

double GNormalDistributionsTransform::getStepSize() const {
  return step_size_;
}

float GNormalDistributionsTransform::getResolution() const {
  return resolution_;
}

double GNormalDistributionsTransform::getOutlierRatio() const {
  return outlier_ratio_;
}

double GNormalDistributionsTransform::getTransformationProbability() const {
  return transformation_probability_;
}

int GNormalDistributionsTransform::getRealIterations() const {
  return nr_iterations_;
}

void GNormalDistributionsTransform::setInputTarget(pcl::PointCloud<pcl::PointXYZI>::Ptr& input) {
  GRegistration::setInputTarget(input);
}

void GNormalDistributionsTransform::setInputTarget(pcl::PointCloud<pcl::PointXYZ>::Ptr& input) {
  GRegistration::setInputTarget(input);
}

void GNormalDistributionsTransform::computeTransformation(const Eigen::Matrix<float, 4, 4>& guess) {
  cuda_icp_ndt::CudaNDT ndt(stream_);
  ndt.setMaximumIterations(max_iterations_);
  ndt.setTransformationEpsilon(static_cast<float>(transformation_epsilon_));
  const auto target_soa = convertSoA(target_);
  const auto source_soa = convertSoA(source_);
  Eigen::Matrix4f current_guess = guess;
  const float scales[3] = {4.0f, 2.0f, 1.0f};
  for (float scale : scales) {
    const float res = resolution_ * scale;
    const float max_corr = res * 6.0f;
    const int min_points = scale >= 2.0f ? 1 : 3;
    int search_radius = static_cast<int>(std::ceil(max_corr / res));
    if (search_radius < 1) {
      search_radius = 1;
    }
    if (target_.n > 0) {
      ndt.setMaxCorrespondenceDistance(max_corr);
      ndt.setSearchRadius(search_radius);
      ndt.setInputTarget(target_soa, res, min_points);
    }
    if (source_.n > 0) {
      ndt.setInputSource(source_soa);
    }
    ndt.align(current_guess);
    if (ndt.getFinalNumIteration() == 0) {
      continue;
    }
    current_guess = ndt.getFinalTransformation();
  }

  final_transformation_ = ndt.getFinalTransformation();
  nr_iterations_ = ndt.getFinalNumIteration();
  converged_ = ndt.hasConverged();
  transformation_probability_ = ndt.getTransformationProbability();
}

}  // namespace gpu
