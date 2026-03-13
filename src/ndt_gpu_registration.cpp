#include "ndt_gpu/Registration.h"

#include <pcl/common/point_tests.h>
#include "cuda_icp_ndt/points_soa.h"

namespace gpu {

GRegistration::GRegistration() = default;

GRegistration::GRegistration(cudaStream_t stream) : stream_(stream) {}

GRegistration::~GRegistration() = default;

void GRegistration::align(const Eigen::Matrix<float, 4, 4>& guess) {
  computeTransformation(guess);
}

void GRegistration::setTransformationEpsilon(double trans_eps) {
  transformation_epsilon_ = trans_eps;
}

double GRegistration::getTransformationEpsilon() const {
  return transformation_epsilon_;
}

void GRegistration::setMaximumIterations(int max_itr) {
  max_iterations_ = max_itr;
}

int GRegistration::getMaximumIterations() const {
  return max_iterations_;
}

void GRegistration::setUseCudaGraph(bool enable) {
  use_cuda_graph_ = enable;
}

bool GRegistration::getUseCudaGraph() const {
  return use_cuda_graph_;
}

void GRegistration::setUseMultiPassGraph(bool enable) {
  use_multi_pass_graph_ = enable;
}

bool GRegistration::getUseMultiPassGraph() const {
  return use_multi_pass_graph_;
}

void GRegistration::setUseVoxelLikelihood(bool enable) {
  use_voxel_likelihood_ = enable;
}

bool GRegistration::getUseVoxelLikelihood() const {
  return use_voxel_likelihood_;
}

Eigen::Matrix<float, 4, 4> GRegistration::getFinalTransformation() const {
  return final_transformation_;
}

int GRegistration::getFinalNumIteration() const {
  return nr_iterations_;
}

bool GRegistration::hasConverged() const {
  return converged_;
}

GRegistration::PointsSoAHost GRegistration::toSoA(pcl::PointCloud<pcl::PointXYZI>::Ptr& cloud) {
  PointsSoAHost out;
  out.x.reserve(cloud->size());
  out.y.reserve(cloud->size());
  out.z.reserve(cloud->size());
  for (const auto& p : cloud->points) {
    if (!pcl::isFinite(p)) {
      continue;
    }
    out.x.push_back(p.x);
    out.y.push_back(p.y);
    out.z.push_back(p.z);
  }
  out.n = static_cast<int>(out.x.size());
  return out;
}

GRegistration::PointsSoAHost GRegistration::toSoA(pcl::PointCloud<pcl::PointXYZ>::Ptr& cloud) {
  PointsSoAHost out;
  out.x.reserve(cloud->size());
  out.y.reserve(cloud->size());
  out.z.reserve(cloud->size());
  for (const auto& p : cloud->points) {
    if (!pcl::isFinite(p)) {
      continue;
    }
    out.x.push_back(p.x);
    out.y.push_back(p.y);
    out.z.push_back(p.z);
  }
  out.n = static_cast<int>(out.x.size());
  return out;
}

void GRegistration::setInputSource(pcl::PointCloud<pcl::PointXYZI>::Ptr& input) {
  source_ = toSoA(input);
}

void GRegistration::setInputSource(pcl::PointCloud<pcl::PointXYZ>::Ptr& input) {
  source_ = toSoA(input);
}

void GRegistration::setInputTarget(pcl::PointCloud<pcl::PointXYZI>::Ptr& input) {
  target_ = toSoA(input);
}

void GRegistration::setInputTarget(pcl::PointCloud<pcl::PointXYZ>::Ptr& input) {
  target_ = toSoA(input);
}

}  // namespace gpu
