#include <chrono>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <string>

#include <Eigen/Core>
#include <pcl/common/transforms.h>
#include <pcl/filters/filter.h>
#include <pcl/io/pcd_io.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl/registration/gicp.h>
#include <pcl/registration/icp.h>

#include "cuda_icp_ndt/math_utils.h"
#include "cuda_icp_ndt/voxel_grid.h"
#include "ndt_gpu/GeneralizedIterativeClosestPoint.h"
#include "ndt_gpu/IterativeClosestPoint.h"
#include "ndt_gpu/NormalDistributionsTransform.h"

namespace {

using CloudPtr = pcl::PointCloud<pcl::PointXYZI>::Ptr;

CloudPtr makeCloud(int n, const Eigen::Vector3f& offset) {
  auto cloud = CloudPtr(new pcl::PointCloud<pcl::PointXYZI>());
  cloud->resize(n);
  for (int i = 0; i < n; ++i) {
    float x = static_cast<float>(i % 10);
    float y = static_cast<float>((i / 10) % 10);
    float z = static_cast<float>(i / 100);
    (*cloud)[i].x = x + offset.x();
    (*cloud)[i].y = y + offset.y();
    (*cloud)[i].z = z + offset.z();
    (*cloud)[i].intensity = 1.0f;
  }
  return cloud;
}

CloudPtr downsampleByStride(const CloudPtr& cloud, size_t max_points) {
  if (!cloud || cloud->size() <= max_points || max_points == 0) {
    return cloud;
  }
  auto out = CloudPtr(new pcl::PointCloud<pcl::PointXYZI>());
  out->reserve(max_points);
  const size_t step = std::max<size_t>(1, cloud->size() / max_points);
  for (size_t i = 0; i < cloud->size(); i += step) {
    out->push_back((*cloud)[i]);
  }
  out->width = static_cast<uint32_t>(out->size());
  out->height = 1;
  return out;
}

CloudPtr filterFinite(const CloudPtr& cloud) {
  if (!cloud) {
    return cloud;
  }
  auto out = CloudPtr(new pcl::PointCloud<pcl::PointXYZI>());
  std::vector<int> indices;
  pcl::removeNaNFromPointCloud(*cloud, *out, indices);
  out->is_dense = true;
  return out;
}

bool checkTransform(const Eigen::Matrix4f& T, const Eigen::Vector3f& expected, float tol) {
  Eigen::Vector3f t = T.block<3,1>(0,3);
  return (t - expected).norm() < tol;
}

struct Result {
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW
  std::string name;
  double ms = 0.0;
  float fitness = 0.0f;
  Eigen::Matrix4f transform = Eigen::Matrix4f::Identity();
};

struct ResultPair {
  Result capture;
  Result steady;
};

void logResult(const Result& r, int source_points, int target_points) {
  std::cout << "[" << r.name << "] "
            << "time_ms=" << r.ms
            << " source=" << source_points
            << " target=" << target_points
            << " fitness=" << r.fitness
            << "\n";
}

void saveAligned(const CloudPtr& source,
                 const Eigen::Matrix4f& transform,
                 const std::filesystem::path& dir,
                 const std::string& tag) {
  pcl::PointCloud<pcl::PointXYZI> aligned;
  pcl::transformPointCloud(*source, aligned, transform);
  std::filesystem::path out_path = dir / ("aligned_" + tag + ".pcd");
  pcl::io::savePCDFileBinary(out_path.string(), aligned);
}

void printMatrix(const std::string& name, const Eigen::Matrix4f& mat) {
  std::cout << name << " transform:\n" << mat << "\n";
}

Result runGpuICP(const CloudPtr& target, const CloudPtr& source, const Eigen::Matrix4f& guess, float resolution) {
  gpu::GIterativeClosestPoint icp;
  icp.setResolution(resolution);
  icp.setMaximumIterations(10);
  icp.setTransformationEpsilon(1e-4);
  icp.setUseCudaGraph(true);
  icp.setUseVoxelLikelihood(true);
  icp.setUseMultiPassGraph(true);
  std::cerr << "[INFO] GPU ICP setInputTarget\n";
  icp.setInputTarget(const_cast<CloudPtr&>(target));
  std::cerr << "[INFO] GPU ICP setInputSource\n";
  icp.setInputSource(const_cast<CloudPtr&>(source));

  auto t0 = std::chrono::steady_clock::now();
  std::cerr << "[INFO] GPU ICP align\n";
  icp.align(guess);
  auto t1 = std::chrono::steady_clock::now();

  Result r;
  r.name = "GPU_ICP";
  r.ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  r.fitness = icp.getFitnessScore();
  r.transform = icp.getFinalTransformation();
  return r;
}

ResultPair runGpuICPWithWarmup(const CloudPtr& target, const CloudPtr& source, const Eigen::Matrix4f& guess,
                               float resolution) {
  gpu::GIterativeClosestPoint icp;
  icp.setResolution(resolution);
  icp.setMaximumIterations(10);
  icp.setTransformationEpsilon(1e-3);
  icp.setUseCudaGraph(true);
  icp.setUseVoxelLikelihood(true);
  icp.setUseMultiPassGraph(true);
  std::cerr << "[INFO] GPU ICP setInputTarget\n";
  icp.setInputTarget(const_cast<CloudPtr&>(target));
  std::cerr << "[INFO] GPU ICP setInputSource\n";
  icp.setInputSource(const_cast<CloudPtr&>(source));

  auto t0 = std::chrono::steady_clock::now();
  std::cerr << "[INFO] GPU ICP align\n";
  icp.align(guess);
  auto t1 = std::chrono::steady_clock::now();

  ResultPair out;
  out.capture.name = "GPU_ICP_CAPTURE";
  out.capture.ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  out.capture.fitness = icp.getFitnessScore();
  out.capture.transform = icp.getFinalTransformation();

  auto t2 = std::chrono::steady_clock::now();
  icp.align(guess);
  auto t3 = std::chrono::steady_clock::now();

  out.steady.name = "GPU_ICP_STEADY";
  out.steady.ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
  out.steady.fitness = icp.getFitnessScore();
  out.steady.transform = icp.getFinalTransformation();
  return out;
}

Result runGpuGICP(const CloudPtr& target, const CloudPtr& source, const Eigen::Matrix4f& guess, float resolution) {
  gpu::GGeneralizedIterativeClosestPoint gicp;
  gicp.setResolution(resolution);
  gicp.setMaximumIterations(10);
  gicp.setTransformationEpsilon(1e-4);
  gicp.setUseCudaGraph(true);
  gicp.setUseVoxelLikelihood(true);
  gicp.setUseMultiPassGraph(true);
  gicp.setInputTarget(const_cast<CloudPtr&>(target));
  gicp.setInputSource(const_cast<CloudPtr&>(source));

  auto t0 = std::chrono::steady_clock::now();
  gicp.align(guess);
  auto t1 = std::chrono::steady_clock::now();

  Result r;
  r.name = "GPU_GICP";
  r.ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  r.fitness = gicp.getFitnessScore();
  r.transform = gicp.getFinalTransformation();
  return r;
}

ResultPair runGpuGICPWithWarmup(const CloudPtr& target, const CloudPtr& source, const Eigen::Matrix4f& guess,
                                float resolution) {
  gpu::GGeneralizedIterativeClosestPoint gicp;
  gicp.setResolution(resolution);
  gicp.setMaximumIterations(10);
  gicp.setTransformationEpsilon(1e-3);
  gicp.setUseCudaGraph(true);
  gicp.setUseVoxelLikelihood(true);
  gicp.setUseMultiPassGraph(true);
  gicp.setInputTarget(const_cast<CloudPtr&>(target));
  gicp.setInputSource(const_cast<CloudPtr&>(source));

  auto t0 = std::chrono::steady_clock::now();
  gicp.align(guess);
  auto t1 = std::chrono::steady_clock::now();

  ResultPair out;
  out.capture.name = "GPU_GICP_CAPTURE";
  out.capture.ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  out.capture.fitness = gicp.getFitnessScore();
  out.capture.transform = gicp.getFinalTransformation();

  auto t2 = std::chrono::steady_clock::now();
  gicp.align(guess);
  auto t3 = std::chrono::steady_clock::now();

  out.steady.name = "GPU_GICP_STEADY";
  out.steady.ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
  out.steady.fitness = gicp.getFitnessScore();
  out.steady.transform = gicp.getFinalTransformation();
  return out;
}

Result runGpuNDT(const CloudPtr& target, const CloudPtr& source, const Eigen::Matrix4f& guess, float resolution) {
  gpu::GNormalDistributionsTransform ndt;
  ndt.setResolution(resolution);
  ndt.setMaximumIterations(10);
  ndt.setTransformationEpsilon(1e-4);
  ndt.setUseCudaGraph(true);
  ndt.setUseMultiPassGraph(true);
  ndt.setInputTarget(const_cast<CloudPtr&>(target));
  ndt.setInputSource(const_cast<CloudPtr&>(source));

  auto t0 = std::chrono::steady_clock::now();
  ndt.align(guess);
  auto t1 = std::chrono::steady_clock::now();

  Result r;
  r.name = "GPU_NDT";
  r.ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  r.fitness = static_cast<float>(ndt.getTransformationProbability());
  r.transform = ndt.getFinalTransformation();
  return r;
}

ResultPair runGpuNDTWithWarmup(const CloudPtr& target, const CloudPtr& source, const Eigen::Matrix4f& guess,
                               float resolution) {
  gpu::GNormalDistributionsTransform ndt;
  ndt.setResolution(resolution);
  ndt.setMaximumIterations(10);
  ndt.setTransformationEpsilon(1e-4);
  ndt.setUseCudaGraph(true);
  ndt.setUseMultiPassGraph(true);
  ndt.setInputTarget(const_cast<CloudPtr&>(target));
  ndt.setInputSource(const_cast<CloudPtr&>(source));

  auto t0 = std::chrono::steady_clock::now();
  ndt.align(guess);
  auto t1 = std::chrono::steady_clock::now();

  ResultPair out;
  out.capture.name = "GPU_NDT_CAPTURE";
  out.capture.ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  out.capture.fitness = static_cast<float>(ndt.getTransformationProbability());
  out.capture.transform = ndt.getFinalTransformation();

  auto t2 = std::chrono::steady_clock::now();
  ndt.align(guess);
  auto t3 = std::chrono::steady_clock::now();

  out.steady.name = "GPU_NDT_STEADY";
  out.steady.ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
  out.steady.fitness = static_cast<float>(ndt.getTransformationProbability());
  out.steady.transform = ndt.getFinalTransformation();
  return out;
}
Result runCpuICP(const CloudPtr& target, const CloudPtr& source, const Eigen::Matrix4f& guess) {
  pcl::IterativeClosestPoint<pcl::PointXYZI, pcl::PointXYZI> icp;
  icp.setInputTarget(target);
  icp.setInputSource(source);
  icp.setMaximumIterations(20);

  pcl::PointCloud<pcl::PointXYZI> aligned;
  auto t0 = std::chrono::steady_clock::now();
  icp.align(aligned, guess);
  auto t1 = std::chrono::steady_clock::now();

  Result r;
  r.name = "CPU_ICP";
  r.ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  r.fitness = static_cast<float>(icp.getFitnessScore());
  r.transform = icp.getFinalTransformation();
  return r;
}

Result runCpuGICP(const CloudPtr& target, const CloudPtr& source, const Eigen::Matrix4f& guess) {
  pcl::GeneralizedIterativeClosestPoint<pcl::PointXYZI, pcl::PointXYZI> gicp;
  gicp.setInputTarget(target);
  gicp.setInputSource(source);
  gicp.setMaximumIterations(20);

  pcl::PointCloud<pcl::PointXYZI> aligned;
  auto t0 = std::chrono::steady_clock::now();
  gicp.align(aligned, guess);
  auto t1 = std::chrono::steady_clock::now();

  Result r;
  r.name = "CPU_GICP";
  r.ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  r.fitness = static_cast<float>(gicp.getFitnessScore());
  r.transform = gicp.getFinalTransformation();
  return r;
}

Result runCpuNDT(const CloudPtr& target, const CloudPtr& source, const Eigen::Matrix4f& guess, float resolution) {
  using cuda_icp_ndt::PointsSoAHost;
  using cuda_icp_ndt::VoxelGridStatsHost;
  using cuda_icp_ndt::buildVoxelGridStats;

  std::cerr << "[INFO] CPU NDT setup\n";
  PointsSoAHost target_host;
  PointsSoAHost source_host;
  target_host.n = static_cast<int>(target->size());
  source_host.n = static_cast<int>(source->size());
  target_host.x.reserve(target_host.n);
  target_host.y.reserve(target_host.n);
  target_host.z.reserve(target_host.n);
  source_host.x.reserve(source_host.n);
  source_host.y.reserve(source_host.n);
  source_host.z.reserve(source_host.n);
  for (const auto& p : *target) {
    target_host.x.push_back(p.x);
    target_host.y.push_back(p.y);
    target_host.z.push_back(p.z);
  }
  for (const auto& p : *source) {
    source_host.x.push_back(p.x);
    source_host.y.push_back(p.y);
    source_host.z.push_back(p.z);
  }

  const int min_points_per_voxel = 6;
  VoxelGridStatsHost stats;
  if (!buildVoxelGridStats(target_host, resolution, min_points_per_voxel, 1e-3f, &stats)) {
    Result r;
    r.name = "CPU_NDT";
    r.fitness = 0.0f;
    r.transform = guess;
    return r;
  }

  auto t0 = std::chrono::steady_clock::now();
  Eigen::Matrix4f T = guess;
  float fitness = 0.0f;
  for (int iter = 0; iter < 10; ++iter) {
    double A_upper[21] = {0.0};
    double b_vec[6] = {0.0};
    int inliers = 0;
    double total_error = 0.0;

    const Eigen::Matrix3f R = T.block<3,3>(0,0);
    const Eigen::Vector3f t = T.block<3,1>(0,3);
    for (int i = 0; i < source_host.n; ++i) {
      const float sx = source_host.x[i];
      const float sy = source_host.y[i];
      const float sz = source_host.z[i];
      const float px = R(0,0) * sx + R(0,1) * sy + R(0,2) * sz + t.x();
      const float py = R(1,0) * sx + R(1,1) * sy + R(1,2) * sz + t.y();
      const float pz = R(2,0) * sx + R(2,1) * sy + R(2,2) * sz + t.z();

      const int ix = static_cast<int>(std::floor((px - stats.min_bound.x) / stats.voxel_size));
      const int iy = static_cast<int>(std::floor((py - stats.min_bound.y) / stats.voxel_size));
      const int iz = static_cast<int>(std::floor((pz - stats.min_bound.z) / stats.voxel_size));
      if (ix < 0 || iy < 0 || iz < 0 || ix >= stats.dims.x || iy >= stats.dims.y || iz >= stats.dims.z) {
        continue;
      }
      const int voxel_id = ix + iy * stats.dims.x + iz * stats.dims.x * stats.dims.y;
      if (stats.count[voxel_id] < min_points_per_voxel) {
        continue;
      }

      const float mx = stats.mean_x[voxel_id];
      const float my = stats.mean_y[voxel_id];
      const float mz = stats.mean_z[voxel_id];
      const float inv_xx = stats.inv_xx[voxel_id];
      const float inv_xy = stats.inv_xy[voxel_id];
      const float inv_xz = stats.inv_xz[voxel_id];
      const float inv_yy = stats.inv_yy[voxel_id];
      const float inv_yz = stats.inv_yz[voxel_id];
      const float inv_zz = stats.inv_zz[voxel_id];

      const float rx = px - mx;
      const float ry = py - my;
      const float rz = pz - mz;
      const float q0 = inv_xx * rx + inv_xy * ry + inv_xz * rz;
      const float q1 = inv_xy * rx + inv_yy * ry + inv_yz * rz;
      const float q2 = inv_xz * rx + inv_yz * ry + inv_zz * rz;
      const float maha = rx * q0 + ry * q1 + rz * q2;
      const float weight = std::exp(-0.5f * maha);

      const float j00 = 1.0f, j01 = 0.0f, j02 = 0.0f;
      const float j10 = 0.0f, j11 = 1.0f, j12 = 0.0f;
      const float j20 = 0.0f, j21 = 0.0f, j22 = 1.0f;
      const float j03 = 0.0f, j04 =  pz, j05 = -py;
      const float j13 = -pz, j14 = 0.0f, j15 =  px;
      const float j23 =  py, j24 = -px, j25 = 0.0f;

      const float wr0 = (inv_xx * rx + inv_xy * ry + inv_xz * rz) * weight;
      const float wr1 = (inv_xy * rx + inv_yy * ry + inv_yz * rz) * weight;
      const float wr2 = (inv_xz * rx + inv_yz * ry + inv_zz * rz) * weight;

      const float b0 = j00 * wr0 + j10 * wr1 + j20 * wr2;
      const float b1 = j01 * wr0 + j11 * wr1 + j21 * wr2;
      const float b2 = j02 * wr0 + j12 * wr1 + j22 * wr2;
      const float b3 = j03 * wr0 + j13 * wr1 + j23 * wr2;
      const float b4 = j04 * wr0 + j14 * wr1 + j24 * wr2;
      const float b5 = j05 * wr0 + j15 * wr1 + j25 * wr2;

      const float j[3][6] = {
          {j00, j01, j02, j03, j04, j05},
          {j10, j11, j12, j13, j14, j15},
          {j20, j21, j22, j23, j24, j25}
      };

      int k = 0;
      for (int row = 0; row < 6; ++row) {
        for (int col = row; col < 6; ++col) {
          const float jw0 = inv_xx * j[0][col] + inv_xy * j[1][col] + inv_xz * j[2][col];
          const float jw1 = inv_xy * j[0][col] + inv_yy * j[1][col] + inv_yz * j[2][col];
          const float jw2 = inv_xz * j[0][col] + inv_yz * j[1][col] + inv_zz * j[2][col];
          const double sum = (j[0][row] * jw0 + j[1][row] * jw1 + j[2][row] * jw2) * weight;
          A_upper[k++] += sum;
        }
      }

      b_vec[0] += b0;
      b_vec[1] += b1;
      b_vec[2] += b2;
      b_vec[3] += b3;
      b_vec[4] += b4;
      b_vec[5] += b5;
      inliers += 1;
      total_error += static_cast<double>(maha);
    }

    if (inliers == 0) {
      break;
    }
    Eigen::Matrix<double, 6, 6> A = Eigen::Matrix<double, 6, 6>::Zero();
    Eigen::Matrix<double, 6, 1> b;
    int k = 0;
    for (int row = 0; row < 6; ++row) {
      for (int col = row; col < 6; ++col) {
        A(row, col) = A_upper[k];
        A(col, row) = A_upper[k];
        ++k;
      }
    }
    for (int i = 0; i < 6; ++i) {
      b(i) = b_vec[i];
    }

    const Eigen::Matrix<double, 6, 1> dx = A.ldlt().solve(-b);
    if (!dx.allFinite()) {
      break;
    }
    const float step_norm = static_cast<float>(dx.norm());
    T = cuda_icp_ndt::se3Exp(dx.cast<float>()) * T;
    fitness = static_cast<float>(std::exp(-0.5 * (total_error / static_cast<double>(inliers))));
    if (step_norm < 1e-4f) {
      break;
    }
  }
  auto t1 = std::chrono::steady_clock::now();

  Result r;
  r.name = "CPU_NDT";
  r.ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  r.fitness = fitness;
  r.transform = T;
  return r;
}

CloudPtr loadCloud(const std::string& path) {
  auto cloud = CloudPtr(new pcl::PointCloud<pcl::PointXYZI>());
  if (pcl::io::loadPCDFile(path, *cloud) != 0) {
    return CloudPtr();
  }
  return cloud;
}

float computeSafeResolution(const CloudPtr& target, float base_resolution, long long max_voxels) {
  if (!target || target->empty()) {
    return base_resolution;
  }
  float min_x = std::numeric_limits<float>::max();
  float min_y = std::numeric_limits<float>::max();
  float min_z = std::numeric_limits<float>::max();
  float max_x = std::numeric_limits<float>::lowest();
  float max_y = std::numeric_limits<float>::lowest();
  float max_z = std::numeric_limits<float>::lowest();
  for (const auto& p : *target) {
    min_x = std::min(min_x, p.x);
    min_y = std::min(min_y, p.y);
    min_z = std::min(min_z, p.z);
    max_x = std::max(max_x, p.x);
    max_y = std::max(max_y, p.y);
    max_z = std::max(max_z, p.z);
  }
  const double range_x = std::max(1e-3, static_cast<double>(max_x - min_x));
  const double range_y = std::max(1e-3, static_cast<double>(max_y - min_y));
  const double range_z = std::max(1e-3, static_cast<double>(max_z - min_z));

  double voxel = base_resolution;
  double dim_x = range_x / voxel + 1.0;
  double dim_y = range_y / voxel + 1.0;
  double dim_z = range_z / voxel + 1.0;
  double num = dim_x * dim_y * dim_z;

  if (num > static_cast<double>(max_voxels)) {
    double scale = std::cbrt(num / static_cast<double>(max_voxels));
    voxel *= scale;
    voxel = std::max(voxel, static_cast<double>(base_resolution));
  }

  return static_cast<float>(voxel);
}

}  // namespace

int main(int argc, char** argv) {
  std::cerr << "[INFO] test_gpu_registration start\n";
  CloudPtr target;
  CloudPtr source;
  std::filesystem::path out_dir;

  if (argc >= 3) {
    target = loadCloud(argv[1]);
    source = loadCloud(argv[2]);
    if (!target || !source) {
      std::cerr << "Failed to load PCD files.\n";
      return 1;
    }
    if (argc >= 4) {
      out_dir = std::filesystem::path(argv[3]);
    } else {
      out_dir = std::filesystem::path(argv[2]).parent_path();
    }
  } else {
    const int n = 1000;
    Eigen::Vector3f shift(0.5f, -0.2f, 0.1f);
    target = makeCloud(n, Eigen::Vector3f::Zero());
    source = makeCloud(n, shift);
    out_dir = std::filesystem::current_path();
  }

  const size_t max_target_points = 2000000;
  const size_t max_source_points = 1000000;
  target = downsampleByStride(target, max_target_points);
  source = downsampleByStride(source, max_source_points);
  target = filterFinite(target);
  source = filterFinite(source);
  if (!target || !source || target->empty() || source->empty()) {
    std::cerr << "Invalid or empty point cloud after downsample.\n";
    return 1;
  }
  target->width = static_cast<uint32_t>(target->size());
  target->height = 1;
  target->is_dense = true;
  source->width = static_cast<uint32_t>(source->size());
  source->height = 1;
  source->is_dense = true;

  std::cerr << "[INFO] loaded clouds\n";
  Eigen::Matrix4f guess = Eigen::Matrix4f::Identity();
  const int source_points = static_cast<int>(source->size());
  const int target_points = static_cast<int>(target->size());

  const float base_resolution = 0.5f;
  const long long max_voxels = 10000000LL;
  const float resolution = computeSafeResolution(target, base_resolution, max_voxels);
  if (resolution != base_resolution) {
    std::cout << "[INFO] Adjusted voxel resolution from " << base_resolution
              << " to " << resolution << " to cap dense grid size.\n";
  }

  Result cpu_icp;
  Result cpu_gicp;
  Result cpu_ndt;
  if (argc < 4) {
    std::cerr << "[INFO] running CPU ICP\n";
    cpu_icp = runCpuICP(target, source, guess);
    std::cerr << "[INFO] running CPU GICP\n";
    cpu_gicp = runCpuGICP(target, source, guess);
    std::cerr << "[INFO] running CPU NDT\n";
    cpu_ndt = runCpuNDT(target, source, guess, resolution);
  }

  std::cerr << "[INFO] running GPU ICP\n";
  ResultPair gpu_icp = runGpuICPWithWarmup(target, source, guess, resolution);
  std::cerr << "[INFO] running GPU GICP\n";
  ResultPair gpu_gicp = runGpuGICPWithWarmup(target, source, guess, resolution);
  std::cerr << "[INFO] running GPU NDT\n";
  ResultPair gpu_ndt = runGpuNDTWithWarmup(target, source, guess, resolution);

  // logResult(gpu_icp.capture, source_points, target_points);
  logResult(gpu_icp.steady, source_points, target_points);

  logResult(cpu_icp, source_points, target_points);
  
  // logResult(gpu_gicp.capture, source_points, target_points);
  logResult(gpu_gicp.steady, source_points, target_points);
  {
    logResult(cpu_gicp, source_points, target_points);
  }
  // logResult(gpu_ndt.capture, source_points, target_points);
  logResult(gpu_ndt.steady, source_points, target_points);
  {
    logResult(cpu_ndt, source_points, target_points);
  }

  printMatrix("GPU_ICP", gpu_icp.steady.transform);
  {
    printMatrix("CPU_ICP", cpu_icp.transform);
  }
  printMatrix("GPU_GICP", gpu_gicp.steady.transform);
  {
    printMatrix("CPU_GICP", cpu_gicp.transform);
  }
  printMatrix("GPU_NDT", gpu_ndt.steady.transform);
  {
    printMatrix("CPU_NDT", cpu_ndt.transform);
  }

  saveAligned(source, gpu_icp.steady.transform, out_dir, "gpu_icp");
  saveAligned(source, gpu_gicp.steady.transform, out_dir, "gpu_gicp");
  saveAligned(source, gpu_ndt.steady.transform, out_dir, "gpu_ndt");

  if (argc < 3) {
    Eigen::Vector3f shift(0.5f, -0.2f, 0.1f);
    if (!checkTransform(gpu_icp.steady.transform, -shift, 0.2f)) {
      std::cerr << "GPU ICP failed\n";
    }
    if (!checkTransform(gpu_gicp.steady.transform, -shift, 0.2f)) {
      std::cerr << "GPU GICP failed\n";
    }
    if (!checkTransform(gpu_ndt.steady.transform, -shift, 0.4f)) {
      std::cerr << "GPU NDT failed\n";
    }
  }

  std::cout << "Test completed.\n";
  return 0;
}
