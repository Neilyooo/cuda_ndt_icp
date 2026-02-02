#include <iostream>
#include <Eigen/Core>
#include "cuda_icp_ndt/icp_cuda.h"

using cuda_icp_ndt::PointsSoAHost;
using cuda_icp_ndt::CudaICP;

int main() {
  PointsSoAHost target;
  PointsSoAHost source;
  const int n = 1000;
  target.resize(n);
  source.resize(n);

  for (int i = 0; i < n; ++i) {
    float x = static_cast<float>(i % 10);
    float y = static_cast<float>((i / 10) % 10);
    float z = static_cast<float>(i / 100);
    target.x[i] = x;
    target.y[i] = y;
    target.z[i] = z;

    source.x[i] = x + 0.5f;
    source.y[i] = y - 0.2f;
    source.z[i] = z + 0.1f;
  }

  CudaICP icp;
  icp.setMaximumIterations(10);
  icp.setTransformationEpsilon(1e-4f);
  icp.setInputTarget(target, 1.0f);
  icp.setInputSource(source);

  Eigen::Matrix4f guess = Eigen::Matrix4f::Identity();
  icp.align(guess);

  std::cout << "ICP converged: " << icp.hasConverged() << "\n";
  std::cout << "Iterations: " << icp.getFinalNumIteration() << "\n";
  std::cout << "Fitness: " << icp.getFitnessScore() << "\n";
  std::cout << "T:\n" << icp.getFinalTransformation() << "\n";
  return 0;
}
