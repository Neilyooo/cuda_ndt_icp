#pragma once

#include <vector>
#include <cuda_runtime.h>
#include "cuda_icp_ndt/cuda_check.h"

namespace cuda_icp_ndt {

struct PointsSoAHost {
  std::vector<float> x;
  std::vector<float> y;
  std::vector<float> z;
  int n = 0;

  void resize(int count) {
    n = count;
    x.resize(count);
    y.resize(count);
    z.resize(count);
  }
};

struct PointsSoADevice {
  float* x = nullptr;
  float* y = nullptr;
  float* z = nullptr;
  int n = 0;

  void allocate(int count);
  void free();
  void upload(const PointsSoAHost& host, cudaStream_t stream);
};

}  // namespace cuda_icp_ndt
