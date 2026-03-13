#include "cuda_icp_ndt/points_soa.h"

namespace cuda_icp_ndt {

void PointsSoADevice::allocate(int count) {
  if (count <= 0) {
    n = 0;
    return;
  }
  n = count;
  CUDA_CHECK(cudaMalloc(&x, sizeof(float) * n));
  CUDA_CHECK(cudaMalloc(&y, sizeof(float) * n));
  CUDA_CHECK(cudaMalloc(&z, sizeof(float) * n));
}

void PointsSoADevice::free() {
  if (x) CUDA_CHECK(cudaFree(x));
  if (y) CUDA_CHECK(cudaFree(y));
  if (z) CUDA_CHECK(cudaFree(z));
  x = nullptr;
  y = nullptr;
  z = nullptr;
  n = 0;
}

void PointsSoADevice::upload(const PointsSoAHost& host, cudaStream_t stream) {
  if (host.n == 0) {
    n = 0;
    return;
  }
  if (n != host.n) {
    free();
    allocate(host.n);
  }
  CUDA_CHECK(cudaMemcpyAsync(x, host.x.data(), sizeof(float) * host.n, cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(y, host.y.data(), sizeof(float) * host.n, cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(z, host.z.data(), sizeof(float) * host.n, cudaMemcpyHostToDevice, stream));
}

}  // namespace cuda_icp_ndt
