#pragma once

#include <cuda_runtime.h>

namespace cuda_icp_ndt {

__device__ inline double atomicAddDouble(double* addr, double val) {
#if __CUDA_ARCH__ >= 600
  return atomicAdd(addr, val);
#else
  unsigned long long int* address_as_ull = reinterpret_cast<unsigned long long int*>(addr);
  unsigned long long int old = *address_as_ull;
  unsigned long long int assumed;
  do {
    assumed = old;
    old = atomicCAS(address_as_ull, assumed,
                    __double_as_longlong(val + __longlong_as_double(assumed)));
  } while (assumed != old);
  return __longlong_as_double(old);
#endif
}

}  // namespace cuda_icp_ndt
