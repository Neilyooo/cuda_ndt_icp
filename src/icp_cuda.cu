#include "cuda_icp_ndt/icp_cuda.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <Eigen/Dense>
#include "cuda_icp_ndt/cuda_check.h"
#include "cuda_icp_ndt/math_utils.h"
#include "cuda_icp_ndt/cuda_atomic.h"

namespace cuda_icp_ndt {

namespace {

__device__ __forceinline__ float warpReduceSum(float v) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_down_sync(0xffffffff, v, offset);
  }
  return v;
}

__device__ __forceinline__ int warpReduceSumInt(int v) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_down_sync(0xffffffff, v, offset);
  }
  return v;
}

__device__ int flattenIndex(int ix, int iy, int iz, const int3& dims) {
  return ix + iy * dims.x + iz * dims.x * dims.y;
}

__device__ bool voxelCoord(const float3& p, float voxel_size, const float3& min_bound,
                           const int3& dims, int3* out) {
  const int ix = static_cast<int>(floorf((p.x - min_bound.x) / voxel_size));
  const int iy = static_cast<int>(floorf((p.y - min_bound.y) / voxel_size));
  const int iz = static_cast<int>(floorf((p.z - min_bound.z) / voxel_size));
  if (ix < 0 || iy < 0 || iz < 0 || ix >= dims.x || iy >= dims.y || iz >= dims.z) {
    return false;
  }
  out->x = ix;
  out->y = iy;
  out->z = iz;
  return true;
}

__global__ void icp_normal_equations_kernel(
    const PointsSoADevice src,
    const PointsSoADevice tgt,
    const VoxelGridIndexDevice grid,
    const float max_corr_distance2,
    const int search_radius,
    const float r00, const float r01, const float r02,
    const float r10, const float r11, const float r12,
    const float r20, const float r21, const float r22,
    const float tx, const float ty, const float tz,
    double* A_upper, double* b_vec, int* inliers, double* total_error) {

  __shared__ float sA[21];
  __shared__ float sB[6];
  __shared__ float sErr;
  __shared__ int sInliers;

  if (threadIdx.x < 21) {
    sA[threadIdx.x] = 0.0f;
  }
  if (threadIdx.x < 6) {
    sB[threadIdx.x] = 0.0f;
  }
  if (threadIdx.x == 0) {
    sErr = 0.0f;
    sInliers = 0;
  }
  __syncthreads();

  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const bool active = idx < src.n;
  const int lane = threadIdx.x & 31;

  float a[21] = {0.0f};
  float b[6] = {0.0f};
  float err = 0.0f;
  int inl = 0;

  if (active) {
    const float sx = src.x[idx];
    const float sy = src.y[idx];
    const float sz = src.z[idx];

    const float px = r00 * sx + r01 * sy + r02 * sz + tx;
    const float py = r10 * sx + r11 * sy + r12 * sz + ty;
    const float pz = r20 * sx + r21 * sy + r22 * sz + tz;

    float3 p{px, py, pz};
    int3 vc;
    if (voxelCoord(p, grid.voxel_size, grid.min_bound, grid.dims, &vc)) {
      float best_dist = 1e30f;
      int best_idx = -1;

      for (int dz = -search_radius; dz <= search_radius; ++dz) {
        for (int dy = -search_radius; dy <= search_radius; ++dy) {
          for (int dx = -search_radius; dx <= search_radius; ++dx) {
            const int nx = vc.x + dx;
            const int ny = vc.y + dy;
            const int nz = vc.z + dz;
            if (nx < 0 || ny < 0 || nz < 0 || nx >= grid.dims.x || ny >= grid.dims.y || nz >= grid.dims.z) {
              continue;
            }
            const int voxel_id = flattenIndex(nx, ny, nz, grid.dims);
            const int start = grid.voxel_offsets[voxel_id];
            const int end = grid.voxel_offsets[voxel_id + 1];
            for (int i = start; i < end; ++i) {
              const int tidx = grid.point_indices[i];
              const float dxp = px - tgt.x[tidx];
              const float dyp = py - tgt.y[tidx];
              const float dzp = pz - tgt.z[tidx];
              const float dist = dxp * dxp + dyp * dyp + dzp * dzp;
              if (dist < best_dist) {
                best_dist = dist;
                best_idx = tidx;
              }
            }
          }
        }
      }

      if (best_idx >= 0 && best_dist <= max_corr_distance2) {
        const float rx = px - tgt.x[best_idx];
        const float ry = py - tgt.y[best_idx];
        const float rz = pz - tgt.z[best_idx];

        const float j00 = 1.0f, j01 = 0.0f, j02 = 0.0f;
        const float j10 = 0.0f, j11 = 1.0f, j12 = 0.0f;
        const float j20 = 0.0f, j21 = 0.0f, j22 = 1.0f;
        const float j03 = 0.0f, j04 =  pz, j05 = -py;
        const float j13 = -pz, j14 = 0.0f, j15 =  px;
        const float j23 =  py, j24 = -px, j25 = 0.0f;

        const float b0 = j00 * rx + j10 * ry + j20 * rz;
        const float b1 = j01 * rx + j11 * ry + j21 * rz;
        const float b2 = j02 * rx + j12 * ry + j22 * rz;
        const float b3 = j03 * rx + j13 * ry + j23 * rz;
        const float b4 = j04 * rx + j14 * ry + j24 * rz;
        const float b5 = j05 * rx + j15 * ry + j25 * rz;

        const float j[3][6] = {
            {j00, j01, j02, j03, j04, j05},
            {j10, j11, j12, j13, j14, j15},
            {j20, j21, j22, j23, j24, j25}
        };

        int k = 0;
        for (int row = 0; row < 6; ++row) {
          for (int col = row; col < 6; ++col) {
            float sum = 0.0f;
            sum += j[0][row] * j[0][col];
            sum += j[1][row] * j[1][col];
            sum += j[2][row] * j[2][col];
            a[k++] = sum;
          }
        }

        b[0] = b0;
        b[1] = b1;
        b[2] = b2;
        b[3] = b3;
        b[4] = b4;
        b[5] = b5;
        inl = 1;
        err = rx * rx + ry * ry + rz * rz;
      }
    }
  }

  for (int i = 0; i < 21; ++i) {
    float val = warpReduceSum(a[i]);
    if (lane == 0) {
      atomicAdd(&sA[i], val);
    }
  }
  for (int i = 0; i < 6; ++i) {
    float val = warpReduceSum(b[i]);
    if (lane == 0) {
      atomicAdd(&sB[i], val);
    }
  }
  float err_val = warpReduceSum(err);
  if (lane == 0) {
    atomicAdd(&sErr, err_val);
  }
  int inl_val = warpReduceSumInt(inl);
  if (lane == 0) {
    atomicAdd(&sInliers, inl_val);
  }
  __syncthreads();

  if (threadIdx.x == 0) {
    for (int i = 0; i < 21; ++i) {
      atomicAddDouble(&A_upper[i], static_cast<double>(sA[i]));
    }
    for (int i = 0; i < 6; ++i) {
      atomicAddDouble(&b_vec[i], static_cast<double>(sB[i]));
    }
    atomicAdd(inliers, sInliers);
    atomicAddDouble(total_error, static_cast<double>(sErr));
  }
}

}  // namespace

CudaICP::CudaICP(cudaStream_t stream) : RegistrationBase(stream) {
  CUDA_CHECK(cudaMalloc(&d_A_, sizeof(double) * 21));
  CUDA_CHECK(cudaMalloc(&d_b_, sizeof(double) * 6));
  CUDA_CHECK(cudaMalloc(&d_inliers_, sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d_error_, sizeof(double)));
}

CudaICP::~CudaICP() {
  d_target_.free();
  d_source_.free();
  grid_dev_.free();
  if (d_A_) CUDA_CHECK(cudaFree(d_A_));
  if (d_b_) CUDA_CHECK(cudaFree(d_b_));
  if (d_inliers_) CUDA_CHECK(cudaFree(d_inliers_));
  if (d_error_) CUDA_CHECK(cudaFree(d_error_));
}

void CudaICP::setInputTarget(const PointsSoAHost& target, float voxel_size) {
  if (target.n != last_target_n_ ||
      target.x.data() != last_target_x_ ||
      target.y.data() != last_target_y_ ||
      target.z.data() != last_target_z_) {
    d_target_.upload(target, stream_);
    last_target_n_ = target.n;
    last_target_x_ = target.x.data();
    last_target_y_ = target.y.data();
    last_target_z_ = target.z.data();
  }
  grid_ready_ = false;
  if (!max_corr_set_) {
    max_corr_distance_ = voxel_size * 2.5f;
    max_corr_distance2_ = max_corr_distance_ * max_corr_distance_;
  }
  if (max_corr_distance_ > 0.0f && voxel_size > 0.0f) {
    search_radius_ = static_cast<int>(std::ceil(max_corr_distance_ / voxel_size));
    if (search_radius_ < 1) {
      search_radius_ = 1;
    }
  }
  grid_ready_ = buildVoxelGridIndexGPU(d_target_, voxel_size, max_corr_distance_, kMaxVoxelsLimit, &grid_dev_,
                                       &grid_meta_, stream_);
  if (!grid_ready_) {
    std::fprintf(stderr, "[CudaICP] target voxel grid too large or invalid.\n");
    return;
  }
}

void CudaICP::setMaxCorrespondenceDistance(float distance) {
  max_corr_distance_ = distance;
  max_corr_distance2_ = distance > 0.0f ? distance * distance : -1.0f;
  max_corr_set_ = true;
}

void CudaICP::setInputSource(const PointsSoAHost& source) {
  if (source.n != last_source_n_ ||
      source.x.data() != last_source_x_ ||
      source.y.data() != last_source_y_ ||
      source.z.data() != last_source_z_) {
    d_source_.upload(source, stream_);
    last_source_n_ = source.n;
    last_source_x_ = source.x.data();
    last_source_y_ = source.y.data();
    last_source_z_ = source.z.data();
  }
}

void CudaICP::align(const Eigen::Matrix4f& guess) {
  if (d_target_.n == 0 || d_source_.n == 0 || !grid_ready_) {
    converged_ = false;
    final_num_iterations_ = 0;
    final_transform_ = guess;
    fitness_score_ = 0.0f;
    return;
  }
  std::memcpy(final_transform_.data(), guess.data(), sizeof(float) * 16);
  converged_ = false;
  final_num_iterations_ = 0;

  for (int iter = 0; iter < max_iterations_; ++iter) {
    CUDA_CHECK(cudaMemsetAsync(d_A_, 0, sizeof(double) * 21, stream_));
    CUDA_CHECK(cudaMemsetAsync(d_b_, 0, sizeof(double) * 6, stream_));
    CUDA_CHECK(cudaMemsetAsync(d_inliers_, 0, sizeof(int), stream_));
    CUDA_CHECK(cudaMemsetAsync(d_error_, 0, sizeof(double), stream_));

    const Eigen::Matrix3f R = final_transform_.block<3,3>(0,0);
    const Eigen::Vector3f t = final_transform_.block<3,1>(0,3);

    const int threads = 256;
    const int blocks = (d_source_.n + threads - 1) / threads;
    icp_normal_equations_kernel<<<blocks, threads, 0, stream_>>>(
        d_source_, d_target_, grid_dev_, max_corr_distance2_, search_radius_,
        R(0,0), R(0,1), R(0,2),
        R(1,0), R(1,1), R(1,2),
        R(2,0), R(2,1), R(2,2),
        t.x(), t.y(), t.z(),
        d_A_, d_b_, d_inliers_, d_error_);
    CUDA_CHECK(cudaGetLastError());

    double h_A[21] = {0.0};
    double h_b[6] = {0.0};
    int h_inliers = 0;
    double h_error = 0.0;

    CUDA_CHECK(cudaMemcpyAsync(h_A, d_A_, sizeof(double) * 21, cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaMemcpyAsync(h_b, d_b_, sizeof(double) * 6, cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaMemcpyAsync(&h_inliers, d_inliers_, sizeof(int), cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaMemcpyAsync(&h_error, d_error_, sizeof(double), cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));

    if (h_inliers == 0) {
      break;
    }

    Eigen::Matrix<double, 6, 6> A = Eigen::Matrix<double, 6, 6>::Zero();
    Eigen::Matrix<double, 6, 1> b;
    int k = 0;
    for (int row = 0; row < 6; ++row) {
      for (int col = row; col < 6; ++col) {
        A(row, col) = h_A[k];
        A(col, row) = h_A[k];
        ++k;
      }
    }
    for (int i = 0; i < 6; ++i) {
      b(i) = h_b[i];
    }

    Eigen::Matrix<double, 6, 1> dx = A.ldlt().solve(-b);
    if (!dx.allFinite()) {
      break;
    }

    const float step_norm = static_cast<float>(dx.norm());
    final_transform_ = se3Exp(dx.cast<float>()) * final_transform_;
    fitness_score_ = static_cast<float>(h_error / static_cast<double>(h_inliers));

    final_num_iterations_ = iter + 1;
    if (step_norm < transformation_epsilon_) {
      converged_ = true;
      break;
    }
  }
}

}  // namespace cuda_icp_ndt
