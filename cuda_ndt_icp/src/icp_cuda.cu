#include "cuda_icp_ndt/icp_cuda.h"

#include <algorithm>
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

__device__ __forceinline__ void matMul4x4(const float* A, const float* B, float* C) {
  for (int c = 0; c < 4; ++c) {
    for (int r = 0; r < 4; ++r) {
      float sum = 0.0f;
      for (int k = 0; k < 4; ++k) {
        sum += A[r + k * 4] * B[k + c * 4];
      }
      C[r + c * 4] = sum;
    }
  }
}

__device__ __forceinline__ void se3Exp(const float* xi, float* T) {
  const float vx = xi[0];
  const float vy = xi[1];
  const float vz = xi[2];
  const float wx = xi[3];
  const float wy = xi[4];
  const float wz = xi[5];

  const float theta = sqrtf(wx * wx + wy * wy + wz * wz);
  float R[9];
  float V[9];

  if (theta > 1e-6f) {
    const float inv_theta = 1.0f / theta;
    const float ax = wx * inv_theta;
    const float ay = wy * inv_theta;
    const float az = wz * inv_theta;
    const float s = sinf(theta);
    const float c = cosf(theta);
    const float one_c = 1.0f - c;

    R[0] = c + ax * ax * one_c;
    R[3] = ax * ay * one_c - az * s;
    R[6] = ax * az * one_c + ay * s;
    R[1] = ay * ax * one_c + az * s;
    R[4] = c + ay * ay * one_c;
    R[7] = ay * az * one_c - ax * s;
    R[2] = az * ax * one_c - ay * s;
    R[5] = az * ay * one_c + ax * s;
    R[8] = c + az * az * one_c;

    const float a = one_c * inv_theta;
    const float b = (theta - s) * inv_theta;

    V[0] = 1.0f + b * (ay * ay + az * az);
    V[3] = -b * ax * ay - a * az;
    V[6] = -b * ax * az + a * ay;
    V[1] = -b * ay * ax + a * az;
    V[4] = 1.0f + b * (ax * ax + az * az);
    V[7] = -b * ay * az - a * ax;
    V[2] = -b * az * ax - a * ay;
    V[5] = -b * az * ay + a * ax;
    V[8] = 1.0f + b * (ax * ax + ay * ay);
  } else {
    R[0] = 1.0f; R[3] = -wz;  R[6] = wy;
    R[1] = wz;  R[4] = 1.0f; R[7] = -wx;
    R[2] = -wy; R[5] = wx;  R[8] = 1.0f;
    V[0] = 1.0f; V[3] = -0.5f * wz; V[6] = 0.5f * wy;
    V[1] = 0.5f * wz; V[4] = 1.0f; V[7] = -0.5f * wx;
    V[2] = -0.5f * wy; V[5] = 0.5f * wx; V[8] = 1.0f;
  }

  const float tx = V[0] * vx + V[3] * vy + V[6] * vz;
  const float ty = V[1] * vx + V[4] * vy + V[7] * vz;
  const float tz = V[2] * vx + V[5] * vy + V[8] * vz;

  T[0] = R[0]; T[4] = R[3]; T[8]  = R[6]; T[12] = tx;
  T[1] = R[1]; T[5] = R[4]; T[9]  = R[7]; T[13] = ty;
  T[2] = R[2]; T[6] = R[5]; T[10] = R[8]; T[14] = tz;
  T[3] = 0.0f; T[7] = 0.0f; T[11] = 0.0f; T[15] = 1.0f;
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
    const float* transform,
    const int* status,
    double* A_upper, double* b_vec, int* inliers, double* total_error) {

  if (status && *status != 0) {
    return;
  }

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
    const float r00 = transform[0];
    const float r10 = transform[1];
    const float r20 = transform[2];
    const float r01 = transform[4];
    const float r11 = transform[5];
    const float r21 = transform[6];
    const float r02 = transform[8];
    const float r12 = transform[9];
    const float r22 = transform[10];
    const float tx = transform[12];
    const float ty = transform[13];
    const float tz = transform[14];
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

__global__ void icp_voxel_likelihood_kernel(
    const PointsSoADevice src,
    const VoxelGridStatsDevice stats,
    const int min_points_per_voxel,
    const float max_corr_distance2,
    const int search_radius,
    const float* transform,
    const int* status,
    double* A_upper, double* b_vec, int* inliers, double* total_error) {

  if (status && *status != 0) {
    return;
  }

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
    const float r00 = transform[0];
    const float r10 = transform[1];
    const float r20 = transform[2];
    const float r01 = transform[4];
    const float r11 = transform[5];
    const float r21 = transform[6];
    const float r02 = transform[8];
    const float r12 = transform[9];
    const float r22 = transform[10];
    const float tx = transform[12];
    const float ty = transform[13];
    const float tz = transform[14];
    const float sx = src.x[idx];
    const float sy = src.y[idx];
    const float sz = src.z[idx];

    const float px = r00 * sx + r01 * sy + r02 * sz + tx;
    const float py = r10 * sx + r11 * sy + r12 * sz + ty;
    const float pz = r20 * sx + r21 * sy + r22 * sz + tz;

    float3 p{px, py, pz};
    int3 vc;
    if (voxelCoord(p, stats.voxel_size, stats.min_bound, stats.dims, &vc)) {
      float best_dist = 1e30f;
      int best_voxel = -1;

      for (int dz = -search_radius; dz <= search_radius; ++dz) {
        for (int dy = -search_radius; dy <= search_radius; ++dy) {
          for (int dx = -search_radius; dx <= search_radius; ++dx) {
            const int nx = vc.x + dx;
            const int ny = vc.y + dy;
            const int nz = vc.z + dz;
            if (nx < 0 || ny < 0 || nz < 0 || nx >= stats.dims.x || ny >= stats.dims.y || nz >= stats.dims.z) {
              continue;
            }
            const int voxel_id = flattenIndex(nx, ny, nz, stats.dims);
            if (stats.count[voxel_id] < min_points_per_voxel) {
              continue;
            }
            const float mx = stats.mean_x[voxel_id];
            const float my = stats.mean_y[voxel_id];
            const float mz = stats.mean_z[voxel_id];
            const float dxp = px - mx;
            const float dyp = py - my;
            const float dzp = pz - mz;
            const float dist = dxp * dxp + dyp * dyp + dzp * dzp;
            if (dist < best_dist) {
              best_dist = dist;
              best_voxel = voxel_id;
            }
          }
        }
      }

      if (best_voxel >= 0 && best_dist <= max_corr_distance2) {
        const float mx = stats.mean_x[best_voxel];
        const float my = stats.mean_y[best_voxel];
        const float mz = stats.mean_z[best_voxel];
        const float rx = px - mx;
        const float ry = py - my;
        const float rz = pz - mz;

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
            float sum = j[0][row] * j[0][col] + j[1][row] * j[1][col] + j[2][row] * j[2][col];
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

__global__ void icp_solve_update_kernel(const double* A_upper,
                                       const double* b_vec,
                                       const int* inliers,
                                       float* transform,
                                       float* step_norm) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  if (*inliers <= 0) {
    *step_norm = 0.0f;
    return;
  }

  double A[6][7];
  int k = 0;
  for (int row = 0; row < 6; ++row) {
    for (int col = row; col < 6; ++col) {
      const double v = A_upper[k++];
      A[row][col] = v;
      A[col][row] = v;
    }
  }
  for (int i = 0; i < 6; ++i) {
    A[i][6] = -b_vec[i];
  }

  for (int col = 0; col < 6; ++col) {
    int pivot = col;
    double max_val = fabs(A[col][col]);
    for (int row = col + 1; row < 6; ++row) {
      const double v = fabs(A[row][col]);
      if (v > max_val) {
        max_val = v;
        pivot = row;
      }
    }
    if (max_val < 1e-12) {
      *step_norm = 0.0f;
      return;
    }
    if (pivot != col) {
      for (int j = col; j < 7; ++j) {
        double tmp = A[col][j];
        A[col][j] = A[pivot][j];
        A[pivot][j] = tmp;
      }
    }
    const double inv = 1.0 / A[col][col];
    for (int j = col; j < 7; ++j) {
      A[col][j] *= inv;
    }
    for (int row = 0; row < 6; ++row) {
      if (row == col) continue;
      const double factor = A[row][col];
      for (int j = col; j < 7; ++j) {
        A[row][j] -= factor * A[col][j];
      }
    }
  }

  float dx[6];
  float norm2 = 0.0f;
  for (int i = 0; i < 6; ++i) {
    dx[i] = static_cast<float>(A[i][6]);
    norm2 += dx[i] * dx[i];
  }
  *step_norm = sqrtf(norm2);

  float delta[16];
  se3Exp(dx, delta);
  float updated[16];
  matMul4x4(delta, transform, updated);
  for (int i = 0; i < 16; ++i) {
    transform[i] = updated[i];
  }
}

__global__ void icp_solve_update_graph_kernel(const double* A_upper,
                                             const double* b_vec,
                                             const int* inliers,
                                             const double* total_error,
                                             int* status,
                                             int iter_index,
                                             float epsilon,
                                             float* transform,
                                             float* step_norm,
                                             int* final_inliers,
                                             double* final_error,
                                             int* final_iter) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  if (*status != 0) {
    return;
  }
  if (*inliers <= 0) {
    if (atomicCAS(status, 0, 2) == 0) {
      *final_iter = iter_index + 1;
      *final_inliers = 0;
      *final_error = 0.0;
    }
    *step_norm = 0.0f;
    return;
  }

  double A[6][7];
  int k = 0;
  for (int row = 0; row < 6; ++row) {
    for (int col = row; col < 6; ++col) {
      const double v = A_upper[k++];
      A[row][col] = v;
      A[col][row] = v;
    }
  }
  for (int i = 0; i < 6; ++i) {
    A[i][6] = -b_vec[i];
  }

  for (int col = 0; col < 6; ++col) {
    int pivot = col;
    double max_val = fabs(A[col][col]);
    for (int row = col + 1; row < 6; ++row) {
      const double v = fabs(A[row][col]);
      if (v > max_val) {
        max_val = v;
        pivot = row;
      }
    }
    if (max_val < 1e-12) {
      if (atomicCAS(status, 0, 2) == 0) {
        *final_iter = iter_index + 1;
        *final_inliers = *inliers;
        *final_error = *total_error;
      }
      *step_norm = 0.0f;
      return;
    }
    if (pivot != col) {
      for (int j = col; j < 7; ++j) {
        double tmp = A[col][j];
        A[col][j] = A[pivot][j];
        A[pivot][j] = tmp;
      }
    }
    const double inv = 1.0 / A[col][col];
    for (int j = col; j < 7; ++j) {
      A[col][j] *= inv;
    }
    for (int row = 0; row < 6; ++row) {
      if (row == col) continue;
      const double factor = A[row][col];
      for (int j = col; j < 7; ++j) {
        A[row][j] -= factor * A[col][j];
      }
    }
  }

  float dx[6];
  float norm2 = 0.0f;
  for (int i = 0; i < 6; ++i) {
    dx[i] = static_cast<float>(A[i][6]);
    norm2 += dx[i] * dx[i];
  }
  *step_norm = sqrtf(norm2);

  float delta[16];
  se3Exp(dx, delta);
  float updated[16];
  matMul4x4(delta, transform, updated);
  for (int i = 0; i < 16; ++i) {
    transform[i] = updated[i];
  }

  if (norm2 < epsilon * epsilon) {
    if (atomicCAS(status, 0, 1) == 0) {
      *final_iter = iter_index + 1;
      *final_inliers = *inliers;
      *final_error = *total_error;
    }
  }
}

}  // namespace

CudaICP::CudaICP(cudaStream_t stream) : RegistrationBase(stream) {
  if (!stream_) {
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
    own_stream_ = true;
  }
  CUDA_CHECK(cudaMalloc(&d_A_, sizeof(double) * 21));
  CUDA_CHECK(cudaMalloc(&d_b_, sizeof(double) * 6));
  CUDA_CHECK(cudaMalloc(&d_inliers_, sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d_error_, sizeof(double)));
  CUDA_CHECK(cudaMalloc(&d_transform_, sizeof(float) * 16));
  CUDA_CHECK(cudaMalloc(&d_step_norm_, sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_status_, sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d_final_iter_, sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d_final_inliers_, sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d_final_error_, sizeof(double)));
}

CudaICP::~CudaICP() {
  d_target_.free();
  d_source_.free();
  grid_dev_.free();
  stats_dev_.free();
  if (d_A_) CUDA_CHECK(cudaFree(d_A_));
  if (d_b_) CUDA_CHECK(cudaFree(d_b_));
  if (d_inliers_) CUDA_CHECK(cudaFree(d_inliers_));
  if (d_error_) CUDA_CHECK(cudaFree(d_error_));
  if (d_transform_) CUDA_CHECK(cudaFree(d_transform_));
  if (d_step_norm_) CUDA_CHECK(cudaFree(d_step_norm_));
  if (d_status_) CUDA_CHECK(cudaFree(d_status_));
  if (d_final_iter_) CUDA_CHECK(cudaFree(d_final_iter_));
  if (d_final_inliers_) CUDA_CHECK(cudaFree(d_final_inliers_));
  if (d_final_error_) CUDA_CHECK(cudaFree(d_final_error_));
  if (graph_exec_coarse_) CUDA_CHECK(cudaGraphExecDestroy(graph_exec_coarse_));
  if (graph_coarse_) CUDA_CHECK(cudaGraphDestroy(graph_coarse_));
  if (graph_exec_) CUDA_CHECK(cudaGraphExecDestroy(graph_exec_));
  if (graph_) CUDA_CHECK(cudaGraphDestroy(graph_));
  if (own_stream_ && stream_) {
    CUDA_CHECK(cudaStreamDestroy(stream_));
  }
}

void CudaICP::setInputTarget(const PointsSoAHost& target, float voxel_size) {
  voxel_size_ = voxel_size;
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
  if (use_voxel_likelihood_) {
    stats_ready_ = buildVoxelGridStatsGPU(
        d_target_, voxel_size, min_points_per_voxel_, 1e-3f, max_corr_distance_, kMaxVoxelsLimit, &stats_dev_,
        &stats_meta_, stream_);
    if (!stats_ready_) {
      std::fprintf(stderr, "[CudaICP] target voxel stats failed.\n");
      return;
    }
    stats_rebuild_ = false;
  }
  graph_dirty_ = true;
}

void CudaICP::setMaxCorrespondenceDistance(float distance) {
  max_corr_distance_ = distance;
  max_corr_distance2_ = distance > 0.0f ? distance * distance : -1.0f;
  max_corr_set_ = true;
  graph_dirty_ = true;
}

void CudaICP::setUseVoxelLikelihood(bool enable) {
  use_voxel_likelihood_ = enable;
  stats_rebuild_ = enable;
  graph_dirty_ = true;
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
  graph_dirty_ = true;
}

void CudaICP::align(const Eigen::Matrix4f& guess) {
  if (d_target_.n == 0 || d_source_.n == 0 || !grid_ready_) {
    converged_ = false;
    final_num_iterations_ = 0;
    final_transform_ = guess;
    fitness_score_ = 0.0f;
    return;
  }
  if (use_voxel_likelihood_ && (stats_rebuild_ || !stats_ready_)) {
    stats_ready_ = buildVoxelGridStatsGPU(
        d_target_, voxel_size_, min_points_per_voxel_, 1e-3f, max_corr_distance_, kMaxVoxelsLimit, &stats_dev_,
        &stats_meta_, stream_);
    if (!stats_ready_) {
      std::fprintf(stderr, "[CudaICP] target voxel stats failed.\n");
      converged_ = false;
      final_num_iterations_ = 0;
      final_transform_ = guess;
      fitness_score_ = 0.0f;
      return;
    }
    stats_rebuild_ = false;
  }
  std::memcpy(final_transform_.data(), guess.data(), sizeof(float) * 16);
  CUDA_CHECK(cudaMemcpyAsync(d_transform_, guess.data(), sizeof(float) * 16, cudaMemcpyHostToDevice, stream_));
  converged_ = false;
  final_num_iterations_ = 0;

  if (use_cuda_graph_) {
    if (use_multi_pass_graph_ != last_multi_pass_) {
      graph_dirty_ = true;
      last_multi_pass_ = use_multi_pass_graph_;
    }

    const int coarse_iters = std::max(1, max_iterations_ / 2);
    const int coarse_search_radius = std::max(1, search_radius_ * 2);
    const float coarse_max_corr_distance2 =
        max_corr_distance2_ > 0.0f ? (max_corr_distance2_ * 4.0f) : max_corr_distance2_;
    const float coarse_epsilon = transformation_epsilon_ * 4.0f;

    if (graph_dirty_ || graph_iterations_ != max_iterations_ || !graph_exec_ ||
        (use_multi_pass_graph_ && (graph_iterations_coarse_ != coarse_iters || !graph_exec_coarse_))) {
      if (graph_exec_) {
        CUDA_CHECK(cudaGraphExecDestroy(graph_exec_));
        graph_exec_ = nullptr;
      }
      if (graph_) {
        CUDA_CHECK(cudaGraphDestroy(graph_));
        graph_ = nullptr;
      }
      if (graph_exec_coarse_) {
        CUDA_CHECK(cudaGraphExecDestroy(graph_exec_coarse_));
        graph_exec_coarse_ = nullptr;
      }
      if (graph_coarse_) {
        CUDA_CHECK(cudaGraphDestroy(graph_coarse_));
        graph_coarse_ = nullptr;
      }
      CUDA_CHECK(cudaStreamSynchronize(stream_));

      if (use_multi_pass_graph_) {
        CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeGlobal));
        for (int iter = 0; iter < coarse_iters; ++iter) {
          CUDA_CHECK(cudaMemsetAsync(d_A_, 0, sizeof(double) * 21, stream_));
          CUDA_CHECK(cudaMemsetAsync(d_b_, 0, sizeof(double) * 6, stream_));
          CUDA_CHECK(cudaMemsetAsync(d_inliers_, 0, sizeof(int), stream_));
          CUDA_CHECK(cudaMemsetAsync(d_error_, 0, sizeof(double), stream_));

          const int threads = 256;
          const int blocks = (d_source_.n + threads - 1) / threads;
          if (use_voxel_likelihood_) {
            icp_voxel_likelihood_kernel<<<blocks, threads, 0, stream_>>>(
                d_source_, stats_dev_, min_points_per_voxel_, coarse_max_corr_distance2, coarse_search_radius,
                d_transform_, d_status_, d_A_, d_b_, d_inliers_, d_error_);
          } else {
            icp_normal_equations_kernel<<<blocks, threads, 0, stream_>>>(
                d_source_, d_target_, grid_dev_, coarse_max_corr_distance2, coarse_search_radius, d_transform_,
                d_status_, d_A_, d_b_, d_inliers_, d_error_);
          }
          icp_solve_update_graph_kernel<<<1, 1, 0, stream_>>>(
              d_A_, d_b_, d_inliers_, d_error_, d_status_, iter, coarse_epsilon, d_transform_, d_step_norm_,
              d_final_inliers_, d_final_error_, d_final_iter_);
        }
        CUDA_CHECK(cudaStreamEndCapture(stream_, &graph_coarse_));
        CUDA_CHECK(cudaGraphInstantiate(&graph_exec_coarse_, graph_coarse_, nullptr, nullptr, 0));
        graph_iterations_coarse_ = coarse_iters;
      }

      CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeGlobal));
      for (int iter = 0; iter < max_iterations_; ++iter) {
        CUDA_CHECK(cudaMemsetAsync(d_A_, 0, sizeof(double) * 21, stream_));
        CUDA_CHECK(cudaMemsetAsync(d_b_, 0, sizeof(double) * 6, stream_));
        CUDA_CHECK(cudaMemsetAsync(d_inliers_, 0, sizeof(int), stream_));
        CUDA_CHECK(cudaMemsetAsync(d_error_, 0, sizeof(double), stream_));

        const int threads = 256;
        const int blocks = (d_source_.n + threads - 1) / threads;
        if (use_voxel_likelihood_) {
          icp_voxel_likelihood_kernel<<<blocks, threads, 0, stream_>>>(
              d_source_, stats_dev_, min_points_per_voxel_, max_corr_distance2_, search_radius_, d_transform_,
              d_status_, d_A_, d_b_, d_inliers_, d_error_);
        } else {
          icp_normal_equations_kernel<<<blocks, threads, 0, stream_>>>(
              d_source_, d_target_, grid_dev_, max_corr_distance2_, search_radius_, d_transform_, d_status_,
              d_A_, d_b_, d_inliers_, d_error_);
        }
        icp_solve_update_graph_kernel<<<1, 1, 0, stream_>>>(
            d_A_, d_b_, d_inliers_, d_error_, d_status_, iter, transformation_epsilon_, d_transform_, d_step_norm_,
            d_final_inliers_, d_final_error_, d_final_iter_);
      }
      CUDA_CHECK(cudaStreamEndCapture(stream_, &graph_));
      CUDA_CHECK(cudaGraphInstantiate(&graph_exec_, graph_, nullptr, nullptr, 0));
      graph_iterations_ = max_iterations_;
      graph_dirty_ = false;
    }

    if (use_multi_pass_graph_) {
      CUDA_CHECK(cudaMemsetAsync(d_status_, 0, sizeof(int), stream_));
      CUDA_CHECK(cudaMemsetAsync(d_final_iter_, 0, sizeof(int), stream_));
      CUDA_CHECK(cudaMemsetAsync(d_final_inliers_, 0, sizeof(int), stream_));
      CUDA_CHECK(cudaMemsetAsync(d_final_error_, 0, sizeof(double), stream_));
      CUDA_CHECK(cudaGraphLaunch(graph_exec_coarse_, stream_));
      CUDA_CHECK(cudaStreamSynchronize(stream_));
    }

    CUDA_CHECK(cudaMemsetAsync(d_status_, 0, sizeof(int), stream_));
    CUDA_CHECK(cudaMemsetAsync(d_final_iter_, 0, sizeof(int), stream_));
    CUDA_CHECK(cudaMemsetAsync(d_final_inliers_, 0, sizeof(int), stream_));
    CUDA_CHECK(cudaMemsetAsync(d_final_error_, 0, sizeof(double), stream_));

    CUDA_CHECK(cudaGraphLaunch(graph_exec_, stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));

    int h_status = 0;
    int h_final_iter = 0;
    int h_final_inliers = 0;
    double h_final_error = 0.0;
    int h_inliers = 0;
    double h_error = 0.0;

    CUDA_CHECK(cudaMemcpyAsync(&h_status, d_status_, sizeof(int), cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaMemcpyAsync(&h_final_iter, d_final_iter_, sizeof(int), cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaMemcpyAsync(&h_final_inliers, d_final_inliers_, sizeof(int), cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaMemcpyAsync(&h_final_error, d_final_error_, sizeof(double), cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaMemcpyAsync(&h_inliers, d_inliers_, sizeof(int), cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaMemcpyAsync(&h_error, d_error_, sizeof(double), cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaMemcpyAsync(final_transform_.data(), d_transform_, sizeof(float) * 16,
                               cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));

    if (h_status == 1) {
      converged_ = true;
      final_num_iterations_ = h_final_iter;
      fitness_score_ = h_final_inliers > 0
                           ? static_cast<float>(h_final_error / static_cast<double>(h_final_inliers))
                           : 0.0f;
    } else if (h_status == 2) {
      converged_ = false;
      final_num_iterations_ = h_final_iter;
      fitness_score_ = 0.0f;
    } else {
      converged_ = false;
      final_num_iterations_ = max_iterations_;
      fitness_score_ = h_inliers > 0 ? static_cast<float>(h_error / static_cast<double>(h_inliers)) : 0.0f;
    }
    return;
  }

  for (int iter = 0; iter < max_iterations_; ++iter) {
    CUDA_CHECK(cudaMemsetAsync(d_A_, 0, sizeof(double) * 21, stream_));
    CUDA_CHECK(cudaMemsetAsync(d_b_, 0, sizeof(double) * 6, stream_));
    CUDA_CHECK(cudaMemsetAsync(d_inliers_, 0, sizeof(int), stream_));
    CUDA_CHECK(cudaMemsetAsync(d_error_, 0, sizeof(double), stream_));

    const int threads = 256;
    const int blocks = (d_source_.n + threads - 1) / threads;
    if (use_voxel_likelihood_) {
      icp_voxel_likelihood_kernel<<<blocks, threads, 0, stream_>>>(
          d_source_, stats_dev_, min_points_per_voxel_, max_corr_distance2_, search_radius_, d_transform_,
          nullptr, d_A_, d_b_, d_inliers_, d_error_);
    } else {
      icp_normal_equations_kernel<<<blocks, threads, 0, stream_>>>(
          d_source_, d_target_, grid_dev_, max_corr_distance2_, search_radius_, d_transform_, nullptr,
          d_A_, d_b_, d_inliers_, d_error_);
    }
    CUDA_CHECK(cudaGetLastError());

    int h_inliers = 0;
    double h_error = 0.0;
    float h_step = 0.0f;

    icp_solve_update_kernel<<<1, 1, 0, stream_>>>(d_A_, d_b_, d_inliers_, d_transform_, d_step_norm_);
    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaMemcpyAsync(&h_inliers, d_inliers_, sizeof(int), cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaMemcpyAsync(&h_error, d_error_, sizeof(double), cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaMemcpyAsync(&h_step, d_step_norm_, sizeof(float), cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));

    if (h_inliers == 0) {
      break;
    }
    const float step_norm = h_step;
    fitness_score_ = static_cast<float>(h_error / static_cast<double>(h_inliers));

    final_num_iterations_ = iter + 1;
    if (step_norm < transformation_epsilon_) {
      converged_ = true;
      break;
    }
  }

  CUDA_CHECK(cudaMemcpyAsync(final_transform_.data(), d_transform_, sizeof(float) * 16,
                             cudaMemcpyDeviceToHost, stream_));
  CUDA_CHECK(cudaStreamSynchronize(stream_));
}

}  // namespace cuda_icp_ndt
