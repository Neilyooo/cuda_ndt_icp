#include "cuda_icp_ndt/gicp_cuda.h"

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

__device__ __forceinline__ double dot6(const double* a, const double* b) {
  double sum = 0.0;
  for (int i = 0; i < 6; ++i) {
    sum += a[i] * b[i];
  }
  return sum;
}

__device__ __forceinline__ void mat6Vec(const double A[6][6], const double* x, double* y) {
  for (int r = 0; r < 6; ++r) {
    double sum = 0.0;
    for (int c = 0; c < 6; ++c) {
      sum += A[r][c] * x[c];
    }
    y[r] = sum;
  }
}

__device__ __forceinline__ void mat3Vec(const double A[3][3], const double* x, double* y) {
  for (int r = 0; r < 3; ++r) {
    y[r] = A[r][0] * x[0] + A[r][1] * x[1] + A[r][2] * x[2];
  }
}

__device__ __forceinline__ void mat3Mul(const double A[3][3], const double B[3][3], double C[3][3]) {
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) {
      C[r][c] = A[r][0] * B[0][c] + A[r][1] * B[1][c] + A[r][2] * B[2][c];
    }
  }
}

__device__ __forceinline__ void mat3Transpose(const double A[3][3], double AT[3][3]) {
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) {
      AT[r][c] = A[c][r];
    }
  }
}

__device__ bool invertSymmetric3x3d(const double xx, const double xy, const double xz,
                                    const double yy, const double yz, const double zz,
                                    double* out_xx, double* out_xy, double* out_xz,
                                    double* out_yy, double* out_yz, double* out_zz) {
  const double det = xx * (yy * zz - yz * yz) - xy * (xy * zz - xz * yz) + xz * (xy * yz - xz * yy);
  if (fabs(det) < 1e-12) {
    return false;
  }
  const double inv_det = 1.0 / det;
  *out_xx = (yy * zz - yz * yz) * inv_det;
  *out_xy = (xz * yz - xy * zz) * inv_det;
  *out_xz = (xy * yz - xz * yy) * inv_det;
  *out_yy = (xx * zz - xz * xz) * inv_det;
  *out_yz = (xz * xy - xx * yz) * inv_det;
  *out_zz = (xx * yy - xy * xy) * inv_det;
  return true;
}

__device__ void jacobiEigen3x3(const double A_in[3][3], double eigvals[3], double eigvecs[3][3]) {
  double A[3][3];
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) {
      A[r][c] = A_in[r][c];
      eigvecs[r][c] = (r == c) ? 1.0 : 0.0;
    }
  }

  for (int iter = 0; iter < 16; ++iter) {
    int p = 0, q = 1;
    double max_off = fabs(A[0][1]);
    double a02 = fabs(A[0][2]);
    double a12 = fabs(A[1][2]);
    if (a02 > max_off) { max_off = a02; p = 0; q = 2; }
    if (a12 > max_off) { max_off = a12; p = 1; q = 2; }
    if (max_off < 1e-12) {
      break;
    }

    const double app = A[p][p];
    const double aqq = A[q][q];
    const double apq = A[p][q];
    const double tau = (aqq - app) / (2.0 * apq);
    const double t = (tau >= 0.0) ? (1.0 / (tau + sqrt(1.0 + tau * tau)))
                                  : (-1.0 / (-tau + sqrt(1.0 + tau * tau)));
    const double c = 1.0 / sqrt(1.0 + t * t);
    const double s = t * c;

    A[p][p] = app - t * apq;
    A[q][q] = aqq + t * apq;
    A[p][q] = 0.0;
    A[q][p] = 0.0;

    for (int k = 0; k < 3; ++k) {
      if (k != p && k != q) {
        const double akp = A[k][p];
        const double akq = A[k][q];
        A[k][p] = c * akp - s * akq;
        A[p][k] = A[k][p];
        A[k][q] = s * akp + c * akq;
        A[q][k] = A[k][q];
      }
    }

    for (int k = 0; k < 3; ++k) {
      const double vkp = eigvecs[k][p];
      const double vkq = eigvecs[k][q];
      eigvecs[k][p] = c * vkp - s * vkq;
      eigvecs[k][q] = s * vkp + c * vkq;
    }
  }

  eigvals[0] = A[0][0];
  eigvals[1] = A[1][1];
  eigvals[2] = A[2][2];

  int order[3] = {0, 1, 2};
  for (int i = 0; i < 3; ++i) {
    for (int j = i + 1; j < 3; ++j) {
      if (eigvals[order[j]] < eigvals[order[i]]) {
        int tmp = order[i];
        order[i] = order[j];
        order[j] = tmp;
      }
    }
  }
  double vals_sorted[3];
  double vecs_sorted[3][3];
  for (int i = 0; i < 3; ++i) {
    vals_sorted[i] = eigvals[order[i]];
    for (int r = 0; r < 3; ++r) {
      vecs_sorted[r][i] = eigvecs[r][order[i]];
    }
  }
  for (int i = 0; i < 3; ++i) {
    eigvals[i] = vals_sorted[i];
    for (int r = 0; r < 3; ++r) {
      eigvecs[r][i] = vecs_sorted[r][i];
    }
  }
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

__device__ bool invertSymmetric3x3(const float xx, const float xy, const float xz,
                                   const float yy, const float yz, const float zz,
                                   float* out_xx, float* out_xy, float* out_xz,
                                   float* out_yy, float* out_yz, float* out_zz) {
  const float det = xx * (yy * zz - yz * yz) - xy * (xy * zz - xz * yz) + xz * (xy * yz - xz * yy);
  if (fabsf(det) < 1e-9f) {
    return false;
  }
  const float inv_det = 1.0f / det;
  *out_xx = (yy * zz - yz * yz) * inv_det;
  *out_xy = (xz * yz - xy * zz) * inv_det;
  *out_xz = (xy * yz - xz * yy) * inv_det;
  *out_yy = (xx * zz - xz * xz) * inv_det;
  *out_yz = (xz * xy - xx * yz) * inv_det;
  *out_zz = (xx * yy - xy * xy) * inv_det;
  return true;
}

__global__ void gicp_normal_equations_kernel(
    const PointsSoADevice src,
    const PointsSoADevice tgt,
    const VoxelGridIndexDevice grid,
    const VoxelGridStatsDevice tgt_stats,
    const VoxelGridStatsDevice src_stats,
    const float max_corr_distance2,
    const int search_radius,
    const int min_points_per_voxel,
    const float* transform,
    const int use_point_to_plane,
    const float normal_consistency_min_dot,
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
    const bool use_sorted = (grid.sorted_x != nullptr);
    const float* tgt_x = use_sorted ? grid.sorted_x : tgt.x;
    const float* tgt_y = use_sorted ? grid.sorted_y : tgt.y;
    const float* tgt_z = use_sorted ? grid.sorted_z : tgt.z;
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
      int best_voxel = -1;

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
              const int point_index = use_sorted ? i : tidx;
              const float dxp = px - tgt_x[point_index];
              const float dyp = py - tgt_y[point_index];
              const float dzp = pz - tgt_z[point_index];
              const float dist = dxp * dxp + dyp * dyp + dzp * dzp;
              if (dist < best_dist) {
                best_dist = dist;
                best_idx = point_index;
                best_voxel = voxel_id;
              }
            }
          }
        }
      }

      if (best_idx >= 0 && best_voxel >= 0 && best_dist <= max_corr_distance2) {
        const int tgt_voxel_id = best_voxel;
        float3 src_voxel_coord;
        int3 src_vox;
        src_voxel_coord.x = sx;
        src_voxel_coord.y = sy;
        src_voxel_coord.z = sz;
        if (voxelCoord(src_voxel_coord, src_stats.voxel_size, src_stats.min_bound, src_stats.dims, &src_vox)) {
          const int src_voxel_id = flattenIndex(src_vox.x, src_vox.y, src_vox.z, src_stats.dims);

          if (tgt_stats.count[tgt_voxel_id] >= min_points_per_voxel &&
              src_stats.count[src_voxel_id] >= min_points_per_voxel) {
            if (use_point_to_plane) {
              const float nx = tgt_stats.normal_x[tgt_voxel_id];
              const float ny = tgt_stats.normal_y[tgt_voxel_id];
              const float nz = tgt_stats.normal_z[tgt_voxel_id];
              const float n2 = nx * nx + ny * ny + nz * nz;
              if (n2 > 1e-6f) {
                bool valid = true;
                if (normal_consistency_min_dot > 0.0f) {
                  const float snx = src_stats.normal_x[src_voxel_id];
                  const float sny = src_stats.normal_y[src_voxel_id];
                  const float snz = src_stats.normal_z[src_voxel_id];
                  const float dot = nx * snx + ny * sny + nz * snz;
                  if (fabsf(dot) < normal_consistency_min_dot) {
                    valid = false;
                  }
                }
                const float qx = tgt_x[best_idx];
                const float qy = tgt_y[best_idx];
                const float qz = tgt_z[best_idx];
                const float rx = px - qx;
                const float ry = py - qy;
                const float rz = pz - qz;
                const float residual = nx * rx + ny * ry + nz * rz;

                const float cxx = src_stats.cov_xx[src_voxel_id];
                const float cxy = src_stats.cov_xy[src_voxel_id];
                const float cxz = src_stats.cov_xz[src_voxel_id];
                const float cyy = src_stats.cov_yy[src_voxel_id];
                const float cyz = src_stats.cov_yz[src_voxel_id];
                const float czz = src_stats.cov_zz[src_voxel_id];

                const float txx = tgt_stats.cov_xx[tgt_voxel_id];
                const float txy = tgt_stats.cov_xy[tgt_voxel_id];
                const float txz = tgt_stats.cov_xz[tgt_voxel_id];
                const float tyy = tgt_stats.cov_yy[tgt_voxel_id];
                const float tyz = tgt_stats.cov_yz[tgt_voxel_id];
                const float tzz = tgt_stats.cov_zz[tgt_voxel_id];

                const float r00f = r00, r01f = r01, r02f = r02;
                const float r10f = r10, r11f = r11, r12f = r12;
                const float r20f = r20, r21f = r21, r22f = r22;

                const float rc00 = r00f * cxx + r01f * cxy + r02f * cxz;
                const float rc01 = r00f * cxy + r01f * cyy + r02f * cyz;
                const float rc02 = r00f * cxz + r01f * cyz + r02f * czz;

                const float rc10 = r10f * cxx + r11f * cxy + r12f * cxz;
                const float rc11 = r10f * cxy + r11f * cyy + r12f * cyz;
                const float rc12 = r10f * cxz + r11f * cyz + r12f * czz;

                const float rc20 = r20f * cxx + r21f * cxy + r22f * cxz;
                const float rc21 = r20f * cxy + r21f * cyy + r22f * cyz;
                const float rc22 = r20f * cxz + r21f * cyz + r22f * czz;

                const float sxx = rc00 * r00f + rc01 * r01f + rc02 * r02f + txx;
                const float sxy = rc00 * r10f + rc01 * r11f + rc02 * r12f + txy;
                const float sxz = rc00 * r20f + rc01 * r21f + rc02 * r22f + txz;
                const float syy = rc10 * r10f + rc11 * r11f + rc12 * r12f + tyy;
                const float syz = rc10 * r20f + rc11 * r21f + rc12 * r22f + tyz;
                const float szz = rc20 * r20f + rc21 * r21f + rc22 * r22f + tzz;

                float inv_xx, inv_xy, inv_xz, inv_yy, inv_yz, inv_zz;
                if (!invertSymmetric3x3(sxx, sxy, sxz, syy, syz, szz,
                                        &inv_xx, &inv_xy, &inv_xz, &inv_yy, &inv_yz, &inv_zz)) {
                  valid = false;
                }
                const float w0 = inv_xx * nx + inv_xy * ny + inv_xz * nz;
                const float w1 = inv_xy * nx + inv_yy * ny + inv_yz * nz;
                const float w2 = inv_xz * nx + inv_yz * ny + inv_zz * nz;
                const float weight = nx * w0 + ny * w1 + nz * w2;
                if (!(weight > 0.0f) || !isfinite(weight)) {
                  valid = false;
                }

                if (valid) {
                  const float j0 = -ny * pz + nz * py;
                  const float j1 = nx * pz - nz * px;
                  const float j2 = -nx * py + ny * px;
                  const float j3 = nx;
                  const float j4 = ny;
                  const float j5 = nz;
                  const float j[6] = {j0, j1, j2, j3, j4, j5};

                  int k = 0;
                  for (int row = 0; row < 6; ++row) {
                    for (int col = row; col < 6; ++col) {
                      a[k++] = weight * j[row] * j[col];
                    }
                  }
                  b[0] = weight * j0 * residual;
                  b[1] = weight * j1 * residual;
                  b[2] = weight * j2 * residual;
                  b[3] = weight * j3 * residual;
                  b[4] = weight * j4 * residual;
                  b[5] = weight * j5 * residual;
                  inl = 1;
                  err = residual * residual;
                }
              }
            } else {
              const float cxx = src_stats.cov_xx[src_voxel_id];
              const float cxy = src_stats.cov_xy[src_voxel_id];
              const float cxz = src_stats.cov_xz[src_voxel_id];
              const float cyy = src_stats.cov_yy[src_voxel_id];
              const float cyz = src_stats.cov_yz[src_voxel_id];
              const float czz = src_stats.cov_zz[src_voxel_id];

              const float txx = tgt_stats.cov_xx[tgt_voxel_id];
              const float txy = tgt_stats.cov_xy[tgt_voxel_id];
              const float txz = tgt_stats.cov_xz[tgt_voxel_id];
              const float tyy = tgt_stats.cov_yy[tgt_voxel_id];
              const float tyz = tgt_stats.cov_yz[tgt_voxel_id];
              const float tzz = tgt_stats.cov_zz[tgt_voxel_id];

              const float r00f = r00, r01f = r01, r02f = r02;
              const float r10f = r10, r11f = r11, r12f = r12;
              const float r20f = r20, r21f = r21, r22f = r22;

              const float rc00 = r00f * cxx + r01f * cxy + r02f * cxz;
              const float rc01 = r00f * cxy + r01f * cyy + r02f * cyz;
              const float rc02 = r00f * cxz + r01f * cyz + r02f * czz;

              const float rc10 = r10f * cxx + r11f * cxy + r12f * cxz;
              const float rc11 = r10f * cxy + r11f * cyy + r12f * cyz;
              const float rc12 = r10f * cxz + r11f * cyz + r12f * czz;

              const float rc20 = r20f * cxx + r21f * cxy + r22f * cxz;
              const float rc21 = r20f * cxy + r21f * cyy + r22f * cyz;
              const float rc22 = r20f * cxz + r21f * cyz + r22f * czz;

              const float sxx = rc00 * r00f + rc01 * r01f + rc02 * r02f + txx;
              const float sxy = rc00 * r10f + rc01 * r11f + rc02 * r12f + txy;
              const float sxz = rc00 * r20f + rc01 * r21f + rc02 * r22f + txz;
              const float syy = rc10 * r10f + rc11 * r11f + rc12 * r12f + tyy;
              const float syz = rc10 * r20f + rc11 * r21f + rc12 * r22f + tyz;
              const float szz = rc20 * r20f + rc21 * r21f + rc22 * r22f + tzz;

              float inv_xx, inv_xy, inv_xz, inv_yy, inv_yz, inv_zz;
              if (invertSymmetric3x3(sxx, sxy, sxz, syy, syz, szz,
                                     &inv_xx, &inv_xy, &inv_xz, &inv_yy, &inv_yz, &inv_zz)) {
                const float rx = px - tgt_x[best_idx];
                const float ry = py - tgt_y[best_idx];
                const float rz = pz - tgt_z[best_idx];

                const float j00 = 1.0f, j01 = 0.0f, j02 = 0.0f;
                const float j10 = 0.0f, j11 = 1.0f, j12 = 0.0f;
                const float j20 = 0.0f, j21 = 0.0f, j22 = 1.0f;
                const float j03 = 0.0f, j04 =  pz, j05 = -py;
                const float j13 = -pz, j14 = 0.0f, j15 =  px;
                const float j23 =  py, j24 = -px, j25 = 0.0f;

                const float wr0 = inv_xx * rx + inv_xy * ry + inv_xz * rz;
                const float wr1 = inv_xy * rx + inv_yy * ry + inv_yz * rz;
                const float wr2 = inv_xz * rx + inv_yz * ry + inv_zz * rz;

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
                    float sum = j[0][row] * jw0 + j[1][row] * jw1 + j[2][row] * jw2;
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
        }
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

__global__ void gicp_vgicp_likelihood_kernel(
    const PointsSoADevice src,
    const VoxelGridStatsDevice tgt_stats,
    const VoxelGridStatsDevice src_stats,
    const float max_corr_distance2,
    const int search_radius,
    const int min_points_per_voxel,
    const float* transform,
    const int use_point_to_plane,
    const float normal_consistency_min_dot,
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
    if (voxelCoord(p, tgt_stats.voxel_size, tgt_stats.min_bound, tgt_stats.dims, &vc)) {
      int best_voxel = -1;
      float best_maha = 1e30f;

      for (int dz = -search_radius; dz <= search_radius; ++dz) {
        for (int dy = -search_radius; dy <= search_radius; ++dy) {
          for (int dx = -search_radius; dx <= search_radius; ++dx) {
            const int nx = vc.x + dx;
            const int ny = vc.y + dy;
            const int nz = vc.z + dz;
            if (nx < 0 || ny < 0 || nz < 0 || nx >= tgt_stats.dims.x || ny >= tgt_stats.dims.y ||
                nz >= tgt_stats.dims.z) {
              continue;
            }
            const int voxel_id = flattenIndex(nx, ny, nz, tgt_stats.dims);
            if (tgt_stats.count[voxel_id] < min_points_per_voxel) {
              continue;
            }
            const float mx = tgt_stats.mean_x[voxel_id];
            const float my = tgt_stats.mean_y[voxel_id];
            const float mz = tgt_stats.mean_z[voxel_id];

            const float inv_xx = tgt_stats.inv_xx[voxel_id];
            const float inv_xy = tgt_stats.inv_xy[voxel_id];
            const float inv_xz = tgt_stats.inv_xz[voxel_id];
            const float inv_yy = tgt_stats.inv_yy[voxel_id];
            const float inv_yz = tgt_stats.inv_yz[voxel_id];
            const float inv_zz = tgt_stats.inv_zz[voxel_id];

            const float rx = px - mx;
            const float ry = py - my;
            const float rz = pz - mz;
            const float euclid2 = rx * rx + ry * ry + rz * rz;
            if (euclid2 > max_corr_distance2) {
              continue;
            }
            const float q0 = inv_xx * rx + inv_xy * ry + inv_xz * rz;
            const float q1 = inv_xy * rx + inv_yy * ry + inv_yz * rz;
            const float q2 = inv_xz * rx + inv_yz * ry + inv_zz * rz;
            const float maha = rx * q0 + ry * q1 + rz * q2;
            if (maha < best_maha) {
              best_maha = maha;
              best_voxel = voxel_id;
            }
          }
        }
      }

      if (best_voxel >= 0) {
        float3 src_voxel_coord{sx, sy, sz};
        int3 src_vox;
        if (voxelCoord(src_voxel_coord, src_stats.voxel_size, src_stats.min_bound, src_stats.dims, &src_vox)) {
          const int src_voxel_id = flattenIndex(src_vox.x, src_vox.y, src_vox.z, src_stats.dims);
          if (src_stats.count[src_voxel_id] >= min_points_per_voxel &&
              tgt_stats.count[best_voxel] >= min_points_per_voxel) {
            if (use_point_to_plane) {
              const float nx = tgt_stats.normal_x[best_voxel];
              const float ny = tgt_stats.normal_y[best_voxel];
              const float nz = tgt_stats.normal_z[best_voxel];
              const float n2 = nx * nx + ny * ny + nz * nz;
              if (n2 > 1e-6f) {
                bool valid = true;
                if (normal_consistency_min_dot > 0.0f) {
                  const float snx = src_stats.normal_x[src_voxel_id];
                  const float sny = src_stats.normal_y[src_voxel_id];
                  const float snz = src_stats.normal_z[src_voxel_id];
                  const float dot = nx * snx + ny * sny + nz * snz;
                  if (fabsf(dot) < normal_consistency_min_dot) {
                    valid = false;
                  }
                }
                const float qx = tgt_stats.mean_x[best_voxel];
                const float qy = tgt_stats.mean_y[best_voxel];
                const float qz = tgt_stats.mean_z[best_voxel];
                const float rx = px - qx;
                const float ry = py - qy;
                const float rz = pz - qz;
                const float residual = nx * rx + ny * ry + nz * rz;

                const float cxx = src_stats.cov_xx[src_voxel_id];
                const float cxy = src_stats.cov_xy[src_voxel_id];
                const float cxz = src_stats.cov_xz[src_voxel_id];
                const float cyy = src_stats.cov_yy[src_voxel_id];
                const float cyz = src_stats.cov_yz[src_voxel_id];
                const float czz = src_stats.cov_zz[src_voxel_id];

                const float txx = tgt_stats.cov_xx[best_voxel];
                const float txy = tgt_stats.cov_xy[best_voxel];
                const float txz = tgt_stats.cov_xz[best_voxel];
                const float tyy = tgt_stats.cov_yy[best_voxel];
                const float tyz = tgt_stats.cov_yz[best_voxel];
                const float tzz = tgt_stats.cov_zz[best_voxel];

                const float r00f = r00, r01f = r01, r02f = r02;
                const float r10f = r10, r11f = r11, r12f = r12;
                const float r20f = r20, r21f = r21, r22f = r22;

                const float rc00 = r00f * cxx + r01f * cxy + r02f * cxz;
                const float rc01 = r00f * cxy + r01f * cyy + r02f * cyz;
                const float rc02 = r00f * cxz + r01f * cyz + r02f * czz;

                const float rc10 = r10f * cxx + r11f * cxy + r12f * cxz;
                const float rc11 = r10f * cxy + r11f * cyy + r12f * cyz;
                const float rc12 = r10f * cxz + r11f * cyz + r12f * czz;

                const float rc20 = r20f * cxx + r21f * cxy + r22f * cxz;
                const float rc21 = r20f * cxy + r21f * cyy + r22f * cyz;
                const float rc22 = r20f * cxz + r21f * cyz + r22f * czz;

                const float sxx = rc00 * r00f + rc01 * r01f + rc02 * r02f + txx;
                const float sxy = rc00 * r10f + rc01 * r11f + rc02 * r12f + txy;
                const float sxz = rc00 * r20f + rc01 * r21f + rc02 * r22f + txz;
                const float syy = rc10 * r10f + rc11 * r11f + rc12 * r12f + tyy;
                const float syz = rc10 * r20f + rc11 * r21f + rc12 * r22f + tyz;
                const float szz = rc20 * r20f + rc21 * r21f + rc22 * r22f + tzz;

                float inv_xx, inv_xy, inv_xz, inv_yy, inv_yz, inv_zz;
                if (!invertSymmetric3x3(sxx, sxy, sxz, syy, syz, szz,
                                        &inv_xx, &inv_xy, &inv_xz, &inv_yy, &inv_yz, &inv_zz)) {
                  valid = false;
                }
                const float w0 = inv_xx * nx + inv_xy * ny + inv_xz * nz;
                const float w1 = inv_xy * nx + inv_yy * ny + inv_yz * nz;
                const float w2 = inv_xz * nx + inv_yz * ny + inv_zz * nz;
                const float weight = nx * w0 + ny * w1 + nz * w2;
                if (!(weight > 0.0f) || !isfinite(weight)) {
                  valid = false;
                }

                if (valid) {
                  const float j0 = -ny * pz + nz * py;
                  const float j1 = nx * pz - nz * px;
                  const float j2 = -nx * py + ny * px;
                  const float j3 = nx;
                  const float j4 = ny;
                  const float j5 = nz;
                  const float j[6] = {j0, j1, j2, j3, j4, j5};

                  int k = 0;
                  for (int row = 0; row < 6; ++row) {
                    for (int col = row; col < 6; ++col) {
                      a[k++] = weight * j[row] * j[col];
                    }
                  }
                  b[0] = weight * j0 * residual;
                  b[1] = weight * j1 * residual;
                  b[2] = weight * j2 * residual;
                  b[3] = weight * j3 * residual;
                  b[4] = weight * j4 * residual;
                  b[5] = weight * j5 * residual;
                  inl = 1;
                  err = residual * residual;
                }
              }
            } else {
            const float cxx = src_stats.cov_xx[src_voxel_id];
            const float cxy = src_stats.cov_xy[src_voxel_id];
            const float cxz = src_stats.cov_xz[src_voxel_id];
            const float cyy = src_stats.cov_yy[src_voxel_id];
            const float cyz = src_stats.cov_yz[src_voxel_id];
            const float czz = src_stats.cov_zz[src_voxel_id];

            const float txx = tgt_stats.cov_xx[best_voxel];
            const float txy = tgt_stats.cov_xy[best_voxel];
            const float txz = tgt_stats.cov_xz[best_voxel];
            const float tyy = tgt_stats.cov_yy[best_voxel];
            const float tyz = tgt_stats.cov_yz[best_voxel];
            const float tzz = tgt_stats.cov_zz[best_voxel];

            const float r00f = r00, r01f = r01, r02f = r02;
            const float r10f = r10, r11f = r11, r12f = r12;
            const float r20f = r20, r21f = r21, r22f = r22;

            const float rc00 = r00f * cxx + r01f * cxy + r02f * cxz;
            const float rc01 = r00f * cxy + r01f * cyy + r02f * cyz;
            const float rc02 = r00f * cxz + r01f * cyz + r02f * czz;

            const float rc10 = r10f * cxx + r11f * cxy + r12f * cxz;
            const float rc11 = r10f * cxy + r11f * cyy + r12f * cyz;
            const float rc12 = r10f * cxz + r11f * cyz + r12f * czz;

            const float rc20 = r20f * cxx + r21f * cxy + r22f * cxz;
            const float rc21 = r20f * cxy + r21f * cyy + r22f * cyz;
            const float rc22 = r20f * cxz + r21f * cyz + r22f * czz;

            const float sxx = rc00 * r00f + rc01 * r01f + rc02 * r02f + txx;
            const float sxy = rc00 * r10f + rc01 * r11f + rc02 * r12f + txy;
            const float sxz = rc00 * r20f + rc01 * r21f + rc02 * r22f + txz;
            const float syy = rc10 * r10f + rc11 * r11f + rc12 * r12f + tyy;
            const float syz = rc10 * r20f + rc11 * r21f + rc12 * r22f + tyz;
            const float szz = rc20 * r20f + rc21 * r21f + rc22 * r22f + tzz;

            float inv_xx, inv_xy, inv_xz, inv_yy, inv_yz, inv_zz;
            if (invertSymmetric3x3(sxx, sxy, sxz, syy, syz, szz,
                                   &inv_xx, &inv_xy, &inv_xz, &inv_yy, &inv_yz, &inv_zz)) {
              const float mx = tgt_stats.mean_x[best_voxel];
              const float my = tgt_stats.mean_y[best_voxel];
              const float mz = tgt_stats.mean_z[best_voxel];
              const float rx = px - mx;
              const float ry = py - my;
              const float rz = pz - mz;

              const float j00 = 1.0f, j01 = 0.0f, j02 = 0.0f;
              const float j10 = 0.0f, j11 = 1.0f, j12 = 0.0f;
              const float j20 = 0.0f, j21 = 0.0f, j22 = 1.0f;
              const float j03 = 0.0f, j04 =  pz, j05 = -py;
              const float j13 = -pz, j14 = 0.0f, j15 =  px;
              const float j23 =  py, j24 = -px, j25 = 0.0f;

              const float wr0 = inv_xx * rx + inv_xy * ry + inv_xz * rz;
              const float wr1 = inv_xy * rx + inv_yy * ry + inv_yz * rz;
              const float wr2 = inv_xz * rx + inv_yz * ry + inv_zz * rz;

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
                  float sum = j[0][row] * jw0 + j[1][row] * jw1 + j[2][row] * jw2;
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
      }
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

__global__ void gicp_solve_update_kernel(const double* A_upper,
                                        const double* b_vec,
                                        const int* inliers,
                                        int use_dc_reg,
                                        double kappa_target,
                                        int pcg_iters,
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

  if (use_dc_reg) {
    double H[6][6];
    for (int r = 0; r < 6; ++r) {
      for (int c = 0; c < 6; ++c) {
        H[r][c] = A[r][c];
      }
    }

    double Htt[3][3];
    double HRR[3][3];
    double HtR[3][3];
    double HRt[3][3];
    for (int r = 0; r < 3; ++r) {
      for (int c = 0; c < 3; ++c) {
        Htt[r][c] = H[r][c];
        HRR[r][c] = H[r + 3][c + 3];
        HtR[r][c] = H[r][c + 3];
        HRt[r][c] = H[r + 3][c];
      }
    }

    double invHtt_xx, invHtt_xy, invHtt_xz, invHtt_yy, invHtt_yz, invHtt_zz;
    double invHRR_xx, invHRR_xy, invHRR_xz, invHRR_yy, invHRR_yz, invHRR_zz;
    if (!invertSymmetric3x3d(Htt[0][0], Htt[0][1], Htt[0][2], Htt[1][1], Htt[1][2], Htt[2][2],
                             &invHtt_xx, &invHtt_xy, &invHtt_xz, &invHtt_yy, &invHtt_yz, &invHtt_zz) ||
        !invertSymmetric3x3d(HRR[0][0], HRR[0][1], HRR[0][2], HRR[1][1], HRR[1][2], HRR[2][2],
                             &invHRR_xx, &invHRR_xy, &invHRR_xz, &invHRR_yy, &invHRR_yz, &invHRR_zz)) {
      use_dc_reg = 0;
    } else {
      double invHtt[3][3] = {
          {invHtt_xx, invHtt_xy, invHtt_xz},
          {invHtt_xy, invHtt_yy, invHtt_yz},
          {invHtt_xz, invHtt_yz, invHtt_zz}
      };
      double invHRR[3][3] = {
          {invHRR_xx, invHRR_xy, invHRR_xz},
          {invHRR_xy, invHRR_yy, invHRR_yz},
          {invHRR_xz, invHRR_yz, invHRR_zz}
      };

      double tmp1[3][3];
      double tmp2[3][3];
      double SR[3][3];
      double St[3][3];

      mat3Mul(HRt, invHtt, tmp1);
      mat3Mul(tmp1, HtR, tmp2);
      for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
          SR[r][c] = HRR[r][c] - tmp2[r][c];
        }
      }

      mat3Mul(HtR, invHRR, tmp1);
      mat3Mul(tmp1, HRt, tmp2);
      for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
          St[r][c] = Htt[r][c] - tmp2[r][c];
        }
      }

      double eigR[3];
      double eigV_R[3][3];
      double eigT[3];
      double eigV_T[3][3];
      jacobiEigen3x3(SR, eigR, eigV_R);
      jacobiEigen3x3(St, eigT, eigV_T);

      const double eps = 1e-12;
      double maxR = fmax(fmax(eigR[0], eigR[1]), eigR[2]);
      double maxT = fmax(fmax(eigT[0], eigT[1]), eigT[2]);
      if (!(maxR > 0.0) || !(maxT > 0.0)) {
        use_dc_reg = 0;
      } else {
        const double kappa = fmax(kappa_target, 1.0);
        double clampR = maxR / kappa;
        double clampT = maxT / kappa;
        double invR[3];
        double invT[3];
        for (int i = 0; i < 3; ++i) {
          const double vR = fmax(eigR[i], clampR);
          const double vT = fmax(eigT[i], clampT);
          invR[i] = 1.0 / fmax(vR, eps);
          invT[i] = 1.0 / fmax(vT, eps);
        }

        double PR[3][3];
        double PT[3][3];
        double Vt[3][3];
        double Vr[3][3];
        for (int r = 0; r < 3; ++r) {
          for (int c = 0; c < 3; ++c) {
            Vr[r][c] = eigV_R[r][c];
            Vt[r][c] = eigV_T[r][c];
          }
        }
        double VrT[3][3];
        double VtT[3][3];
        mat3Transpose(Vr, VrT);
        mat3Transpose(Vt, VtT);

        double DinvR[3][3] = {{invR[0], 0.0, 0.0}, {0.0, invR[1], 0.0}, {0.0, 0.0, invR[2]}};
        double DinvT[3][3] = {{invT[0], 0.0, 0.0}, {0.0, invT[1], 0.0}, {0.0, 0.0, invT[2]}};
        mat3Mul(Vr, DinvR, tmp1);
        mat3Mul(tmp1, VrT, PR);
        mat3Mul(Vt, DinvT, tmp1);
        mat3Mul(tmp1, VtT, PT);

        double b[6];
        for (int i = 0; i < 6; ++i) {
          b[i] = A[i][6];
        }

        double x[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        double r[6];
        for (int i = 0; i < 6; ++i) {
          r[i] = b[i];
        }
        double z[6];
        mat3Vec(PT, r, z);
        mat3Vec(PR, r + 3, z + 3);

        double p[6];
        for (int i = 0; i < 6; ++i) {
          p[i] = z[i];
        }
        double rz = dot6(r, z);
        const double tol = 1e-8;
        const int iters = pcg_iters > 0 ? pcg_iters : 8;
        for (int iter = 0; iter < iters; ++iter) {
          double Hp[6];
          mat6Vec(H, p, Hp);
          double denom = dot6(p, Hp);
          if (fabs(denom) < eps) {
            break;
          }
          double alpha = rz / denom;
          for (int i = 0; i < 6; ++i) {
            x[i] += alpha * p[i];
            r[i] -= alpha * Hp[i];
          }
          double rnorm = sqrt(dot6(r, r));
          if (rnorm < tol) {
            break;
          }
          mat3Vec(PT, r, z);
          mat3Vec(PR, r + 3, z + 3);
          double rz_new = dot6(r, z);
          double beta = rz_new / fmax(rz, eps);
          for (int i = 0; i < 6; ++i) {
            p[i] = z[i] + beta * p[i];
          }
          rz = rz_new;
        }

        float dx[6];
        float norm2 = 0.0f;
        for (int i = 0; i < 6; ++i) {
          dx[i] = static_cast<float>(x[i]);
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
        return;
      }
    }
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

__global__ void gicp_solve_update_graph_kernel(const double* A_upper,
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

CudaGICP::CudaGICP(cudaStream_t stream) : RegistrationBase(stream) {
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

CudaGICP::~CudaGICP() {
  d_target_.free();
  d_source_.free();
  grid_dev_.free();
  target_stats_dev_.free();
  source_stats_dev_.free();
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

void CudaGICP::setInputTarget(const PointsSoAHost& target, float voxel_size) {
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
  target_stats_ready_ = false;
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
                                       &grid_meta_, stream_, true);
  if (!grid_ready_) {
    std::fprintf(stderr, "[CudaGICP] target voxel grid too large or invalid.\n");
    return;
  }
  target_stats_ready_ = buildVoxelGridStatsGPU(
      d_target_, voxel_size, 3, 1e-3f, max_corr_distance_, kMaxVoxelsLimit, &target_stats_dev_, &target_stats_meta_,
      stream_);
  if (!target_stats_ready_) {
    std::fprintf(stderr, "[CudaGICP] target voxel stats failed.\n");
    return;
  }
  graph_dirty_ = true;
}

void CudaGICP::setMaxCorrespondenceDistance(float distance) {
  max_corr_distance_ = distance;
  max_corr_distance2_ = distance > 0.0f ? distance * distance : -1.0f;
  max_corr_set_ = true;
  graph_dirty_ = true;
}

void CudaGICP::setUseVoxelLikelihood(bool enable) {
  use_voxel_likelihood_ = enable;
  graph_dirty_ = true;
}

void CudaGICP::setUsePointToPlane(bool enable) {
  use_point_to_plane_ = enable;
  graph_dirty_ = true;
}

void CudaGICP::setNormalConsistencyMinDot(float min_dot) {
  normal_consistency_min_dot_ = min_dot;
  graph_dirty_ = true;
}

void CudaGICP::setUseDCReg(bool enable) {
  use_dc_reg_ = enable;
  if (enable) {
    use_cuda_graph_ = false;
  }
  graph_dirty_ = true;
}

void CudaGICP::setDCRegKappaTarget(float kappa_target) {
  dc_reg_kappa_target_ = kappa_target;
  graph_dirty_ = true;
}

void CudaGICP::setDCRegPCGIterations(int iters) {
  dc_reg_pcg_iters_ = iters;
  graph_dirty_ = true;
}

void CudaGICP::setInputSource(const PointsSoAHost& source) {
  // Source scans change every frame; always upload to avoid stale device data.
  d_source_.upload(source, stream_);
  last_source_n_ = source.n;
  last_source_x_ = source.x.data();
  last_source_y_ = source.y.data();
  last_source_z_ = source.z.data();
  source_stats_ready_ = false;
  const float voxel_size = grid_ready_ ? grid_meta_.voxel_size : 1.0f;
  source_stats_ready_ = buildVoxelGridStatsGPU(
      d_source_, voxel_size, 3, 1e-3f, max_corr_distance_, kMaxVoxelsLimit, &source_stats_dev_, &source_stats_meta_,
      stream_);
  if (!source_stats_ready_) {
    std::fprintf(stderr, "[CudaGICP] source voxel stats failed.\n");
    return;
  }
  graph_dirty_ = true;
}

void CudaGICP::align(const Eigen::Matrix4f& guess) {
  last_normal_valid_ = false;
  if (d_target_.n == 0 || d_source_.n == 0 || !grid_ready_ || !target_stats_ready_ || !source_stats_ready_) {
    converged_ = false;
    final_num_iterations_ = 0;
    final_transform_ = guess;
    fitness_score_ = 0.0f;
    return;
  }
  std::memcpy(final_transform_.data(), guess.data(), sizeof(float) * 16);
  CUDA_CHECK(cudaMemcpyAsync(d_transform_, guess.data(), sizeof(float) * 16, cudaMemcpyHostToDevice, stream_));
  converged_ = false;
  final_num_iterations_ = 0;

  const bool use_graph = use_cuda_graph_ && !use_dc_reg_;
  if (use_graph) {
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
            gicp_vgicp_likelihood_kernel<<<blocks, threads, 0, stream_>>>(
                d_source_, target_stats_dev_, source_stats_dev_, coarse_max_corr_distance2, coarse_search_radius, 3,
                d_transform_, use_point_to_plane_ ? 1 : 0, normal_consistency_min_dot_,
                d_status_, d_A_, d_b_, d_inliers_, d_error_);
          } else {
            gicp_normal_equations_kernel<<<blocks, threads, 0, stream_>>>(
                d_source_, d_target_, grid_dev_, target_stats_dev_, source_stats_dev_, coarse_max_corr_distance2,
                coarse_search_radius, 3, d_transform_, use_point_to_plane_ ? 1 : 0, normal_consistency_min_dot_,
                d_status_, d_A_, d_b_, d_inliers_, d_error_);
          }
          gicp_solve_update_graph_kernel<<<1, 1, 0, stream_>>>(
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
          gicp_vgicp_likelihood_kernel<<<blocks, threads, 0, stream_>>>(
              d_source_, target_stats_dev_, source_stats_dev_, max_corr_distance2_, search_radius_, 3,
              d_transform_, use_point_to_plane_ ? 1 : 0, normal_consistency_min_dot_,
              d_status_, d_A_, d_b_, d_inliers_, d_error_);
        } else {
          gicp_normal_equations_kernel<<<blocks, threads, 0, stream_>>>(
              d_source_, d_target_, grid_dev_, target_stats_dev_, source_stats_dev_, max_corr_distance2_,
              search_radius_, 3, d_transform_, use_point_to_plane_ ? 1 : 0, normal_consistency_min_dot_,
              d_status_, d_A_, d_b_, d_inliers_, d_error_);
        }
        gicp_solve_update_graph_kernel<<<1, 1, 0, stream_>>>(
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
    CUDA_CHECK(cudaMemcpyAsync(last_A_upper_.data(), d_A_, sizeof(double) * 21, cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaMemcpyAsync(last_b_.data(), d_b_, sizeof(double) * 6, cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaMemcpyAsync(final_transform_.data(), d_transform_, sizeof(float) * 16,
                               cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));

    last_inliers_ = h_inliers;
    last_error_ = h_error;
    last_normal_valid_ = true;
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

  int last_inliers = 0;
  double last_error = 0.0;
  for (int iter = 0; iter < max_iterations_; ++iter) {
    CUDA_CHECK(cudaMemsetAsync(d_A_, 0, sizeof(double) * 21, stream_));
    CUDA_CHECK(cudaMemsetAsync(d_b_, 0, sizeof(double) * 6, stream_));
    CUDA_CHECK(cudaMemsetAsync(d_inliers_, 0, sizeof(int), stream_));
    CUDA_CHECK(cudaMemsetAsync(d_error_, 0, sizeof(double), stream_));

    const int threads = 256;
    const int blocks = (d_source_.n + threads - 1) / threads;
    if (use_voxel_likelihood_) {
      gicp_vgicp_likelihood_kernel<<<blocks, threads, 0, stream_>>>(
          d_source_, target_stats_dev_, source_stats_dev_, max_corr_distance2_, search_radius_, 3,
          d_transform_, use_point_to_plane_ ? 1 : 0, normal_consistency_min_dot_,
          nullptr, d_A_, d_b_, d_inliers_, d_error_);
    } else {
      gicp_normal_equations_kernel<<<blocks, threads, 0, stream_>>>(
          d_source_, d_target_, grid_dev_, target_stats_dev_, source_stats_dev_, max_corr_distance2_, search_radius_, 3,
          d_transform_, use_point_to_plane_ ? 1 : 0, normal_consistency_min_dot_,
          nullptr, d_A_, d_b_, d_inliers_, d_error_);
    }
    CUDA_CHECK(cudaGetLastError());
    int h_inliers = 0;
    double h_error = 0.0;
    float h_step = 0.0f;

    gicp_solve_update_kernel<<<1, 1, 0, stream_>>>(
        d_A_, d_b_, d_inliers_,
        use_dc_reg_ ? 1 : 0, static_cast<double>(dc_reg_kappa_target_), dc_reg_pcg_iters_,
        d_transform_, d_step_norm_);
    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaMemcpyAsync(&h_inliers, d_inliers_, sizeof(int), cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaMemcpyAsync(&h_error, d_error_, sizeof(double), cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaMemcpyAsync(&h_step, d_step_norm_, sizeof(float), cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));

    last_inliers = h_inliers;
    last_error = h_error;
    if (h_inliers == 0) {
      break;
    }

    fitness_score_ = static_cast<float>(h_error / static_cast<double>(h_inliers));

    final_num_iterations_ = iter + 1;
    if (h_step < transformation_epsilon_) {
      converged_ = true;
      break;
    }
  }

  CUDA_CHECK(cudaMemcpyAsync(last_A_upper_.data(), d_A_, sizeof(double) * 21, cudaMemcpyDeviceToHost, stream_));
  CUDA_CHECK(cudaMemcpyAsync(last_b_.data(), d_b_, sizeof(double) * 6, cudaMemcpyDeviceToHost, stream_));
  CUDA_CHECK(cudaMemcpyAsync(final_transform_.data(), d_transform_, sizeof(float) * 16,
                             cudaMemcpyDeviceToHost, stream_));
  CUDA_CHECK(cudaStreamSynchronize(stream_));
  last_inliers_ = last_inliers;
  last_error_ = last_error;
  last_normal_valid_ = true;
}

}  // namespace cuda_icp_ndt
