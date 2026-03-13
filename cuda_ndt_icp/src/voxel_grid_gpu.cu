#include "cuda_icp_ndt/voxel_grid.h"

#include <cmath>
#include <cstdio>
#include <thrust/device_ptr.h>
#include <thrust/execution_policy.h>
#include <thrust/extrema.h>
#include <thrust/reduce.h>
#include <thrust/scan.h>
#include <thrust/sort.h>
#include "cuda_icp_ndt/cuda_check.h"

namespace cuda_icp_ndt {

namespace {

struct VoxelAccum {
  float sum_x;
  float sum_y;
  float sum_z;
  float sum_xx;
  float sum_xy;
  float sum_xz;
  float sum_yy;
  float sum_yz;
  float sum_zz;
  int count;
};

struct VoxelAccumPlus {
  __host__ __device__ VoxelAccum operator()(const VoxelAccum& a, const VoxelAccum& b) const {
    VoxelAccum out;
    out.sum_x = a.sum_x + b.sum_x;
    out.sum_y = a.sum_y + b.sum_y;
    out.sum_z = a.sum_z + b.sum_z;
    out.sum_xx = a.sum_xx + b.sum_xx;
    out.sum_xy = a.sum_xy + b.sum_xy;
    out.sum_xz = a.sum_xz + b.sum_xz;
    out.sum_yy = a.sum_yy + b.sum_yy;
    out.sum_yz = a.sum_yz + b.sum_yz;
    out.sum_zz = a.sum_zz + b.sum_zz;
    out.count = a.count + b.count;
    return out;
  }
};

__device__ int flattenIndex(int ix, int iy, int iz, const int3& dims) {
  return ix + iy * dims.x + iz * dims.x * dims.y;
}

__global__ void voxel_count_kernel(PointsSoADevice points,
                                   float voxel_size,
                                   float3 min_bound,
                                   int3 dims,
                                   int* voxel_offsets) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= points.n) return;
  const float x = points.x[idx];
  const float y = points.y[idx];
  const float z = points.z[idx];
  const int ix = static_cast<int>(floorf((x - min_bound.x) / voxel_size));
  const int iy = static_cast<int>(floorf((y - min_bound.y) / voxel_size));
  const int iz = static_cast<int>(floorf((z - min_bound.z) / voxel_size));
  if (ix < 0 || iy < 0 || iz < 0 || ix >= dims.x || iy >= dims.y || iz >= dims.z) {
    return;
  }
  const int id = flattenIndex(ix, iy, iz, dims);
  atomicAdd(&voxel_offsets[id + 1], 1);
}

__global__ void voxel_fill_kernel(PointsSoADevice points,
                                  float voxel_size,
                                  float3 min_bound,
                                  int3 dims,
                                  int* voxel_offsets,
                                  int* voxel_cursor,
                                  int* point_indices) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= points.n) return;
  const float x = points.x[idx];
  const float y = points.y[idx];
  const float z = points.z[idx];
  const int ix = static_cast<int>(floorf((x - min_bound.x) / voxel_size));
  const int iy = static_cast<int>(floorf((y - min_bound.y) / voxel_size));
  const int iz = static_cast<int>(floorf((z - min_bound.z) / voxel_size));
  if (ix < 0 || iy < 0 || iz < 0 || ix >= dims.x || iy >= dims.y || iz >= dims.z) {
    return;
  }
  const int id = flattenIndex(ix, iy, iz, dims);
  const int pos = atomicAdd(&voxel_cursor[id], 1);
  point_indices[pos] = idx;
}

__global__ void voxel_sort_points_kernel(PointsSoADevice points,
                                         const int* point_indices,
                                         int num_points,
                                         int total_count,
                                         float* sorted_x,
                                         float* sorted_y,
                                         float* sorted_z) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= num_points) return;
  if (idx >= total_count) return;
  const int src_idx = point_indices[idx];
  if (src_idx < 0 || src_idx >= points.n) {
    return;
  }
  sorted_x[idx] = points.x[src_idx];
  sorted_y[idx] = points.y[src_idx];
  sorted_z[idx] = points.z[src_idx];
}

__global__ void voxel_key_accum_kernel(PointsSoADevice points,
                                       float voxel_size,
                                       float3 min_bound,
                                       int3 dims,
                                       int num_voxels,
                                       int* keys,
                                       VoxelAccum* vals) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= points.n) return;
  const float x = points.x[idx];
  const float y = points.y[idx];
  const float z = points.z[idx];
  const int ix = static_cast<int>(floorf((x - min_bound.x) / voxel_size));
  const int iy = static_cast<int>(floorf((y - min_bound.y) / voxel_size));
  const int iz = static_cast<int>(floorf((z - min_bound.z) / voxel_size));
  if (ix < 0 || iy < 0 || iz < 0 || ix >= dims.x || iy >= dims.y || iz >= dims.z) {
    keys[idx] = num_voxels;
    vals[idx] = VoxelAccum{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0};
    return;
  }
  const float ox = min_bound.x + static_cast<float>(ix) * voxel_size;
  const float oy = min_bound.y + static_cast<float>(iy) * voxel_size;
  const float oz = min_bound.z + static_cast<float>(iz) * voxel_size;
  const float rx = x - ox;
  const float ry = y - oy;
  const float rz = z - oz;
  const int id = flattenIndex(ix, iy, iz, dims);
  keys[idx] = id;
  vals[idx] = VoxelAccum{
      rx, ry, rz,
      rx * rx, rx * ry, rx * rz,
      ry * ry, ry * rz, rz * rz,
      1};
}

__global__ void voxel_scatter_kernel(const int* keys,
                                     const VoxelAccum* vals,
                                     int num_entries,
                                     int num_voxels,
                                     int* count,
                                     float* sum_x,
                                     float* sum_y,
                                     float* sum_z,
                                     float* sum_xx,
                                     float* sum_xy,
                                     float* sum_xz,
                                     float* sum_yy,
                                     float* sum_yz,
                                     float* sum_zz) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= num_entries) return;
  const int key = keys[idx];
  if (key < 0 || key >= num_voxels) return;
  const VoxelAccum v = vals[idx];
  if (v.count <= 0) return;
  count[key] = v.count;
  sum_x[key] = v.sum_x;
  sum_y[key] = v.sum_y;
  sum_z[key] = v.sum_z;
  sum_xx[key] = v.sum_xx;
  sum_xy[key] = v.sum_xy;
  sum_xz[key] = v.sum_xz;
  sum_yy[key] = v.sum_yy;
  sum_yz[key] = v.sum_yz;
  sum_zz[key] = v.sum_zz;
}

__global__ void voxel_accumulate_kernel(PointsSoADevice points,
                                        float voxel_size,
                                        float3 min_bound,
                                        int3 dims,
                                        int* count,
                                        float* sum_x,
                                        float* sum_y,
                                        float* sum_z,
                                        float* sum_xx,
                                        float* sum_xy,
                                        float* sum_xz,
                                        float* sum_yy,
                                        float* sum_yz,
                                        float* sum_zz) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= points.n) return;
  const float x = points.x[idx];
  const float y = points.y[idx];
  const float z = points.z[idx];
  const int ix = static_cast<int>(floorf((x - min_bound.x) / voxel_size));
  const int iy = static_cast<int>(floorf((y - min_bound.y) / voxel_size));
  const int iz = static_cast<int>(floorf((z - min_bound.z) / voxel_size));
  if (ix < 0 || iy < 0 || iz < 0 || ix >= dims.x || iy >= dims.y || iz >= dims.z) {
    return;
  }
  const float ox = min_bound.x + static_cast<float>(ix) * voxel_size;
  const float oy = min_bound.y + static_cast<float>(iy) * voxel_size;
  const float oz = min_bound.z + static_cast<float>(iz) * voxel_size;
  const float rx = x - ox;
  const float ry = y - oy;
  const float rz = z - oz;
  const int id = flattenIndex(ix, iy, iz, dims);
  atomicAdd(&count[id], 1);
  atomicAdd(&sum_x[id], rx);
  atomicAdd(&sum_y[id], ry);
  atomicAdd(&sum_z[id], rz);
  atomicAdd(&sum_xx[id], rx * rx);
  atomicAdd(&sum_xy[id], rx * ry);
  atomicAdd(&sum_xz[id], rx * rz);
  atomicAdd(&sum_yy[id], ry * ry);
  atomicAdd(&sum_yz[id], ry * rz);
  atomicAdd(&sum_zz[id], rz * rz);
}

__device__ bool invertSymmetric3x3(float xx, float xy, float xz,
                                   float yy, float yz, float zz,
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

__device__ void dominantEigenvectorFromSym3x3(float xx, float xy, float xz,
                                              float yy, float yz, float zz,
                                              float* out_x, float* out_y, float* out_z) {
  float vx = 1.0f;
  float vy = 0.0f;
  float vz = 0.0f;
  for (int i = 0; i < 4; ++i) {
    const float nx = xx * vx + xy * vy + xz * vz;
    const float ny = xy * vx + yy * vy + yz * vz;
    const float nz = xz * vx + yz * vy + zz * vz;
    const float norm = sqrtf(nx * nx + ny * ny + nz * nz);
    if (norm < 1e-9f || !isfinite(norm)) {
      *out_x = 0.0f;
      *out_y = 0.0f;
      *out_z = 0.0f;
      return;
    }
    const float inv_norm = 1.0f / norm;
    vx = nx * inv_norm;
    vy = ny * inv_norm;
    vz = nz * inv_norm;
  }
  *out_x = vx;
  *out_y = vy;
  *out_z = vz;
}

__global__ void voxel_finalize_kernel(int num_voxels,
                                      int min_points,
                                      float regularization,
                                      float voxel_size,
                                      float3 min_bound,
                                      int3 dims,
                                      int* count,
                                      float* mean_x,
                                      float* mean_y,
                                      float* mean_z,
                                      float* normal_x,
                                      float* normal_y,
                                      float* normal_z,
                                      float* cov_xx,
                                      float* cov_xy,
                                      float* cov_xz,
                                      float* cov_yy,
                                      float* cov_yz,
                                      float* cov_zz,
                                      float* inv_xx,
                                      float* inv_xy,
                                      float* inv_xz,
                                      float* inv_yy,
                                      float* inv_yz,
                                      float* inv_zz) {
  const int id = blockIdx.x * blockDim.x + threadIdx.x;
  if (id >= num_voxels) return;
  const int c = count[id];
  if (c < min_points) {
    normal_x[id] = 0.0f;
    normal_y[id] = 0.0f;
    normal_z[id] = 0.0f;
    inv_xx[id] = 0.0f;
    inv_xy[id] = 0.0f;
    inv_xz[id] = 0.0f;
    inv_yy[id] = 0.0f;
    inv_yz[id] = 0.0f;
    inv_zz[id] = 0.0f;
    return;
  }
  const float inv_c = 1.0f / static_cast<float>(c);
  const int ix = id % dims.x;
  const int iy = (id / dims.x) % dims.y;
  const int iz = id / (dims.x * dims.y);
  const float ox = min_bound.x + static_cast<float>(ix) * voxel_size;
  const float oy = min_bound.y + static_cast<float>(iy) * voxel_size;
  const float oz = min_bound.z + static_cast<float>(iz) * voxel_size;
  const float mx_rel = mean_x[id] * inv_c;
  const float my_rel = mean_y[id] * inv_c;
  const float mz_rel = mean_z[id] * inv_c;
  const float mx = mx_rel + ox;
  const float my = my_rel + oy;
  const float mz = mz_rel + oz;

  const float cxx = cov_xx[id] * inv_c - mx_rel * mx_rel + regularization;
  const float cxy = cov_xy[id] * inv_c - mx_rel * my_rel;
  const float cxz = cov_xz[id] * inv_c - mx_rel * mz_rel;
  const float cyy = cov_yy[id] * inv_c - my_rel * my_rel + regularization;
  const float cyz = cov_yz[id] * inv_c - my_rel * mz_rel;
  const float czz = cov_zz[id] * inv_c - mz_rel * mz_rel + regularization;

  mean_x[id] = mx;
  mean_y[id] = my;
  mean_z[id] = mz;
  cov_xx[id] = cxx;
  cov_xy[id] = cxy;
  cov_xz[id] = cxz;
  cov_yy[id] = cyy;
  cov_yz[id] = cyz;
  cov_zz[id] = czz;

  float ixx, ixy, ixz, iyy, iyz, izz;
  if (invertSymmetric3x3(cxx, cxy, cxz, cyy, cyz, czz, &ixx, &ixy, &ixz, &iyy, &iyz, &izz)) {
    inv_xx[id] = ixx;
    inv_xy[id] = ixy;
    inv_xz[id] = ixz;
    inv_yy[id] = iyy;
    inv_yz[id] = iyz;
    inv_zz[id] = izz;
    float nx = 0.0f, ny = 0.0f, nz = 0.0f;
    dominantEigenvectorFromSym3x3(ixx, ixy, ixz, iyy, iyz, izz, &nx, &ny, &nz);
    normal_x[id] = nx;
    normal_y[id] = ny;
    normal_z[id] = nz;
  } else {
    const float inv_reg = 1.0f / regularization;
    inv_xx[id] = inv_reg;
    inv_xy[id] = 0.0f;
    inv_xz[id] = 0.0f;
    inv_yy[id] = inv_reg;
    inv_yz[id] = 0.0f;
    inv_zz[id] = inv_reg;
    normal_x[id] = 0.0f;
    normal_y[id] = 0.0f;
    normal_z[id] = 0.0f;
  }
}

bool computeMinMax(const PointsSoADevice& points, float3* min_out, float3* max_out, cudaStream_t stream) {
  if (!min_out || !max_out || points.n <= 0) {
    return false;
  }
  thrust::device_ptr<float> px(points.x);
  thrust::device_ptr<float> py(points.y);
  thrust::device_ptr<float> pz(points.z);

  auto minmax_x = thrust::minmax_element(thrust::cuda::par.on(stream), px, px + points.n);
  auto minmax_y = thrust::minmax_element(thrust::cuda::par.on(stream), py, py + points.n);
  auto minmax_z = thrust::minmax_element(thrust::cuda::par.on(stream), pz, pz + points.n);

  float min_x = 0.0f, max_x = 0.0f;
  float min_y = 0.0f, max_y = 0.0f;
  float min_z = 0.0f, max_z = 0.0f;
  CUDA_CHECK(cudaMemcpyAsync(&min_x, minmax_x.first.get(), sizeof(float), cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaMemcpyAsync(&max_x, minmax_x.second.get(), sizeof(float), cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaMemcpyAsync(&min_y, minmax_y.first.get(), sizeof(float), cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaMemcpyAsync(&max_y, minmax_y.second.get(), sizeof(float), cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaMemcpyAsync(&min_z, minmax_z.first.get(), sizeof(float), cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaMemcpyAsync(&max_z, minmax_z.second.get(), sizeof(float), cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));

  if (!std::isfinite(min_x) || !std::isfinite(max_x) ||
      !std::isfinite(min_y) || !std::isfinite(max_y) ||
      !std::isfinite(min_z) || !std::isfinite(max_z)) {
    static int warn_count = 0;
    if (warn_count < 5) {
      std::fprintf(stderr,
                   "[cuda_ndt_icp] computeMinMax non-finite bounds: "
                   "min(%.6f, %.6f, %.6f) max(%.6f, %.6f, %.6f)\n",
                   min_x, min_y, min_z, max_x, max_y, max_z);
      ++warn_count;
    }
    return false;
  }

  min_out->x = min_x;
  min_out->y = min_y;
  min_out->z = min_z;
  max_out->x = max_x;
  max_out->y = max_y;
  max_out->z = max_z;
  return true;
}

bool computeDimsAdaptive(const float3& min_bound, const float3& max_bound, float voxel_size, float margin,
                         int max_voxels, VoxelGridIndexMeta* meta, const char* tag) {
  if (!meta) {
    return false;
  }
  if (!std::isfinite(min_bound.x) || !std::isfinite(min_bound.y) || !std::isfinite(min_bound.z) ||
      !std::isfinite(max_bound.x) || !std::isfinite(max_bound.y) || !std::isfinite(max_bound.z)) {
    static int warn_count = 0;
    if (warn_count < 5) {
      std::fprintf(stderr,
                   "[cuda_ndt_icp] %s bounds non-finite: min(%.6f, %.6f, %.6f) max(%.6f, %.6f, %.6f)\n",
                   tag ? tag : "grid",
                   min_bound.x, min_bound.y, min_bound.z,
                   max_bound.x, max_bound.y, max_bound.z);
      ++warn_count;
    }
    return false;
  }
  float3 min_expanded = min_bound;
  float3 max_expanded = max_bound;
  if (margin > 0.0f) {
    min_expanded.x -= margin;
    min_expanded.y -= margin;
    min_expanded.z -= margin;
    max_expanded.x += margin;
    max_expanded.y += margin;
    max_expanded.z += margin;
  }
  float vs = voxel_size;
  for (int attempt = 0; attempt < 4; ++attempt) {
    if (!std::isfinite(vs) || vs <= 0.0f) {
      return false;
    }
    const int dim_x = static_cast<int>(floorf((max_expanded.x - min_expanded.x) / vs)) + 1;
    const int dim_y = static_cast<int>(floorf((max_expanded.y - min_expanded.y) / vs)) + 1;
    const int dim_z = static_cast<int>(floorf((max_expanded.z - min_expanded.z) / vs)) + 1;
    if (dim_x <= 0 || dim_y <= 0 || dim_z <= 0) {
      return false;
    }
    const long long num_voxels = static_cast<long long>(dim_x)
        * static_cast<long long>(dim_y)
        * static_cast<long long>(dim_z);
    if (num_voxels > 0 && num_voxels <= max_voxels) {
      meta->voxel_size = vs;
      meta->min_bound = min_expanded;
      meta->dims = {dim_x, dim_y, dim_z};
      meta->num_voxels = static_cast<int>(num_voxels);
      return true;
    }
    static int warn_count = 0;
    if (warn_count < 5) {
      std::fprintf(stderr,
                   "[cuda_ndt_icp] %s dims too large (attempt %d): "
                   "voxel_size=%.3f dims=%d,%d,%d num=%lld (limit=%d), "
                   "expanding voxel size.\n",
                   tag ? tag : "grid",
                   attempt, vs, dim_x, dim_y, dim_z, num_voxels, max_voxels);
      ++warn_count;
    }
    vs *= 2.0f;
  }
  return false;
}

}  // namespace

bool buildVoxelGridIndexGPU(const PointsSoADevice& points,
                            float voxel_size,
                            float margin,
                            int max_voxels,
                            VoxelGridIndexDevice* out,
                            VoxelGridIndexMeta* meta,
                            cudaStream_t stream,
                            bool build_sorted_points) {
  if (!out || !meta || points.n <= 0) {
    return false;
  }
  float3 min_bound;
  float3 max_bound;
  if (!computeMinMax(points, &min_bound, &max_bound, stream)) {
    return false;
  }
  meta->num_points = points.n;
  if (!computeDimsAdaptive(min_bound, max_bound, voxel_size, margin, max_voxels, meta, "grid_index")) {
    return false;
  }

  out->free();
  out->voxel_size = meta->voxel_size;
  out->min_bound = meta->min_bound;
  out->dims = meta->dims;

  const int num_voxels = meta->num_voxels;
  const float3 grid_min = meta->min_bound;
  const size_t offsets_bytes = sizeof(int) * (static_cast<size_t>(num_voxels) + 1);
  const size_t indices_bytes = sizeof(int) * static_cast<size_t>(points.n);
  CUDA_CHECK(cudaMalloc(&out->voxel_offsets, offsets_bytes));
  CUDA_CHECK(cudaMalloc(&out->point_indices, indices_bytes));
  CUDA_CHECK(cudaMemsetAsync(out->voxel_offsets, 0, offsets_bytes, stream));

  const int threads = 256;
  const int blocks = (points.n + threads - 1) / threads;
  voxel_count_kernel<<<blocks, threads, 0, stream>>>(
      points, voxel_size, grid_min, meta->dims, out->voxel_offsets);
  CUDA_CHECK(cudaGetLastError());

  thrust::device_ptr<int> offsets_ptr(out->voxel_offsets);
  thrust::exclusive_scan(thrust::cuda::par.on(stream),
                         offsets_ptr, offsets_ptr + (num_voxels + 1), offsets_ptr);

  int* voxel_cursor = nullptr;
  CUDA_CHECK(cudaMalloc(&voxel_cursor, sizeof(int) * static_cast<size_t>(num_voxels)));
  CUDA_CHECK(cudaMemcpyAsync(voxel_cursor, out->voxel_offsets,
                             sizeof(int) * static_cast<size_t>(num_voxels),
                             cudaMemcpyDeviceToDevice, stream));
  voxel_fill_kernel<<<blocks, threads, 0, stream>>>(
      points, voxel_size, grid_min, meta->dims, out->voxel_offsets, voxel_cursor, out->point_indices);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaFree(voxel_cursor));

  if (build_sorted_points) {
    int total_count = points.n;
    CUDA_CHECK(cudaMalloc(&out->sorted_x, sizeof(float) * static_cast<size_t>(points.n)));
    CUDA_CHECK(cudaMalloc(&out->sorted_y, sizeof(float) * static_cast<size_t>(points.n)));
    CUDA_CHECK(cudaMalloc(&out->sorted_z, sizeof(float) * static_cast<size_t>(points.n)));
    CUDA_CHECK(cudaMemcpyAsync(&total_count, out->voxel_offsets + num_voxels, sizeof(int),
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    if (total_count < 0) {
      total_count = 0;
    } else if (total_count > points.n) {
      total_count = points.n;
    }
    voxel_sort_points_kernel<<<blocks, threads, 0, stream>>>(
        points, out->point_indices, points.n, total_count, out->sorted_x, out->sorted_y, out->sorted_z);
    CUDA_CHECK(cudaGetLastError());
  }
  return true;
}

bool buildVoxelGridStatsGPU(const PointsSoADevice& points,
                            float voxel_size,
                            int min_points_per_voxel,
                            float regularization,
                            float margin,
                            int max_voxels,
                            VoxelGridStatsDevice* out,
                            VoxelGridIndexMeta* meta,
                            cudaStream_t stream) {
  if (!out || !meta || points.n <= 0) {
    return false;
  }
  float3 min_bound;
  float3 max_bound;
  if (!computeMinMax(points, &min_bound, &max_bound, stream)) {
    return false;
  }
  meta->num_points = points.n;
  if (!computeDimsAdaptive(min_bound, max_bound, voxel_size, margin, max_voxels, meta, "grid_stats")) {
    return false;
  }

  out->free();
  out->voxel_size = meta->voxel_size;
  out->min_bound = meta->min_bound;
  out->dims = meta->dims;

  const int num_voxels = meta->num_voxels;
  const float3 grid_min = meta->min_bound;
  const size_t count_bytes = sizeof(int) * static_cast<size_t>(num_voxels);
  const size_t float_bytes = sizeof(float) * static_cast<size_t>(num_voxels);

  CUDA_CHECK(cudaMalloc(&out->count, count_bytes));
  CUDA_CHECK(cudaMalloc(&out->mean_x, float_bytes));
  CUDA_CHECK(cudaMalloc(&out->mean_y, float_bytes));
  CUDA_CHECK(cudaMalloc(&out->mean_z, float_bytes));
  CUDA_CHECK(cudaMalloc(&out->normal_x, float_bytes));
  CUDA_CHECK(cudaMalloc(&out->normal_y, float_bytes));
  CUDA_CHECK(cudaMalloc(&out->normal_z, float_bytes));
  CUDA_CHECK(cudaMalloc(&out->cov_xx, float_bytes));
  CUDA_CHECK(cudaMalloc(&out->cov_xy, float_bytes));
  CUDA_CHECK(cudaMalloc(&out->cov_xz, float_bytes));
  CUDA_CHECK(cudaMalloc(&out->cov_yy, float_bytes));
  CUDA_CHECK(cudaMalloc(&out->cov_yz, float_bytes));
  CUDA_CHECK(cudaMalloc(&out->cov_zz, float_bytes));
  CUDA_CHECK(cudaMalloc(&out->inv_xx, float_bytes));
  CUDA_CHECK(cudaMalloc(&out->inv_xy, float_bytes));
  CUDA_CHECK(cudaMalloc(&out->inv_xz, float_bytes));
  CUDA_CHECK(cudaMalloc(&out->inv_yy, float_bytes));
  CUDA_CHECK(cudaMalloc(&out->inv_yz, float_bytes));
  CUDA_CHECK(cudaMalloc(&out->inv_zz, float_bytes));

  CUDA_CHECK(cudaMemsetAsync(out->count, 0, count_bytes, stream));
  CUDA_CHECK(cudaMemsetAsync(out->mean_x, 0, float_bytes, stream));
  CUDA_CHECK(cudaMemsetAsync(out->mean_y, 0, float_bytes, stream));
  CUDA_CHECK(cudaMemsetAsync(out->mean_z, 0, float_bytes, stream));
  CUDA_CHECK(cudaMemsetAsync(out->normal_x, 0, float_bytes, stream));
  CUDA_CHECK(cudaMemsetAsync(out->normal_y, 0, float_bytes, stream));
  CUDA_CHECK(cudaMemsetAsync(out->normal_z, 0, float_bytes, stream));
  CUDA_CHECK(cudaMemsetAsync(out->cov_xx, 0, float_bytes, stream));
  CUDA_CHECK(cudaMemsetAsync(out->cov_xy, 0, float_bytes, stream));
  CUDA_CHECK(cudaMemsetAsync(out->cov_xz, 0, float_bytes, stream));
  CUDA_CHECK(cudaMemsetAsync(out->cov_yy, 0, float_bytes, stream));
  CUDA_CHECK(cudaMemsetAsync(out->cov_yz, 0, float_bytes, stream));
  CUDA_CHECK(cudaMemsetAsync(out->cov_zz, 0, float_bytes, stream));

  const int threads = 256;
  const int blocks = (points.n + threads - 1) / threads;
  const float density = static_cast<float>(points.n) / static_cast<float>(num_voxels);
  const bool use_sort_reduce = density > 4.0f;

  if (use_sort_reduce) {
    int* d_keys = nullptr;
    VoxelAccum* d_vals = nullptr;
    int* d_unique_keys = nullptr;
    VoxelAccum* d_unique_vals = nullptr;
    CUDA_CHECK(cudaMalloc(&d_keys, sizeof(int) * static_cast<size_t>(points.n)));
    CUDA_CHECK(cudaMalloc(&d_vals, sizeof(VoxelAccum) * static_cast<size_t>(points.n)));
    CUDA_CHECK(cudaMalloc(&d_unique_keys, sizeof(int) * static_cast<size_t>(points.n)));
    CUDA_CHECK(cudaMalloc(&d_unique_vals, sizeof(VoxelAccum) * static_cast<size_t>(points.n)));

    voxel_key_accum_kernel<<<blocks, threads, 0, stream>>>(
        points, voxel_size, grid_min, meta->dims, num_voxels, d_keys, d_vals);
    CUDA_CHECK(cudaGetLastError());

    thrust::device_ptr<int> keys_ptr(d_keys);
    thrust::device_ptr<VoxelAccum> vals_ptr(d_vals);
    thrust::device_ptr<int> unique_keys_ptr(d_unique_keys);
    thrust::device_ptr<VoxelAccum> unique_vals_ptr(d_unique_vals);

    thrust::sort_by_key(thrust::cuda::par.on(stream), keys_ptr, keys_ptr + points.n, vals_ptr);
    auto end_pair = thrust::reduce_by_key(thrust::cuda::par.on(stream),
                                          keys_ptr, keys_ptr + points.n,
                                          vals_ptr,
                                          unique_keys_ptr, unique_vals_ptr,
                                          thrust::equal_to<int>(), VoxelAccumPlus());
    const int num_unique = static_cast<int>(end_pair.first - unique_keys_ptr);

    const int unique_blocks = (num_unique + threads - 1) / threads;
    voxel_scatter_kernel<<<unique_blocks, threads, 0, stream>>>(
        d_unique_keys, d_unique_vals, num_unique, num_voxels,
        out->count,
        out->mean_x, out->mean_y, out->mean_z,
        out->cov_xx, out->cov_xy, out->cov_xz,
        out->cov_yy, out->cov_yz, out->cov_zz);
    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaFree(d_unique_vals));
    CUDA_CHECK(cudaFree(d_unique_keys));
    CUDA_CHECK(cudaFree(d_vals));
    CUDA_CHECK(cudaFree(d_keys));
  } else {
    voxel_accumulate_kernel<<<blocks, threads, 0, stream>>>(
        points, voxel_size, grid_min, meta->dims,
        out->count,
        out->mean_x, out->mean_y, out->mean_z,
        out->cov_xx, out->cov_xy, out->cov_xz,
        out->cov_yy, out->cov_yz, out->cov_zz);
    CUDA_CHECK(cudaGetLastError());
  }

  const int voxel_blocks = (num_voxels + threads - 1) / threads;
  voxel_finalize_kernel<<<voxel_blocks, threads, 0, stream>>>(
      num_voxels, min_points_per_voxel, regularization,
      meta->voxel_size, meta->min_bound, meta->dims,
      out->count,
      out->mean_x, out->mean_y, out->mean_z,
      out->normal_x, out->normal_y, out->normal_z,
      out->cov_xx, out->cov_xy, out->cov_xz,
      out->cov_yy, out->cov_yz, out->cov_zz,
      out->inv_xx, out->inv_xy, out->inv_xz,
      out->inv_yy, out->inv_yz, out->inv_zz);
  CUDA_CHECK(cudaGetLastError());
  return true;
}

}  // namespace cuda_icp_ndt
