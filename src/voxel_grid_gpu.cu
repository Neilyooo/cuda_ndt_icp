#include "cuda_icp_ndt/voxel_grid.h"

#include <cmath>
#include <thrust/device_ptr.h>
#include <thrust/execution_policy.h>
#include <thrust/extrema.h>
#include <thrust/scan.h>
#include "cuda_icp_ndt/cuda_check.h"

namespace cuda_icp_ndt {

namespace {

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
  const int id = flattenIndex(ix, iy, iz, dims);
  atomicAdd(&count[id], 1);
  atomicAdd(&sum_x[id], x);
  atomicAdd(&sum_y[id], y);
  atomicAdd(&sum_z[id], z);
  atomicAdd(&sum_xx[id], x * x);
  atomicAdd(&sum_xy[id], x * y);
  atomicAdd(&sum_xz[id], x * z);
  atomicAdd(&sum_yy[id], y * y);
  atomicAdd(&sum_yz[id], y * z);
  atomicAdd(&sum_zz[id], z * z);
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

__global__ void voxel_finalize_kernel(int num_voxels,
                                      int min_points,
                                      float regularization,
                                      int* count,
                                      float* mean_x,
                                      float* mean_y,
                                      float* mean_z,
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
    inv_xx[id] = 0.0f;
    inv_xy[id] = 0.0f;
    inv_xz[id] = 0.0f;
    inv_yy[id] = 0.0f;
    inv_yz[id] = 0.0f;
    inv_zz[id] = 0.0f;
    return;
  }
  const float inv_c = 1.0f / static_cast<float>(c);
  const float mx = mean_x[id] * inv_c;
  const float my = mean_y[id] * inv_c;
  const float mz = mean_z[id] * inv_c;

  const float cxx = cov_xx[id] * inv_c - mx * mx + regularization;
  const float cxy = cov_xy[id] * inv_c - mx * my;
  const float cxz = cov_xz[id] * inv_c - mx * mz;
  const float cyy = cov_yy[id] * inv_c - my * my + regularization;
  const float cyz = cov_yz[id] * inv_c - my * mz;
  const float czz = cov_zz[id] * inv_c - mz * mz + regularization;

  mean_x[id] = mx;
  mean_y[id] = my;
  mean_z[id] = mz;
  cov_xx[id] = cxx;
  cov_xy[id] = cxy;
  cov_xz[id] = cxz;
  cov_yy[id] = cyy;
  cov_yz[id] = cyz;
  cov_zz[id] = czz;

  float ix, iy, iz, iyz, iyy, izz;
  if (invertSymmetric3x3(cxx, cxy, cxz, cyy, cyz, czz, &ix, &iy, &iz, &iyy, &iyz, &izz)) {
    inv_xx[id] = ix;
    inv_xy[id] = iy;
    inv_xz[id] = iz;
    inv_yy[id] = iyy;
    inv_yz[id] = iyz;
    inv_zz[id] = izz;
  } else {
    const float inv_reg = 1.0f / regularization;
    inv_xx[id] = inv_reg;
    inv_xy[id] = 0.0f;
    inv_xz[id] = 0.0f;
    inv_yy[id] = inv_reg;
    inv_yz[id] = 0.0f;
    inv_zz[id] = inv_reg;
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

  min_out->x = min_x;
  min_out->y = min_y;
  min_out->z = min_z;
  max_out->x = max_x;
  max_out->y = max_y;
  max_out->z = max_z;
  return true;
}

bool computeDims(const float3& min_bound, const float3& max_bound, float voxel_size, float margin, int max_voxels,
                 VoxelGridIndexMeta* meta) {
  if (!meta) {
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
  const int dim_x = static_cast<int>(floorf((max_expanded.x - min_expanded.x) / voxel_size)) + 1;
  const int dim_y = static_cast<int>(floorf((max_expanded.y - min_expanded.y) / voxel_size)) + 1;
  const int dim_z = static_cast<int>(floorf((max_expanded.z - min_expanded.z) / voxel_size)) + 1;
  if (dim_x <= 0 || dim_y <= 0 || dim_z <= 0) {
    return false;
  }
  const long long num_voxels = static_cast<long long>(dim_x)
      * static_cast<long long>(dim_y)
      * static_cast<long long>(dim_z);
  if (num_voxels <= 0 || num_voxels > max_voxels) {
    return false;
  }
  meta->voxel_size = voxel_size;
  meta->min_bound = min_expanded;
  meta->dims = {dim_x, dim_y, dim_z};
  meta->num_voxels = static_cast<int>(num_voxels);
  return true;
}

}  // namespace

bool buildVoxelGridIndexGPU(const PointsSoADevice& points,
                            float voxel_size,
                            float margin,
                            int max_voxels,
                            VoxelGridIndexDevice* out,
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
  if (!computeDims(min_bound, max_bound, voxel_size, margin, max_voxels, meta)) {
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
  if (!computeDims(min_bound, max_bound, voxel_size, margin, max_voxels, meta)) {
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
  CUDA_CHECK(cudaMemsetAsync(out->cov_xx, 0, float_bytes, stream));
  CUDA_CHECK(cudaMemsetAsync(out->cov_xy, 0, float_bytes, stream));
  CUDA_CHECK(cudaMemsetAsync(out->cov_xz, 0, float_bytes, stream));
  CUDA_CHECK(cudaMemsetAsync(out->cov_yy, 0, float_bytes, stream));
  CUDA_CHECK(cudaMemsetAsync(out->cov_yz, 0, float_bytes, stream));
  CUDA_CHECK(cudaMemsetAsync(out->cov_zz, 0, float_bytes, stream));

  const int threads = 256;
  const int blocks = (points.n + threads - 1) / threads;
  voxel_accumulate_kernel<<<blocks, threads, 0, stream>>>(
      points, voxel_size, grid_min, meta->dims,
      out->count,
      out->mean_x, out->mean_y, out->mean_z,
      out->cov_xx, out->cov_xy, out->cov_xz,
      out->cov_yy, out->cov_yz, out->cov_zz);
  CUDA_CHECK(cudaGetLastError());

  const int voxel_blocks = (num_voxels + threads - 1) / threads;
  voxel_finalize_kernel<<<voxel_blocks, threads, 0, stream>>>(
      num_voxels, min_points_per_voxel, regularization,
      out->count,
      out->mean_x, out->mean_y, out->mean_z,
      out->cov_xx, out->cov_xy, out->cov_xz,
      out->cov_yy, out->cov_yz, out->cov_zz,
      out->inv_xx, out->inv_xy, out->inv_xz,
      out->inv_yy, out->inv_yz, out->inv_zz);
  CUDA_CHECK(cudaGetLastError());
  return true;
}

}  // namespace cuda_icp_ndt
