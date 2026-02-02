#include "cuda_icp_ndt/voxel_grid.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace cuda_icp_ndt {

namespace {

int flattenIndex(int ix, int iy, int iz, const int3& dims) {
  return ix + iy * dims.x + iz * dims.x * dims.y;
}

constexpr long long kMaxVoxels = 20000000LL;

bool invertSymmetric3x3(float xx, float xy, float xz,
                        float yy, float yz, float zz,
                        float* out_xx, float* out_xy, float* out_xz,
                        float* out_yy, float* out_yz, float* out_zz) {
  const float a = xx;
  const float b = xy;
  const float c = xz;
  const float d = yy;
  const float e = yz;
  const float f = zz;

  const float det = a * (d * f - e * e) - b * (b * f - c * e) + c * (b * e - c * d);
  if (std::fabs(det) < 1e-9f) {
    return false;
  }
  const float inv_det = 1.0f / det;

  *out_xx = (d * f - e * e) * inv_det;
  *out_xy = (c * e - b * f) * inv_det;
  *out_xz = (b * e - c * d) * inv_det;
  *out_yy = (a * f - c * c) * inv_det;
  *out_yz = (c * b - a * e) * inv_det;
  *out_zz = (a * d - b * b) * inv_det;
  return true;
}

void dominantEigenvectorFromSym3x3(float xx, float xy, float xz,
                                   float yy, float yz, float zz,
                                   float* out_x, float* out_y, float* out_z) {
  float vx = 1.0f;
  float vy = 0.0f;
  float vz = 0.0f;
  for (int i = 0; i < 4; ++i) {
    const float nx = xx * vx + xy * vy + xz * vz;
    const float ny = xy * vx + yy * vy + yz * vz;
    const float nz = xz * vx + yz * vy + zz * vz;
    const float norm = std::sqrt(nx * nx + ny * ny + nz * nz);
    if (norm < 1e-9f || !std::isfinite(norm)) {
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

}  // namespace

bool buildVoxelGridIndex(const PointsSoAHost& points, float voxel_size, VoxelGridIndexHost* out) {
  if (!out || points.n == 0) {
    return false;
  }

  float min_x = std::numeric_limits<float>::max();
  float min_y = std::numeric_limits<float>::max();
  float min_z = std::numeric_limits<float>::max();
  float max_x = std::numeric_limits<float>::lowest();
  float max_y = std::numeric_limits<float>::lowest();
  float max_z = std::numeric_limits<float>::lowest();

  for (int i = 0; i < points.n; ++i) {
    min_x = std::min(min_x, points.x[i]);
    min_y = std::min(min_y, points.y[i]);
    min_z = std::min(min_z, points.z[i]);
    max_x = std::max(max_x, points.x[i]);
    max_y = std::max(max_y, points.y[i]);
    max_z = std::max(max_z, points.z[i]);
  }

  const int dim_x = static_cast<int>(std::floor((max_x - min_x) / voxel_size)) + 1;
  const int dim_y = static_cast<int>(std::floor((max_y - min_y) / voxel_size)) + 1;
  const int dim_z = static_cast<int>(std::floor((max_z - min_z) / voxel_size)) + 1;

  if (dim_x <= 0 || dim_y <= 0 || dim_z <= 0) {
    return false;
  }

  const long long num_voxels = static_cast<long long>(dim_x)
      * static_cast<long long>(dim_y)
      * static_cast<long long>(dim_z);
  if (num_voxels <= 0 || num_voxels > kMaxVoxels) {
    return false;
  }

  out->voxel_size = voxel_size;
  out->min_bound = {min_x, min_y, min_z};
  out->dims = {dim_x, dim_y, dim_z};
  out->voxel_offsets.assign(static_cast<size_t>(num_voxels) + 1, 0);
  out->point_indices.resize(points.n);

  std::vector<int> voxel_ids(points.n, 0);
  for (int i = 0; i < points.n; ++i) {
    const int ix = static_cast<int>(std::floor((points.x[i] - min_x) / voxel_size));
    const int iy = static_cast<int>(std::floor((points.y[i] - min_y) / voxel_size));
    const int iz = static_cast<int>(std::floor((points.z[i] - min_z) / voxel_size));
    const int id = flattenIndex(ix, iy, iz, out->dims);
    voxel_ids[i] = id;
    out->voxel_offsets[id + 1] += 1;
  }

  for (int i = 1; i <= num_voxels; ++i) {
    out->voxel_offsets[static_cast<size_t>(i)] += out->voxel_offsets[static_cast<size_t>(i - 1)];
  }

  std::vector<int> cursor = out->voxel_offsets;
  for (int i = 0; i < points.n; ++i) {
    const int id = voxel_ids[i];
    const int pos = cursor[id]++;
    out->point_indices[pos] = i;
  }

  return true;
}

bool buildVoxelGridStats(const PointsSoAHost& points,
                         float voxel_size,
                         int min_points_per_voxel,
                         float regularization,
                         VoxelGridStatsHost* out) {
  if (!out || points.n == 0) {
    return false;
  }

  VoxelGridIndexHost index;
  if (!buildVoxelGridIndex(points, voxel_size, &index)) {
    return false;
  }

  const long long num_voxels = static_cast<long long>(index.dims.x)
      * static_cast<long long>(index.dims.y)
      * static_cast<long long>(index.dims.z);
  if (num_voxels <= 0 || num_voxels > kMaxVoxels) {
    return false;
  }
  out->voxel_size = voxel_size;
  out->min_bound = index.min_bound;
  out->dims = index.dims;
  const size_t count = static_cast<size_t>(num_voxels);
  out->count.assign(count, 0);
  out->mean_x.assign(count, 0.0f);
  out->mean_y.assign(count, 0.0f);
  out->mean_z.assign(count, 0.0f);
  out->normal_x.assign(count, 0.0f);
  out->normal_y.assign(count, 0.0f);
  out->normal_z.assign(count, 0.0f);
  out->cov_xx.assign(count, 0.0f);
  out->cov_xy.assign(count, 0.0f);
  out->cov_xz.assign(count, 0.0f);
  out->cov_yy.assign(count, 0.0f);
  out->cov_yz.assign(count, 0.0f);
  out->cov_zz.assign(count, 0.0f);
  out->inv_xx.assign(count, 0.0f);
  out->inv_xy.assign(count, 0.0f);
  out->inv_xz.assign(count, 0.0f);
  out->inv_yy.assign(count, 0.0f);
  out->inv_yz.assign(count, 0.0f);
  out->inv_zz.assign(count, 0.0f);

  for (int v = 0; v < static_cast<int>(num_voxels); ++v) {
    const int start = index.voxel_offsets[v];
    const int end = index.voxel_offsets[v + 1];
    const int count = end - start;
    out->count[v] = count;
    if (count < min_points_per_voxel) {
      continue;
    }

    float sum_x = 0.0f;
    float sum_y = 0.0f;
    float sum_z = 0.0f;
    for (int i = start; i < end; ++i) {
      const int idx = index.point_indices[i];
      sum_x += points.x[idx];
      sum_y += points.y[idx];
      sum_z += points.z[idx];
    }
    const float inv_count = 1.0f / static_cast<float>(count);
    const float mean_x = sum_x * inv_count;
    const float mean_y = sum_y * inv_count;
    const float mean_z = sum_z * inv_count;
    out->mean_x[v] = mean_x;
    out->mean_y[v] = mean_y;
    out->mean_z[v] = mean_z;

    float c_xx = 0.0f;
    float c_xy = 0.0f;
    float c_xz = 0.0f;
    float c_yy = 0.0f;
    float c_yz = 0.0f;
    float c_zz = 0.0f;
    for (int i = start; i < end; ++i) {
      const int idx = index.point_indices[i];
      const float dx = points.x[idx] - mean_x;
      const float dy = points.y[idx] - mean_y;
      const float dz = points.z[idx] - mean_z;
      c_xx += dx * dx;
      c_xy += dx * dy;
      c_xz += dx * dz;
      c_yy += dy * dy;
      c_yz += dy * dz;
      c_zz += dz * dz;
    }
    c_xx = c_xx * inv_count + regularization;
    c_xy = c_xy * inv_count;
    c_xz = c_xz * inv_count;
    c_yy = c_yy * inv_count + regularization;
    c_yz = c_yz * inv_count;
    c_zz = c_zz * inv_count + regularization;

    out->cov_xx[v] = c_xx;
    out->cov_xy[v] = c_xy;
    out->cov_xz[v] = c_xz;
    out->cov_yy[v] = c_yy;
    out->cov_yz[v] = c_yz;
    out->cov_zz[v] = c_zz;

    float inv_xx, inv_xy, inv_xz, inv_yy, inv_yz, inv_zz;
    if (invertSymmetric3x3(c_xx, c_xy, c_xz, c_yy, c_yz, c_zz,
                           &inv_xx, &inv_xy, &inv_xz,
                           &inv_yy, &inv_yz, &inv_zz)) {
      out->inv_xx[v] = inv_xx;
      out->inv_xy[v] = inv_xy;
      out->inv_xz[v] = inv_xz;
      out->inv_yy[v] = inv_yy;
      out->inv_yz[v] = inv_yz;
      out->inv_zz[v] = inv_zz;
      float nx = 0.0f, ny = 0.0f, nz = 0.0f;
      dominantEigenvectorFromSym3x3(inv_xx, inv_xy, inv_xz, inv_yy, inv_yz, inv_zz, &nx, &ny, &nz);
      out->normal_x[v] = nx;
      out->normal_y[v] = ny;
      out->normal_z[v] = nz;
    }
  }

  return true;
}

void VoxelGridIndexDevice::upload(const VoxelGridIndexHost& host, cudaStream_t stream) {
  voxel_size = host.voxel_size;
  min_bound = host.min_bound;
  dims = host.dims;
  const size_t offsets_bytes = sizeof(int) * host.voxel_offsets.size();
  const size_t indices_bytes = sizeof(int) * host.point_indices.size();
  CUDA_CHECK(cudaMalloc(&voxel_offsets, offsets_bytes));
  CUDA_CHECK(cudaMalloc(&point_indices, indices_bytes));
  CUDA_CHECK(cudaMemcpyAsync(voxel_offsets, host.voxel_offsets.data(), offsets_bytes,
                             cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(point_indices, host.point_indices.data(), indices_bytes,
                             cudaMemcpyHostToDevice, stream));
}

void VoxelGridIndexDevice::free() {
  if (voxel_offsets) CUDA_CHECK(cudaFree(voxel_offsets));
  if (point_indices) CUDA_CHECK(cudaFree(point_indices));
  if (sorted_x) CUDA_CHECK(cudaFree(sorted_x));
  if (sorted_y) CUDA_CHECK(cudaFree(sorted_y));
  if (sorted_z) CUDA_CHECK(cudaFree(sorted_z));
  voxel_offsets = nullptr;
  point_indices = nullptr;
  sorted_x = nullptr;
  sorted_y = nullptr;
  sorted_z = nullptr;
}

void VoxelGridStatsDevice::upload(const VoxelGridStatsHost& host, cudaStream_t stream) {
  voxel_size = host.voxel_size;
  min_bound = host.min_bound;
  dims = host.dims;
  const size_t num = host.count.size();
  const size_t bytes_i = sizeof(int) * num;
  const size_t bytes_f = sizeof(float) * num;

  CUDA_CHECK(cudaMalloc(&count, bytes_i));
  CUDA_CHECK(cudaMalloc(&mean_x, bytes_f));
  CUDA_CHECK(cudaMalloc(&mean_y, bytes_f));
  CUDA_CHECK(cudaMalloc(&mean_z, bytes_f));
  CUDA_CHECK(cudaMalloc(&normal_x, bytes_f));
  CUDA_CHECK(cudaMalloc(&normal_y, bytes_f));
  CUDA_CHECK(cudaMalloc(&normal_z, bytes_f));
  CUDA_CHECK(cudaMalloc(&cov_xx, bytes_f));
  CUDA_CHECK(cudaMalloc(&cov_xy, bytes_f));
  CUDA_CHECK(cudaMalloc(&cov_xz, bytes_f));
  CUDA_CHECK(cudaMalloc(&cov_yy, bytes_f));
  CUDA_CHECK(cudaMalloc(&cov_yz, bytes_f));
  CUDA_CHECK(cudaMalloc(&cov_zz, bytes_f));
  CUDA_CHECK(cudaMalloc(&inv_xx, bytes_f));
  CUDA_CHECK(cudaMalloc(&inv_xy, bytes_f));
  CUDA_CHECK(cudaMalloc(&inv_xz, bytes_f));
  CUDA_CHECK(cudaMalloc(&inv_yy, bytes_f));
  CUDA_CHECK(cudaMalloc(&inv_yz, bytes_f));
  CUDA_CHECK(cudaMalloc(&inv_zz, bytes_f));

  CUDA_CHECK(cudaMemcpyAsync(count, host.count.data(), bytes_i, cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(mean_x, host.mean_x.data(), bytes_f, cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(mean_y, host.mean_y.data(), bytes_f, cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(mean_z, host.mean_z.data(), bytes_f, cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(normal_x, host.normal_x.data(), bytes_f, cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(normal_y, host.normal_y.data(), bytes_f, cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(normal_z, host.normal_z.data(), bytes_f, cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(cov_xx, host.cov_xx.data(), bytes_f, cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(cov_xy, host.cov_xy.data(), bytes_f, cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(cov_xz, host.cov_xz.data(), bytes_f, cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(cov_yy, host.cov_yy.data(), bytes_f, cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(cov_yz, host.cov_yz.data(), bytes_f, cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(cov_zz, host.cov_zz.data(), bytes_f, cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(inv_xx, host.inv_xx.data(), bytes_f, cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(inv_xy, host.inv_xy.data(), bytes_f, cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(inv_xz, host.inv_xz.data(), bytes_f, cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(inv_yy, host.inv_yy.data(), bytes_f, cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(inv_yz, host.inv_yz.data(), bytes_f, cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(inv_zz, host.inv_zz.data(), bytes_f, cudaMemcpyHostToDevice, stream));
}

void VoxelGridStatsDevice::free() {
  if (count) CUDA_CHECK(cudaFree(count));
  if (mean_x) CUDA_CHECK(cudaFree(mean_x));
  if (mean_y) CUDA_CHECK(cudaFree(mean_y));
  if (mean_z) CUDA_CHECK(cudaFree(mean_z));
  if (normal_x) CUDA_CHECK(cudaFree(normal_x));
  if (normal_y) CUDA_CHECK(cudaFree(normal_y));
  if (normal_z) CUDA_CHECK(cudaFree(normal_z));
  if (cov_xx) CUDA_CHECK(cudaFree(cov_xx));
  if (cov_xy) CUDA_CHECK(cudaFree(cov_xy));
  if (cov_xz) CUDA_CHECK(cudaFree(cov_xz));
  if (cov_yy) CUDA_CHECK(cudaFree(cov_yy));
  if (cov_yz) CUDA_CHECK(cudaFree(cov_yz));
  if (cov_zz) CUDA_CHECK(cudaFree(cov_zz));
  if (inv_xx) CUDA_CHECK(cudaFree(inv_xx));
  if (inv_xy) CUDA_CHECK(cudaFree(inv_xy));
  if (inv_xz) CUDA_CHECK(cudaFree(inv_xz));
  if (inv_yy) CUDA_CHECK(cudaFree(inv_yy));
  if (inv_yz) CUDA_CHECK(cudaFree(inv_yz));
  if (inv_zz) CUDA_CHECK(cudaFree(inv_zz));
  count = nullptr;
  mean_x = mean_y = mean_z = nullptr;
  normal_x = normal_y = normal_z = nullptr;
  cov_xx = cov_xy = cov_xz = cov_yy = cov_yz = cov_zz = nullptr;
  inv_xx = inv_xy = inv_xz = inv_yy = inv_yz = inv_zz = nullptr;
}

}  // namespace cuda_icp_ndt
