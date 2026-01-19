#pragma once

#include <Eigen/Core>

namespace cuda_icp_ndt {

inline Eigen::Matrix3f skew(const Eigen::Vector3f& v) {
  Eigen::Matrix3f m;
  m << 0.0f, -v.z(), v.y(),
       v.z(), 0.0f, -v.x(),
       -v.y(), v.x(), 0.0f;
  return m;
}

inline Eigen::Matrix4f se3Exp(const Eigen::Matrix<float, 6, 1>& xi) {
  Eigen::Vector3f w = xi.tail<3>();
  Eigen::Vector3f v = xi.head<3>();
  float theta = w.norm();

  Eigen::Matrix3f R = Eigen::Matrix3f::Identity();
  Eigen::Matrix3f V = Eigen::Matrix3f::Identity();

  if (theta > 1e-6f) {
    Eigen::Matrix3f W = skew(w / theta);
    R = Eigen::Matrix3f::Identity()
        + std::sin(theta) * W
        + (1.0f - std::cos(theta)) * (W * W);
    V = Eigen::Matrix3f::Identity()
        + (1.0f - std::cos(theta)) / theta * W
        + (theta - std::sin(theta)) / theta * (W * W);
  }

  Eigen::Matrix4f T = Eigen::Matrix4f::Identity();
  T.block<3,3>(0,0) = R;
  T.block<3,1>(0,3) = V * v;
  return T;
}

}  // namespace cuda_icp_ndt
