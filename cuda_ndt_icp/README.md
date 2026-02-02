# cuda_icp_ndt

Native CUDA reference implementations of ICP, GICP, and NDT for 3D point clouds.

This project is intentionally written as a **clean CUDA-first reference** with explicit data layout, stream usage, and memory management. It is not a drop-in replacement for production NDT/GICP libraries; it is a readable, auditable CUDA baseline you can extend.

## Build

```bash
mkdir -p build
cd build
cmake .. -DCUDA_ICP_NDT_BUILD_EXAMPLES=ON
cmake --build . -j
```

## Layout

```
cuda_icp_ndt/
  include/cuda_icp_ndt/  # public headers
  src/                   # CUDA/C++ implementations
  docs/                  # design + API notes
  examples/              # minimal example
```

## Notes

- Data layout is **SoA** (structure-of-arrays) by default for coalesced global memory access.
- All GPU work uses **explicit streams**; no hidden default-stream synchronization.
- Host-side voxel grid building is used to keep GPU code compact and predictable.

See `docs/design.md` for detailed design and algorithm notes.
cuda ndt icp
