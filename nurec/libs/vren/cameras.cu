// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "utils.h"

#include <vren/cameras.cuh>
#include <vren/overload_visitor.h>

#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

#include <cstring>

void inline __device__ store(torch::TensorAccessor<float, 1, torch::RestrictPtrTraits, int32_t> pose_accessor, Pose3 const& pose) {
    // Helper function to store an encoded 3d pose in a tensor accessor
    pose_accessor[0] = pose.t.x;
    pose_accessor[1] = pose.t.y;
    pose_accessor[2] = pose.t.z;
    pose_accessor[3] = pose.q.x;
    pose_accessor[4] = pose.q.y;
    pose_accessor[5] = pose.q.z;
    pose_accessor[6] = pose.q.w;
}

void inline __device__ store(torch::TensorAccessor<float, 1, torch::RestrictPtrTraits, int32_t> point2_accessor, float2 const& point) {
    // Helper function to store an encoded 2d point a tensor accessor
    point2_accessor[0] = point.x;
    point2_accessor[1] = point.y;
}

void inline __device__ store(torch::TensorAccessor<float, 1, torch::RestrictPtrTraits, int32_t> ray_accessor, Ray3 const& ray) {
    // Helper function to store an encoded 3d ray a tensor accessor
    ray_accessor[0] = ray.org.x;
    ray_accessor[1] = ray.org.y;
    ray_accessor[2] = ray.org.z;
    ray_accessor[3] = ray.dir.x;
    ray_accessor[4] = ray.dir.y;
    ray_accessor[5] = ray.dir.z;
}

template <class CameraModel>
__global__ void camera_rays_to_image_points_kernel(
    CameraModel camera_model,
    torch::PackedTensorAccessor32<float, 2, torch::RestrictPtrTraits> const cam_rays,
    torch::PackedTensorAccessor32<float, 2, torch::RestrictPtrTraits> image_points,
    torch::PackedTensorAccessor32<bool, 1, torch::RestrictPtrTraits> valid_flag) {

    auto const ray_idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (ray_idx >= cam_rays.size(0))
        // Ray does not exist
        return;

    auto const cam_ray              = cam_rays[ray_idx];
    auto const [image_point, valid] = camera_model.camera_ray_to_image_point(make_float3(cam_ray[0],
                                                                                         cam_ray[1],
                                                                                         cam_ray[2]));

    auto local_image_point = image_points[ray_idx];
    local_image_point[0]   = image_point.x;
    local_image_point[1]   = image_point.y;

    valid_flag[ray_idx] = valid;
}

std::tuple<torch::Tensor, torch::Tensor> camera_rays_to_image_points_cu(
    CameraModelParametersVariant const camera_model_parameters,
    torch::Tensor const cam_rays) {
    auto const cam_rays_arg = torch::TensorArg{cam_rays, "cam_rays", 1};

    torch::checkAllContiguous(__func__, {cam_rays_arg});

    auto const N_rays = cam_rays.size(0);

    torch::checkSize(__func__, cam_rays_arg, {N_rays, 3});

    auto image_points = torch::zeros({N_rays, 2}, cam_rays.options());
    auto valid_flag   = torch::zeros({N_rays}, cam_rays.options().dtype(torch::kBool));

    auto launchKernel = [&](auto const& camera_model) {
        auto const threads = dim3(256);
        auto const blocks  = dim3((N_rays + threads.x - 1) / threads.x);
        auto const stream  = c10::cuda::getCurrentCUDAStream().stream();

        camera_rays_to_image_points_kernel<<<blocks, threads, 0, stream>>>(
            camera_model,
            cam_rays.packed_accessor32<float, 2, torch::RestrictPtrTraits>(),
            image_points.packed_accessor32<float, 2, torch::RestrictPtrTraits>(),
            valid_flag.packed_accessor32<bool, 1, torch::RestrictPtrTraits>());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    };

    std::visit(
        OverloadVisitor{
            [&](OpenCVPinholeCameraModelParameters const& params) { launchKernel(OpenCVPinholeCameraModel(params)); },
            [&](OpenCVFisheyeCameraModelParameters const& params) { launchKernel(OpenCVFisheyeCameraModel(params)); },
            [&](FThetaCameraModelParameters const& params) { launchKernel(FThetaCameraModel(params)); },
        },
        camera_model_parameters);

    return {image_points, valid_flag};
}

template <size_t N_ROLLING_SHUTTER_ITERATIONS, class CameraModel>
__global__ void world_points_to_image_points_shutter_pose_kernel(
    CameraModel camera_model,
    RollingShutter rolling_shutter,
    torch::PackedTensorAccessor32<float, 2, torch::RestrictPtrTraits> const world_points,
    torch::PackedTensorAccessor32<float, 2, torch::RestrictPtrTraits> image_points,
    torch::PackedTensorAccessor32<bool, 1, torch::RestrictPtrTraits> valid_flag,
    torch::PackedTensorAccessor32<int64_t, 1, torch::RestrictPtrTraits> timestamps_us,
    torch::PackedTensorAccessor32<float, 2, torch::RestrictPtrTraits> T_world_sensors) {

    auto const point_idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (point_idx >= world_points.size(0))
        // Ray does not exist
        return;

    auto& local_valid_flag    = valid_flag[point_idx];
    auto& local_timestamp_us  = timestamps_us[point_idx];
    auto local_image_point    = image_points[point_idx];
    auto local_T_world_sensor = T_world_sensors[point_idx];

    auto const T_world_sensor_start = rolling_shutter.pose_start();
    auto const T_world_sensor_end   = rolling_shutter.pose_end();

    auto const local_world_point = world_points[point_idx];
    auto const world_point       = make_float3(local_world_point[0], local_world_point[1], local_world_point[2]);

    // Always perform transformation using start pose
    auto const [image_point_start, valid_start] = camera_model.camera_ray_to_image_point(
        T_world_sensor_start.transform_point(world_point));

    if (camera_model.parameters.shutter_type == ShutterType::GLOBAL) {
        // Exit early if we have a global shutter sensor
        local_valid_flag   = valid_start;
        local_timestamp_us = rolling_shutter.timestamp_start_us();
        store(local_image_point, image_point_start);
        store(local_T_world_sensor, T_world_sensor_start);
        return;
    }

    // Do initial transformations using both start and end poses to determine all candidate
    // points and take union of valid projections as iteration starting points
    auto const [image_point_end, valid_end] = camera_model.camera_ray_to_image_point(
        T_world_sensor_end.transform_point(world_point));

    // This selection prefers points at the start-of-frame pose over end-of-frame points
    // - the optimization will determine the final timestamp for each point
    auto init_image_point = float2{};
    if (valid_start) {
        init_image_point = image_point_start;
    } else if (valid_end) {
        init_image_point = image_point_end;
    } else {
        // No valid projection at start or finish -> mark point as invalid. Still
        // return projection result at end of frame to be consistent with ncore, as
        // this will be condensed at the python interface level
        local_valid_flag   = false;
        local_timestamp_us = rolling_shutter.timestamp_end_us();
        store(local_image_point, image_point_end);
        store(local_T_world_sensor, T_world_sensor_end);
        return;
    }

    // Compute the new timestamp and project again
    auto image_points_rs_prev = init_image_point;
    auto valid_rs_prev        = true;
    auto relative_frame_time  = float{};
    auto T_world_sensor_rs    = Pose3{};

#pragma unroll
    for (auto j = 0; j < N_ROLLING_SHUTTER_ITERATIONS; ++j) {
        relative_frame_time = camera_model.shutter_relative_frame_time(image_points_rs_prev);
        T_world_sensor_rs   = rolling_shutter.interpolate_shutter_pose(relative_frame_time);

        auto const [image_point_rs, valid_rs] = camera_model.camera_ray_to_image_point(
            T_world_sensor_rs.transform_point(world_point));
        image_points_rs_prev = image_point_rs;
        valid_rs_prev        = valid_rs;
    }

    local_valid_flag   = valid_rs_prev;
    local_timestamp_us = rolling_shutter.interpolate_timestamps_us(relative_frame_time);

    store(local_image_point, image_points_rs_prev);
    store(local_T_world_sensor, T_world_sensor_rs);
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> world_points_to_image_points_shutter_pose_cu(
    CameraModelParametersVariant const camera_model_parameters,
    RollingShutterParameters const rolling_shutter_parameters,
    torch::Tensor const world_points) {
    auto const world_points_arg = torch::TensorArg{world_points, "world_points", 1};

    torch::checkAllContiguous(__func__, {world_points_arg});

    auto const N_rays = world_points.size(0);

    torch::checkSize(__func__, world_points_arg, {N_rays, 3});

    auto image_points    = torch::zeros({N_rays, 2}, world_points.options());
    auto valid_flag      = torch::zeros({N_rays}, world_points.options().dtype(torch::kBool));
    auto timestamps_us   = torch::zeros({N_rays}, world_points.options().dtype(torch::kInt64));
    auto T_world_sensors = torch::zeros({N_rays, 7}, world_points.options());

    // fixed number of rolling-shutter iterations - same as in NCore
    auto constexpr N_ROLLING_SHUTTER_ITERATIONS = 10;

    auto const rolling_shutter = RollingShutter(rolling_shutter_parameters);

    auto launchKernel = [&](auto const& camera_model) {
        auto const threads = dim3(256);
        auto const blocks  = dim3((N_rays + threads.x - 1) / threads.x);
        auto const stream  = c10::cuda::getCurrentCUDAStream().stream();

        world_points_to_image_points_shutter_pose_kernel<N_ROLLING_SHUTTER_ITERATIONS><<<blocks, threads, 0, stream>>>(
            camera_model, rolling_shutter,
            world_points.packed_accessor32<float, 2, torch::RestrictPtrTraits>(),
            image_points.packed_accessor32<float, 2, torch::RestrictPtrTraits>(),
            valid_flag.packed_accessor32<bool, 1, torch::RestrictPtrTraits>(),
            timestamps_us.packed_accessor32<int64_t, 1, torch::RestrictPtrTraits>(),
            T_world_sensors.packed_accessor32<float, 2, torch::RestrictPtrTraits>());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    };

    std::visit(
        OverloadVisitor{
            [&](OpenCVPinholeCameraModelParameters const& params) { launchKernel(OpenCVPinholeCameraModel(params)); },
            [&](OpenCVFisheyeCameraModelParameters const& params) { launchKernel(OpenCVFisheyeCameraModel(params)); },
            [&](FThetaCameraModelParameters const& params) { launchKernel(FThetaCameraModel(params)); },
        },
        camera_model_parameters);

    return {image_points, valid_flag, timestamps_us, T_world_sensors};
}

// Kernel that reads rolling shutter parameters from tensor global memory
template <class CameraModel>
__global__ void image_points_to_world_points_shutter_pose_kernel(
    CameraModel camera_model,
    torch::PackedTensorAccessor32<float, 2, torch::RestrictPtrTraits> const T_sensor_worlds, // (2, 7) tquat poses
    torch::PackedTensorAccessor32<int64_t, 1, torch::RestrictPtrTraits> const timestamps_us, // (2,) timestamps
    torch::PackedTensorAccessor32<float, 2, torch::RestrictPtrTraits> const image_points,
    torch::PackedTensorAccessor32<float, 2, torch::RestrictPtrTraits> rays,
    torch::PackedTensorAccessor32<int64_t, 1, torch::RestrictPtrTraits> ray_timestamps_us,
    torch::PackedTensorAccessor32<float, 2, torch::RestrictPtrTraits> ray_T_sensor_worlds) {

    auto const point_idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (point_idx >= image_points.size(0))
        return; // Point does not exist

    auto const local_image_point = image_points[point_idx];
    auto const image_point       = make_float2(local_image_point[0], local_image_point[1]);

    // Read poses from tensor (they are already T_sensor_world, no inversion needed)
    auto const T_sensor_world_start_tquat = T_sensor_worlds[0];
    auto const T_sensor_world_end_tquat   = T_sensor_worlds[1];

    Pose3 const T_sensor_world_start{
        make_float3(T_sensor_world_start_tquat[0], T_sensor_world_start_tquat[1], T_sensor_world_start_tquat[2]),
        make_float4(T_sensor_world_start_tquat[3], T_sensor_world_start_tquat[4], T_sensor_world_start_tquat[5], T_sensor_world_start_tquat[6])};
    Pose3 const T_sensor_world_end{
        make_float3(T_sensor_world_end_tquat[0], T_sensor_world_end_tquat[1], T_sensor_world_end_tquat[2]),
        make_float4(T_sensor_world_end_tquat[3], T_sensor_world_end_tquat[4], T_sensor_world_end_tquat[5], T_sensor_world_end_tquat[6])};

    // Read timestamps
    std::array<uint64_t, 2> timestamps_array = {static_cast<uint64_t>(timestamps_us[0]), static_cast<uint64_t>(timestamps_us[1])};

    auto const [ray, ray_timestamp_us, ray_T_sensor_world] =
        camera_model.image_point_to_world_ray_shutter_pose(
            image_point, T_sensor_world_start, T_sensor_world_end, timestamps_array);

    store(rays[point_idx], ray);

    ray_timestamps_us[point_idx] = ray_timestamp_us;

    store(ray_T_sensor_worlds[point_idx], ray_T_sensor_world);
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> image_points_to_world_points_shutter_pose_cu(
    CameraModelParametersVariant const camera_model_parameters,
    torch::Tensor const T_sensor_worlds, // (2, 7) tensor with tquat poses
    torch::Tensor const timestamps_us,   // (2,) tensor with int64 timestamps
    torch::Tensor const image_points) {
    auto const image_points_arg    = torch::TensorArg{image_points, "image_points", 1};
    auto const T_sensor_worlds_arg = torch::TensorArg{T_sensor_worlds, "T_sensor_worlds", 2};
    auto const timestamps_us_arg   = torch::TensorArg{timestamps_us, "timestamps_us", 3};

    torch::checkAllContiguous(__func__, {image_points_arg, T_sensor_worlds_arg, timestamps_us_arg});

    auto const N_points = image_points.size(0);

    torch::checkSize(__func__, image_points_arg, {N_points, 2});
    torch::checkSize(__func__, T_sensor_worlds_arg, {2, 7});
    torch::checkSize(__func__, timestamps_us_arg, {2});

    // Allocate output tensors
    auto world_rays                = torch::zeros({N_points, 6}, image_points.options());
    auto world_ray_timestamps_us   = torch::zeros({N_points}, image_points.options().dtype(torch::kInt64));
    auto world_ray_T_sensor_worlds = torch::zeros({N_points, 7}, image_points.options());

    auto launchKernel = [&](auto const& camera_model) {
        auto const threads = dim3(256);
        auto const blocks  = dim3((N_points + threads.x - 1) / threads.x);
        auto const stream  = c10::cuda::getCurrentCUDAStream().stream();

        image_points_to_world_points_shutter_pose_kernel<<<blocks, threads, 0, stream>>>(
            camera_model,
            T_sensor_worlds.packed_accessor32<float, 2, torch::RestrictPtrTraits>(),
            timestamps_us.packed_accessor32<int64_t, 1, torch::RestrictPtrTraits>(),
            image_points.packed_accessor32<float, 2, torch::RestrictPtrTraits>(),
            world_rays.packed_accessor32<float, 2, torch::RestrictPtrTraits>(),
            world_ray_timestamps_us.packed_accessor32<int64_t, 1, torch::RestrictPtrTraits>(),
            world_ray_T_sensor_worlds.packed_accessor32<float, 2, torch::RestrictPtrTraits>());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    };

    std::visit(
        OverloadVisitor{
            [&](OpenCVPinholeCameraModelParameters const& params) { launchKernel(OpenCVPinholeCameraModel(params)); },
            [&](OpenCVFisheyeCameraModelParameters const& params) { launchKernel(OpenCVFisheyeCameraModel(params)); },
            [&](FThetaCameraModelParameters const& params) { launchKernel(FThetaCameraModel(params)); },
        },
        camera_model_parameters);

    return {world_rays, world_ray_timestamps_us, world_ray_T_sensor_worlds};
}

namespace {

// Generate pixel-center world rays and shutter timestamps for each camera row.
template <class CameraModel>
__global__ void generate_world_rays_shutter_pose_batch_kernel(
    CameraModel const* camera_models,
    torch::PackedTensorAccessor32<float, 3, torch::RestrictPtrTraits> const poses,
    torch::PackedTensorAccessor32<int64_t, 2, torch::RestrictPtrTraits> const timestamps,
    torch::PackedTensorAccessor32<float, 3, torch::RestrictPtrTraits> rays,
    torch::PackedTensorAccessor32<int64_t, 2, torch::RestrictPtrTraits> ray_timestamps) {
    auto const camera_idx = blockIdx.y;
    auto const point_idx  = blockIdx.x * blockDim.x + threadIdx.x;
    if (point_idx >= rays.size(1))
        return;

    auto const& model      = camera_models[camera_idx];
    auto const width       = model.parameters.resolution[0];
    auto const image_point = make_float2(
        static_cast<float>(point_idx % width) + .5f,
        static_cast<float>(point_idx / width) + .5f);
    auto const start = poses[camera_idx][0];
    auto const end   = poses[camera_idx][1];
    Pose3 const start_pose{
        make_float3(start[0], start[1], start[2]),
        make_float4(start[3], start[4], start[5], start[6])};
    Pose3 const end_pose{
        make_float3(end[0], end[1], end[2]),
        make_float4(end[3], end[4], end[5], end[6])};
    std::array<uint64_t, 2> const times = {
        static_cast<uint64_t>(timestamps[camera_idx][0]),
        static_cast<uint64_t>(timestamps[camera_idx][1])};

    // Reuse exactly the single-camera lens, shutter interpolation and ray math.
    auto const [ray, timestamp, pose] =
        model.image_point_to_world_ray_shutter_pose(image_point, start_pose, end_pose, times);
    store(rays[camera_idx][point_idx], ray);
    ray_timestamps[camera_idx][point_idx] = timestamp;
}

// Upload this call's calibration and allocate camera-major ray/timestamp outputs.
template <class Parameters, class CameraModel>
std::tuple<torch::Tensor, torch::Tensor> launch_world_rays_batch(
    std::vector<CameraModelParametersVariant> const& parameters,
    torch::Tensor const& poses,
    torch::Tensor const& timestamps,
    int64_t n_points) {
    auto const batch_size = static_cast<int64_t>(parameters.size());
    // Constructors copy host lens fields and windshield coefficients into inline device storage.
    // parameters.external_distortion_parameters and its host vectors are not part of CameraModel.
    static_assert(std::is_trivially_copyable_v<CameraModel>, "CUDA camera tables require trivially copyable device models");
    auto models_cpu = torch::empty(
        {batch_size * static_cast<int64_t>(sizeof(CameraModel))},
        torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCPU).pinned_memory(true));
    for (int64_t camera_idx = 0; camera_idx < batch_size; ++camera_idx) {
        CameraModel const model(std::get<Parameters>(parameters[camera_idx]));
        std::memcpy(models_cpu.data_ptr<uint8_t>() + camera_idx * sizeof(CameraModel), &model, sizeof(CameraModel));
    }
    auto models_gpu     = models_cpu.to(poses.device(), true);
    auto rays           = torch::empty({batch_size, n_points, 6}, poses.options());
    auto ray_timestamps = torch::empty({batch_size, n_points}, timestamps.options());
    auto const threads  = dim3(256);
    auto const blocks   = dim3((n_points + threads.x - 1) / threads.x, batch_size);
    auto const stream   = c10::cuda::getCurrentCUDAStream().stream();
    generate_world_rays_shutter_pose_batch_kernel<<<blocks, threads, 0, stream>>>(
        reinterpret_cast<CameraModel const*>(models_gpu.data_ptr<uint8_t>()),
        poses.packed_accessor32<float, 3, torch::RestrictPtrTraits>(),
        timestamps.packed_accessor32<int64_t, 2, torch::RestrictPtrTraits>(),
        rays.packed_accessor32<float, 3, torch::RestrictPtrTraits>(),
        ray_timestamps.packed_accessor32<int64_t, 2, torch::RestrictPtrTraits>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {rays, ray_timestamps};
}

} // namespace

// Validate a uniform lens/resolution group and generate its rays on the current CUDA stream.
std::tuple<torch::Tensor, torch::Tensor> generate_world_rays_shutter_pose_batch_cu(
    std::vector<CameraModelParametersVariant> const& camera_model_parameters,
    torch::Tensor const& poses,
    torch::Tensor const& timestamps) {
    auto const batch_size = static_cast<int64_t>(camera_model_parameters.size());
    TORCH_CHECK(batch_size > 0 && batch_size <= 65535, "Camera ray batch must contain 1 through 65535 cameras");
    TORCH_CHECK(poses.is_cuda() && timestamps.is_cuda(), "Camera poses and timestamps must be CUDA tensors");
    TORCH_CHECK(poses.device() == timestamps.device(), "Camera poses and timestamps must share a CUDA device");
    TORCH_CHECK(poses.scalar_type() == torch::kFloat32, "Camera poses must be float32");
    TORCH_CHECK(timestamps.scalar_type() == torch::kInt64, "Camera timestamps must be int64");
    auto const poses_arg      = torch::TensorArg{poses, "poses", 2};
    auto const timestamps_arg = torch::TensorArg{timestamps, "timestamps", 3};
    torch::checkAllContiguous(__func__, {poses_arg, timestamps_arg});
    torch::checkSize(__func__, poses_arg, {batch_size, 2, 7});
    torch::checkSize(__func__, timestamps_arg, {batch_size, 2});
    c10::cuda::CUDAGuard guard(poses.device());

    auto const first_kind = camera_model_parameters.front().index();
    auto const resolution = std::visit(
        [](auto const& parameters) { return parameters.resolution; }, camera_model_parameters.front());
    TORCH_CHECK(resolution[0] > 0 && resolution[1] > 0, "Camera resolution must be positive");
    auto const n_points = static_cast<int64_t>(resolution[0] * resolution[1]);
    TORCH_CHECK(n_points <= std::numeric_limits<int32_t>::max() / (6 * batch_size),
                "Camera ray batch exceeds the tensor indexing limit");
    for (auto const& parameters : camera_model_parameters) {
        TORCH_CHECK(parameters.index() == first_kind, "Camera ray batches must use one lens model type");
        TORCH_CHECK(std::visit([&](auto const& p) { return p.resolution == resolution; }, parameters),
                    "Camera ray batches must have the same resolution");
    }

    return std::visit(
        OverloadVisitor{
            [&](OpenCVPinholeCameraModelParameters const&) {
                return launch_world_rays_batch<OpenCVPinholeCameraModelParameters, OpenCVPinholeCameraModel<>>(
                    camera_model_parameters, poses, timestamps, n_points);
            },
            [&](OpenCVFisheyeCameraModelParameters const&) {
                return launch_world_rays_batch<OpenCVFisheyeCameraModelParameters, OpenCVFisheyeCameraModel<>>(
                    camera_model_parameters, poses, timestamps, n_points);
            },
            [&](FThetaCameraModelParameters const&) {
                return launch_world_rays_batch<FThetaCameraModelParameters, FThetaCameraModel<>>(
                    camera_model_parameters, poses, timestamps, n_points);
            },
        },
        camera_model_parameters.front());
}

namespace {

// Select reusable calibration rows and evaluate each current view's pixel rays.
template <class CameraModel>
__global__ void generate_world_rays_from_camera_models_kernel(
    CameraModel const* camera_models,
    int64_t const model_count,
    torch::PackedTensorAccessor32<int64_t, 1, torch::RestrictPtrTraits> const model_indices,
    torch::PackedTensorAccessor32<float, 3, torch::RestrictPtrTraits> const poses,
    torch::PackedTensorAccessor32<int64_t, 2, torch::RestrictPtrTraits> const timestamps,
    torch::PackedTensorAccessor32<float, 3, torch::RestrictPtrTraits> rays,
    torch::PackedTensorAccessor32<int64_t, 2, torch::RestrictPtrTraits> ray_timestamps) {
    auto const camera_idx = blockIdx.y;
    auto const point_idx  = blockIdx.x * blockDim.x + threadIdx.x;
    if (point_idx >= rays.size(1))
        return;

    auto const model_idx = model_indices[camera_idx];
    CUDA_KERNEL_ASSERT(model_idx >= 0 && model_idx < model_count);
    auto const& model      = camera_models[model_idx];
    auto const width       = model.parameters.resolution[0];
    auto const image_point = make_float2(
        static_cast<float>(point_idx % width) + .5f,
        static_cast<float>(point_idx / width) + .5f);
    auto const start = poses[camera_idx][0];
    auto const end   = poses[camera_idx][1];
    Pose3 const start_pose{
        make_float3(start[0], start[1], start[2]),
        make_float4(start[3], start[4], start[5], start[6])};
    Pose3 const end_pose{
        make_float3(end[0], end[1], end[2]),
        make_float4(end[3], end[4], end[5], end[6])};
    std::array<uint64_t, 2> const times = {
        static_cast<uint64_t>(timestamps[camera_idx][0]),
        static_cast<uint64_t>(timestamps[camera_idx][1])};

    // Reuse exactly the single-camera lens, shutter interpolation and ray math.
    auto const [ray, timestamp, pose] =
        model.image_point_to_world_ray_shutter_pose(image_point, start_pose, end_pose, times);
    store(rays[camera_idx][point_idx], ray);
    ray_timestamps[camera_idx][point_idx] = timestamp;
}

// Return owning CUDA byte storage for fixed calibration, uploaded on the current stream.
template <class Parameters, class CameraModel>
CameraModelBatch upload_camera_models(
    std::vector<CameraModelParametersVariant> const& parameters,
    torch::Tensor const& reference,
    CameraModelKind const kind,
    int64_t const width,
    int64_t const height) {
    auto const count = static_cast<int64_t>(parameters.size());
    auto models_cpu  = torch::empty(
        {count, static_cast<int64_t>(sizeof(CameraModel))},
        torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCPU).pinned_memory(true));
    // Constructors copy host lens fields and windshield coefficients into inline device storage.
    // parameters.external_distortion_parameters and its host vectors are not part of CameraModel.
    static_assert(std::is_trivially_copyable_v<CameraModel>, "CUDA camera tables require trivially copyable device models");
    for (int64_t index = 0; index < count; ++index) {
        CameraModel const model(std::get<Parameters>(parameters[index]));
        std::memcpy(models_cpu.data_ptr<uint8_t>() + index * sizeof(CameraModel), &model, sizeof(CameraModel));
    }
    return CameraModelBatch{models_cpu.to(reference.device(), true), kind, width, height};
}

// Borrow the calibration pool and allocate fresh [views, pixels, 6] rays and [views, pixels] times.
template <class CameraModel>
std::tuple<torch::Tensor, torch::Tensor> launch_world_rays_from_camera_models(
    CameraModelBatch const& models,
    torch::Tensor const& indices,
    torch::Tensor const& poses,
    torch::Tensor const& timestamps) {
    TORCH_CHECK(models.storage.size(1) == sizeof(CameraModel), "Invalid camera model storage layout");
    auto const count    = indices.size(0);
    auto const n_points = models.width * models.height;
    auto rays           = torch::empty({count, n_points, 6}, poses.options());
    auto ray_timestamps = torch::empty({count, n_points}, timestamps.options());
    auto const threads  = dim3(256);
    auto const blocks   = dim3((n_points + threads.x - 1) / threads.x, count);
    auto const stream   = c10::cuda::getCurrentCUDAStream().stream();
    generate_world_rays_from_camera_models_kernel<<<blocks, threads, 0, stream>>>(
        reinterpret_cast<CameraModel const*>(models.storage.data_ptr<uint8_t>()),
        models.storage.size(0),
        indices.packed_accessor32<int64_t, 1, torch::RestrictPtrTraits>(),
        poses.packed_accessor32<float, 3, torch::RestrictPtrTraits>(),
        timestamps.packed_accessor32<int64_t, 2, torch::RestrictPtrTraits>(),
        rays.packed_accessor32<float, 3, torch::RestrictPtrTraits>(),
        ray_timestamps.packed_accessor32<int64_t, 2, torch::RestrictPtrTraits>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {rays, ray_timestamps};
}

} // namespace

// Validate and upload a uniform calibration pool to the reference tensor's CUDA device.
CameraModelBatch prepare_camera_models_cu(
    std::vector<CameraModelParametersVariant> const& camera_model_parameters,
    torch::Tensor const& reference) {
    auto const count = static_cast<int64_t>(camera_model_parameters.size());
    TORCH_CHECK(count > 0 && count <= 65535, "Camera model pools require 1 through 65535 calibrations");
    TORCH_CHECK(reference.is_cuda(), "Camera model pools require a CUDA reference tensor");
    c10::cuda::CUDAGuard guard(reference.device());
    auto const first_kind = camera_model_parameters.front().index();
    auto const resolution = std::visit(
        [](auto const& parameters) { return parameters.resolution; }, camera_model_parameters.front());
    auto const width  = static_cast<int64_t>(resolution[0]);
    auto const height = static_cast<int64_t>(resolution[1]);
    TORCH_CHECK(width > 0 && height > 0, "Camera resolution must be positive");
    TORCH_CHECK(width <= std::numeric_limits<int32_t>::max() / (6 * height),
                "Camera resolution exceeds the tensor indexing limit");
    for (auto const& parameters : camera_model_parameters) {
        TORCH_CHECK(parameters.index() == first_kind, "Camera model pools must use one lens model type");
        TORCH_CHECK(std::visit([&](auto const& p) { return p.resolution == resolution; }, parameters),
                    "Camera model pools must have the same resolution");
    }
    return std::visit(
        OverloadVisitor{
            [&](OpenCVPinholeCameraModelParameters const&) {
                return upload_camera_models<OpenCVPinholeCameraModelParameters, OpenCVPinholeCameraModel<>>(
                    camera_model_parameters, reference, CameraModelKind::Pinhole, width, height);
            },
            [&](OpenCVFisheyeCameraModelParameters const&) {
                return upload_camera_models<OpenCVFisheyeCameraModelParameters, OpenCVFisheyeCameraModel<>>(
                    camera_model_parameters, reference, CameraModelKind::Fisheye, width, height);
            },
            [&](FThetaCameraModelParameters const&) {
                return upload_camera_models<FThetaCameraModelParameters, FThetaCameraModel<>>(
                    camera_model_parameters, reference, CameraModelKind::FTheta, width, height);
            },
        },
        camera_model_parameters.front());
}

// Validate current view inputs, then dispatch ray generation using borrowed fixed calibration.
std::tuple<torch::Tensor, torch::Tensor> generate_world_rays_from_camera_models_cu(
    CameraModelBatch const& models,
    torch::Tensor const& indices,
    torch::Tensor const& poses,
    torch::Tensor const& timestamps) {
    TORCH_CHECK(models.storage.is_cuda() && indices.is_cuda() && poses.is_cuda() && timestamps.is_cuda(),
                "Camera models, indices, poses and timestamps must be CUDA tensors");
    TORCH_CHECK(models.storage.device() == poses.device() && indices.device() == poses.device() && timestamps.device() == poses.device(), "Camera ray inputs must share a CUDA device");
    TORCH_CHECK(models.storage.scalar_type() == torch::kUInt8 && models.storage.dim() == 2 && models.storage.size(0) > 0, "Camera model storage must have shape (C, model_bytes) and dtype uint8");
    TORCH_CHECK(poses.scalar_type() == torch::kFloat32, "Camera poses must be float32");
    TORCH_CHECK(indices.scalar_type() == torch::kInt64 && timestamps.scalar_type() == torch::kInt64,
                "Camera model indices and timestamps must be int64");
    TORCH_CHECK(indices.dim() == 1, "Camera model indices must have shape (B,)");
    auto const count    = indices.size(0);
    auto const n_points = models.width * models.height;
    TORCH_CHECK(count > 0 && count <= 65535, "Camera ray batches require 1 through 65535 cameras");
    TORCH_CHECK(n_points <= std::numeric_limits<int32_t>::max() / (6 * count),
                "Camera ray batch exceeds the tensor indexing limit");
    auto const models_arg     = torch::TensorArg{models.storage, "models", 1};
    auto const indices_arg    = torch::TensorArg{indices, "indices", 2};
    auto const poses_arg      = torch::TensorArg{poses, "poses", 3};
    auto const timestamps_arg = torch::TensorArg{timestamps, "timestamps", 4};
    torch::checkAllContiguous(__func__, {models_arg, indices_arg, poses_arg, timestamps_arg});
    torch::checkSize(__func__, poses_arg, {count, 2, 7});
    torch::checkSize(__func__, timestamps_arg, {count, 2});
    c10::cuda::CUDAGuard guard(poses.device());
    switch (models.kind) {
    case CameraModelKind::Pinhole:
        return launch_world_rays_from_camera_models<OpenCVPinholeCameraModel<>>(models, indices, poses, timestamps);
    case CameraModelKind::Fisheye:
        return launch_world_rays_from_camera_models<OpenCVFisheyeCameraModel<>>(models, indices, poses, timestamps);
    case CameraModelKind::FTheta:
        return launch_world_rays_from_camera_models<FThetaCameraModel<>>(models, indices, poses, timestamps);
    }
    TORCH_CHECK(false, "Unsupported camera model kind");
}
