// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Inference entrypoints included by collector.slang. Camera metadata columns
// describe ray offset, width,
// height, row/column stride, start/end/default-query/exposure, frustum/estimation flags.
// The conservative cull is the scalar kernel with camera-indexed tensor access.

[CUDAKernel]
[AutoPyBindCUDA]
void build_active_tracks_indices_camera_batch(
    TensorView<int32_t> output_active_tracks_indices,
    TensorView<int32_t> output_active_count,
    TensorView<float> tracks_poses,
    TensorView<int64_t> tracks_timestamps,
    TensorView<int32_t> tracks_packinfo,
    TensorView<float> cuboids_dimensions,
    TensorView<float> frustum_rays,
    TensorView<int64_t> camera_metadata,
    TensorView<float> frustum_margins,
) {
    let camera = cudaBlockIdx().y;
    if (camera_metadata.load(uint2(camera, 10)) == 0) return;
    let ray_offset = uint(camera_metadata.load(uint2(camera, 0)));
    let frustum_rays_width = int32_t(camera_metadata.load(uint2(camera, 1)));
    let frustum_rays_height = int32_t(camera_metadata.load(uint2(camera, 2)));
    let frame_start_timestamp = camera_metadata.load(uint2(camera, 5));
    let frame_end_timestamp = camera_metadata.load(uint2(camera, 6));
    let frustum_margin_rad = frustum_margins.load(camera);
    let nb_tracks = tracks_packinfo.size(0);
    let tid = cudaBlockIdx().x * cudaBlockDim().x + cudaThreadIdx().x;
    if (tid >= nb_tracks) {
        return;
    }

    let use_frustum = camera_metadata.load(uint2(camera, 9)) != 0;
    if (!track_intersects_time_frustum(
            tracks_poses, tracks_timestamps, tracks_packinfo, cuboids_dimensions,
            frustum_rays, tid, frame_start_timestamp, frame_end_timestamp,
            ray_offset, frustum_rays_height, frustum_rays_width, frustum_margin_rad, use_frustum)) {
        return;
    }

    // Survived all 4 plane tests. Claim a slot in the compact list.
    int32_t my_idx;
    output_active_count.InterlockedAdd(camera, int32_t(1), my_idx);
    output_active_tracks_indices[camera * nb_tracks + my_idx] = int32_t(tid);
}


// All lanes reduce one camera/track together, exactly as in the scalar masked
// kernel. Ray indices map the decimated image grid onto the original full rays.
[CUDAKernel]
[AutoPyBindCUDA]
void estimate_tracks_timestamps_camera_batch(
    TensorView<int64_t> output_sum_count,
    TensorView<float> rays,
    TensorView<int64_t> rays_timestamps,
    TensorView<float> tracks_poses,
    TensorView<int64_t> tracks_timestamps,
    TensorView<int32_t> tracks_packinfo,
    TensorView<float> cuboids_dimensions,
    TensorView<int32_t> active_tracks_indices,
    TensorView<int32_t> active_count,
    TensorView<int64_t> camera_metadata,
    no_diff uint blocks_per_camera,
) {
    let camera = cudaBlockIdx().y;
    let nb_active_tracks = uint(active_count.load(camera));
    if (nb_active_tracks == 0) return;
    let nb_tracks = uint(tracks_packinfo.size(0));
    let offset = uint(camera_metadata.load(uint2(camera, 0)));
    let width = uint(camera_metadata.load(uint2(camera, 1)));
    let height = uint(camera_metadata.load(uint2(camera, 2)));
    let row_stride = uint(camera_metadata.load(uint2(camera, 3)));
    let col_stride = uint(camera_metadata.load(uint2(camera, 4)));
    let sampled_width = (width + col_stride - 1) / col_stride;
    let sampled_height = (height + row_stride - 1) / row_stride;
    let nb_rays = sampled_width * sampled_height;
    let ray_blocks = (nb_rays + cudaBlockDim().x - 1) / cudaBlockDim().x;
    let work_count = nb_active_tracks * ray_blocks;
    let handler = ray_intersect::timestamps_estimation::SparseWaveReduceIntersectionHandler(
        output_sum_count, camera_metadata.load(uint2(camera, 7)));
    for (uint work = cudaBlockIdx().x; work < work_count; work += blocks_per_camera) {
        let active_idx = work % nb_active_tracks;
        let track_idx = uint(active_tracks_indices.load(camera * nb_tracks + active_idx));
        let local_ray = (work / nb_active_tracks) * cudaBlockDim().x + cudaThreadIdx().x;
        var result = makeTuple(float2(-1.0f), int64_t(0));
        if (local_ray < nb_rays) {
            let ray_idx = offset + (local_ray / sampled_width) * row_stride * width
                + (local_ray % sampled_width) * col_stride;
            result = ray_intersect::intersect_one_ray_with_one_track_geometry<ray_intersect::LieIntersectionStrategy>(
                ray_idx, track_idx, rays, rays_timestamps, tracks_poses, tracks_timestamps,
                tracks_packinfo, cuboids_dimensions);
        }
        handler.handle_intersection(result._0, camera * nb_tracks + track_idx, result._1);
    }
}

public struct CameraBatchTimestampsFetcher : ITimestampsFetcher {
    // Borrowed CUDA int64 [cameras * tracks, 2]: summed offsets in us and hit counts.
    public TensorView<int64_t> sums_and_counts;
    // Borrowed CUDA int64 metadata; column 7 holds each camera's default motion query in us.
    public TensorView<int64_t> camera_metadata;
    // Positive track count defining the camera-major flattened row layout.
    public uint tracks_per_camera;

    // Resolve ray hits or use frame start for global shutter, midpoint otherwise.
    int64_t fetch(no_diff uint track_idx) {
        let camera = track_idx / tracks_per_camera;
        let default_timestamp = camera_metadata.load(uint2(camera, 7));
        let count = sums_and_counts.load(uint2(track_idx, 1));
        return count > 0
            ? default_timestamp + sums_and_counts.load(uint2(track_idx, 0)) / count
            : default_timestamp;
    }
}

// Packinfo repeats owner indices, while output indices carry the camera. Poses,
// timestamps, SE(3) interpolation and endpoint tolerance are the scalar helpers.
[CUDAKernel]
[AutoPyBindCUDA]
void interpolate_tracks_poses_camera_batch(
    no_diff uint count,
    DiffTensorView output_poses,
    TensorView<bool> output_inside,
    TensorView<int64_t> output_resolved_timestamps,
    DiffTensorView tracks_poses,
    TensorView<int64_t> tracks_timestamps,
    TensorView<int32_t> tracks_packinfo,
    CameraBatchTimestampsFetcher timestamps,
    TensorView<int64_t> max_positive_timestamp_gap_us,
) {
    let tid = cudaBlockIdx().x * cudaBlockDim().x + cudaThreadIdx().x;
    if (tid >= count) return;
    let camera = tid / timestamps.tracks_per_camera;
    let exposure = timestamps.camera_metadata.load(uint2(camera, 8));
    fetch_tracks<CameraBatchTimestampsFetcher, PoseInterpolator>(
        output_poses, output_inside, output_resolved_timestamps, tracks_poses,
        tracks_timestamps, tracks_packinfo, timestamps, max_positive_timestamp_gap_us, exposure, tid);
}
