# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Camera-axis VREN rays must retain the single-camera numerical result."""

import dataclasses
import gc
import unittest

from unittest.mock import patch

import numpy as np
import torch

from ncore.data import (
    BivariateWindshieldModelParameters,
    FThetaCameraModelParameters,
    OpenCVFisheyeCameraModelParameters,
    OpenCVPinholeCameraModelParameters,
    ReferencePolynomial,
    ShutterType,
)
from nurec.libs.vren.interface import (
    generate_world_rays_from_camera_models,
    generate_world_rays_shutter_pose_batch,
    image_points_to_world_rays_shutter_pose,
    prepare_camera_models,
)


def _camera_parameters(kind):
    """Construct calibrated camera parameters for the ray-generation parity cases."""
    common = dict(
        resolution=np.array([32, 20], dtype=np.uint64),
        shutter_type=ShutterType.ROLLING_TOP_TO_BOTTOM,
        principal_point=np.array([15.25, 9.75], dtype=np.float32),
    )
    if kind == "ftheta":
        return FThetaCameraModelParameters(
            **common,
            reference_poly=FThetaCameraModelParameters.PolynomialType.PIXELDIST_TO_ANGLE,
            pixeldist_to_angle_poly=np.array([0, 0.03, 0, 0, 0, 0], dtype=np.float32),
            angle_to_pixeldist_poly=np.array([0, 1 / 0.03, 0, 0, 0, 0], dtype=np.float32),
            linear_cde=np.array([1.01, 0.005, -0.002], dtype=np.float32),
            max_angle=2.0,
        )
    if kind == "fisheye":
        return OpenCVFisheyeCameraModelParameters(
            **common,
            focal_length=np.array([29.1, 30.2], dtype=np.float32),
            radial_coeffs=np.array([0.01, 0.001, 0, 0], dtype=np.float32),
            max_angle=2.0,
        )
    return OpenCVPinholeCameraModelParameters(
        **common,
        focal_length=np.array([29.1, 30.2], dtype=np.float32),
        radial_coeffs=np.array([0.01, 0.001, 0, 0, 0, 0], dtype=np.float32),
        tangential_coeffs=np.array([0.002, -0.001], dtype=np.float32),
        thin_prism_coeffs=np.zeros(4, dtype=np.float32),
    )


def _camera_ray_inputs(count):
    """Give each view independent motion and int64 shutter timestamps."""
    poses = torch.tensor(
        [
            [
                [0.1 * i, -0.2 * i, 0.03, 0, 0, np.sin(i * 0.05), np.cos(i * 0.05)],
                [0.1 * i + 0.05, -0.2 * i + 0.02, 0.03, 0, 0, np.sin(i * 0.05 + 0.01), np.cos(i * 0.05 + 0.01)],
            ]
            for i in range(count)
        ],
        dtype=torch.float32,
        device="cuda",
    )
    timestamps = torch.tensor(
        [[1_600_000_000_000_000 + i * 901, 1_600_000_000_030_000 + i * 777] for i in range(count)],
        dtype=torch.int64,
        device="cuda",
    )
    return poses, timestamps


def _windshield_parameters():
    """Use all four inline coefficient arrays with nonidentity fourth-degree terms."""
    coefficients = []
    for first, last in (
        ((0.001, 1.002, 0.0003), 1e-5),
        ((-0.002, -0.0004, 0.998), -2e-5),
        ((-0.001, 0.998, -0.0003), -1e-5),
        ((0.002, 0.0004, 1.002), 2e-5),
    ):
        poly = np.zeros(15, dtype=np.float32)
        poly[:3] = first
        poly[-1] = last
        coefficients.append(poly)
    return BivariateWindshieldModelParameters(
        reference_poly=ReferencePolynomial.FORWARD,
        horizontal_poly=coefficients[0],
        vertical_poly=coefficients[1],
        horizontal_poly_inverse=coefficients[2],
        vertical_poly_inverse=coefficients[3],
    )


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
class TestCameraBatchRays(unittest.TestCase):
    def compare(self, parameters):
        """Compare batched rays with independently generated per-view rays."""
        count = len(parameters)
        poses, timestamps = _camera_ray_inputs(count)
        rays, times = generate_world_rays_shutter_pose_batch(parameters, poses, timestamps)
        models = prepare_camera_models(parameters, poses)
        indices = torch.arange(count, device=poses.device, dtype=torch.int64)
        cached_rays, cached_times = generate_world_rays_from_camera_models(models, indices, poses, timestamps)
        self.assertEqual(models.storage.dtype, torch.uint8)
        self.assertEqual(models.storage.shape[0], count)
        self.assertLess(models.storage.numel(), count * 2048)
        torch.testing.assert_close(cached_rays, rays, atol=0, rtol=0)
        torch.testing.assert_close(cached_times, times, atol=0, rtol=0)
        # A later frame can reuse the calibration pool in a different order,
        # including repeated cameras, without any CPU calibration conversion or upload.
        selection = torch.tensor([count - 1, 0, count - 1], device=poses.device, dtype=torch.int64)
        selected_poses = poses.index_select(0, selection).clone()
        selected_poses[:, :, 0] += 0.3
        selected_times = timestamps.index_select(0, selection) + 100_000
        reordered_rays, reordered_times = generate_world_rays_from_camera_models(
            models, selection, selected_poses, selected_times
        )
        expected_rays, expected_times = generate_world_rays_shutter_pose_batch(
            [parameters[count - 1], parameters[0], parameters[count - 1]], selected_poses, selected_times
        )
        torch.testing.assert_close(reordered_rays, expected_rays, atol=0, rtol=0)
        torch.testing.assert_close(reordered_times, expected_times, atol=0, rtol=0)
        width, height = map(int, parameters[0].resolution)
        yy, xx = torch.meshgrid(torch.arange(height), torch.arange(width), indexing="ij")
        points = (torch.stack([xx, yy], dim=-1).reshape(-1, 2).to(torch.float32) + 0.5).cuda()
        for index, calibration in enumerate(parameters):
            reference = image_points_to_world_rays_shutter_pose(calibration, points, poses[index], timestamps[index])
            torch.testing.assert_close(rays[index], reference.world_rays, atol=0, rtol=0)
            torch.testing.assert_close(times[index], reference.timestamps_us, atol=0, rtol=0)
        self.assertEqual(tuple(rays.shape), (count, width * height, 6))
        self.assertTrue(torch.isfinite(rays).all().item())

    def test_lens_models_independent_intrinsics_and_shutter_directions_match_exactly(self):
        """Verify lens models independent intrinsics and shutter directions match exactly."""
        shutters = (
            ShutterType.ROLLING_TOP_TO_BOTTOM,
            ShutterType.ROLLING_RIGHT_TO_LEFT,
            ShutterType.GLOBAL,
            ShutterType.ROLLING_BOTTOM_TO_TOP,
            ShutterType.ROLLING_LEFT_TO_RIGHT,
        )
        for kind in ("ftheta", "fisheye", "pinhole"):
            with self.subTest(kind=kind):
                original = _camera_parameters(kind)
                cameras = [
                    dataclasses.replace(
                        original,
                        principal_point=original.principal_point + np.float32(index * 0.125),
                        shutter_type=shutter,
                    )
                    for index, shutter in enumerate(shutters)
                ]
                self.compare(cameras)
                self.compare(list(reversed(cameras)))

    def test_ftheta_forward_polynomial_and_windshield_match_exactly(self):
        """Verify ftheta forward polynomial and windshield match exactly."""
        camera = _camera_parameters("ftheta")
        windshield = BivariateWindshieldModelParameters(
            reference_poly=ReferencePolynomial.FORWARD,
            horizontal_poly=np.array([0, 1, 0], dtype=np.float32),
            vertical_poly=np.array([0, 0, 1], dtype=np.float32),
            horizontal_poly_inverse=np.array([0, 1, 0], dtype=np.float32),
            vertical_poly_inverse=np.array([0, 0, 1], dtype=np.float32),
        )
        self.compare(
            [
                camera,
                dataclasses.replace(
                    camera,
                    reference_poly=FThetaCameraModelParameters.PolynomialType.ANGLE_TO_PIXELDIST,
                    shutter_type=ShutterType.ROLLING_LEFT_TO_RIGHT,
                    external_distortion_parameters=windshield,
                ),
            ]
        )

    def test_nonidentity_windshield_coefficients_match_scalar_for_every_lens(self):
        """Pack nonidentity windshield coefficients alongside plain cameras for every lens type."""
        for kind in ("pinhole", "fisheye", "ftheta"):
            with self.subTest(kind=kind):
                camera = _camera_parameters(kind)
                windshield = _windshield_parameters()
                self.compare(
                    [
                        camera,
                        dataclasses.replace(
                            camera,
                            external_distortion_parameters=windshield,
                            shutter_type=ShutterType.ROLLING_RIGHT_TO_LEFT,
                        ),
                        dataclasses.replace(
                            camera,
                            external_distortion_parameters=windshield,
                            shutter_type=ShutterType.GLOBAL,
                        ),
                    ]
                )

    def test_prepared_windshield_storage_is_independent_of_host_inputs(self):
        """Prepared device rows retain their values after source lens/vector mutation and release."""
        for kind in ("pinhole", "fisheye", "ftheta"):
            with self.subTest(kind=kind):
                camera = dataclasses.replace(
                    _camera_parameters(kind), external_distortion_parameters=_windshield_parameters()
                )
                cameras = [camera, dataclasses.replace(camera, principal_point=camera.principal_point + 0.125)]
                poses, timestamps = _camera_ray_inputs(len(cameras))
                expected_rays, expected_times = generate_world_rays_shutter_pose_batch(cameras, poses, timestamps)
                models = prepare_camera_models(cameras, poses)
                indices = torch.tensor([1, 0, 1], device="cuda", dtype=torch.int64)
                selected_poses = poses.index_select(0, indices)
                selected_times = timestamps.index_select(0, indices)
                camera.principal_point.fill(np.nan)
                for name in ("horizontal_poly", "vertical_poly", "horizontal_poly_inverse", "vertical_poly_inverse"):
                    getattr(camera.external_distortion_parameters, name).fill(np.nan)
                del camera, cameras
                gc.collect()
                with patch("nurec.libs.vren.interface.to_vren", side_effect=AssertionError("Host inputs released")):
                    rays, times = generate_world_rays_from_camera_models(
                        models, indices, selected_poses, selected_times
                    )
                torch.testing.assert_close(rays, expected_rays.index_select(0, indices), atol=0, rtol=0)
                torch.testing.assert_close(times, expected_times.index_select(0, indices), atol=0, rtol=0)

    def test_cached_generation_never_reconverts_or_uploads_calibration(self):
        """Verify cached generation never reconverts or uploads calibration."""
        camera = _camera_parameters("ftheta")
        cameras = [camera, dataclasses.replace(camera, principal_point=camera.principal_point + 0.125)]
        poses = torch.zeros((2, 2, 7), device="cuda")
        poses[..., 6] = 1
        timestamps = torch.tensor([[10, 20], [30, 40]], device="cuda", dtype=torch.int64)
        models = prepare_camera_models(cameras, poses)
        indices = torch.arange(2, device="cuda", dtype=torch.int64)
        # The uncached control verifies the profiler can detect the C++ upload.
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as uncached:
            expected_rays, expected_times = generate_world_rays_shutter_pose_batch(cameras, poses, timestamps)
        with (
            patch("nurec.libs.vren.interface.to_vren", side_effect=AssertionError("Calibration already resident")),
            torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as cached,
        ):
            rays, times = generate_world_rays_from_camera_models(models, indices, poses, timestamps)
        self.assertIn("aten::_to_copy", {event.key for event in uncached.key_averages()})
        self.assertNotIn("aten::_to_copy", {event.key for event in cached.key_averages()})
        self.assertNotIn("aten::to", {event.key for event in cached.key_averages()})
        torch.testing.assert_close(rays, expected_rays, atol=0, rtol=0)
        torch.testing.assert_close(times, expected_times, atol=0, rtol=0)

    def test_cached_ray_input_contracts(self):
        """Verify cached ray input contracts."""
        camera = _camera_parameters("ftheta")
        poses = torch.zeros((2, 2, 7), device="cuda")
        poses[..., 6] = 1
        timestamps = torch.zeros((2, 2), device="cuda", dtype=torch.int64)
        models = prepare_camera_models([camera, camera], poses)
        indices = torch.arange(2, device="cuda", dtype=torch.int64)
        with self.assertRaisesRegex(RuntimeError, "float32"):
            generate_world_rays_from_camera_models(models, indices, poses.half(), timestamps)
        with self.assertRaisesRegex(RuntimeError, "int64"):
            generate_world_rays_from_camera_models(models, indices.to(torch.int32), poses, timestamps)
        with self.assertRaisesRegex(RuntimeError, "contiguous"):
            generate_world_rays_from_camera_models(
                models, indices, torch.zeros((4, 2, 7), device="cuda")[::2], timestamps
            )
        with self.assertRaisesRegex(RuntimeError, "CUDA"):
            prepare_camera_models([camera], torch.empty(0))
        with self.assertRaisesRegex(RuntimeError, "one lens model type"):
            prepare_camera_models([camera, _camera_parameters("pinhole")], poses)

    def test_native_group_rejects_mixed_lens_types_and_sizes(self):
        """Verify native group rejects mixed lens types and sizes."""
        poses = torch.zeros((2, 2, 7), device="cuda")
        timestamps = torch.zeros((2, 2), device="cuda", dtype=torch.int64)
        camera = _camera_parameters("ftheta")
        with self.assertRaisesRegex(RuntimeError, "one lens model type"):
            generate_world_rays_shutter_pose_batch([camera, _camera_parameters("pinhole")], poses, timestamps)
        with self.assertRaisesRegex(RuntimeError, "same resolution"):
            generate_world_rays_shutter_pose_batch(
                [camera, dataclasses.replace(camera, resolution=np.array([16, 20], dtype=np.uint64))],
                poses,
                timestamps,
            )


if __name__ == "__main__":
    unittest.main()
