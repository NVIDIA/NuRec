# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Test suite for GSplatRenderer using msgpack-based test cases.

Test flow:
1. Load test inputs from compressed msgpack files (legacy msgpack format)
2. Extract Gaussian parameters from model dict
3. Run rendering with GSplatRenderer
4. Validate output properties (shape, dtype, finite values, value ranges)

NOTE: This test previously used a live rendering oracle for golden-value comparison.
The oracle was removed as part of the renderer migration. Future work:
replace with baked golden tensors in @gsplat_render_test_assets.

Debug Visualization:
Set GSPLAT_TEST_DEBUG=1 to save rendered outputs as PNG images for visual inspection.
Images are saved to gsplat_test_output/{self.test_name}/

Ex:
  bazel test --test_env GSPLAT_TEST_DEBUG=1 --test_arg=-s --test_output=streamed --test_env GSPLAT_TEST_OUTPUT_DIR=$PWD/out //nurec/models/gaussians:gsplat_render_test
"""

import gzip
import os
import pickle

from contextlib import contextmanager, nullcontext
from typing import Any, Callable, Optional, Union, cast

import msgpack
import numpy as np
import pytest
import torch

from gsplat.ftheta import _validate_ftheta_parameters
from omegaconf import OmegaConf
from PIL import Image

from ncore.data import ConcreteCameraModelParametersUnion
from nurec.config.model import GSplatRendererConfig
from nurec.models.base import BaseModel
from nurec.models.gaussians import renderers_batch, renderers_batch_prepare, renderers_batch_raster
from nurec.models.gaussians.renderers import GSplatRenderer
from nurec.utils.batch import FrameMeta, RenderingData
from nurec.utils.renamed_keys import adopt_renamed_key


# Debug flag - set GSPLAT_TEST_DEBUG=1 to enable visual output
DEBUG_OUTPUT_ENABLED = os.environ.get("GSPLAT_TEST_DEBUG", "0") == "1"
# Use Bazel's test outputs directory if available, otherwise fall back to current directory
DEBUG_OUTPUT_DIR = os.environ.get(
    "GSPLAT_TEST_OUTPUT_DIR", os.environ.get("TEST_UNDECLARED_OUTPUTS_DIR", "gsplat_test_output")
)


def _apply_turbo_colormap(img_normalized, *, invert=False):
    """Apply Google's Turbo colormap to normalized image data."""
    if invert:
        img_normalized = 1.0 - img_normalized

    turbo_colormap_data = np.array(
        [
            [0.000, 0.00000, 0.00000, 0.00000],  # Black
            [0.111, 0.18995, 0.07176, 0.23217],  # Dark blue
            [0.222, 0.25107, 0.38574, 0.63426],  # Blue
            [0.333, 0.19874, 0.59516, 0.74892],  # Cyan
            [0.444, 0.11253, 0.73386, 0.61556],  # Teal
            [0.556, 0.25748, 0.83105, 0.42809],  # Green
            [0.667, 0.57797, 0.87937, 0.24123],  # Yellow-green
            [0.778, 0.87635, 0.82538, 0.17747],  # Yellow
            [0.889, 0.98323, 0.65569, 0.13103],  # Orange
            [1.000, 0.93752, 0.25005, 0.08334],  # Red
        ]
    )

    img_shape = img_normalized.shape
    t = np.clip(img_normalized.flatten(), 0, 1)
    r = np.interp(t, turbo_colormap_data[:, 0], turbo_colormap_data[:, 1]).reshape(img_shape)
    g = np.interp(t, turbo_colormap_data[:, 0], turbo_colormap_data[:, 2]).reshape(img_shape)
    b = np.interp(t, turbo_colormap_data[:, 0], turbo_colormap_data[:, 3]).reshape(img_shape)

    colored = np.zeros((*img_shape, 3), dtype=np.uint8)
    colored[:, :, 0] = (r * 255).astype(np.uint8)
    colored[:, :, 1] = (g * 255).astype(np.uint8)
    colored[:, :, 2] = (b * 255).astype(np.uint8)
    return colored


def _save_rgb(img, path):
    """Save RGB image (H, W, 3) with values in [0, 1]."""
    img_uint8 = (np.clip(img, 0, 1) * 255).astype(np.uint8)
    Image.fromarray(img_uint8, mode="RGB").save(path)


def _save_grayscale(img, path):
    """Save grayscale image (H, W) with values in [0, 1]."""
    img_uint8 = (np.clip(img, 0, 1) * 255).astype(np.uint8)
    Image.fromarray(img_uint8, mode="L").save(path)


def _save_colormap(img, path, *, invert=False, vmin=None, vmax=None):
    """Save single-channel image with Turbo colormap."""
    if vmin is None:
        vmin = img.min()
    if vmax is None:
        vmax = img.max()

    if vmax > vmin:
        img_normalized = (img - vmin) / (vmax - vmin)
    else:
        img_normalized = np.zeros_like(img)

    colored = _apply_turbo_colormap(img_normalized, invert=invert)
    Image.fromarray(colored, mode="RGB").save(path)


class GSplatRenderTestCase:
    """Test case for GSplatRenderer using legacy msgpack test assets.

    Loads test data from msgpack files and validates GSplatRenderer:
    1. Extracts Gaussian parameters from model dict (legacy or modern format)
    2. Maps renderer settings to GSplat config
    3. Runs GSplatRenderer and validates output properties (shape, dtype, finite,
       value ranges)

    Attributes:
        model: dict containing serialized model data
        renderer: dict containing renderer settings
        frame_id: unique frame identifier
        frame_width, frame_height: frame dimensions
        frame_start_timestamp, frame_end_timestamp: frame capture timestamps
        frames_sensor_model: camera model (Pinhole, Fisheye, F-Theta)
        frames_sensor_ids: sensor IDs
        frames_sensor_start_pose, frames_sensor_end_pose: sensor poses [7] (xyz + quat)
        rays: combined ray data [1, H, W, 6] from rays_origin + rays_direction
        rays_radiance_density: reference RGB+density output [HxWx4]
        rays_hit_distance: reference ray distance output [HxW]
        rays_hit_normal: reference ray normal output [HxWx3] (optional)
        gaussian_parameters: dict with positions, rotations, scales, densities, features
        renderer_config: DictConfig for GSplatRenderer settings
        n_active_features: number of active SH features
        device: torch device for tensors
    """

    def __init__(self, test_case_dict: dict, device: torch.device):
        """Initialize from msgpack test case dictionary.

        Args:
            test_case_dict: unpacked msgpack test case
            device: torch device for tensors
        """
        # Declare optional attributes for type checking
        self.test_name: str = ""
        self.frames_sensor_model: Optional[ConcreteCameraModelParametersUnion] = None
        self.frames_sensor_ids: Optional[torch.Tensor] = None
        self.frames_sensor_start_pose: Optional[torch.Tensor] = None
        self.frames_sensor_end_pose: Optional[torch.Tensor] = None
        self.rays_timestamps_us: Optional[torch.Tensor] = None

        def load_tensor(bytes_data, dtype=np.float32) -> torch.Tensor:
            return torch.from_numpy(np.frombuffer(bytes_data, dtype).copy()).to(device=device)

        # Extract model and check if it's compatible.
        # Checked-in msgpack fixtures still use the pre-rename nre_data envelope.
        model_dict = test_case_dict["model"]
        adopt_renamed_key(model_dict, "nurec_data", "nre_data")
        model_config = model_dict["nurec_data"]["config"]

        # Force model name to sh-gaussians
        model_config["name"] = "sh-gaussians"

        # Disable background and PPISP so they aren't applied during the test
        # Background: Set to "skip-background" to disable background rendering
        if "background" in model_config:
            model_config["background"]["name"] = "skip-background"
        # PPISP: Clear post_processings list to disable post-processing
        if "post_processing" in model_config:
            model_config["post_processing"] = []

        gaussian_params = GSplatRenderTestCase._extract_gaussians_from_msgpack_fixture(model_dict, device)

        # Get renderer settings from test asset config
        renderer_config = test_case_dict["renderer"]
        renderer_config["prepare_before_render"] = False
        renderer_config["rasterize_mode"] = "classic"

        # Extract frame metadata
        self.frame_id = test_case_dict["frame_id"]
        self.frame_width = test_case_dict["frame_width"]
        self.frame_height = test_case_dict["frame_height"]
        self.frame_start_timestamp = test_case_dict["frame_start_timestamp"]
        self.frame_end_timestamp = test_case_dict["frame_end_timestamp"]

        # Get n_active_features (sh_degree) from config
        # (sh_degree+1)² = number of SH bands; e.g., sh_degree=0 -> 1 band (DC only), sh_degree=3 -> 16 bands
        config_sh_degree = model_config.get("particle", {}).get("radiance_sph_degree", 3)
        self.n_active_features = config_sh_degree

        # Extract extra_ray_signal_infos from model config (for camera rendering)
        # Structure: tuple[list[str], list[int], list[Callable]]
        # - List 0: signal names
        # - List 1: signal dimensions
        # - List 2: activation functions
        self.camera_extra_ray_signal_infos = GSplatRenderTestCase._extract_extra_ray_signal_infos(
            model_config, sensor_type="camera"
        )
        print(f"Extra ray signal infos: {len(self.camera_extra_ray_signal_infos[0])} signals")
        if len(self.camera_extra_ray_signal_infos[0]) > 0:
            print(f"  Signal names: {self.camera_extra_ray_signal_infos[0]}")
            print(f"  Signal dims: {self.camera_extra_ray_signal_infos[1]}")

        # Load sensor model and poses
        if "frames_sensor_model" in test_case_dict:
            self.frames_sensor_model = pickle.loads(test_case_dict["frames_sensor_model"])
            self.frames_sensor_ids = load_tensor(test_case_dict["frames_sensor_ids"], dtype=np.int32)
            self.frames_sensor_start_pose = load_tensor(test_case_dict["frames_sensor_start_pose"])
            self.frames_sensor_end_pose = load_tensor(test_case_dict["frames_sensor_end_pose"])
            if self.frames_sensor_end_pose is None:
                self.frames_sensor_end_pose = self.frames_sensor_start_pose
        else:
            self.frames_sensor_model = None
            self.frames_sensor_ids = None
            self.frames_sensor_start_pose = None
            self.frames_sensor_end_pose = None

        # Load rays from msgpack (separate origin and direction arrays)
        h, w = self.frame_height, self.frame_width
        rays_origin = load_tensor(test_case_dict["rays_origin"]).reshape(h, w, 3)
        rays_direction = load_tensor(test_case_dict["rays_direction"]).reshape(h, w, 3)
        # Combine into RenderingData format: [1, H, W, 6] (origin + direction)
        self.rays = torch.cat([rays_origin, rays_direction], dim=-1).unsqueeze(0)

        # Load per-ray timestamps for rolling shutter support
        # Note: rays_timestamp is stored as int64, not float32
        if "rays_timestamp" in test_case_dict:
            rays_timestamp = load_tensor(test_case_dict["rays_timestamp"], dtype=np.int64).reshape(h, w, 1)
            self.rays_timestamps_us = rays_timestamp.unsqueeze(0)  # (1, H, W, 1)
        else:
            self.rays_timestamps_us = None

        # Load reference outputs (convert to numpy for comparison)
        # These need to be [H*W, C] format for comparison
        self.rays_radiance_density = load_tensor(test_case_dict["rays_radiance_density"]).cpu().numpy().reshape(-1, 4)
        self.rays_hit_distance = load_tensor(test_case_dict["rays_hit_distance"]).cpu().numpy().reshape(-1)
        self.rays_hit_normal = (
            load_tensor(test_case_dict["rays_hit_normal"]).cpu().numpy().reshape(-1, 3)
            if "rays_hit_normal" in test_case_dict
            else None
        )

        # Store attributes
        self.model = model_dict
        self.gaussian_parameters = gaussian_params
        self.renderer_config = renderer_config
        self.device = device

    @classmethod
    def from_file(cls, file_path: str, device: torch.device):
        """Load test case from a msgpack test asset file.

        Args:
            file_path: path to .msgpack.gz test file
            device: torch device for tensors

        Returns:
            GSplatRenderTestCase instance
        """
        print(f"GSplatRenderer::TestCase loading test case {file_path}")

        with gzip.open(file_path, "rb") as f:
            test_case_dict = msgpack.unpackb(f.read())

        instance = cls(test_case_dict, device)
        instance.test_name = file_path.split("/")[-1].split(".")[0]
        return instance

    @staticmethod
    def _extract_gaussians_from_msgpack_fixture(model_dict: dict, device: torch.device) -> dict[str, torch.Tensor]:
        """Extract Gaussian parameters from a msgpack model dictionary.

        Pure numpy/dict parsing. Expects modern format:
        .gaussians_nodes.{node_name}.* (e.g., gaussians, background).
        Concatenates all gaussian nodes together, matching collect_gaussian_parameters()
        behavior.

        Args:
            model_dict: model dictionary with particle data
            device: torch device

        Returns:
            dict with concatenated positions, rotations, scales, densities, features, extra_signals

        Raises:
            ValueError: if model is not a Gaussian splatting model or keys not found
        """
        adopt_renamed_key(model_dict, "nurec_data", "nre_data")
        state_dict = model_dict["nurec_data"]["state_dict"]

        # Find all gaussian node prefixes (e.g., .gaussians_nodes.background, .gaussians_nodes.gaussians)
        # Pattern: extract everything matching ".gaussians_nodes.<node_name>"
        node_prefixes = []
        for key in state_dict.keys():
            if ".gaussians_nodes." in key:
                # Extract the prefix up to and including the node name
                # e.g., ".gaussians_nodes.background.positions" -> ".gaussians_nodes.background"
                parts = key.split(".")
                # Find the index of "gaussians_nodes"
                idx = parts.index("gaussians_nodes")
                # Node prefix is up to and including the next part (the node name)
                if idx + 1 < len(parts):
                    prefix = ".".join(parts[: idx + 2])  # Include "gaussians_nodes" and node name
                    if prefix not in node_prefixes:
                        node_prefixes.append(prefix)

        if not node_prefixes:
            raise ValueError("Could not find any Gaussian node parameters in model")

        print(f"Found {len(node_prefixes)} gaussian nodes: {[p.split('.')[-1] for p in node_prefixes]}")

        # Collect parameters from all nodes
        from collections import defaultdict

        all_node_parameters = defaultdict(list)

        for prefix in node_prefixes:
            node_name = prefix.split(".")[-1]

            # Load tensors helper for this node
            def load_param(suffix, node_prefix=prefix):
                key = f"{node_prefix}.{suffix}"
                assert key in state_dict, f"Missing required parameter: {key}"
                data = np.frombuffer(state_dict[key], dtype=np.float16).copy()
                if f"{key}.shape" in state_dict:
                    shape = state_dict[f"{key}.shape"]
                    data = data.reshape(shape)
                return torch.from_numpy(data).to(dtype=torch.float32, device=device).requires_grad_(True)

            # Load extra signals helper (optional parameters)
            def load_param_optional(suffix, default_shape):
                key = f"{prefix}.{suffix}"
                if key in state_dict:
                    data = np.frombuffer(state_dict[key], dtype=np.float16).copy()
                    if f"{key}.shape" in state_dict:
                        shape = state_dict[f"{key}.shape"]
                        data = data.reshape(shape)
                    return torch.from_numpy(data).to(dtype=torch.float32, device=device).requires_grad_(True)
                else:
                    # Return empty tensor with correct shape
                    return torch.zeros(default_shape, dtype=torch.float32, device=device, requires_grad=True)

            # Load core parameters (raw, pre-activation from msgpack)
            positions = load_param("positions")
            rotations = load_param("rotations")
            scales = load_param("scales")
            densities = load_param("densities")

            # Get features stored in split format:
            # - "features_albedo": DC band (base color) [N, 3] or [N, 1, 3]
            # - "features_specular": Higher-order SH bands (view-dependent) [N, K-1, 3]
            features_albedo = load_param("features_albedo")
            features_specular = load_param("features_specular")

            # Flatten albedo to [N, 3] if stored as [N, 1, 3]
            if features_albedo.dim() == 3:
                features_albedo = features_albedo.reshape(features_albedo.shape[0], -1)
            # Flatten specular to [N, (K-1)*3] if stored as [N, K-1, 3]
            if features_specular.dim() == 3:
                features_specular = features_specular.reshape(features_specular.shape[0], -1)

            # Concatenate to [N, K*3] format directly
            features = torch.cat([features_albedo, features_specular], dim=1)

            # Apply activations to match collect_gaussian_parameters() behavior:
            # The get_*() methods apply these activations, so we need to do the same
            # - densities: sigmoid → opacities in [0, 1]
            # - scales: exp → positive scales
            # - rotations: normalize quaternion
            densities = torch.sigmoid(densities)
            scales = torch.exp(scales)

            # Normalize quaternions (msgpack stores WXYZ format, as expected by gsplat)
            if rotations.numel() > 0:
                eps = 1e-8
                norm = torch.clamp(torch.linalg.norm(rotations, dim=-1, keepdim=True), min=eps)
                rotations = rotations / norm

            # Load extra signals
            num_gaussians = positions.shape[0]
            extra_signal = load_param_optional("extra_signal", (num_gaussians, 0))
            camera_extra_signal = load_param_optional("camera_extra_signal", (num_gaussians, 0))
            lidar_extra_signal = load_param_optional("lidar_extra_signal", (num_gaussians, 0))

            # Ensure correct shapes for densities
            if densities.dim() == 1:
                densities = densities.unsqueeze(1)

            # Append this node's parameters to the collection
            all_node_parameters["positions"].append(positions)
            all_node_parameters["rotations"].append(rotations)
            all_node_parameters["scales"].append(scales)
            all_node_parameters["densities"].append(densities)
            all_node_parameters["features"].append(features)
            all_node_parameters["extra_signal"].append(extra_signal)
            all_node_parameters["camera_extra_signal"].append(camera_extra_signal)
            all_node_parameters["lidar_extra_signal"].append(lidar_extra_signal)

            print(f"  Node '{node_name}': {num_gaussians} gaussians")

        # Concatenate all nodes together (matching collect_gaussian_parameters behavior)
        concatenated = {}
        for k, tensors_list in all_node_parameters.items():
            result = torch.cat(tensors_list, dim=0)
            # Ensure concatenated tensors are differentiable
            if result.dtype.is_floating_point and not result.requires_grad:
                result.requires_grad_(True)
            concatenated[k] = result

        # Debug: print concatenated results
        print("Debug - _extract_gaussians_from_msgpack_fixture output:")
        for k, v in concatenated.items():
            print(f"  {k}: shape={v.shape}, dtype={v.dtype}, requires_grad={v.requires_grad}")

        return concatenated

    @staticmethod
    def _extract_extra_ray_signal_infos(
        model_config: dict, sensor_type: str = "camera"
    ) -> tuple[list[str], list[int], list]:
        """Extract extra_ray_signal_infos from model config.

        Mirrors the logic in BaseGaussianModel.__init__() (gaussians_model.py lines 296-328)
        where camera_extra_ray_signal_infos and lidar_extra_ray_signal_infos are built.

        Args:
            model_config: Model configuration dict from msgpack
            sensor_type: "camera" or "lidar"

        Returns:
            tuple[list[str], list[int], list[Callable]]:
                - List 0: signal names
                - List 1: signal dimensions
                - List 2: activation functions
        """
        from nurec.models.utils import get_activation

        signal_names: list[str] = []
        signal_dims: list[int] = []
        signal_activations: list = []

        extra_signal_configs = model_config.get("extra_signal", None)
        if extra_signal_configs is not None:
            # First pass: Add common signals to both camera and lidar ray outputs
            for signal_name, params in extra_signal_configs.items():
                if params["sensor_type"] == "common":
                    signal_dim = params["n_signal_dim"]
                    signal_activation = get_activation(params["activation"])
                    signal_names.append(str(signal_name))
                    signal_dims.append(signal_dim)
                    signal_activations.append(signal_activation)

            # Second pass: Add sensor-specific signals
            for signal_name, params in extra_signal_configs.items():
                if params["sensor_type"] == sensor_type:
                    signal_dim = params["n_signal_dim"]
                    signal_activation = get_activation(params["activation"])
                    signal_names.append(str(signal_name))
                    signal_dims.append(signal_dim)
                    signal_activations.append(signal_activation)

        return (signal_names, signal_dims, signal_activations)

    def run(self, use_rays: bool):
        """Run rendering test verifying GSplatRenderer output properties.

        NOTE: This test previously used a live rendering oracle for golden-value comparison.
        The oracle was removed as part of the renderer migration. Future work:
        replace with baked golden tensors in @gsplat_render_test_assets.

        Args:
            use_rays: If True, pass rays to GSplat renderer instead of using
                sensor model intrinsics directly.

        Raises:
            AssertionError: if outputs have wrong shape, dtype, or fall outside
                valid ranges (finite, opacity in [0, 1], depth >= 0, etc.)
        """
        torch.cuda.synchronize()

        # Create mock model that provides msgpack model_dict to GSplatRenderer
        class MockModel(BaseModel):
            def __init__(self, config, model_dict):
                super().__init__(config)
                self._model_dict = model_dict

            def serialize_to_json_dict(self, with_state_dict: bool = True) -> dict:
                import copy

                result = copy.deepcopy(self._model_dict)
                # If state_dict not requested, replace it with empty dict (GSplatRenderer
                # needs the key but not the data during initialization)
                adopt_renamed_key(result, "nurec_data", "nre_data")
                if not with_state_dict and "nurec_data" in result and "state_dict" in result["nurec_data"]:
                    result["nurec_data"]["state_dict"] = {}
                return result

        # Create GSplat config
        gsplat_config = OmegaConf.create(dict(self.renderer_config))
        gsplat_config.name = "3dgut-gsplat"
        gsplat_config.use_rays = use_rays
        gsplat_config_validated = GSplatRendererConfig.model_validate(gsplat_config)

        # Create GSplat renderer
        model_gsplat = MockModel(config=gsplat_config, model_dict=self.model)
        gsplat_renderer = GSplatRenderer(gsplat_config_validated, model_gsplat)

        # Get rays and frame dimensions
        h, w = self.frame_height, self.frame_width

        # Build poses_tquat_startend (1, 2, 7) from inherited sensor poses
        assert self.frames_sensor_start_pose is not None
        assert self.frames_sensor_end_pose is not None
        poses_tquat = torch.stack([self.frames_sensor_start_pose, self.frames_sensor_end_pose], dim=0).unsqueeze(
            0
        )  # (1, 2, 7)

        # Build timestamps_startend_us (1, 2)
        timestamps_us = torch.tensor(
            [[self.frame_start_timestamp, self.frame_end_timestamp]], dtype=torch.int64, device=self.device
        )

        assert self.frames_sensor_model is not None
        rendering_data = RenderingData(
            rays=self.rays,
            sensor_model_parameters=[self.frames_sensor_model],
            poses_tquat_startend=poses_tquat,
            timestamps_startend_us=timestamps_us,
            timestamps_startend_us_cpu=timestamps_us.cpu(),
            rays_timestamps_us=self.rays_timestamps_us,
        )

        # Build FrameMeta from sensor IDs
        assert self.frames_sensor_ids is not None
        frame_meta = [
            FrameMeta(
                unique_sensor_idx=int(self.frames_sensor_ids[0]),
                unique_frame_idx=int(self.frames_sensor_ids[1]),
                training_frame_idx=0,
                subsample=None,
                T_offset_nurec_startend=None,
            )
        ]

        # Run rendering with GSplatRenderer
        print("Rendering with GSplatRenderer...")
        gsplat_result = gsplat_renderer.render(
            rendering_data=rendering_data,
            gaussian_parameters=self.gaussian_parameters,
            n_active_features=self.n_active_features,
            extra_ray_signal_infos=self.camera_extra_ray_signal_infos,
            frame_meta=frame_meta,
        )

        # Validate core outputs (always required)
        assert gsplat_result.distance is not None, "GSplat ray distance output is None"
        assert gsplat_result.opacity is not None, "GSplat opacity output is None"

        # Extract enabled outputs from config (outputs.camera.*)
        outputs_config = self.renderer_config.get("outputs", {}).get("camera", {})
        enable_features = outputs_config.get("enable_features", True)
        enable_normals = outputs_config.get("enable_normals", True)
        enable_extended_features = outputs_config.get("enable_extended_features", True)

        # Verify RGB output presence matches config
        if enable_features:
            assert gsplat_result.rgb is not None, "GSplat RGB output is None but enable_features=True in config"
        else:
            assert gsplat_result.rgb is None, "GSplat RGB output is not None but enable_features=False in config"

        # enable_distance=False (with features) must skip the depth channel (CDIM 4 -> 3):
        # the renderer returns distance=None with 3-channel RGB, while opacity (alpha) is
        # still produced. Exercises the output-config gate that drives the inference 4->3.
        if enable_features:
            no_depth_config = OmegaConf.create(dict(self.renderer_config))
            no_depth_config.name = "3dgut-gsplat"
            no_depth_config.use_rays = use_rays
            OmegaConf.update(no_depth_config, "outputs.camera.enable_distance", False, force_add=True)
            no_depth_renderer = GSplatRenderer(GSplatRendererConfig.model_validate(no_depth_config), model_gsplat)
            no_depth_result = no_depth_renderer.render(
                rendering_data=rendering_data,
                gaussian_parameters=self.gaussian_parameters,
                n_active_features=self.n_active_features,
                extra_ray_signal_infos=self.camera_extra_ray_signal_infos,
                frame_meta=frame_meta,
            )
            assert no_depth_result.distance is None, (
                "enable_distance=False must yield distance=None (depth must not be rendered)"
            )
            assert no_depth_result.rgb is not None and no_depth_result.rgb.shape[-1] == 3, (
                "enable_distance=False must keep 3-channel RGB"
            )
            assert no_depth_result.opacity is not None, "opacity must still be produced (alpha is free)"

        # Verify normal output presence matches config
        if not enable_normals:
            assert gsplat_result.normal is None, "GSplat normal output is not None but enable_normals=False in config"

        # Verify extra signals output presence matches config
        if not enable_extended_features:
            assert gsplat_result.extra_ray_signals is None, (
                "GSplat extra signals output is not None but enable_extended_features=False in config"
            )

        # Extract GSplat outputs for property validation
        gsplat_opacity = gsplat_result.opacity.detach().cpu().numpy().reshape(-1)
        gsplat_depth_raw = gsplat_result.distance.detach().cpu().numpy().reshape(-1)
        # Normalize depth by opacity (opacity-weighted depth → mean depth per pixel)
        gsplat_depth = np.divide(
            gsplat_depth_raw, gsplat_opacity, out=np.zeros_like(gsplat_depth_raw), where=gsplat_opacity > 0
        )
        gsplat_rgb = None
        if gsplat_result.rgb is not None:
            gsplat_rgb_raw = gsplat_result.rgb.detach().cpu().numpy().reshape(-1, 3)
            gsplat_rgb = np.divide(
                gsplat_rgb_raw,
                gsplat_opacity[:, None],
                out=np.zeros_like(gsplat_rgb_raw),
                where=gsplat_opacity[:, None] > 0,
            )
        gsplat_normal = (
            gsplat_result.normal.detach().cpu().numpy().reshape(-1, 3) if gsplat_result.normal is not None else None
        )

        print(f"GSplatRenderer output statistics for {self.frame_id}:")
        print(
            f"  Config: enable_features={enable_features}, enable_normals={enable_normals}, enable_extended_features={enable_extended_features}"
        )
        if gsplat_rgb is not None:
            print(
                f"  RGB     - min: {gsplat_rgb.min():.6f}, max: {gsplat_rgb.max():.6f}, mean: {gsplat_rgb.mean():.6f}"
            )
        print(
            f"  Depth   - min: {gsplat_depth.min():.6f}, max: {gsplat_depth.max():.6f}, mean: {gsplat_depth.mean():.6f}"
        )
        print(
            f"  Opacity - min: {gsplat_opacity.min():.6f}, max: {gsplat_opacity.max():.6f}, mean: {gsplat_opacity.mean():.6f}"
        )

        # Save debug visualization
        if DEBUG_OUTPUT_ENABLED:
            output_dir = os.path.join(DEBUG_OUTPUT_DIR, self.test_name)
            os.makedirs(output_dir, exist_ok=True)

            gsplat_rgb_img = gsplat_rgb.reshape(h, w, 3) if gsplat_rgb is not None else None
            gsplat_opacity_img = gsplat_opacity.reshape(h, w)
            gsplat_depth_img = gsplat_depth.reshape(h, w)

            if gsplat_rgb_img is not None:
                _save_rgb(gsplat_rgb_img, os.path.join(output_dir, "gsplat_rgb.png"))
            _save_grayscale(gsplat_opacity_img, os.path.join(output_dir, "gsplat_opacity.png"))
            _save_colormap(
                gsplat_depth_img,
                os.path.join(output_dir, "gsplat_depth.png"),
                invert=True,
            )
            if gsplat_normal is not None:
                gsplat_normal_img = gsplat_normal.reshape(h, w, 3)
                _save_rgb((gsplat_normal_img + 1) / 2, os.path.join(output_dir, "gsplat_normals.png"))

            print(f"GSplatRenderer debug images saved to {output_dir}")

        # --- Property-based assertions ---

        # Opacity must be in [0, 1] (sigmoid-activated, alpha-blended)
        assert np.all(np.isfinite(gsplat_opacity)), "GSplat opacity contains non-finite values"
        np.testing.assert_array_less(-1e-5, gsplat_opacity, err_msg="GSplat opacity has values below 0")
        np.testing.assert_array_less(gsplat_opacity, 1.0 + 1e-5, err_msg="GSplat opacity has values above 1")

        # Depth: finite and non-negative (background pixels have depth=0)
        assert np.all(np.isfinite(gsplat_depth)), "GSplat depth contains non-finite values"
        np.testing.assert_array_less(-1e-5, gsplat_depth, err_msg="GSplat depth has negative values")

        if enable_features:
            assert gsplat_rgb is not None
            # RGB must be finite
            assert np.all(np.isfinite(gsplat_rgb)), "GSplat RGB contains non-finite values"
            # If saturate_radiance is enabled (default True), RGB must be in [0, 1]
            model_config = self.model.get("nurec_data", {}).get("config", {})
            if model_config.get("saturate_radiance", True):
                np.testing.assert_array_less(-1e-5, gsplat_rgb, err_msg="GSplat RGB (saturated) has values below 0")
                np.testing.assert_array_less(
                    gsplat_rgb, 1.0 + 1e-5, err_msg="GSplat RGB (saturated) has values above 1"
                )

        if gsplat_normal is not None:
            assert np.all(np.isfinite(gsplat_normal)), "GSplat normal contains non-finite values"

        torch.cuda.synchronize()


def _discover_test_asset_paths() -> list[str]:
    """Discover msgpack test asset files for GSplat testing.

    Returns:
        list of paths to .msgpack test files, or [] when the asset archive
        is not available (the parameterized tests are skipped in that case).

    TODO: replace @nrend_test_assets sentinel with @gsplat_render_test_assets
    once baked golden tensors are published (see D8 / Phase 6 migration plan).
    Until then this returns [] and the parametrized test_gsplat_renderer cases
    are skipped; test_render_mode_rgb_skips_depth_channel still runs.
    """
    from python.runfiles import runfiles

    RUNFILES = runfiles.Create()
    # Sentinel file from the (now-removed) nrend_test_assets archive.
    # When @gsplat_render_test_assets is published, update this path.
    test_assets_location = RUNFILES.Rlocation("nrend_test_assets/nrend_test_nerf_reference_0.2.334_250227.msgpack")
    if test_assets_location is None:
        # Asset archive not yet available — parametrized cases will be skipped.
        return []

    test_assets_dir = os.path.dirname(test_assets_location)
    if not os.path.exists(test_assets_dir):
        return []

    test_asset_paths = [
        os.path.join(test_assets_dir, f)
        for f in os.listdir(test_assets_dir)
        # only include 3dgut inputs (that's what we're testing), and "colmap", which avoids
        # dynamic objects that we don't support yet
        if os.path.isfile(os.path.join(test_assets_dir, f))
        and str(f).endswith(".msgpack")
        and "3dgut" in str(f)
        and "colmap" in str(f)
    ]

    return test_asset_paths


def _generate_test_id(asset_path: str) -> str:
    """Generate test ID from asset path.

    Args:
        asset_path: path to test asset file

    Returns:
        clean test ID (filename without extension)
    """
    filename = os.path.basename(asset_path)
    return os.path.splitext(filename)[0]


_DISCOVERED_ASSET_PATHS = _discover_test_asset_paths()

_ASSET_PATH_PARAMS: list[Any]
_ASSET_PATH_IDS: Union[Callable[[str], str], list[str]]

if _DISCOVERED_ASSET_PATHS:
    _ASSET_PATH_PARAMS = _DISCOVERED_ASSET_PATHS
    _ASSET_PATH_IDS = _generate_test_id
else:
    # Do NOT let this silently collect zero parametrized cases (pytest treats an
    # empty parametrize list as "no test exists", which is indistinguishable from
    # "everything passed" in CI). Emit a single, loudly-skipped case instead so the
    # gap is visible in test reports until @gsplat_render_test_assets is published.
    _ASSET_PATH_PARAMS = [
        pytest.param(
            "",
            marks=pytest.mark.skip(
                reason=(
                    "GSplat golden-output test assets are unavailable: "
                    "@gsplat_render_test_assets has not been published yet "
                    "(see TODO(D8) in nurec/models/gaussians/BUILD.bazel). "
                    "test_gsplat_renderer parametrized cases are being SKIPPED, "
                    "not executed -- this is a known gap, not a pass."
                )
            ),
        )
    ]
    _ASSET_PATH_IDS = ["MISSING_TEST_ASSETS"]


@pytest.mark.skipif(torch.cuda.get_device_capability() < (8, 0), reason="GSplat requires CUDA CC >= 8.0")
@pytest.mark.parametrize("asset_path", _ASSET_PATH_PARAMS, ids=_ASSET_PATH_IDS)
@pytest.mark.parametrize("use_rays", [True, False], ids=["extrays", "intrays"])
def test_gsplat_renderer(asset_path: str, use_rays: bool):
    """Test GSplatRenderer output properties against shape/dtype/range invariants.

    Infers which outputs to validate based on config.outputs.camera.* flags.

    Args:
        asset_path: path to msgpack test case file
        use_rays: If True, pass rays to GSplat renderer
    """
    test_case = GSplatRenderTestCase.from_file(asset_path, device=torch.device("cuda"))
    test_case.run(use_rays)


@pytest.mark.skipif(torch.cuda.get_device_capability() < (8, 0), reason="GSplat requires CUDA CC >= 8.0")
def test_render_mode_rgb_skips_depth_channel():
    """Rendering with render_mode="RGB" (vs "RGB+D") drops the depth channel (CDIM 4 -> 3).

    render_mode is the stable gsplat API the GSplatRenderer selects when the camera
    enable_distance output gate is off. Verifies "RGB" yields 3 channels vs 4 for "RGB+D",
    while the RGB channels and opacity (alpha) stay identical -- so the 4->3 change is
    quality-preserving.
    """
    import gsplat

    device = torch.device("cuda")
    torch.manual_seed(0)

    n = 256
    means = torch.randn(1, n, 3, device=device) * 0.4
    means[..., 2] += 4.0  # place gaussians in front of the camera (z > 0)
    quats = torch.zeros(1, n, 4, device=device)
    quats[..., 0] = 1.0  # identity rotation (w, x, y, z)
    scales = torch.full((1, n, 3), 0.05, device=device)
    opacities = torch.full((1, n), 0.6, device=device)
    colors = torch.rand(1, n, 3, device=device)

    width, height = 64, 48
    viewmats = torch.eye(4, device=device).reshape(1, 1, 4, 4)
    focal = 50.0
    ks = torch.tensor(
        [[focal, 0.0, width / 2.0], [0.0, focal, height / 2.0], [0.0, 0.0, 1.0]],
        device=device,
    ).reshape(1, 1, 3, 3)

    shared = dict(
        means=means,
        quats=quats,
        scales=scales,
        opacities=opacities,
        colors=colors,
        viewmats=viewmats,
        Ks=ks,
        width=width,
        height=height,
        sh_degree=None,
    )

    # render_mode="RGB+D": RGB + depth -> 4 channels, distance present.
    rgbd, alpha_rgbd, _ = gsplat.rasterization(**shared, render_mode="RGB+D")
    assert rgbd.shape[-1] == 4, f"expected RGB+D (4 channels), got {tuple(rgbd.shape)}"

    # render_mode="RGB": depth skipped -> 3 channels (the mode GSplatRenderer uses when
    # the enable_distance gate is off).
    rgb, alpha_rgb, _ = gsplat.rasterization(**shared, render_mode="RGB")
    assert rgb.shape[-1] == 3, f"expected RGB (3 channels), got {tuple(rgb.shape)}"

    # Dropping the depth channel must not change the rendered color or opacity (depth is
    # an independent appended channel) -> confirms the 4->3 change is quality-preserving.
    torch.testing.assert_close(rgbd[..., :3], rgb, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(alpha_rgbd, alpha_rgb, rtol=1e-4, atol=1e-4)


def _make_camera_batch_request(n: int, offset: float, *, parallel: bool) -> dict[str, Any]:
    """Small independent camera state, including the explicit world rays."""
    import gsplat

    device = torch.device("cuda")
    width, height = 64, 48
    means = torch.randn(1, n, 3, device=device) * 0.6
    means[..., 2] += 3.0
    viewmats = torch.eye(4, device=device).reshape(1, 1, 4, 4)
    viewmats[..., 0, 3] = offset
    ks = torch.tensor([[50.0, 0.0, width / 2], [0.0, 50.0, height / 2], [0.0, 0.0, 1.0]], device=device).reshape(
        1, 1, 3, 3
    )
    y, x = torch.meshgrid(
        torch.arange(height, device=device) + 0.5,
        torch.arange(width, device=device) + 0.5,
        indexing="ij",
    )
    rays = torch.stack(
        (
            torch.full_like(x, -offset),
            torch.zeros_like(x),
            torch.zeros_like(x),
            (x - width / 2) / 50,
            (y - height / 2) / 50,
            torch.ones_like(x),
        ),
        dim=-1,
    )
    return dict(
        means=means,
        quats=torch.randn(1, n, 4, device=device),
        scales=torch.rand(1, n, 3, device=device) * 0.12 + 0.05,
        opacities=torch.rand(1, n, device=device) * 0.8,
        colors=torch.randn(n, 16, 3, device=device, dtype=torch.float16) * 0.1,
        viewmats=viewmats,
        Ks=ks,
        width=width,
        height=height,
        near_plane=0.1,
        far_plane=100.0,
        radius_clip=0.0,
        eps2d=0.09,
        sh_degree=3,
        tile_size=8,
        render_mode="RGB-d",
        rasterize_mode="classic",
        camera_model="pinhole",
        global_z_order=False,
        ut_params=gsplat.rendering.UnscentedTransformParameters(),
        rolling_shutter=gsplat.RollingShutterType.GLOBAL,
        viewmats_rs=None,
        with_ut=True,
        with_eval3d=True,
        return_normals=False,
        packed=False,
        sparse_grad=False,
        absgrad=False,
        extra_signals=None,
        extra_signals_sh_degree=None,
        renderer_config=(gsplat.RendererConfig_ParallelBatch() if parallel else gsplat.RendererConfig_MixedBatch()),
        masks=None,
        rays=rays,
    )


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 0),
    reason="GSplat requires CUDA CC >= 8.0",
)
@pytest.mark.parametrize("parallel", [False, True])
@pytest.mark.parametrize(
    "variant",
    [
        "sh",
        "sh_generic",
        "ftheta_rs",
        "fourier",
        "fourier_generic",
        "fourier_shared",
        "fourier_shared_generic",
        "fourier_window",
        "fourier_window_generic",
        "direct_extra",
        "extra_sh",
    ],
)
def test_camera_batch_matches_independent_rasterizations_bitwise(parallel: bool, variant: str, monkeypatch) -> None:
    """Keep per-pixel draw order, fp16 SH arithmetic and per-camera calibration exact."""
    import gsplat

    torch.manual_seed(42)
    with torch.inference_mode():
        # Different row counts exercise padding and the flattened Gaussian-id remap.
        requests = [
            _make_camera_batch_request(120, 0.0, parallel=parallel),
            _make_camera_batch_request(120 if "shared" in variant else 143, 0.15, parallel=parallel),
        ]
        for index, request in enumerate(requests):
            n = request["means"].shape[-2]
            if variant in ("sh_generic", "fourier_generic", "fourier_shared_generic", "fourier_window_generic"):
                request["colors"] = request["colors"][:, :9].contiguous()
                request["sh_degree"] = 2
            if variant == "ftheta_rs" or variant.startswith("fourier"):
                focal = 50.0 + 10.0 * index
                request["camera_model"] = "ftheta"
                request["ftheta_coeffs"] = gsplat.rendering.FThetaCameraDistortionParameters(
                    reference_poly=(
                        gsplat.rendering.FThetaPolynomialType.ANGLE_TO_PIXELDIST
                        if index
                        else gsplat.rendering.FThetaPolynomialType.PIXELDIST_TO_ANGLE
                    ),
                    pixeldist_to_angle_poly=(0.0, 1.0 / focal, 0.0, 0.0, 0.0, 0.0),
                    angle_to_pixeldist_poly=(0.0, focal, 0.0, 0.0, 0.0, 0.0),
                    max_angle=1.5,
                    linear_cde=(1.0 + index * 0.05, index * 0.01, index * -0.02),
                )
                request["viewmats_rs"] = request["viewmats"].clone()
                request["viewmats_rs"][..., 0, 3] += 0.03
                request["rolling_shutter"] = gsplat.RollingShutterType.ROLLING_TOP_TO_BOTTOM
                request["return_normals"] = True
                request["masks"] = torch.rand(1, 1, 6, 8, device="cuda") > 0.3
            if variant.startswith("fourier"):
                # One scene-row window is shared by every state; rows outside it retain ordinary SH band zero.
                start, end = (7, 114) if "window" in variant else (0, 120)
                request["fourier_albedo"] = torch.randn(end - start, 4, 3, device="cuda") * 0.1
                request["fourier_theta"] = 0.2 + index * 0.4
                request["fourier_row_range"] = (start, end)
            elif variant == "direct_extra":
                request["render_mode"] = "RGB"
                request["extra_signals"] = torch.rand(1, n, 1, device="cuda")
            elif variant == "extra_sh":
                request["render_mode"] = "d"
                request["sh_degree"] = None
                request["extra_signals"] = torch.rand(n, 16, 3, device="cuda", dtype=torch.float16)
                request["extra_signals_sh_degree"] = 3

        shared_rays = shared_albedo = None
        if "shared" in variant:
            # Match production: independent cameras reference one ray batch and
            # one immutable Fourier parameter volume, with distinct phases.
            shared_rays = torch.stack([request["rays"] for request in requests])
            shared_albedo = torch.nn.Parameter(requests[0]["fourier_albedo"], requires_grad=True)
            for index, request in enumerate(requests):
                request["rays"] = shared_rays[index]
                request["fourier_albedo"] = shared_albedo.view_as(shared_albedo)

        independent = [gsplat.rasterization(**request) for request in requests]
        # Verify this is one GPU launch API per preparation stage, not a loop
        # that happens to return a batched output tensor.
        import gsplat.cuda._wrapper as gsplat_cuda

        original = gsplat_cuda._make_lazy_cuda_func
        calls: list[str] = []
        captured_inputs = {}
        entered_ranges = []
        exited_ranges = []

        @contextmanager
        def nvtx_range(name):
            """Record range entry/exit to check stage boundaries without a profiler."""
            entered_ranges.append(name)
            try:
                yield
            finally:
                exited_ranges.append(name)

        # --nsight must expose GPU stages even when --enable-timing is false.
        import nurec.models.gaussians.renderers as renderer_module

        monkeypatch.setattr(renderer_module, "ScopedTimer", lambda *_args, **_kwargs: nullcontext())
        monkeypatch.setattr(torch.cuda.nvtx, "range", nvtx_range)

        def tracked(name):
            """Wrap the native operation factory so kernel calls and arguments can be inspected."""
            op = original(name)

            def invoke(*args, **kwargs):
                """Record native invocation arguments and then delegate to the real operation."""
                calls.append(name)
                if name == "projection_ut_3dgs_fused_with_packed_params":
                    captured_inputs["projection_ftheta"] = kwargs["ftheta_coeffs"]
                elif name == "spherical_harmonics_with_batched_coeffs_fwd":
                    # The public GSplat Fourier wrapper forwards positional arguments.
                    schema = torch.ops.gsplat.spherical_harmonics_with_batched_coeffs_fwd.default._schema
                    arguments = dict(zip((arg.name for arg in schema.arguments), args, strict=False))
                    arguments.update(kwargs)
                    captured_inputs["albedo"] = arguments.get("fourier_albedo")
                elif name == "rasterize_to_pixels_from_world_3dgs_with_packed_params":
                    captured_inputs["rays"] = kwargs["rays"]
                    captured_inputs["raster_ftheta"] = kwargs["ftheta_coeffs"]
                return op(*args, **kwargs)

            return invoke

        monkeypatch.setattr(gsplat_cuda, "_make_lazy_cuda_func", tracked)
        renderer = object.__new__(GSplatRenderer)
        calibration = renderers_batch_prepare._camera_batch_ftheta_coeffs(renderer, requests)
        if calibration is not None:
            # Each field preserves request order independently of GSplat's device representation.
            for name, dtype in (
                ("reference_poly", torch.int32),
                ("pixeldist_to_angle_poly", torch.float32),
                ("angle_to_pixeldist_poly", torch.float32),
                ("max_angle", torch.float32),
                ("linear_cde", torch.float32),
            ):
                values = [getattr(item["ftheta_coeffs"], name) for item in requests]
                if name == "reference_poly":
                    values = [int(value) for value in values]
                expected_field = torch.tensor(values, dtype=dtype, device="cuda")
                torch.testing.assert_close(getattr(calibration, name), expected_field, rtol=0, atol=0)
        phases = (
            torch.tensor([request["fourier_theta"] for request in requests], device="cuda", dtype=torch.float64)
            if variant.startswith("fourier")
            else None
        )
        batched = renderers_batch_raster._rasterize_camera_batch(
            requests, ftheta_coeffs=calibration, fourier_phases=phases
        )
        expected_ranges = [
            f"GSplatRenderer/render_batch/{stage}(cameras=2)"
            for stage in ("projection", "SH", "intersect_sort", "rasterization")
        ]
        assert entered_ranges == exited_ranges == expected_ranges
        if shared_rays is not None:
            assert captured_inputs["rays"].data_ptr() == shared_rays.data_ptr()
            assert captured_inputs["rays"].shape == (2, 1, 48, 64, 6)
            assert shared_albedo is not None
            assert captured_inputs["albedo"].data_ptr() == shared_albedo.data_ptr()
            assert captured_inputs["albedo"].ndim == 3
        # Projection and rasterization retain the cache's exact owner, including explicit-ray calls.
        assert captured_inputs["projection_ftheta"] is calibration
        assert captured_inputs["raster_ftheta"] is calibration
        assert calls.count("projection_ut_3dgs_fused_with_packed_params") == 1
        assert calls.count("intersect_tile_with_offsets") == 1
        assert calls.count("rasterize_to_pixels_from_world_3dgs_with_packed_params") == 1
        assert (
            calls.count("assemble_proj_features_unpacked_fwd")
            + calls.count("spherical_harmonics_with_batched_coeffs_fwd")
        ) == 1
        # Check the shared completion path against raw singleton raster outputs.
        # Clipping/activation must happen once over the batch, not once per view.
        if variant not in ("direct_extra", "extra_sh"):
            from nurec.models.gaussians.renderers_batch_types import _PreparedRender

            renderer._clamp_rgb = False
            output_flags = dict(
                enable_features=True, enable_distance=True, enable_normals=requests[0]["return_normals"]
            )
            prepared = [_PreparedRender(request, output_flags, ([], [], [])) for request in requests]
            finished = renderers_batch._finish_camera_batch(renderer, prepared, batched)
            for request, raw, result in zip(requests, independent, finished, strict=True):
                assert torch.equal(result.rgb, raw[0][0, 0, ..., :3].reshape(-1, 3))
                assert torch.equal(result.opacity, raw[1][0, 0, ..., 0].reshape(-1))
                assert torch.equal(result.distance, raw[0][0, 0, ..., 3].reshape(-1))
                expected_visibility = raw[2]["radii"].amax(dim=-1).reshape(-1) > 0
                if request.get("masks") is not None:
                    assert torch.equal(result.frustum_visibility, expected_visibility.float())
                    expected_visibility &= raw[2]["tiles_per_gauss"].reshape(-1) > 0
                assert torch.equal(result.visibility, expected_visibility.float())
        for expected, actual in zip(independent, batched, strict=True):
            assert torch.equal(expected[0], actual[0])
            assert torch.equal(expected[1], actual[1])
            for name in ("radii", "tiles_per_gauss", "render_extra_signals", "normals"):
                if name in expected[2]:
                    assert torch.equal(expected[2][name], actual[2][name]), name


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Batch calibration requires CUDA")
def test_ftheta_batch_parameters_validate_storage_and_preserve_scalar_serialization() -> None:
    """Reject malformed calibration fields while retaining scalar pickle compatibility."""
    import gsplat.cuda._wrapper as gsplat_cuda

    scalar = gsplat_cuda.FThetaCameraDistortionParameters(max_angle=1.25)
    assert pickle.loads(pickle.dumps(scalar)).max_angle == scalar.max_angle
    requests = [_make_camera_batch_request(20, 0.0, parallel=False) for _ in range(2)]
    for request in requests:
        request["camera_model"] = "ftheta"
        request["ftheta_coeffs"] = scalar
    valid = gsplat_cuda._make_lazy_cuda_cls("FThetaCameraDistortionBatchedParams")
    for invalid in (
        torch.zeros(2, 6),
        torch.zeros(2, 6, device="cuda", dtype=torch.float64),
        torch.zeros(6, 2, device="cuda").T,
        torch.zeros(2, 5, device="cuda"),
    ):
        with pytest.raises((RuntimeError, ValueError)):
            native = valid(
                torch.zeros(2, device="cuda", dtype=torch.int32),
                invalid,
                torch.zeros(2, 6, device="cuda"),
                torch.ones(2, device="cuda"),
                torch.zeros(2, 3, device="cuda"),
            )
            renderers_batch_raster._prepare_camera_batch(requests, ftheta_coeffs=native)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Batch calibration requires CUDA")
def test_ftheta_batch_projection_rejects_mismatched_image_count() -> None:
    """Reject calibration whose view count differs from the projected images."""
    import gsplat

    with torch.inference_mode():
        requests = [_make_camera_batch_request(20, 0.0, parallel=False) for _ in range(2)]
        for request in requests:
            request["camera_model"] = "ftheta"
            request["ftheta_coeffs"] = gsplat.rendering.FThetaCameraDistortionParameters()
        with pytest.raises(RuntimeError, match="(views|rows|images|view count)"):
            renderers_batch_raster._prepare_camera_batch(
                requests,
                ftheta_coeffs=gsplat.prepare_ftheta_parameters([requests[0]["ftheta_coeffs"]], device="cuda"),
            )


@pytest.mark.parametrize("failure_stage", ["prepare", "raster"])
def test_camera_batch_restores_fold_after_preparation_or_raster_failure(monkeypatch, failure_stage) -> None:
    """Explicit prepared requests retain per-item folds and restore renderer state on failure."""
    import gsplat

    from nurec.models.gaussians.renderers_batch_types import _PreparedRender

    renderer = object.__new__(GSplatRenderer)
    previous_fold = {"old": True}
    renderer._fourier_fold_ref = previous_fold
    observed_folds = []

    def prepare(*args, **kwargs):
        """Prepare the configured fake render inputs while recording state for later assertions."""
        observed_folds.append(renderer._fourier_fold_ref)
        if failure_stage == "prepare" and len(observed_folds) == 2:
            raise RuntimeError("synthetic rasterization failure")
        return _PreparedRender({"camera": len(observed_folds)}, {}, ([], [], []))

    def fail(_requests, **_kwargs):
        """Inject the failure used to verify cleanup and state restoration."""
        raise RuntimeError("synthetic rasterization failure")

    monkeypatch.setattr(renderers_batch_prepare, "_prepare_camera_render", prepare)
    monkeypatch.setattr(renderers_batch_prepare, "_can_batch_view", lambda *_args: True)
    monkeypatch.setattr(renderers_batch_prepare, "_build_camera_batch_viewmats", lambda _data: [None, None])
    monkeypatch.setattr(renderers_batch, "_camera_batch_key", lambda _request: (("compatible",), None))
    monkeypatch.setattr(renderers_batch_raster, "_rasterize_camera_batch", fail)
    monkeypatch.setattr(gsplat, "rasterization", lambda **_kwargs: pytest.fail("Expected one batched rasterization"))
    folds = [{"time": 1}, {"time": 2}]
    with pytest.raises(RuntimeError, match="synthetic rasterization failure"):
        renderer.render_batch([None, None], [{}, {}], 3, ([], [], []), [[], []], fourier_folds=folds)
    assert observed_folds == folds
    assert renderer._fourier_fold_ref is previous_fold
    assert renderer.last_camera_batch_sizes == ([2] if failure_stage == "raster" else [])


def test_camera_batch_calibration_cache_tracks_order_values_and_stream():
    """Invalidate fixed-calibration cache entries when view order, coefficients or CUDA stream change."""
    import gsplat

    with torch.inference_mode():
        renderer = object.__new__(GSplatRenderer)
        requests = [_make_camera_batch_request(8, 0.0, parallel=True) for _ in range(2)]
        for index, request in enumerate(requests):
            request["camera_model"] = "ftheta"
            request["ftheta_coeffs"] = gsplat.rendering.FThetaCameraDistortionParameters(max_angle=1.5 + index * 0.1)
        first = renderers_batch_prepare._camera_batch_ftheta_coeffs(renderer, requests)
        fields = ("reference_poly", "pixeldist_to_angle_poly", "angle_to_pixeldist_poly", "max_angle", "linear_cde")
        repeated = renderers_batch_prepare._camera_batch_ftheta_coeffs(renderer, requests)
        for name in fields:
            torch.testing.assert_close(getattr(repeated, name), getattr(first, name), rtol=0, atol=0)
        reordered = renderers_batch_prepare._camera_batch_ftheta_coeffs(renderer, requests[::-1])
        for name in fields:
            torch.testing.assert_close(getattr(reordered, name), getattr(first, name).flip(0), rtol=0, atol=0)
        retained = {name: getattr(reordered, name).clone() for name in fields}
        requests[0]["ftheta_coeffs"].max_angle = 1.8
        changed = renderers_batch_prepare._camera_batch_ftheta_coeffs(renderer, requests[::-1])
        assert changed is not reordered
        for name in fields:
            torch.testing.assert_close(getattr(reordered, name), retained[name], rtol=0, atol=0)
        assert changed.max_angle.tolist() != reordered.max_angle.tolist()
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            other = renderers_batch_prepare._camera_batch_ftheta_coeffs(renderer, requests[::-1])
        torch.cuda.current_stream().wait_stream(stream)
        assert other is not changed
        for name in fields:
            torch.testing.assert_close(getattr(other, name), getattr(changed, name), rtol=0, atol=0)


def test_camera_batch_keeps_rendered_outputs_after_reusing_geometry():
    """Input scratch buffers may be overwritten; previously returned images may not."""
    with torch.inference_mode():
        requests = [_make_camera_batch_request(24, offset, parallel=True) for offset in (0.0, 0.2)]
        first = renderers_batch_raster._rasterize_camera_batch(requests)
        saved = [(colors.clone(), alpha.clone()) for colors, alpha, _ in first]
        for request in requests:
            request["means"].add_(0.7)
            request["colors"].add_(0.1)
        second = renderers_batch_raster._rasterize_camera_batch(requests)
        assert any(not torch.equal(before[0], after[0]) for before, after in zip(first, second, strict=True))
        for previous, snapshot in zip(first, saved, strict=True):
            torch.testing.assert_close(previous[0], snapshot[0], rtol=0, atol=0)
            torch.testing.assert_close(previous[1], snapshot[1], rtol=0, atol=0)


def _make_windshield_batch_coeffs(*, backward: bool = False):
    """Create nonidentity windshield coefficients that exercise distortion-aware projection."""
    import gsplat

    params = gsplat.rendering.BivariateWindshieldModelParameters()
    params.reference_poly = (
        gsplat.rendering.ExternalDistortionReferencePolynomial.BACKWARD
        if backward
        else gsplat.rendering.ExternalDistortionReferencePolynomial.FORWARD
    )
    # Nonidentity optics exercise distortion-aware projection, not just routing.
    params.horizontal_poly = torch.tensor([0.002, 1.001, 0.0007], dtype=torch.float32)
    params.vertical_poly = torch.tensor([-0.001, 0.0008, 1.002], dtype=torch.float32)
    params.horizontal_poly_inverse = torch.tensor([-0.002, 0.999, -0.0007], dtype=torch.float32)
    params.vertical_poly_inverse = torch.tensor([0.001, -0.0008, 0.998], dtype=torch.float32)
    return params


@pytest.mark.parametrize(
    "field",
    ["horizontal_poly", "vertical_poly", "horizontal_poly_inverse", "vertical_poly_inverse", "reference_poly"],
)
def test_windshield_batch_key_keeps_distinct_calibrations_separate(field: str):
    """Verify batch compatibility and per-view results through the extracted implementation."""
    with torch.inference_mode():
        first = _make_camera_batch_request(8, 0.0, parallel=True)
        second = _make_camera_batch_request(8, 0.1, parallel=True)
        first["external_distortion_coeffs"] = _make_windshield_batch_coeffs()
        second["external_distortion_coeffs"] = _make_windshield_batch_coeffs()
        first_key, first_reason = renderers_batch._camera_batch_key(first)
        second_key, second_reason = renderers_batch._camera_batch_key(second)
        assert first_reason is second_reason is None
        assert first_key == second_key  # Equal values, independently allocated objects.
        if field == "reference_poly":
            second["external_distortion_coeffs"] = _make_windshield_batch_coeffs(backward=True)
        else:
            polynomial = getattr(second["external_distortion_coeffs"], field).clone()
            polynomial[0] += 0.001
            setattr(second["external_distortion_coeffs"], field, polynomial)
        assert renderers_batch._camera_batch_key(second)[0] != first_key
        second["external_distortion_coeffs"] = None
        assert renderers_batch._camera_batch_key(second)[0] != first_key


def test_windshield_batch_key_falls_back_without_host_calibration():
    """Verify batch compatibility and per-view results through the extracted implementation."""
    from types import SimpleNamespace

    with torch.inference_mode():
        request = _make_camera_batch_request(8, 0.0, parallel=True)
        request["external_distortion_coeffs"] = SimpleNamespace()
        assert renderers_batch._camera_batch_key(request)[1] is not None
        params = _make_windshield_batch_coeffs()
        request["external_distortion_coeffs"] = SimpleNamespace(
            reference_poly=params.reference_poly,
            horizontal_poly=params.horizontal_poly.cuda(),
            vertical_poly=params.vertical_poly,
            horizontal_poly_inverse=params.horizontal_poly_inverse,
            vertical_poly_inverse=params.vertical_poly_inverse,
        )
        assert renderers_batch._camera_batch_key(request)[1] == "windshield batching requires host calibration vectors"


@pytest.mark.parametrize("parallel", [False, True])
@pytest.mark.parametrize("backward", [False, True])
@pytest.mark.parametrize("frame_count", [6, 10])
def test_windshield_frames_match_scalar_rasterizations_bitwise(
    parallel: bool, backward: bool, frame_count: int, monkeypatch
):
    """Compare six- and ten-frame rolling-shutter batches with bitwise-identical scalar rasterizations."""
    import gsplat
    import gsplat.cuda._wrapper as gsplat_cuda

    torch.manual_seed(71)
    with torch.inference_mode():
        requests = [
            _make_camera_batch_request(120 + 3 * frame, 0.04 * frame, parallel=parallel) for frame in range(frame_count)
        ]
        for request in requests:
            request["camera_model"] = "ftheta"
            request["ftheta_coeffs"] = gsplat.rendering.FThetaCameraDistortionParameters(
                reference_poly=gsplat.rendering.FThetaPolynomialType.PIXELDIST_TO_ANGLE,
                pixeldist_to_angle_poly=(0.0, 0.02, 0.0, 0.0, 0.0, 0.0),
                angle_to_pixeldist_poly=(0.0, 50.0, 0.0, 0.0, 0.0, 0.0),
                max_angle=1.5,
                linear_cde=(1.0, 0.0, 0.0),
            )
            request["external_distortion_coeffs"] = _make_windshield_batch_coeffs(backward=backward)
            request["viewmats_rs"] = request["viewmats"].clone()
            request["viewmats_rs"][..., 0, 3] += 0.03
            request["rolling_shutter"] = gsplat.RollingShutterType.ROLLING_TOP_TO_BOTTOM
            request["return_normals"] = True
        keys = [renderers_batch._camera_batch_key(request) for request in requests]
        assert all(reason is None and key == keys[0][0] for key, reason in keys)
        independent = [gsplat.rasterization(**request) for request in requests]
        assert all(output[1].count_nonzero() > 0 for output in independent)
        original = gsplat_cuda._make_lazy_cuda_func
        calls = []

        def tracked(name):
            """Wrap the native operation factory so kernel calls and arguments can be inspected."""
            op = original(name)

            def invoke(*args, **kwargs):
                """Record native invocation arguments and then delegate to the real operation."""
                calls.append(name)
                return op(*args, **kwargs)

            return invoke

        monkeypatch.setattr(gsplat_cuda, "_make_lazy_cuda_func", tracked)
        batched = renderers_batch_raster._rasterize_camera_batch(requests)
        assert calls.count("projection_ut_3dgs_fused_with_packed_params") == 1
        assert calls.count("rasterize_to_pixels_from_world_3dgs_with_packed_params") == 1
        assert len(batched) == frame_count
        for expected, actual in zip(independent, batched, strict=True):
            assert torch.equal(expected[0], actual[0])
            assert torch.equal(expected[1], actual[1])
            for name in ("radii", "tiles_per_gauss", "normals"):
                assert torch.equal(expected[2][name], actual[2][name]), name


def _make_independent_batch_renderer(variant: str, parallel: bool, use_rays: bool = True) -> GSplatRenderer:
    """Create a real renderer with explicit output gates and a minimal serialized model config."""
    from types import SimpleNamespace

    has_extra = variant in ("extra", "extra_sh", "fallback_channels")
    has_rgb = variant not in ("extra", "extra_sh", "depth_only")
    particle = dict(
        camera_extra_signal_dim=3 if has_extra else 0, camera_extra_signal_sph_degree=3 if variant == "extra_sh" else 0
    )
    model = SimpleNamespace(
        serialize_to_json_dict=lambda **_kwargs: {
            "nurec_data": {"config": {"saturate_radiance": True, "particle": particle}}
        }
    )
    config = GSplatRendererConfig.model_validate(
        dict(
            name="3dgut-gsplat",
            use_rays=use_rays,
            packed=False,
            sparse_grad=False,
            absgrad=False,
            renderer_config="parallel_batch" if parallel else "mixed_batch",
            outputs=dict(
                camera=dict(
                    enable_features=has_rgb,
                    enable_distance=variant != "rgb_only",
                    enable_normals=True,
                    enable_extended_features=False,
                    enable_sensor_features=has_extra,
                )
            ),
            active_tile_mask=dict(enabled=variant == "masked"),
            tiling=dict(strategy="custom", camera=dict(tile_width=8, tile_height=8)),
        )
    )
    # This test double supplies the serialized configuration consumed by renderer initialization.
    return GSplatRenderer(config, cast(BaseModel, model))


def _independent_camera_calibration(index: int, variant: str):
    """Build per-view pinhole/FTheta calibration, optionally including a shared windshield model."""
    from ncore.data import (
        BivariateWindshieldModelParameters,
        FThetaCameraModelParameters,
        OpenCVFisheyeCameraModelParameters,
        OpenCVPinholeCameraModelParameters,
        ReferencePolynomial,
        ShutterType,
    )

    resolution = np.array([64, 48], dtype=np.uint64)
    principal_point = np.array([32.0 + index * 0.1, 24.0], dtype=np.float32)
    shutter_type = (
        ShutterType.ROLLING_TOP_TO_BOTTOM if variant in ("rolling", "ftheta", "windshield") else ShutterType.GLOBAL
    )
    if variant == "distorted_fisheye":
        return OpenCVFisheyeCameraModelParameters(
            resolution=resolution,
            principal_point=principal_point,
            shutter_type=shutter_type,
            focal_length=np.array([50.0, 50.0], dtype=np.float32),
            radial_coeffs=np.array([0.1 + index * 0.01, -0.02, 0.003, -0.0004], dtype=np.float32),
            max_angle=1.5,
        )
    if variant not in ("ftheta", "windshield"):
        distorted = variant == "distorted_pinhole"
        return OpenCVPinholeCameraModelParameters(
            resolution=resolution,
            principal_point=principal_point,
            shutter_type=shutter_type,
            focal_length=np.array([50.0, 50.0], dtype=np.float32),
            radial_coeffs=np.array(
                [0.1 + index * 0.01, -0.02, 0.003, 0.0, 0.0, 0.0] if distorted else [0.0] * 6, dtype=np.float32
            ),
            tangential_coeffs=np.array([0.005, -0.003] if distorted else [0.0, 0.0], dtype=np.float32),
            thin_prism_coeffs=np.zeros(4, dtype=np.float32),
        )
    focal = 50.0 + index * 5.0
    camera = FThetaCameraModelParameters(
        resolution=resolution,
        principal_point=principal_point,
        shutter_type=shutter_type,
        reference_poly=FThetaCameraModelParameters.PolynomialType.PIXELDIST_TO_ANGLE,
        pixeldist_to_angle_poly=np.array([0, 1 / focal, 0, 0, 0, 0], dtype=np.float32),
        angle_to_pixeldist_poly=np.array([0, focal, 0, 0, 0, 0], dtype=np.float32),
        linear_cde=np.array([1.0, 0.0, 0.0], dtype=np.float32),
        max_angle=1.5,
    )
    if variant == "windshield":
        camera.external_distortion_parameters = BivariateWindshieldModelParameters(
            reference_poly=ReferencePolynomial.FORWARD,
            horizontal_poly=np.array([0.002, 1.001, 0.0007], dtype=np.float32),
            vertical_poly=np.array([-0.001, 0.0008, 1.002], dtype=np.float32),
            horizontal_poly_inverse=np.array([-0.002, 0.999, -0.0007], dtype=np.float32),
            vertical_poly_inverse=np.array([0.001, -0.0008, 0.998], dtype=np.float32),
        )
    return camera


def _independent_camera_view(index: int, variant: str):
    """Create one real ray bundle and collected Gaussian state with distinct pose/time/frame identity."""
    from nurec.libs.vren.interface import generate_world_rays_shutter_pose_batch

    parameters = _independent_camera_calibration(index, variant)
    start = torch.tensor([-index * 0.15, 0, 0, 0, 0, 0, 1], device="cuda", dtype=torch.float32)
    end = start.clone()
    if variant in ("rolling", "ftheta", "windshield"):
        end[0] += 0.03
    poses = torch.stack((start, end)).unsqueeze(0)
    timestamps = torch.tensor([[1_000_000 + index * 111, 1_010_000 + index * 87]], device="cuda", dtype=torch.int64)
    rays, times = generate_world_rays_shutter_pose_batch([parameters], poses, timestamps)
    data = RenderingData(
        rays=rays.reshape(1, 48, 64, 6),
        sensor_model_parameters=[parameters],
        poses_tquat_startend=poses,
        timestamps_startend_us=timestamps,
        timestamps_startend_us_cpu=timestamps.cpu(),
        rays_timestamps_us=times.reshape(1, 48, 64, 1),
    )
    if variant == "masked":
        # Nontrivial masks exercise output visibility narrowing as well as actual raster suppression.
        data.active_tile_mask = (torch.arange(48, device="cuda").reshape(1, 6, 8) + index) % 3 != 0
    request = _make_camera_batch_request(120 + index * 7, 0.0, parallel=True)
    n = request["means"].shape[-2]
    features = request["colors"].reshape(n, -1)
    if variant in ("extra", "extra_sh", "depth_only"):
        features = request["colors"][:, 0, :].float()
    extra_width = 48 if variant == "extra_sh" else (3 if variant in ("extra", "fallback_channels") else 0)
    gaussians = dict(
        positions=request["means"][0],
        rotations=request["quats"][0],
        scales=request["scales"][0],
        densities=request["opacities"][0],
        features=features,
        extra_signal=torch.empty(n, 0, device="cuda"),
        camera_extra_signal=torch.randn(n, extra_width, device="cuda"),
        lidar_extra_signal=torch.empty(n, 0, device="cuda"),
    )
    return data, gaussians


def _independent_fourier_snapshots(gaussians):
    """Give each view its own phase and Fourier volume, including different Gaussian row counts."""
    snapshots = []
    for index, parameters in enumerate(gaussians):
        count = parameters["positions"].shape[0]
        snapshots.append(
            dict(
                albedo=torch.randn(count, 4, 3, device="cuda") * 0.1,
                start=0,
                size=count,
                frame_timestamp_us=200 + index * 400,
                timestamps_us_min=0,
                timestamps_us_max=1000,
                remap_min=0.0,
                remap_max=1.0,
            )
        )
    return snapshots


def _assert_independent_renderer_outputs_equal(actual, expected):
    """Require bitwise equality for all image channels, visibility and activated extra signals."""
    for name in ("rgb", "opacity", "distance", "normal", "visibility", "frustum_visibility"):
        left, right = getattr(actual, name), getattr(expected, name)
        assert (left is None) == (right is None), name
        if right is not None:
            assert torch.equal(left, right), name
    assert (actual.extra_ray_signals is None) == (expected.extra_ray_signals is None)
    if expected.extra_ray_signals is not None:
        for left, right in zip(actual.extra_ray_signals.to_tuple(), expected.extra_ray_signals.to_tuple(), strict=True):
            assert (left is None) == (right is None)
            if right is not None:
                assert torch.equal(left, right)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 0),
    reason="GSplat requires CUDA CC >= 8.0",
)
@pytest.mark.parametrize("parallel", [False, True])
@pytest.mark.parametrize(
    "variant",
    [
        "global",
        "rolling",
        "distorted_pinhole",
        "distorted_fisheye",
        "ftheta",
        "windshield",
        "masked",
        "fourier",
        "extra",
        "extra_sh",
        "rgb_only",
        "depth_only",
        "fallback_channels",
        "mixed_windshield",
        "mixed_fourier",
    ],
)
@pytest.mark.parametrize("count", [1, 2])
@pytest.mark.parametrize("use_rays", [True, False])
@pytest.mark.parametrize("distance_mode", ["accumulated", "expected"])
def test_camera_batch_matches_unchanged_renderer_bitwise(
    variant, parallel, count, use_rays, distance_mode, monkeypatch
):
    """Compare the complete public batch API with independent calls to the scalar renderer."""
    torch.manual_seed(173)
    with torch.inference_mode():
        renderer = _make_independent_batch_renderer(variant, parallel, use_rays)
        renderer.config.distance_mode_camera = distance_mode
        assert renderer.use_rays is use_rays
        # A third windshield view must render separately while the first two FTheta views share one launch.
        view_variants = (
            (["ftheta", "ftheta", "windshield"] if count == 2 else ["ftheta"])
            if variant.startswith("mixed")
            else [variant] * count
        )
        views = [_independent_camera_view(index, kind) for index, kind in enumerate(view_variants)]
        data, gaussians = map(list, zip(*views, strict=True))
        metadata = [
            [FrameMeta(unique_sensor_idx=index, unique_frame_idx=index + 11, training_frame_idx=index)]
            for index in range(len(views))
        ]
        folds = _independent_fourier_snapshots(gaussians) if variant in ("fourier", "mixed_fourier") else None
        signals = (
            (["velocity"], [3], [torch.sigmoid])
            if variant in ("extra", "extra_sh", "fallback_channels")
            else ([], [], [])
        )
        expected = []
        for index in range(len(views)):
            renderer._fourier_fold_ref = folds[index] if folds is not None else None
            expected.append(renderer.render(data[index], gaussians[index], 3, signals, frame_meta=metadata[index]))
        retained_fold = renderer._fourier_fold_ref
        original_render = renderer.render
        scalar_calls = []

        def scalar(*args, **kwargs):
            """Track actual fallback calls while executing the scalar renderer."""
            scalar_calls.append(args[0])
            return original_render(*args, **kwargs)

        monkeypatch.setattr(renderer, "render", scalar)
        actual = renderer.render_batch(data, gaussians, 3, signals, metadata, fourier_folds=folds)
        assert renderer._fourier_fold_ref is retained_fold
        expected_groups = (
            [2, 1]
            if variant.startswith("mixed") and count == 2
            else ([1] * count if variant == "fallback_channels" else [len(views)])
        )
        assert renderer.last_camera_batch_sizes == expected_groups
        assert len(scalar_calls) == (count if variant == "fallback_channels" else 0)
        assert all(result.opacity.count_nonzero() > 0 for result in expected)
        for result, reference in zip(actual, expected, strict=True):
            _assert_independent_renderer_outputs_equal(result, reference)


@pytest.mark.parametrize("count", [1, 2])
@pytest.mark.parametrize("fails", [False, True])
def test_original_renderer_fallback_retains_view_and_fourier_identity(count, fails):
    """Singleton/unsupported requests use scalar rendering and restore the saved Fourier state on failure."""
    from types import SimpleNamespace

    data, gaussians, metadata = [object() for _ in range(count)], [{} for _ in range(count)], [[] for _ in range(count)]
    previous = {"retained": True}
    folds = [{"view": index} for index in range(count)]
    calls = []
    renderer = SimpleNamespace(_use_3dgut=False, use_rays=True, _fourier_fold_ref=previous)

    def scalar(view, parameters, degree, signals, *, frame_meta):
        """Observe original scalar inputs and fail optionally without requiring GPU rendering."""
        index = len(calls)
        assert view is data[index] and parameters is gaussians[index] and frame_meta is metadata[index]
        assert renderer._fourier_fold_ref is folds[index]
        calls.append(index)
        if fails:
            raise RuntimeError("scalar render failure")
        return view

    renderer.render = scalar
    with torch.no_grad():
        if fails:
            with pytest.raises(RuntimeError, match="scalar render failure"):
                renderers_batch.render_batch(renderer, data, gaussians, 3, ([], [], []), metadata, folds)
        else:
            assert renderers_batch.render_batch(renderer, data, gaussians, 3, ([], [], []), metadata, folds) == data
            assert renderer.last_camera_batch_sizes == [1] * count
    assert renderer._fourier_fold_ref is previous


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_ftheta_prepared_snapshot_preserves_scalar_api(device):
    """Round-trip scalar calibration and retain ordered snapshots after source edits/deletion."""
    import gsplat

    first = gsplat.rendering.FThetaCameraDistortionParameters(max_angle=1.5)
    second = gsplat.rendering.FThetaCameraDistortionParameters(max_angle=2.0)
    prepared = gsplat.prepare_ftheta_parameters([first, second, first], device=device)
    native = prepared
    assert native.reference_poly.shape == (3,) and native.reference_poly.dtype == torch.int32
    assert native.pixeldist_to_angle_poly.shape == (3, 6)
    assert native.max_angle.dtype == torch.float32
    assert native.max_angle.tolist() == [1.5, 2.0, 1.5]
    first.max_angle = 1.0
    restored = pickle.loads(pickle.dumps(first))
    assert restored.max_angle == 1.0
    del first, second
    assert prepared.max_angle.data_ptr() == native.max_angle.data_ptr()
    assert native.max_angle.tolist() == [1.5, 2.0, 1.5]
    viewmats = torch.eye(4, device=device).repeat(3, 1, 1)
    _validate_ftheta_parameters(prepared, device=prepared.device, camera_model="ftheta", viewmats=viewmats)
    with pytest.raises(ValueError, match="view count"):
        _validate_ftheta_parameters(prepared, device=prepared.device, camera_model="ftheta", viewmats=viewmats[:2])
    with pytest.raises(ValueError, match="device"):
        _validate_ftheta_parameters(prepared, device=torch.device("meta"), camera_model="ftheta", viewmats=viewmats)
    with pytest.raises(ValueError, match="at least one"):
        gsplat.prepare_ftheta_parameters([], device=device)


def test_ftheta_prepared_renderer_cache_separates_cuda_streams():
    """Reuse registered calibration tables within each CUDA stream and retain both entries."""
    import gsplat

    with torch.inference_mode():
        renderer = object.__new__(GSplatRenderer)
        requests = [_make_camera_batch_request(8, 0.0, parallel=True) for _ in range(2)]
        renderer._prepared_ftheta_adapters = {}
        for index, request in enumerate(requests):
            request["camera_model"] = "ftheta"
            request["ftheta_coeffs"] = gsplat.rendering.FThetaCameraDistortionParameters(max_angle=1.5 + index * 0.5)
            calibration = object()
            renderer._prepared_ftheta_adapters[(id(calibration), request["means"].device)] = (
                calibration,
                {"ftheta_coeffs": request["ftheta_coeffs"]},
            )

        first = renderers_batch_prepare._camera_batch_ftheta_coeffs(renderer, requests)
        assert renderers_batch_prepare._camera_batch_ftheta_coeffs(renderer, requests) is first
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            other = renderers_batch_prepare._camera_batch_ftheta_coeffs(renderer, requests)
            assert renderers_batch_prepare._camera_batch_ftheta_coeffs(renderer, requests) is other
        torch.cuda.current_stream().wait_stream(stream)

        assert other is not first
        assert renderers_batch_prepare._camera_batch_ftheta_coeffs(renderer, requests) is first
        fields = ("reference_poly", "pixeldist_to_angle_poly", "angle_to_pixeldist_poly", "max_angle", "linear_cde")
        for name in fields:
            torch.testing.assert_close(getattr(other, name), getattr(first, name), rtol=0, atol=0)
        assert first.max_angle.tolist() == [1.5, 2.0]


@pytest.mark.parametrize("parallel", [False, True])
def test_public_rasterization_accepts_prepared_ftheta(parallel):
    """The public calibration argument selects scalar or prepared projection with identical pixels."""
    import gsplat

    with torch.inference_mode():
        request = _make_camera_batch_request(120, 0.0, parallel=parallel)
        request["camera_model"] = "ftheta"
        parameters = gsplat.rendering.FThetaCameraDistortionParameters(
            pixeldist_to_angle_poly=(0.0, 0.02, 0.0, 0.0, 0.0, 0.0),
            angle_to_pixeldist_poly=(0.0, 50.0, 0.0, 0.0, 0.0, 0.0),
            max_angle=1.5,
            linear_cde=(1.0, 0.0, 0.0),
        )
        scalar = gsplat.rasterization(**request, ftheta_coeffs=parameters)
        prepared = gsplat.prepare_ftheta_parameters([parameters], device="cuda")
        pointer = prepared.max_angle.data_ptr()
        for _ in range(2):
            actual = gsplat.rasterization(**request, ftheta_coeffs=prepared)
            assert torch.equal(actual[0], scalar[0])
            assert torch.equal(actual[1], scalar[1])
            assert prepared.max_angle.data_ptr() == pointer
        request["rays"] = None
        scalar = gsplat.rasterization(**request, ftheta_coeffs=parameters)
        actual = gsplat.rasterization(**request, ftheta_coeffs=prepared)
        assert torch.equal(actual[0], scalar[0])
        assert torch.equal(actual[1], scalar[1])


@pytest.mark.parametrize("parallel", [False, True])
def test_public_prepared_ftheta_preserves_per_view_calibration(parallel):
    """Two distinct lens calibrations must match their scalar renders in the original view order."""
    import gsplat

    torch.manual_seed(91)
    with torch.inference_mode():
        request = _make_camera_batch_request(120, 0.0, parallel=parallel)
        request["camera_model"] = "ftheta"
        parameters = [
            gsplat.rendering.FThetaCameraDistortionParameters(
                pixeldist_to_angle_poly=(0.0, 1.0 / focal, 0.0, 0.0, 0.0, 0.0),
                angle_to_pixeldist_poly=(0.0, focal, 0.0, 0.0, 0.0, 0.0),
                max_angle=1.5,
                linear_cde=(1.0, 0.0, 0.0),
            )
            for focal in (45.0, 60.0)
        ]
        expected = [gsplat.rasterization(**request, ftheta_coeffs=p) for p in parameters]
        request["viewmats"] = request["viewmats"].repeat(1, 2, 1, 1)
        request["Ks"] = request["Ks"].repeat(1, 2, 1, 1)
        request["rays"] = request["rays"].reshape(1, 1, request["height"], request["width"], 6).repeat(1, 2, 1, 1, 1)
        prepared = gsplat.prepare_ftheta_parameters(parameters, device="cuda")
        actual = gsplat.rasterization(**request, ftheta_coeffs=prepared)
        for camera, reference in enumerate(expected):
            assert torch.equal(actual[0][:, camera : camera + 1], reference[0])
            assert torch.equal(actual[1][:, camera : camera + 1], reference[1])


def test_ftheta_prepared_renderer_cache_reuses_alternating_groups():
    """Retain multiple immutable calibration arrangements without packing again when groups alternate."""
    import gsplat

    renderer = object.__new__(GSplatRenderer)
    requests = [_make_camera_batch_request(8, 0.0, parallel=True) for _ in range(2)]
    renderer._prepared_ftheta_adapters = {}
    for index, request in enumerate(requests):
        request["camera_model"] = "ftheta"
        request["ftheta_coeffs"] = gsplat.rendering.FThetaCameraDistortionParameters(max_angle=1.5 + index)
        calibration = object()
        renderer._prepared_ftheta_adapters[(id(calibration), request["means"].device)] = (
            calibration,
            {"ftheta_coeffs": request["ftheta_coeffs"]},
        )
    forward = renderers_batch_prepare._camera_batch_ftheta_coeffs(renderer, requests)
    reverse = renderers_batch_prepare._camera_batch_ftheta_coeffs(renderer, requests[::-1])
    assert renderers_batch_prepare._camera_batch_ftheta_coeffs(renderer, requests) is forward
    assert renderers_batch_prepare._camera_batch_ftheta_coeffs(renderer, requests[::-1]) is reverse
    assert torch.equal(forward.max_angle.flip(0), reverse.max_angle)


@pytest.mark.parametrize("destination", ["meta", "cuda"])
@pytest.mark.parametrize("prewarm_destination", [False, True])
@torch.no_grad()
def test_prepared_ftheta_adapters_follow_render_device(destination, prewarm_destination, monkeypatch):
    """Reusing or repreparing the same camera on another device must never return old-device intrinsics."""
    from types import SimpleNamespace

    from nurec.models.gaussians.renderers import SensorModelParametersAdapter

    renderer = _make_independent_batch_renderer("ftheta", parallel=True, use_rays=False)
    calibration = _independent_camera_calibration(0, "ftheta")
    cameras = [SimpleNamespace(intrinsics=calibration)]
    cpu = torch.device("cpu")
    device = torch.device("cuda", torch.cuda.current_device()) if destination == "cuda" else torch.device("meta")
    factory = SensorModelParametersAdapter.factory
    factory_devices = []

    def make_adapter(parameters, target, pool, *, cache_intrinsics=True):
        """Prepared and transient batch intrinsics must both stay outside the session-constant pool."""
        assert not cache_intrinsics
        factory_devices.append(torch.device(target))
        return factory(parameters, target, pool, cache_intrinsics=cache_intrinsics)

    def prepare_table(parameters, target):
        """Isolate native CUDA-only calibration packing from device-aware adapter selection."""
        return SimpleNamespace(parameters=tuple(parameters), native=object())

    def project(target):
        """Exercise production projection preparation without launching a raster kernel."""
        matrix = torch.eye(4, device=target)
        return renderers_batch_prepare._prepare_camera_projection(
            renderer, SimpleNamespace(w=64, h=48), calibration, target, (matrix, matrix)
        )

    monkeypatch.setattr(SensorModelParametersAdapter, "factory", staticmethod(make_adapter))
    monkeypatch.setattr(renderers_batch_prepare, "_prepare_ftheta_table", prepare_table)
    renderers_batch_prepare.prepare_static_ftheta(renderer, cameras, cpu)
    original = project(cpu).sensor_kwargs["Ks"]
    assert original.device == cpu
    assert factory_devices == [cpu]

    # An unindexed CUDA device must share the same prepared entry as its resolved index.
    preparation_device = torch.device(destination)
    if prewarm_destination:
        renderers_batch_prepare.prepare_static_ftheta(renderer, cameras, preparation_device)
    assert project(device).sensor_kwargs["Ks"].device == device
    assert factory_devices == [cpu, device]
    if not prewarm_destination:
        renderers_batch_prepare.prepare_static_ftheta(renderer, cameras, preparation_device)
    prepared = project(device).sensor_kwargs["Ks"]
    calls_before_reuse = list(factory_devices)
    for target in (cpu, device, cpu, device):
        renderers_batch_prepare.prepare_static_ftheta(renderer, cameras, target)
        intrinsics = project(target).sensor_kwargs["Ks"]
        assert intrinsics.device == target
        assert intrinsics is (original if target == cpu else prepared)
    assert factory_devices == calls_before_reuse
    assert set(renderer._prepared_ftheta_adapters) == {(id(calibration), cpu), (id(calibration), device)}
    assert len(renderer._prepared_ftheta_tables) == 2


@pytest.mark.parametrize("parallel", [False, True])
def test_prepared_ftheta_cache_bounds_calibrations_without_invalidating_handles(parallel):
    """Public preparation releases unused snapshots while caller-owned evicted inputs still render exactly."""
    import gc
    import weakref

    from nurec.render.render import RenderableModel

    torch.manual_seed(153)
    with torch.inference_mode():
        renderer = _make_independent_batch_renderer("ftheta", parallel)
        model = torch.nn.Module()
        model.register_parameter("device_anchor", torch.nn.Parameter(torch.empty(0, device="cuda")))
        model._camera_renderer = renderer
        renderable = RenderableModel(model)
        data, gaussians = _independent_camera_view(0, "ftheta")
        calibration = data.sensor_model_parameters[0]
        retained = renderable.prepare_camera_inputs([(calibration, (64, 48))])[0]
        data.sensor_model_parameters = [retained.intrinsics]
        expected = renderer.render_batch([data], [gaussians], 3, ([], [], []), [[]])[0]
        assert expected.opacity.count_nonzero() > 0

        capacity = renderers_batch_prepare._PREPARED_FTHETA_CACHE_CAPACITY
        unused = []
        for index in range(1, capacity + 9):
            prepared = renderable.prepare_camera_inputs([(_independent_camera_calibration(index, "ftheta"), (64, 48))])[
                0
            ]
            unused.append(weakref.ref(prepared.intrinsics))
            assert len(renderer._prepared_ftheta_adapters) <= capacity
            assert len(renderer._prepared_ftheta_tables) <= capacity
        del prepared
        gc.collect()
        assert all(reference() is None for reference in unused[:8])
        assert len(renderable._static_camera_inputs.prepared_cameras) == capacity
        assert (id(retained.intrinsics), renderable.device) not in renderer._prepared_ftheta_adapters

        # Eviction drops reusable cache ownership; the request still owns its immutable calibration snapshot.
        actual = renderer.render_batch([data], [gaussians], 3, ([], [], []), [[]])[0]
        _assert_independent_renderer_outputs_equal(actual, expected)
        renderers_batch_prepare.prepare_static_ftheta(renderer, [retained], renderable.device)
        assert (id(retained.intrinsics), renderable.device) in renderer._prepared_ftheta_adapters
        actual = renderer.render_batch([data], [gaussians], 3, ([], [], []), [[]])[0]
        _assert_independent_renderer_outputs_equal(actual, expected)

        # Re-preparation after upstream eviction creates an equal snapshot with an independent lifetime.
        replacement = renderable.prepare_camera_inputs([(calibration, (64, 48))])[0]
        assert replacement is not retained
        data.sensor_model_parameters = [replacement.intrinsics]
        actual = renderer.render_batch([data], [gaussians], 3, ([], [], []), [[]])[0]
        _assert_independent_renderer_outputs_equal(actual, expected)


@pytest.mark.parametrize("parallel", [False, True])
def test_prepared_ftheta_cache_bounds_ordered_groups_and_preserves_borrowed_tensors(parallel):
    """Cache eviction preserves caller-owned native calibration and exact pixels."""
    import gc
    import weakref

    from itertools import islice, permutations
    from types import SimpleNamespace

    from nurec.models.gaussians.renderers import SensorModelParametersAdapter

    torch.manual_seed(157)
    with torch.inference_mode():
        renderer = _make_independent_batch_renderer("ftheta", parallel)
        cameras = [SimpleNamespace(intrinsics=_independent_camera_calibration(index, "ftheta")) for index in range(5)]
        renderers_batch_prepare.prepare_static_ftheta(
            renderer, cameras, torch.device("cuda", torch.cuda.current_device())
        )
        requests = [_make_camera_batch_request(24 + index, 0.02 * index, parallel=parallel) for index in range(5)]
        for camera, request in zip(cameras, requests, strict=True):
            request.update(renderer._prepared_ftheta_adapters[(id(camera.intrinsics), request["means"].device)][1])
            request["camera_model"] = "ftheta"
        borrowed = renderers_batch_prepare._camera_batch_ftheta_coeffs(renderer, requests)
        fields = ("reference_poly", "pixeldist_to_angle_poly", "angle_to_pixeldist_poly", "max_angle", "linear_cde")
        snapshot = {name: getattr(borrowed, name).clone() for name in fields}
        original_key = renderers_batch_prepare._ftheta_table_key(
            [request["ftheta_coeffs"] for request in requests], borrowed.max_angle.device
        )
        handle_ref = weakref.ref(renderer._prepared_ftheta_tables[original_key].native)
        assert renderers_batch_prepare._camera_batch_ftheta_coeffs(renderer, requests) is borrowed
        expected = renderers_batch_raster._rasterize_camera_batch(requests, ftheta_coeffs=borrowed)
        assert any(alpha.count_nonzero() > 0 for _, alpha, _ in expected)

        capacity = renderers_batch_prepare._PREPARED_FTHETA_CACHE_CAPACITY
        # Five ordered cameras permit 120 unique arrangements, exceeding the independent table bound.
        orders = list(islice(permutations(range(5)), capacity + 9))
        recent_key = None
        for index, order in enumerate(orders[1:]):
            ordered = [requests[position] for position in order]
            renderers_batch_prepare._camera_batch_ftheta_coeffs(renderer, ordered)
            if index == 0:
                recent_key = renderers_batch_prepare._ftheta_table_key(
                    [request["ftheta_coeffs"] for request in ordered], borrowed.max_angle.device
                )
            if index == capacity - 2:
                recent_order = [requests[position] for position in orders[1]]
                renderers_batch_prepare._camera_batch_ftheta_coeffs(renderer, recent_order)
            assert len(renderer._prepared_ftheta_tables) <= capacity
        gc.collect()
        assert len(renderer._prepared_ftheta_adapters) == 5
        assert original_key not in renderer._prepared_ftheta_tables
        assert recent_key in renderer._prepared_ftheta_tables
        assert handle_ref() is borrowed
        assert all(torch.equal(getattr(borrowed, name), snapshot[name]) for name in fields)

        rebuilt = renderers_batch_prepare._camera_batch_ftheta_coeffs(renderer, requests)
        assert rebuilt is not borrowed
        assert all(torch.equal(getattr(rebuilt, name), getattr(borrowed, name)) for name in fields)
        actual = renderers_batch_raster._rasterize_camera_batch(requests, ftheta_coeffs=rebuilt)
        for result, reference in zip(actual, expected, strict=True):
            assert torch.equal(result[0], reference[0])
            assert torch.equal(result[1], reference[1])

        # Cached identity keys must own the scalar objects even after the adapter store releases them.
        identities = tuple(id(request["ftheta_coeffs"]) for request in requests)
        renderer._prepared_ftheta_adapters.clear()
        for request in requests:
            del request["ftheta_coeffs"]
        del ordered, recent_order
        gc.collect()
        entry = renderer._prepared_ftheta_tables[original_key]
        assert tuple(id(parameter) for parameter in entry.parameters) == identities
        for camera, parameter in zip(cameras, entry.parameters, strict=True):
            adapter = SensorModelParametersAdapter.factory(
                camera.intrinsics, borrowed.max_angle.device, renderer._camera_sensor_tensors
            )
            reference = renderers_batch_prepare._prepare_ftheta_table(
                [adapter.get_gsplat_sensor_params()["ftheta_coeffs"]], borrowed.max_angle.device
            )
            row = renderers_batch_prepare._prepare_ftheta_table([parameter], borrowed.max_angle.device)
            assert all(torch.equal(getattr(row.native, name), getattr(reference.native, name)) for name in fields)
        # The evicted native owner is released after its final caller gives it up.
        del borrowed
        gc.collect()
        assert handle_ref() is None


@pytest.mark.parametrize("clamp_rgb", [False, True])
def test_camera_batch_honors_owner_rgb_clamp(monkeypatch, clamp_rgb) -> None:
    """Keep HDR radiance for post-processing when the composite disables renderer clipping."""
    from types import SimpleNamespace

    from nurec.models.gaussians.renderers_batch_types import _PreparedRender

    renderer = SimpleNamespace(_clamp_rgb=clamp_rgb)
    request = {"width": 1, "height": 1, "packed": False}
    prepared = _PreparedRender(
        request, dict(enable_features=True, enable_distance=False, enable_normals=False), ([], [], [])
    )
    colors = torch.tensor([[[1.5, -0.5, 0.25]]])
    monkeypatch.setattr(renderers_batch, "_render_visibility", lambda *_args: (None, None))
    result = renderers_batch._finish_render_buffers(renderer, prepared, colors, torch.ones(1, 1, 1), {})
    expected = colors.clamp(0, 1) if clamp_rgb else colors
    assert torch.equal(result.rgb, expected)


@pytest.mark.parametrize(
    ("tiling_mode", "camera_local", "eligible"),
    [("plain", False, True), ("macro-auto", False, False), ("macro-8", False, False), ("plain", True, False)],
)
def test_camera_batch_keeps_macro_and_camera_local_requests_on_scalar_path(
    monkeypatch, tiling_mode, camera_local, eligible
) -> None:
    """Reserve dense world-ray batching for supported views; retain main's other renderer paths."""
    from types import SimpleNamespace

    renderer = SimpleNamespace(_use_3dgut=True, config=SimpleNamespace(camera_tiling_mode=tiling_mode))
    rendering = SimpleNamespace(sensor_model_parameters=[object()], rays_in_camera_space=camera_local)
    monkeypatch.setattr(renderers_batch_prepare, "get_union_types", lambda _union: (object,))
    with torch.no_grad():
        assert renderers_batch_prepare._can_batch_view(renderer, rendering) is eligible
