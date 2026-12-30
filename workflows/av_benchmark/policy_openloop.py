# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run Alpamayo2-Super on the real and the NuRec camera history of one PhysicalAI-AV clip.

Writes the sampled trajectories of both conditions, per t0 and seed, for the Tier 3 reducers.
Runs outside the nre build: the policy code and weights come from the caller's environment.
"""

import argparse
import importlib.metadata
import io
import json

from pathlib import Path

import numpy as np

from PIL import Image, ImageFilter


SCHEMA = "nurec-t3-trajectories/1"
PROBE_SCHEMA = "nurec-t3-probe/1"
MAX_LAG_US = 1000
TOP_P = 0.98
TEMPERATURE = 0.6


def align_offset(pai_ts: np.ndarray, render_ts: np.ndarray) -> tuple[int, float]:
    """Constant offset (render - PAI) of two frame-timestamp series of one camera.

    The series share the camera's frame-to-frame jitter, so the shift whose interval sequences agree
    best pairs the same frames; the offset is then the median timestamp difference over that pairing.
    """
    window = min(len(pai_ts), len(render_ts)) // 2
    costs: dict[int, float] = {}
    for shift in range(-(len(render_ts) - window - 1), len(pai_ts) - window):
        lo, hi = max(0, -shift), min(len(render_ts), len(pai_ts) - shift)
        if hi - lo > window:
            costs[shift] = float(np.abs(np.diff(render_ts[lo:hi]) - np.diff(pai_ts[lo + shift : hi + shift])).mean())
    if not costs:
        raise ValueError("timestamp series too short to align")
    shift = min(costs, key=costs.__getitem__)
    if sum(cost == costs[shift] for cost in costs.values()) > 1:
        raise ValueError("several shifts align equally well; the frame intervals carry no jitter to pair them by")
    lo, hi = max(0, -shift), min(len(render_ts), len(pai_ts) - shift)
    diff = render_ts[lo:hi] - pai_ts[lo + shift : hi + shift]
    return int(np.median(diff)), float(diff.std())


def match_frames(wanted_ts: np.ndarray, render_ts: np.ndarray, offset_us: int) -> tuple[np.ndarray, int]:
    """Index of the render nearest each wanted PAI timestamp, and the largest residual lag."""
    target = np.asarray(wanted_ts) + offset_us
    idx = np.abs(render_ts[None, :] - target[:, None]).argmin(axis=1)
    return idx, int(np.abs(render_ts[idx] - target).max())


def overlay_hood(frame: np.ndarray, hood_rgba: np.ndarray) -> np.ndarray:
    """Composite an RGBA ego hood over an HxWx3 uint8 frame with the gRPC server's blend: img*(1-a) + hood*a."""
    hood = hood_rgba.astype(np.float32) / 255.0
    if hood.shape[:2] != frame.shape[:2]:
        raise ValueError(f"hood {hood.shape[:2]} does not match frame {frame.shape[:2]}")
    alpha = hood[..., 3:]
    out = frame.astype(np.float32) / 255.0 * (1 - alpha) + hood[..., :3] * alpha
    return np.clip(np.rint(out * 255.0), 0, 255).astype(np.uint8)


def degrade_levels(specs: list[str]) -> list[list]:
    """Parse KIND:L1,L2,... specs into [kind, level] pairs, mildest level first within each kind."""
    levels: list[list] = []
    kinds: set[str] = set()
    for spec in specs:
        kind, _, values = spec.partition(":")
        if kind not in ("blur", "jpeg") or kind in kinds or not values:
            raise ValueError(f"expected blur:R,... or jpeg:Q,... once each, got {spec!r}")
        kinds.add(kind)
        parsed = [int(v) for v in values.split(",")]
        low, high = (1, 95) if kind == "jpeg" else (0, 1000)
        if len(set(parsed)) != len(parsed) or not all(low <= v <= high for v in parsed):
            raise ValueError(f"{kind} levels must be distinct and within {low}..{high}, got {spec!r}")
        levels += [[kind, v] for v in sorted(parsed, reverse=kind == "jpeg")]
    return levels


def degrade(frames: np.ndarray, kind: str, level: int) -> np.ndarray:
    """Gaussian-blur (radius) or JPEG-round-trip (quality) each [3, H, W] uint8 frame of [..., 3, H, W]."""
    out = np.empty_like(frames)
    for index in np.ndindex(frames.shape[:-3]):
        image = Image.fromarray(np.ascontiguousarray(frames[index].transpose(1, 2, 0)))
        if kind == "blur":
            image = image.filter(ImageFilter.GaussianBlur(level))
        else:
            buffer = io.BytesIO()
            image.save(buffer, format="JPEG", quality=level)
            image = Image.open(buffer)
        out[index] = np.asarray(image.convert("RGB")).transpose(2, 0, 1)
    return out


def _render_index(render_dir: Path, camera: str) -> tuple[np.ndarray, list[Path]]:
    files = sorted(render_dir.rglob(f"{camera}/*.png"), key=lambda p: int(p.stem))
    if not files:
        raise FileNotFoundError(f"no renders for {camera} under {render_dir}")
    return np.array([int(p.stem) for p in files], dtype=np.int64), files


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--work-dir",
        type=Path,
        required=True,
        help="av_benchmark work dir run with --with ego_hood --with render_policy; any output dir with --degrade",
    )
    parser.add_argument("--clip-id", required=True)
    parser.add_argument("--model", default="nvidia/Alpamayo2-Super")
    parser.add_argument("--revision", default="00554695e729a6ff0b6281fd2c81b18d06e33dbe")
    parser.add_argument("--dataset-revision", help="PhysicalAI-AV dataset revision; default: its main branch")
    parser.add_argument("--seeds", default="0,1,2,3,4", help="comma-separated")
    parser.add_argument("--t0-s", default="3.1,5.1,7.1,9.1,11.1,13.1", help="comma-separated seconds into the clip")
    parser.add_argument("--num-samples", type=int, default=6)
    parser.add_argument(
        "--degrade",
        action="append",
        default=[],
        help="blur:R,... or jpeg:Q,...; compares real frames with degraded real frames instead of NuRec renders",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="default: <work-dir>/metrics/policy_trajectories.json, or policy_probe.json with --degrade",
    )
    args = parser.parse_args(argv)
    levels = degrade_levels(args.degrade)
    render_dir = args.work_dir / "policy" / "renders" / "color"
    hood_dir = args.work_dir / "policy" / "ego-hoods"
    output = args.output or args.work_dir / "metrics" / ("policy_probe.json" if levels else "policy_trajectories.json")

    # Imported here so the helpers above stay importable without the policy stack.
    import physical_ai_av  # type: ignore[import-not-found]
    import torch

    from alpamayo2_super import helper  # type: ignore[import-not-found]
    from alpamayo2_super.input_profiles import select_task_input  # type: ignore[import-not-found]
    from alpamayo2_super.load_physical_aiavdataset import load_physical_aiavdataset  # type: ignore[import-not-found]
    from alpamayo2_super.models.alpamayo2_super import Alpamayo2Super  # type: ignore[import-not-found]

    seeds = [int(s) for s in args.seeds.split(",")]
    t0s_us = [round(float(t) * 1e6) for t in args.t0_s.split(",")]
    avdi = physical_ai_av.PhysicalAIAVDatasetInterface(revision=args.dataset_revision)

    # Expert layer i reads VLM layer i's KV cache, so both halves split at the same layer.
    split, layers = 30, 64
    device_map = {
        "expert.action_space": 0,
        "vlm.model.language_model.rotary_emb": 0,
        "expert.expert.rotary_emb": 0,
        "vlm.model.visual": 0,
        "vlm.model.language_model.embed_tokens": 0,
        "vlm.model.language_model.norm": 1,
        "vlm.lm_head": 1,
        "expert.action_in_proj": 0,
        "expert.expert.norm": 1,
        "expert.action_out_proj": 0,
    }
    for i in range(layers):
        device_map[f"vlm.model.language_model.layers.{i}"] = device_map[f"expert.expert.layers.{i}"] = (
            0 if i < split else 1
        )
    model = Alpamayo2Super.from_pretrained(
        args.model, revision=args.revision, dtype=torch.bfloat16, attn_implementation="sdpa", device_map=device_map
    ).eval()

    def sample(data: dict, frames: "torch.Tensor", seed: int) -> list:
        inputs = helper.prepare_model_inputs({**data, "image_frames": frames}, model.config, model.tokenizer)
        torch.cuda.manual_seed_all(seed)
        torch.manual_seed(seed)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            xyz = model.sample_trajectories_from_data(
                data=helper.to_device(inputs, "cuda:0"),
                top_p=TOP_P,
                temperature=TEMPERATURE,
                num_traj_samples=args.num_samples,
            )[0]
        return xyz.float().cpu().numpy()[0, 0, :, :, :2].round(4).tolist()

    alignment: dict[str, dict] = {}
    renders: dict[str, tuple[np.ndarray, list[Path]]] = {}
    hoods: dict[str, np.ndarray] = {}
    results = []
    for t0_us in t0s_us:
        data = select_task_input(load_physical_aiavdataset(args.clip_id, t0_us=t0_us, avdi=avdi), "trajectory")
        cameras = list(data["camera_names"])
        real = data["image_frames"]
        if levels:
            results.append(
                {
                    "t0_us": t0_us,
                    "real": [sample(data, real, s) for s in seeds],
                    "degraded": {
                        f"{kind}:{level}": [sample(data, frames, s) for s in seeds]
                        for kind, level in levels
                        for frames in [torch.from_numpy(degrade(real.numpy(), kind, level))]
                    },
                }
            )
            continue
        nurec = real.clone()
        max_lag = 0
        for c, camera in enumerate(cameras):
            if camera not in renders:
                renders[camera] = _render_index(render_dir, camera)
                pai_ts = np.asarray(
                    avdi.get_clip_feature(
                        args.clip_id, getattr(avdi.features.CAMERA, camera.upper()), maybe_stream=True
                    ).timestamps,
                    dtype=np.int64,
                )
                offset, residual = align_offset(pai_ts, renders[camera][0])
                alignment[camera] = {"offset_us": offset, "residual_sd_us": residual}
                hoods[camera] = np.asarray(Image.open(hood_dir / f"{camera}.png").convert("RGBA"))
                alignment[camera]["hood_coverage"] = round(float((hoods[camera][..., 3] > 0).mean()), 4)
            if alignment[camera]["residual_sd_us"] != 0:
                raise SystemExit(f"{camera}: renders and PAI frames do not align ({alignment[camera]})")
            idx, lag = match_frames(
                data["absolute_timestamps"][c].numpy(), renders[camera][0], alignment[camera]["offset_us"]
            )
            max_lag = max(max_lag, lag)
            size = (real.shape[-1], real.shape[-2])
            hood = np.asarray(Image.fromarray(hoods[camera]).resize(size, Image.Resampling.BILINEAR))
            for f, j in enumerate(idx):
                frame = np.asarray(
                    Image.open(renders[camera][1][j]).convert("RGB").resize(size, Image.Resampling.BILINEAR)
                )
                nurec[c, f] = torch.from_numpy(overlay_hood(frame, hood)).permute(2, 0, 1)
        if max_lag > MAX_LAG_US:
            raise SystemExit(f"t0 {t0_us}: nearest render is {max_lag} us from a PAI frame")
        results.append(
            {
                "t0_us": t0_us,
                "max_lag_us": max_lag,
                "real": [sample(data, real, s) for s in seeds],
                "nurec": [sample(data, nurec, s) for s in seeds],
            }
        )

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(
            {
                "schema": PROBE_SCHEMA if levels else SCHEMA,
                "clip_id": args.clip_id,
                "model": args.model,
                "revision": args.revision,
                "dataset_revision": args.dataset_revision,
                "policy_version": importlib.metadata.version("alpamayo2_super"),
                "top_p": TOP_P,
                "temperature": TEMPERATURE,
                "torch": torch.__version__,
                "gpus": [torch.cuda.get_device_name(d) for d in range(torch.cuda.device_count())],
                "cameras": cameras,
                "seeds": seeds,
                "num_samples": args.num_samples,
                "alignment": alignment,
                "t0": results,
                **({"levels": levels} if levels else {}),
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
