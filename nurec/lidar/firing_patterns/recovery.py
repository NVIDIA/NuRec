# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Recover a packetless firing-pattern template set from recorded frames.

Where a dataset carries no native templates, the set is recovered from its frames. First the
frame-start grid and the phases the sensor cycles through (Hesai ET30X: four), then one template
per phase, from the best source the record has:

- dense: a record that keeps its non-returning emissions is read whole, one frame per phase:
  the frame whose rays best explain the phase's other frames. Every ray the sensor fired is
  there, so on such a record a frame's drops are exactly its stored no-returns.
- aggregated: a returns-only record has the returns of many frames of each phase aggregated into
  its emissions. A direction that never returns is missing; a sensor whose scan does not repeat
  frame to frame is refused.

Artifact export and the ``firing_pattern`` raydrop mode share the result; ``FrameDrops`` gives
the latter each frame's dropped rays under it. Packet boundaries
cannot be recovered from these frame arrays.

Terms: a *sweep* is one frame's scan (full, or cut short at a record's ends); a *phase* is a
position in the cycle of scans the sensor repeats; a *template* is the rays of one phase.
"""

from __future__ import annotations

import logging

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal, Protocol

import numpy as np
import numpy.typing as npt

from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from nurec.lidar.firing_patterns.matching import (
    RayMatcher,
    embed,
    shot_spacing_deg,
    time_scale_us,
    to_chord,
    to_deg,
    unit,
)
from nurec.lidar.firing_patterns.templates import LidarFiringPatternTemplate, LidarFiringPatternTemplateSet


log = logging.getLogger(__name__)

# Where a template set came from: the dataset itself, its dense frames read whole, or returns aggregated
# across frames.
TemplateSource = Literal["native", "dense", "aggregated"]

# Share of the longest sweep, or of its template's firing span, a frame must span to be full.
FULL_SWEEP = 0.9
# Full sweeps per phase that phase fitting assigns, and aggregation merges: enough
# repeats to cover what any one frame missed.
PHASE_FRAMES = 20
# Frames compared to count the phases, to pick each phase's frame, and to validate the result.
PROBE_FRAMES = 5
# The longest cycle of phases looked for.
MAX_PHASES = 8
# Returns a share of returns explained is estimated from: within 0.4 points of the full count,
# where the decisions it feeds are tens of points apart.
SAMPLED_RETURNS = 20_000
# A lag brings the phase back when its returns recur within this share of the best lag's.
RECUR_PEAK = 0.8
# Share of a frame's returns that must recur for the scan to have come back at all.
# The ET30X's phases overlap at up to 49%, and a phase returns at 93%.
SAME_SCAN = 0.6
# Share of frames whose phase by content must match their phase on the grid.
MIN_GRID_AGREEMENT = 0.9
# Share of a frame's returns its recovered template must explain.
MIN_EXPLAINED = 0.9
# Aggregation merges returns within this percentile of how far an emission's repeats wander,
MERGE_REPEAT_PERCENTILE = 75
# kept within this range of shot spacings: half would reach the neighbouring emission.
MERGE_SPACING_RANGE = (0.1, 0.45)
# Repeats closer than this many shot spacings land exactly on themselves (ET30X).
EXACT_REPEAT_SPACING = 0.01


# --- Reading recorded frames ------------------------------------------------------------------


class TimedFrames(Protocol):
    """Sensor surface carrying only per-frame start and end times."""

    @property
    def frames_timestamps_us(self) -> npt.NDArray[np.integer]: ...


class RecordedLidarSensor(TimedFrames, Protocol):
    """Narrow sensor surface the firing-pattern code reads frames through."""

    @property
    def frames_count(self) -> int: ...

    def get_frame_ray_bundle_direction(self, frame_index: int) -> npt.NDArray[np.floating]: ...

    def get_frame_ray_bundle_timestamp_us(self, frame_index: int) -> npt.NDArray[np.integer]: ...

    def get_frame_ray_bundle_return_distance_m(
        self,
        frame_index: int,
        return_index: int = 0,
    ) -> npt.NDArray[np.floating]: ...


def full_sweep_mask(sensor: TimedFrames) -> npt.NDArray[np.bool_]:
    """Return the frames that have a full sweep duration."""

    spans = np.diff(np.asarray(sensor.frames_timestamps_us), axis=1).reshape(-1)
    return spans >= FULL_SWEEP * float(np.max(spans))


def frame_duration_us(sensor: TimedFrames) -> int | None:
    """Estimate the frame period from the median interval between frame starts.

    A frame's start-to-end span covers its recorded sweep, which can be shorter than
    the period between sweeps. Use successive starts to preserve that distinction.

    Args:
        sensor: Lidar sensor exposing ``frames_timestamps_us`` as an array of shape
            ``(n_frames, 2)`` containing frame start and end times in microseconds.

    Returns:
        The median interval in integer microseconds, or ``None`` when fewer than
        two frames are available. The caller must check that the period is positive.
    """

    starts = np.asarray(sensor.frames_timestamps_us, dtype=np.int64)[:, 0]
    if starts.size < 2:
        return None
    return int(np.median(np.diff(starts)))


def returned_mask(sensor: RecordedLidarSensor, frame_index: int) -> npt.NDArray[np.bool_]:
    """Return which of a frame's slots have a valid closest return."""

    distances = np.asarray(
        sensor.get_frame_ray_bundle_return_distance_m(frame_index=frame_index, return_index=0),
        dtype=np.float64,
    )
    return np.isfinite(distances) & (distances > 0)


def read_frame(
    sensor: RecordedLidarSensor,
    frame_index: int,
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.int64]]:
    """Read one frame's ordered directions and timestamps relative to its start."""

    directions = np.ascontiguousarray(sensor.get_frame_ray_bundle_direction(frame_index), dtype=np.float32)
    timestamps = np.asarray(sensor.get_frame_ray_bundle_timestamp_us(frame_index), dtype=np.int64)
    if directions.shape[0] != timestamps.shape[0]:
        raise ValueError(
            f"directions ({directions.shape[0]}) and timestamps ({timestamps.shape[0]}) "
            f"disagree for frame {frame_index}"
        )
    if not np.isfinite(directions).all():
        raise ValueError(f"frame {frame_index} has non-finite ray directions")

    return directions, timestamps - int(sensor.frames_timestamps_us[frame_index][0])


def read_returns(
    sensor: RecordedLidarSensor,
    frame_index: int,
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.int64]]:
    """A frame's returns alone, even where the record also stores its no-returns."""

    directions, offsets = read_frame(sensor, frame_index)
    returned = returned_mask(sensor, frame_index)
    return directions[returned], offsets[returned]


# --- Phases on the frame-start grid -----------------------------------------------------------


FrameReader = Callable[[RecordedLidarSensor, int], tuple[npt.NDArray[np.float32], npt.NDArray[np.int64]]]


def _spread(frames: list[int], count: int) -> list[int]:
    picks = np.unique(np.linspace(0, len(frames) - 1, min(count, len(frames))).astype(int))
    return [frames[k] for k in picks]


@dataclass(frozen=True)
class FramePhases:
    """The frame-start grid and the full frames of each phase the sensor cycles through.

    Frame ``f`` runs phase ``round((start_f - start_reference) / frame_period_us) % len(frames)``,
    the rule ``LidarFiringPatternTemplateSet.select_index`` applies.
    """

    frames: list[list[int]]
    reference_frame: int
    frame_period_us: int


def _keeps_no_returns(sensor: RecordedLidarSensor, full: list[int]) -> bool:
    return any(not returned_mask(sensor, i).all() for i in _spread(full, PROBE_FRAMES))


def _phase_count(
    sensor: RecordedLidarSensor, full: list[int], probe_frames: int, max_phases: int, rays: FrameReader
) -> int:
    """How many frames the sensor takes to come back to the same scan.

    A frame's rays land on a later frame's best at the lag that brings its phase back. Some of
    the ET30X's phases coincide at times, so the lag must hold at every probe. The scan must
    come back within the lags tried, up to ``max_phases`` or as many as the longest run of full
    frames allows, or a scan that takes longer, or never repeats, would be taken for one phase.

    Raises:
        ValueError: If no consecutive full frames have rays to compare, or the scan never comes
            back within the lags tried.
    """
    usable = set(full)

    def run(i: int) -> int:
        n = 0
        while n < max_phases and i + n + 1 in usable:
            n += 1
        return n

    runs = {i: run(i) for i in full}
    lags = max(runs.values())
    # Probes spread over the record; where none of those has the longest run, spread over the
    # frames that do.
    probes = [i for i in _spread(full, probe_frames) if runs[i] == lags]
    if not probes:
        probes = _spread([i for i in full if runs[i] == lags], probe_frames)
    rows = []
    for i in probes if lags else []:
        frames = [rays(sensor, i + lag) for lag in range(lags + 1)]
        if all(len(dirs) for dirs, _ in frames):
            matcher = RayMatcher(*frames[0])
            rows.append([matcher.explained(*r, sample=SAMPLED_RETURNS) for r in frames[1:]])
    if not rows:
        raise ValueError("no consecutive full sweeps with rays to tell how many frames the scan takes to repeat")
    recur = np.min(rows, axis=0)
    count = int(np.flatnonzero(recur >= RECUR_PEAK * recur.max())[0]) + 1
    log.info("rays recur %s frames later at worst; %d phase(s)", np.round(recur, 2).tolist(), count)
    if recur[count - 1] < SAME_SCAN:
        short = "" if lags == max_phases else ", as many as the longest run of full sweeps allows"
        raise ValueError(
            f"the scan does not come back within the {lags} frame(s) tried{short} (at most "
            f"{recur.max():.0%} of rays recur), so how many frames it takes to repeat is unknown"
        )
    return count


def fit_frame_phases(
    sensor: RecordedLidarSensor,
    *,
    phase_frames: int = PHASE_FRAMES,
    probe_frames: int = PROBE_FRAMES,
    max_phases: int = MAX_PHASES,
    min_agreement: float = MIN_GRID_AGREEMENT,
) -> FramePhases:
    """Fit the frame-start grid and assign full frames to the phases, in grid order.

    Frames are assigned to phases by their rays, not their index, and the assignment must agree
    with the grid: a frame's phase is then told by its start time alone, as serving does. A
    record that keeps its non-returning emissions is compared on all of them, else on returns.

    Raises:
        ValueError: If the period cannot be measured, a phase matches none of the frames, or
            the phases follow the grid in under ``min_agreement`` of the frames.
    """
    period_us = frame_duration_us(sensor)
    if period_us is None or period_us <= 0:
        raise ValueError(f"cannot measure a positive frame period from the frame starts, got {period_us}")
    full = np.flatnonzero(full_sweep_mask(sensor)).tolist()
    if not full:
        raise ValueError("the lidar record contains no full sweep")
    rays: FrameReader = read_frame if _keeps_no_returns(sensor, full) else read_returns
    count = _phase_count(sensor, full, probe_frames, max_phases, rays)
    if count == 1:
        frames = _spread(full, phase_frames)
        return FramePhases([frames], frames[0], period_us)

    # Sample each grid phase on its own: a stride over all frames can fall in step with the cycle.
    starts = np.asarray(sensor.frames_timestamps_us, dtype=np.int64)[:, 0]
    grid = np.round((starts[full] - starts[full[0]]) / period_us).astype(np.int64) % count
    frames = sorted(f for k in range(count) for f in _spread([f for f, g in zip(full, grid) if g == k], phase_frames))

    usable = set(full)
    start = next((i for i in full[len(full) // 2 :] if all(i + k in usable for k in range(count))), None)
    if start is None:
        raise ValueError(f"no {count} consecutive full sweeps to tell the phases apart")
    refs = [RayMatcher(*rays(sensor, start + k)) for k in range(count)]

    def nearest_ref(i: int) -> int:
        frame = rays(sensor, i)
        return int(np.argmax([r.explained(*frame, sample=SAMPLED_RETURNS) for r in refs]))

    by_content = np.array([nearest_ref(i) for i in frames])
    by_grid = np.round((starts[frames] - starts[frames[0]]) / period_us).astype(np.int64) % count
    # Name each content group by the grid phase most of its frames fall on.
    order = [int(np.argmax(np.bincount(by_grid[by_content == k], minlength=count))) for k in range(count)]
    agreed = np.take(order, by_content) == by_grid
    log.info("full frames per phase: %s", np.bincount(by_grid, minlength=count).tolist())
    if sorted(order) != list(range(count)):
        raise ValueError(
            f"the {count} phases told apart by their rays fall on only {len(set(order))} phase(s) of the "
            "frame-start grid, so a frame's phase cannot be told from its start time"
        )
    if agreed.mean() < min_agreement:
        raise ValueError(
            f"the {count} phases follow the frame-start grid in {agreed.mean():.0%} of frames, so a "
            "frame's phase cannot be told from its start time"
        )
    groups = [[f for f, g, ok in zip(frames, by_grid, agreed) if ok and g == k] for k in range(count)]
    return FramePhases(groups, frames[0], period_us)


def _template_set(
    sensor: RecordedLidarSensor,
    phases: FramePhases,
    templates: list[LidarFiringPatternTemplate],
    reference_frame: int,
) -> LidarFiringPatternTemplateSet:
    starts = np.asarray(sensor.frames_timestamps_us, dtype=np.int64)[:, 0]
    reference_us = int(starts[reference_frame])
    period_us = phases.frame_period_us
    # Cut-short sweeps can start off the grid; the fit covers full ones.
    delta_us = starts[full_sweep_mask(sensor)] - reference_us
    residual_us = int(np.abs(delta_us - np.round(delta_us / period_us) * period_us).max())
    return LidarFiringPatternTemplateSet(
        templates=tuple(templates),
        reference_frame_start_us=reference_us,
        frame_period_us=period_us,
        frame_start_tolerance_us=min(residual_us, (period_us - 1) // 2),
    )


# --- Dense: frames that keep their non-returning emissions ----------------------------------------


def _representative_frame(sensor: RecordedLidarSensor, frames: list[int]) -> int | None:
    """The frame retaining non-returning emissions whose rays best explain the other frames' returns.

    A frame can fire a few extra or shifted rays (the first of a record, say), so the template
    is the one the phase's frames agree with rather than the densest. Ties pick the earliest.
    """
    eligible = [frame for frame in frames if not returned_mask(sensor, frame).all()]
    if len(eligible) <= 1:
        return eligible[0] if eligible else None

    returns = {o: read_returns(sensor, o) for o in _spread(frames, PROBE_FRAMES + 1)}

    def agreement(frame: int) -> float:
        matcher = RayMatcher(*read_frame(sensor, frame))
        scores = [matcher.explained(*r, sample=SAMPLED_RETURNS) for o, r in returns.items() if o != frame and len(r[0])]
        return float(np.mean(scores)) if scores else 0.0

    return max(_spread(eligible, PROBE_FRAMES), key=agreement)


def recover_dense(sensor: RecordedLidarSensor, phases: FramePhases) -> LidarFiringPatternTemplateSet:
    """One template per phase, read whole from the phase's representative dense frame.

    Raises:
        ValueError: If a phase has no frame retaining non-returning emissions.
    """
    chosen = []
    for k, frames in enumerate(phases.frames):
        frame = _representative_frame(sensor, frames)
        if frame is None:
            raise ValueError(f"no frame of phase {k} retains dense rays including non-returning emissions")
        chosen.append(frame)
    templates = []
    for frame in chosen:
        directions, offsets = read_frame(sensor, frame)
        if np.any(offsets < 0):
            raise ValueError(f"frame {frame} contains ray timestamps before its declared start")
        templates.append(LidarFiringPatternTemplate(directions_sensor=directions, timestamp_offsets_us=offsets))
    log.info("frames %s read whole, one per phase", chosen)
    return _template_set(sensor, phases, templates, chosen[0])


# --- Aggregated: returns merged across frames -----------------------------------------------------


def _merge_tolerance(
    first: npt.NDArray[np.float64], first_offsets_us: npt.NDArray[np.int64], last: npt.NDArray[np.float64]
) -> tuple[float, float, bool]:
    """How far an emission's repeats wander, read off the first and last frames, furthest apart.

    Returns:
        The angle and the time within which returns are repeats of one emission, and whether
        repeats land exactly on themselves, so that nothing strays.
    """
    spacing_deg = shot_spacing_deg(first)
    repeat_deg = to_deg(cKDTree(first).query(last, k=1)[0])
    low, high = MERGE_SPACING_RANGE
    tolerance_deg = float(
        np.clip(np.percentile(repeat_deg, MERGE_REPEAT_PERCENTILE), low * spacing_deg, high * spacing_deg)
    )
    exact = bool(np.median(repeat_deg) < EXACT_REPEAT_SPACING * spacing_deg)
    return tolerance_deg, time_scale_us(first, first_offsets_us, tolerance_deg), exact


def _cluster(points: npt.NDArray[np.float64], radius: float) -> tuple[int, npt.NDArray[np.int32]]:
    """``(cluster count, each point's cluster)``, clustering points chained within ``radius``."""
    pairs = cKDTree(points).query_pairs(radius, output_type="ndarray")
    graph = coo_matrix((np.ones(len(pairs), dtype=np.int8), (pairs[:, 0], pairs[:, 1])), shape=(len(points),) * 2)
    return connected_components(graph, directed=False)


def _reduce_clusters(
    dirs: npt.NDArray[np.float64],
    offsets_us: npt.NDArray[np.int64],
    origin: npt.NDArray[np.int64],
    n_clusters: int,
    label: npt.NDArray[np.int32],
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.int64]]:
    """Per cluster: its mean direction, its median time, and how many frames it is seen in."""
    # Sorted by cluster then time, each cluster is one run with its median in the middle.
    order = np.lexsort((offsets_us, label))
    bounds = np.searchsorted(label[order], np.arange(n_clusters + 1))
    starts, sizes = bounds[:-1], np.diff(bounds)
    sorted_offsets = offsets_us[order]
    mean_dirs = unit(np.add.reduceat(dirs[order], starts, axis=0))
    median_offsets = 0.5 * (sorted_offsets[starts + (sizes - 1) // 2] + sorted_offsets[starts + sizes // 2])
    # Each (cluster, frame) pair once.
    n_frames = int(origin.max()) + 1
    seen = np.unique(label * n_frames + origin) // n_frames
    return mean_dirs, median_offsets, np.bincount(seen, minlength=n_clusters)


def _seen_cutoff(frames_seen: npt.NDArray[np.int64], n_frames: int) -> int:
    """The fewest frames an emission is seen in: the dip in the histogram between the strays, seen
    in a frame or two, and the emissions, which peak in the upper half."""
    hist = np.bincount(frames_seen, minlength=n_frames + 1)[1 : n_frames + 1]
    half = len(hist) // 2
    peak = half + int(np.argmax(hist[half:]))
    return int(np.argmin(hist[: peak + 1])) + 1


def _merge_returns(
    frames: list[tuple[npt.NDArray[np.float32], npt.NDArray[np.int64]]],
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.int64]]:
    """One phase's emissions, in firing order, from the returns of several frames of it.

    Returns are clustered by direction and in-frame time: without time, the passes of a
    self-crossing scan fuse. Each cluster is one emission, at its mean direction and median time.
    """
    dirs = unit(np.concatenate([d for d, _ in frames]))
    offsets_us = np.concatenate([o for _, o in frames])
    origin = np.repeat(np.arange(len(frames)), [len(o) for _, o in frames])

    first, last = origin == 0, origin == len(frames) - 1
    tolerance_deg, scale_us, exact = _merge_tolerance(dirs[first], offsets_us[first], dirs[last])
    n_clusters, label = _cluster(embed(dirs, offsets_us, tolerance_deg, scale_us), to_chord(tolerance_deg))
    merged_dirs, merged_offsets, frames_seen = _reduce_clusters(dirs, offsets_us, origin, n_clusters, label)

    # Where nothing strays (ET30X), an emission seen once is one that rarely returns.
    keep = frames_seen >= (1 if exact else _seen_cutoff(frames_seen, len(frames)))
    # A merge only adds coverage; ending below one frame means distinct emissions were fused.
    busiest = max(len(o) for _, o in frames)
    if keep.sum() < busiest:
        raise ValueError(
            f"merging {len(frames)} frames gave {int(keep.sum())} emissions, fewer than the {busiest} "
            "returns of one frame: this scan does not repeat frame to frame."
        )
    log.info(
        f"merged {len(frames)} frames into {int(keep.sum())} emissions, grouping within "
        f"{tolerance_deg:.4f} deg and {scale_us:.0f}us"
    )
    fired = np.argsort(merged_offsets[keep], kind="stable")
    return merged_dirs[keep][fired].astype(np.float32), merged_offsets[keep][fired].astype(np.int64)


def recover_aggregated(
    sensor: RecordedLidarSensor,
    phases: FramePhases,
    *,
    probe_frames: int = PROBE_FRAMES,
    min_explained: float = MIN_EXPLAINED,
) -> LidarFiringPatternTemplateSet:
    """One template per phase, merged from the returns of the phase's frames.

    Stored no-returns are ignored, so they remain the truth to score against.

    Raises:
        ValueError: If the scan does not repeat, so that the template the grid selects for a
            frame explains under ``min_explained`` of its returns, in the median probe frame.
    """
    templates = []
    for k, frames in enumerate(phases.frames):
        returns = [r for r in (read_returns(sensor, i) for i in frames) if len(r[0])]
        if not returns:
            raise ValueError(f"no frame of phase {k} has returns to aggregate")
        directions, offsets = _merge_returns(returns)
        templates.append(LidarFiringPatternTemplate(directions_sensor=directions, timestamp_offsets_us=offsets))
    template_set = _template_set(sensor, phases, templates, phases.reference_frame)
    probes = _spread(np.flatnonzero(full_sweep_mask(sensor)).tolist(), probe_frames)
    explained = {
        i: RayMatcher.of(template_set.select(int(sensor.frames_timestamps_us[i][0]))).explained(
            *read_returns(sensor, i), sample=SAMPLED_RETURNS
        )
        for i in probes
    }
    # A scan that does not repeat misses most frames; one odd frame, such as a time-shifted M1P
    # one, is left to FrameDrops to skip.
    if np.median(list(explained.values())) < min_explained:
        shares = ", ".join(f"frame {i}: {e:.1%}" for i, e in explained.items())
        raise ValueError(
            f"the recovered templates explain under {min_explained:.0%} of the returns of most "
            f"probe frames ({shares}): this sensor does not repeat its scan."
        )
    return template_set


# --- Entry point -------------------------------------------------------------------------------


def recover_template_set(
    sensor: RecordedLidarSensor,
) -> tuple[LidarFiringPatternTemplateSet, Literal["dense", "aggregated"]]:
    """Recover the sensor's template set from its frames where they are dense, else aggregate their returns.

    Returns:
        The template set and how it was recovered.

    Raises:
        ValueError: If the phases cannot be fitted, or neither recovery succeeds.
    """
    phases = fit_frame_phases(sensor)
    try:
        return recover_dense(sensor, phases), "dense"
    except ValueError as dense_error:
        try:
            return recover_aggregated(sensor, phases), "aggregated"
        except ValueError as aggregated_error:
            raise ValueError(f"{dense_error}, and aggregated: {aggregated_error}") from aggregated_error


# --- Per-frame drops ---------------------------------------------------------------------------


class FrameDrops:
    """Each recorded frame's dropped rays under a template set.

    A frame's drops are the rays of its template, selected by its start on the template grid as
    serving does, that none of its returns lands on. Matching a frame costs about half a second
    of CPU on the ET30X and never changes, so each frame's drops are kept, as packed bits.

    A sweep can run slow or fast as a whole, an M1P frame by up to 1%, so a frame is matched
    against its template stretched in time to the frame's own span.
    """

    def __init__(self, templates: LidarFiringPatternTemplateSet):
        self.templates = templates
        self._matchers: dict[int, RayMatcher] = {}
        self._frames: dict[int, tuple[int, npt.NDArray[np.uint8], int, float] | None] = {}

    def of_frame(
        self, sensor: RecordedLidarSensor, frame_index: int, workers: int = 1
    ) -> tuple[LidarFiringPatternTemplate, npt.NDArray[np.int64], int, float] | None:
        """``(the frame's template, indices of its dropped rays, its return count, the stretch of
        its sweep against the template)``, or None for a cut-short sweep, which fired only part of
        its template, and for a frame whose returns its template explains under ``MIN_EXPLAINED``
        of. A dropped ray fired at its template offset times the stretch."""
        if frame_index not in self._frames:
            self._frames[frame_index] = None
            start, end = (int(t) for t in sensor.frames_timestamps_us[frame_index])
            index = self.templates.select_index(start)
            # Phases can fire for different spans, so a frame is judged against its own template.
            span = int(self.templates.templates[index].timestamp_offsets_us.max())
            if end - start >= FULL_SWEEP * span:
                if index not in self._matchers:
                    self._matchers[index] = RayMatcher.of(self.templates.templates[index])
                matcher = self._matchers[index]
                directions, offsets = read_returns(sensor, frame_index)
                stretch = (end - start) / span if span else 1.0
                # Shrinking the frame's times is stretching the template's.
                returns = (directions, offsets / stretch)
                # A frame landing off its template would turn the template rays its returns miss
                # into false drops.
                explained = (
                    matcher.explained(*returns, workers=workers, sample=SAMPLED_RETURNS) if len(directions) else 1.0
                )
                if explained < MIN_EXPLAINED:
                    log.warning(
                        f"frame {frame_index}: its template explains {explained:.0%} of its returns, "
                        f"under {MIN_EXPLAINED:.0%}, so it has no drops"
                    )
                else:
                    dropped = matcher.dropped(*returns, workers=workers)
                    self._frames[frame_index] = (index, np.packbits(dropped), len(directions), stretch)
        if (entry := self._frames[frame_index]) is None:
            return None
        index, packed, n_returns, stretch = entry
        template = self.templates.templates[index]
        return template, np.flatnonzero(np.unpackbits(packed, count=template.n_rays)), n_returns, stretch
