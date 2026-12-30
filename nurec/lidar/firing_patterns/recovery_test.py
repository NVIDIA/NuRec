# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from unittest.mock import patch

import numpy as np
import pytest

from scipy.spatial import cKDTree

from nurec.lidar.firing_patterns.matching import RayMatcher
from nurec.lidar.firing_patterns.recovery import (
    MIN_EXPLAINED,
    FrameDrops,
    fit_frame_phases,
    read_returns,
    recover_aggregated,
    recover_dense,
    recover_template_set,
)
from nurec.lidar.firing_patterns.templates import LidarFiringPatternTemplate, LidarFiringPatternTemplateSet


class _FakeSensor:
    def __init__(self, counts: list[int], non_returning: list[int], spans: list[int] | None = None):
        self.frames_count = len(counts)
        starts = np.arange(self.frames_count, dtype=np.int64) * 1_000
        spans = spans or [700] * self.frames_count
        self.frames_timestamps_us = np.stack([starts, starts + spans], axis=1)
        self._counts = counts
        self._non_returning = non_returning

    def get_frame_ray_bundle_timestamp_us(self, frame_index: int):
        start = self.frames_timestamps_us[frame_index, 0]
        span = self.frames_timestamps_us[frame_index, 1] - start
        return start + np.linspace(0, span, self._counts[frame_index]).astype(np.int64)

    def get_frame_ray_bundle_return_distance_m(self, *, frame_index: int, return_index: int):
        del return_index
        result = np.ones(self._counts[frame_index], dtype=np.float32)
        result[: self._non_returning[frame_index]] = 0
        return result

    def get_frame_ray_bundle_direction(self, frame_index: int):
        az = 0.01 * np.arange(self._counts[frame_index])
        return np.stack([np.cos(az), np.sin(az), np.zeros_like(az)], axis=1).astype(np.float32)


def _dense(sensor):
    return recover_dense(sensor, fit_frame_phases(sensor))


class TestRecoverFromFrames:
    def test_skips_densest_ineligible_frame(self):
        templates = _dense(_FakeSensor([10, 8], [0, 1]))

        assert templates.templates[0].n_rays == 8
        assert templates.reference_frame_start_us == 1_000

    def test_reports_when_no_frame_keeps_non_returning_rays(self):
        with pytest.raises(ValueError, match="dense rays including non-returning"):
            _dense(_FakeSensor([10, 8], [0, 0]))

    def test_truncated_majority_does_not_lower_full_sweep_threshold(self):
        templates = _dense(_FakeSensor([20, 20, 20, 8, 8], [1, 1, 1, 1, 1], spans=[100, 100, 100, 700, 700]))

        assert templates.templates[0].n_rays == 8

    def test_a_single_frame_has_no_period(self):
        with pytest.raises(ValueError, match="frame period"):
            fit_frame_phases(_FakeSensor([8], [1]))


N_AZ, N_EL, FRAME_US = 400, 60, 100_000


class _FakeScanner:
    """A scanner that fires the same ``N_AZ * N_EL`` emissions every frame, with a little repeat error."""

    def __init__(
        self,
        *,
        returns_only: bool,
        n_frames: int = 30,
        drop: float = 0.25,
        truncate_first: bool = True,
        n_phases: int = 1,
        drift: float = 0.0,
        n_az: int = N_AZ,
        passes: int = 1,
    ):
        rng = np.random.default_rng(0)
        az = np.deg2rad(0.1 * np.arange(n_az) - 20.0)
        el = np.deg2rad(0.4 * np.arange(N_EL) - 12.0)
        az_g, el_g = np.meshgrid(az, el)
        self.kept, self.fired = [], []
        base_t = np.broadcast_to(200 * np.arange(n_az), az_g.shape).reshape(-1)
        # Each pass fires the same directions again, one pass length after the last one ends.
        self.pass_us = 400 * n_az
        az_g, el_g = np.tile(az_g.reshape(-1), passes), np.tile(el_g.reshape(-1), passes)
        self.pass_of_ray = np.repeat(np.arange(passes), len(base_t))
        base_t = np.concatenate([base_t + p * self.pass_us for p in range(passes)])
        self._frames, spans = [], []
        for k in range(n_frames):
            # A pass repeats the directions of the first exactly, as a row swept twice does.
            jitter = np.tile(np.deg2rad(rng.normal(0.0, 0.004, (2, az_g.size // passes))), passes)
            a, e = az_g.reshape(-1) + jitter[0], el_g.reshape(-1) + jitter[1]
            if drift:
                # A spinning unit not locked to the frame clock starts each frame up to ``drift``
                # columns off.
                a = a + np.deg2rad(0.1 * drift * rng.random())
            # A sensor that cycles through offset scans, as the ET30X does through four; each sits
            # further than the 0.05 deg matching tolerance from the others, rows being 0.4 deg apart.
            e = e + np.deg2rad(0.4 * (k % n_phases) / n_phases)
            d = np.stack([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)], axis=1).astype(np.float32)
            t = k * FRAME_US + base_t
            dist = np.full(len(t), 10.0)
            keep = np.ones(len(t), bool)
            if returns_only:
                keep = rng.random(len(t)) > drop
            else:
                dist[rng.random(len(t)) < drop] = 0.0
            if k == 0 and truncate_first:
                keep &= base_t > 0.8 * base_t.max()
            self.kept.append(keep)
            self.fired.append(d)
            self._frames.append((d[keep], t[keep], dist[keep]))
            spans.append([t[keep].min(), t[keep].max()])
        self.frames_timestamps_us = np.array(spans, dtype=np.int64)

    @property
    def frames_count(self):
        return len(self._frames)

    def get_frame_ray_bundle_direction(self, i):
        return self._frames[i][0]

    def get_frame_ray_bundle_timestamp_us(self, i):
        return self._frames[i][1]

    def get_frame_ray_bundle_return_distance_m(self, frame_index, return_index):
        return self._frames[frame_index][2]


def _score(sensor, templates, k, missed):
    """Precision and recall of the rays predicted dropped in frame ``k``, by the template the grid selects."""
    template = templates.select(int(sensor.frames_timestamps_us[k, 0]))
    dropped = RayMatcher.of(template).dropped(*read_returns(sensor, k))
    # Name each template ray by the true emission it sits on, in the pass its firing time falls in.
    template_pass = np.floor(template.timestamp_offsets_us / sensor.pass_us + 0.25)
    fired = np.column_stack([sensor.fired[k], sensor.pass_of_ray])
    rays = np.column_stack([template.directions_sensor.astype(np.float64), template_pass])
    which = cKDTree(fired).query(rays, k=1)[1]
    predicted = which[dropped]
    hits = np.isin(predicted, missed).sum()
    return hits / len(predicted), hits / len(missed)


def test_aggregates_the_rays_a_frame_missed():
    sensor = _FakeScanner(returns_only=True)
    templates, source = recover_template_set(sensor)
    assert source == "aggregated"
    assert len(templates.templates) == 1
    for k in (5, 17):
        precision, recall = _score(sensor, templates, k, np.flatnonzero(~sensor.kept[k]))
        assert precision > 0.98 and recall > 0.98


@pytest.mark.parametrize("returns_only", [True, False])
def test_a_direction_fired_twice_in_a_frame_is_recovered_as_two_emissions(returns_only):
    sensor = _FakeScanner(returns_only=returns_only, n_az=100, passes=2)
    templates, _ = recover_template_set(sensor)
    assert templates.templates[0].n_rays == 2 * 100 * N_EL
    for k in (5, 17):
        missed = np.flatnonzero(~sensor.kept[k] if returns_only else sensor._frames[k][2] <= 0)
        precision, recall = _score(sensor, templates, k, missed)
        assert precision > 0.98 and recall > 0.98


def test_reads_dense_frames_whole():
    sensor = _FakeScanner(returns_only=False)
    templates, source = recover_template_set(sensor)
    assert source == "dense"
    assert templates.templates[0].n_rays == N_AZ * N_EL
    for k in (5, 17):
        missed = np.flatnonzero(sensor.get_frame_ray_bundle_return_distance_m(k, 0) <= 0)
        assert _score(sensor, templates, k, missed) == (1.0, 1.0)


def test_aggregation_ignores_stored_drops_and_recovers_them():
    sensor = _FakeScanner(returns_only=False)
    templates = recover_aggregated(sensor, fit_frame_phases(sensor))
    for k in (5, 17):
        missed = np.flatnonzero(sensor.get_frame_ray_bundle_return_distance_m(k, 0) <= 0)
        precision, recall = _score(sensor, templates, k, missed)
        assert precision > 0.98 and recall > 0.98


@pytest.mark.parametrize("n_phases", [2, 3, 5])
@pytest.mark.parametrize("returns_only", [True, False])
def test_recovers_one_template_per_phase_selected_by_the_grid(n_phases, returns_only):
    sensor = _FakeScanner(returns_only=returns_only, n_frames=12 * n_phases, n_phases=n_phases, n_az=100)
    templates, _ = recover_template_set(sensor)
    assert len(templates.templates) == n_phases
    assert templates.frame_period_us == FRAME_US
    for k in range(n_phases, 2 * n_phases):
        missed = np.flatnonzero(~sensor.kept[k] if returns_only else sensor._frames[k][2] <= 0)
        precision, recall = _score(sensor, templates, k, missed)
        assert precision > 0.98 and recall > 0.98


def test_phases_follow_the_frame_start_grid():
    sensor = _FakeScanner(returns_only=True, n_frames=48, n_phases=4, n_az=100)
    phases = fit_frame_phases(sensor)
    starts = sensor.frames_timestamps_us[:, 0]
    reference = starts[phases.reference_frame]
    for phase, frames in enumerate(phases.frames):
        ordinals = np.round((starts[frames] - reference) / FRAME_US).astype(int)
        assert set(ordinals % 4) == {phase}
        assert len(set(np.asarray(frames) % 4)) == 1


def test_reads_the_frame_the_others_agree_with_rather_than_an_odd_one():
    sensor = _FakeScanner(returns_only=False)
    # The first full frame fires every ray half a column (0.05 deg) off.
    d, ts, dist = sensor._frames[1]
    az, el = np.arctan2(d[:, 1], d[:, 0]) + np.deg2rad(0.05), np.arcsin(d[:, 2])
    shifted = np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], axis=1)
    sensor._frames[1] = (shifted.astype(np.float32), ts, dist)

    templates, _ = recover_template_set(sensor)
    assert templates.reference_frame_start_us != sensor.frames_timestamps_us[1, 0]


def test_a_short_record_still_tells_its_phases_apart():
    sensor = _FakeScanner(returns_only=False, n_frames=8, n_phases=4)
    assert len(fit_frame_phases(sensor).frames) == 4
    templates, _ = recover_template_set(sensor)
    assert len(templates.templates) == 4
    for k in range(4, 8):
        precision, recall = _score(sensor, templates, k, np.flatnonzero(sensor._frames[k][2] <= 0))
        assert precision > 0.98 and recall > 0.98


def test_refuses_a_record_too_short_for_its_scan_to_come_back():
    with pytest.raises(ValueError, match="does not come back within the 2 frame"):
        fit_frame_phases(_FakeScanner(returns_only=False, n_frames=4, n_phases=4))


def test_refuses_a_scan_that_never_comes_back_in_a_long_record():
    sensor = _FakeScanner(returns_only=True)
    with patch.object(RayMatcher, "explained", return_value=0.3):
        with pytest.raises(ValueError, match="does not come back within the 8 frame"):
            fit_frame_phases(sensor)


def _one_ray_template():
    return LidarFiringPatternTemplate(
        directions_sensor=np.array([[1.0, 0.0, 0.0]], np.float32), timestamp_offsets_us=np.array([0], np.int64)
    )


@pytest.mark.parametrize(("n_phases", "n_frames"), [(4, 160), (4, 317), (3, 178)])
def test_a_record_whose_length_falls_in_step_with_the_cycle_keeps_every_phase(n_phases, n_frames):
    # Narrow scans: the record has to be this long to fall in step, not this wide.
    sensor = _FakeScanner(returns_only=True, n_frames=n_frames, n_phases=n_phases, drop=0.0, n_az=100)
    phases = fit_frame_phases(sensor)
    assert [len(frames) for frames in phases.frames] == [20] * n_phases
    starts = sensor.frames_timestamps_us[:, 0]
    grid = LidarFiringPatternTemplateSet(
        templates=(_one_ray_template(),) * n_phases,
        reference_frame_start_us=int(starts[phases.reference_frame]),
        frame_period_us=phases.frame_period_us,
        frame_start_tolerance_us=0,
    )
    for phase, frames in enumerate(phases.frames):
        assert {grid.select_index(int(starts[f])) for f in frames} == {phase}
        assert len(set(np.asarray(frames) % n_phases)) == 1


@pytest.mark.parametrize("drift", [0.25, 0.5])
def test_drift_within_the_matching_tolerance_is_absorbed(drift):
    sensor = _FakeScanner(returns_only=True, drift=drift)
    templates, _ = recover_template_set(sensor)
    for k in (5, 17):
        precision, recall = _score(sensor, templates, k, np.flatnonzero(~sensor.kept[k]))
        assert precision > 0.98 and recall > 0.98


@pytest.mark.parametrize("drift", [0.75, 1.0, 2.0])
def test_refuses_returns_of_a_scan_that_drifts_frame_to_frame(drift):
    with pytest.raises(ValueError, match="does not repeat"):
        recover_template_set(_FakeScanner(returns_only=True, drift=drift))


def test_one_odd_frame_at_the_record_edge_does_not_refuse_the_lidar():
    sensor = _FakeScanner(returns_only=True)
    # The last frame lands half a row off its template, as a time-shifted M1P frame does.
    last = sensor.frames_count - 1
    d, t, dist = sensor._frames[last]
    e = np.arcsin(d[:, 2]) + np.deg2rad(0.2)
    a = np.arctan2(d[:, 1], d[:, 0])
    lifted = np.stack([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)], axis=1).astype(np.float32)
    sensor._frames[last] = (lifted, t, dist)
    templates, source = recover_template_set(sensor)
    assert source == "aggregated"
    assert FrameDrops(templates).of_frame(sensor, last) is None


@pytest.mark.parametrize("drop", [0.8, 1.0])
def test_a_dense_record_with_few_returns_is_read_whole(drop):
    sensor = _FakeScanner(returns_only=False, n_frames=8, drop=drop, truncate_first=False)
    templates, source = recover_template_set(sensor)
    assert source == "dense"
    assert templates.templates[0].n_rays == N_AZ * N_EL


def _row_scan():
    """A row of rays 0.1 deg apart, fired 50 us apart."""
    az = np.deg2rad(0.1 * np.arange(200))
    return np.stack([np.cos(az), np.sin(az), np.zeros_like(az)], axis=1), 50 * np.arange(200, dtype=np.int64)


class _AlternatingSensor:
    """Frames 10 ms apart that alternate between two scans, a row apart; frame 4 is cut short.

    Frame ``k`` misses ray ``k`` of its scan."""

    def __init__(self):
        self.scans = []
        for phase in range(2):
            dirs, offsets = _row_scan()
            el = np.deg2rad(0.5 * phase)
            dirs = np.column_stack([dirs[:, :2] * np.cos(el), np.full(len(dirs), np.sin(el))])
            self.scans.append((dirs, offsets))
        starts = 10_000 * np.arange(6, dtype=np.int64)
        spans = np.full(6, 9_950)
        spans[4] = 2_000
        self.frames_timestamps_us = np.stack([starts, starts + spans], axis=1)
        self.frames_count = 6

    def get_frame_ray_bundle_direction(self, frame_index):
        return self.scans[frame_index % 2][0]

    def get_frame_ray_bundle_timestamp_us(self, frame_index):
        return self.frames_timestamps_us[frame_index, 0] + self.scans[frame_index % 2][1]

    def get_frame_ray_bundle_return_distance_m(self, frame_index, return_index=0):
        distance = np.full(len(self.scans[frame_index % 2][0]), 10.0)
        distance[frame_index] = 0.0
        return distance


def _alternating_templates(sensor):
    templates = tuple(
        LidarFiringPatternTemplate(directions_sensor=d.astype(np.float32), timestamp_offsets_us=o)
        for d, o in sensor.scans
    )
    return LidarFiringPatternTemplateSet(
        templates=templates, reference_frame_start_us=0, frame_period_us=10_000, frame_start_tolerance_us=0
    )


def test_a_frame_drops_the_rays_of_the_template_its_start_selects():
    sensor = _AlternatingSensor()
    templates = _alternating_templates(sensor)
    drops = FrameDrops(templates)
    for frame in (0, 1, 3, 5):
        template, dropped, n_returns, stretch = drops.of_frame(sensor, frame)
        assert template is templates.templates[frame % 2]
        np.testing.assert_array_equal(dropped, [frame])
        assert n_returns == 199
        assert stretch == 1.0


def test_a_phase_firing_for_a_shorter_span_still_has_drops():
    sensor = _AlternatingSensor()
    # The second scan fires only the first half of the row, and its frames span just that.
    sensor.scans[1] = tuple(a[:100] for a in sensor.scans[1])
    sensor.frames_timestamps_us[1::2, 1] = sensor.frames_timestamps_us[1::2, 0] + 4_950
    drops = FrameDrops(_alternating_templates(sensor))
    for frame in (1, 3, 5):
        np.testing.assert_array_equal(drops.of_frame(sensor, frame)[1], [frame])


def test_a_cut_short_sweep_has_no_drops():
    assert FrameDrops(_alternating_templates(_AlternatingSensor())).of_frame(_AlternatingSensor(), 4) is None


def test_a_frame_its_template_does_not_explain_has_no_drops():
    sensor = _AlternatingSensor()
    drops = FrameDrops(_alternating_templates(sensor))
    # Frame 3 fires the scan of the other phase, which its template sees none of.
    sensor.get_frame_ray_bundle_direction = lambda i: sensor.scans[(i + (i == 3)) % 2][0]
    assert drops.of_frame(sensor, 3) is None
    np.testing.assert_array_equal(drops.of_frame(sensor, 1)[1], [1])


class _RevisitingSensor:
    """Frames 20 ms apart sweeping a row twice, 5 ms apart, so time tells the two passes apart;
    frame ``k`` misses ray ``k``, and frame 1's sweep runs 30% slow."""

    def __init__(self):
        row, offsets = _row_scan()
        self.dirs = np.concatenate([row[:100], row[:100]])
        self.offsets = np.concatenate([offsets[:100], 5_000 + offsets[:100]])
        self.stretch = np.array([1.0, 1.3])
        starts = 20_000 * np.arange(2, dtype=np.int64)
        spans = np.round(self.offsets.max() * self.stretch).astype(np.int64)
        self.frames_timestamps_us = np.stack([starts, starts + spans], axis=1)
        self.frames_count = 2

    def get_frame_ray_bundle_direction(self, frame_index):
        return self.dirs

    def get_frame_ray_bundle_timestamp_us(self, frame_index):
        offsets = np.round(self.offsets * self.stretch[frame_index]).astype(np.int64)
        return self.frames_timestamps_us[frame_index, 0] + offsets

    def get_frame_ray_bundle_return_distance_m(self, frame_index, return_index=0):
        distance = np.full(len(self.dirs), 10.0)
        distance[frame_index] = 0.0
        return distance


def test_a_slow_sweep_is_matched_against_its_template_stretched_to_its_span():
    sensor = _RevisitingSensor()
    template = LidarFiringPatternTemplate(
        directions_sensor=sensor.dirs.astype(np.float32), timestamp_offsets_us=sensor.offsets
    )
    templates = LidarFiringPatternTemplateSet(
        templates=(template,), reference_frame_start_us=0, frame_period_us=20_000, frame_start_tolerance_us=0
    )
    # Unstretched, the second pass of frame 1 lands over 1.5 ms late, past half the 5 ms revisit.
    assert RayMatcher.of(template).explained(*read_returns(sensor, 1)) < MIN_EXPLAINED
    for frame in (0, 1):
        _, dropped, _, stretch = FrameDrops(templates).of_frame(sensor, frame)
        np.testing.assert_array_equal(dropped, [frame])
        assert stretch == pytest.approx(sensor.stretch[frame], abs=1e-3)


def test_each_frame_is_matched_once():
    sensor = _AlternatingSensor()
    drops = FrameDrops(_alternating_templates(sensor))
    with patch.object(RayMatcher, "dropped", autospec=True, side_effect=RayMatcher.dropped) as dropped:
        first = drops.of_frame(sensor, 3)
        second = drops.of_frame(sensor, 3)
    assert dropped.call_count == 1
    np.testing.assert_array_equal(first[1], second[1])
