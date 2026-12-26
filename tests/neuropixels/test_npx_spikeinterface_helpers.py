"""
@author: bartulem
Tests for ``usv_playpen.neuropixels.spikeinterface_helpers``.

Two owned reimplementations of SpikeInterface fork patches are checked:
the closest-channel sparsity built around the phy peak channel, and the
somatic / non-somatic single-channel waveform classifier.

Coverage: the closest-channel mask (peak inclusion, nearest neighbors, the
total-channel cap) and its ``ChannelSparsity`` wrapper, ``classify_somatic``
(canonical somatic, both non-somatic conditions, parameter overrides), and
the template / amplitude metric helpers (exponential decay incl. the
min-peak variant and the poor-fit NaN, spread with and without smoothing,
column-range restriction, amplitude CV binning and its NaN edge cases, and
the SD ratio with and without drift / template correction).
"""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest
from spikeinterface.core import ChannelSparsity

from tests.conftest import write_kilosort_geometry
from usv_playpen.neuropixels.spikeinterface_helpers import (
    _closest_channel_mask,
    check_kilosort_geometry_against_recording,
    check_kilosort_sampling_rate_against_recording,
    check_unit_locations_against_kilosort_template_peaks,
    classify_somatic,
    compute_amplitude_cv,
    compute_sd_ratio,
    get_exp_decay,
    get_spread,
    load_kilosort_geometry_by_recording_channel,
    load_kilosort_template_peak_recording_channels,
    sparsity_around_phy_peak,
    transform_column_range,
)


def _linear_probe(n_channels=10, pitch_um=20.0):
    """
    Description
    -----------
    Build channel coordinates for a single straight column of contacts
    spaced ``pitch_um`` apart along y (x fixed at 0) — the simplest
    layout in which "closest channels" has an obvious answer.

    Parameters
    ----------
    n_channels : int, default 10
        Number of contacts.
    pitch_um : float, default 20.0
        Spacing between adjacent contacts.

    Returns
    -------
    numpy.ndarray
        ``(n_channels, 2)`` array of channel coordinates.
    """
    ys = np.arange(n_channels, dtype=float) * pitch_um
    return np.column_stack([np.zeros(n_channels), ys])


class _StubRecording:
    """
    Description
    -----------
    Minimal duck-typed stand-in for a SpikeInterface ``BaseRecording``
    exposing only what :func:`sparsity_around_phy_peak` consumes —
    ``get_channel_locations()`` and ``channel_ids`` — so the helper can
    be tested without building a real recording.
    """

    def __init__(self, channel_locations, channel_ids):
        """Store the channel locations and ids the sparsity helper reads."""
        self._channel_locations = channel_locations
        self.channel_ids = channel_ids

    def get_channel_locations(self):
        """Return the stored ``(n_channels, 2)`` probe coordinates."""
        return self._channel_locations


class _StubSorting:
    """
    Description
    -----------
    Minimal duck-typed stand-in for a SpikeInterface ``BaseSorting``
    exposing only what :func:`sparsity_around_phy_peak` consumes — the
    ``ch`` peak-channel property via ``get_property('ch')`` and
    ``unit_ids`` — so the helper can be tested without building a real
    sorting.
    """

    def __init__(self, peak_channels, unit_ids):
        """Store the per-unit phy peak channels and the unit ids."""
        self._peak_channels = peak_channels
        self.unit_ids = unit_ids

    def get_property(self, key):
        """Return the peak channels, failing if anything but the ``ch`` property is requested."""
        assert key == "ch"
        return self._peak_channels


def test_closest_channel_mask_selects_peak_and_nearest_neighbors():
    """
    Description
    -----------
    On a linear probe the ``num_channels`` closest channels to a peak
    channel are the peak channel itself plus its nearest neighbors on
    either side. With ``num_channels = 3`` an interior peak channel
    yields {peak-1, peak, peak+1}, and a peak channel at the probe edge
    yields {peak, peak+1, peak+2}.
    """
    channel_locations = _linear_probe(n_channels=10)
    peak_channels = np.array([5, 0])
    mask = _closest_channel_mask(channel_locations, peak_channels, num_channels=3)

    assert mask.shape == (2, 10)
    assert mask[0].sum() == 3
    assert mask[1].sum() == 3
    np.testing.assert_array_equal(np.flatnonzero(mask[0]), [4, 5, 6])
    np.testing.assert_array_equal(np.flatnonzero(mask[1]), [0, 1, 2])


def test_closest_channel_mask_always_includes_the_peak_channel():
    """
    Description
    -----------
    The peak channel is at distance zero from itself, so it must appear
    in every unit's sparse set regardless of ``num_channels``.
    """
    channel_locations = _linear_probe(n_channels=8)
    peak_channels = np.array([0, 3, 7])
    mask = _closest_channel_mask(channel_locations, peak_channels, num_channels=2)

    for unit_ind, peak in enumerate(peak_channels):
        assert mask[unit_ind, peak]


def test_closest_channel_mask_caps_at_total_channel_count():
    """
    Description
    -----------
    Requesting more channels than the probe has must simply select every
    channel rather than raising or producing a malformed mask.
    """
    channel_locations = _linear_probe(n_channels=5)
    peak_channels = np.array([2])
    mask = _closest_channel_mask(channel_locations, peak_channels, num_channels=99)

    assert mask.shape == (1, 5)
    assert mask.all()


def test_sparsity_around_phy_peak_wraps_mask_in_channel_sparsity():
    """
    Description
    -----------
    :func:`sparsity_around_phy_peak` must return a stock
    :class:`spikeinterface.core.ChannelSparsity` whose mask equals the
    pure-array result of :func:`_closest_channel_mask`, with the
    analyzer's ``unit_ids`` and ``channel_ids`` (non-trivial id values)
    threaded through to the per-unit channel-id mapping.
    """
    channel_locations = _linear_probe(n_channels=10)
    peak_channels = np.array([5, 0])
    unit_ids = np.array([100, 101])
    channel_ids = np.arange(10, 20)
    recording = _StubRecording(channel_locations, channel_ids)
    sorting = _StubSorting(peak_channels, unit_ids)

    sparsity = sparsity_around_phy_peak(recording, sorting, num_channels=3)
    expected_mask = _closest_channel_mask(channel_locations, peak_channels, num_channels=3)

    assert isinstance(sparsity, ChannelSparsity)
    np.testing.assert_array_equal(sparsity.mask, expected_mask)
    np.testing.assert_array_equal(sparsity.unit_id_to_channel_ids[100], [14, 15, 16])
    np.testing.assert_array_equal(sparsity.unit_id_to_channel_ids[101], [10, 11, 12])


def test_classify_somatic_canonical_somatic():
    """
    Description
    -----------
    The canonical somatic waveform — a dominant negative trough leading a small
    positive repolarization peak, with no peak before the trough — is classified
    somatic, the full waveform-shape feature set is returned, and the absent
    before-peak yields size / width 0 without error.
    """
    template = np.zeros(61)
    template[30] = -5.0
    template[45] = 1.0
    peaks_info = {'trough_index': 30, 'peak_before_index': None, 'peak_after_index': 45}
    result = classify_somatic(template, peaks_info)

    assert result['somatic'] is True
    assert result['main_trough_size'] == 5.0
    assert result['main_peak_before_size'] == 0.0
    assert result['main_peak_before_width'] == 0.0
    assert result['main_peak_after_size'] == 1.0
    assert result['main_peak_to_trough_ratio'] == pytest.approx(0.2)
    assert set(result) == {
        'somatic', 'main_trough_size', 'main_peak_before_size', 'main_peak_after_size',
        'main_peak_before_width', 'main_trough_width', 'peak1_to_peak2_ratio',
        'trough_to_peak2_ratio', 'main_peak_to_trough_ratio',
    }


def test_classify_somatic_condition_a_nonsomatic():
    """
    Description
    -----------
    A large, narrow positive peak BEFORE the trough (peak-before > 3x peak-after,
    trough not > 5x the before-peak, both narrow) is the axonal / passing-fiber
    signature — condition A flags it non-somatic.
    """
    template = np.zeros(61)
    template[20] = 4.0     # narrow leading peak
    template[30] = -6.0    # trough; main_peak_to_trough = 4/6 = 0.67 < 0.8 -> condition B off
    template[40] = 1.0     # small trailing peak
    peaks_info = {'trough_index': 30, 'peak_before_index': 20, 'peak_after_index': 40}
    result = classify_somatic(template, peaks_info)

    assert result['somatic'] is False
    assert result['peak1_to_peak2_ratio'] == pytest.approx(4.0)
    assert result['trough_to_peak2_ratio'] == pytest.approx(1.5)
    assert result['main_peak_before_width'] < 4
    assert result['main_trough_width'] < 5


def test_classify_somatic_condition_b_nonsomatic():
    """
    Description
    -----------
    A positive peak nearly as large as the trough (> 0.8x) is atypical of a somatic
    spike — condition B flags it non-somatic even though the peak comes AFTER the
    trough (which the old sample-order rule classified somatic).
    """
    template = np.zeros(61)
    template[30] = -5.0
    template[45] = 4.5     # 4.5 / 5 = 0.9 > 0.8
    peaks_info = {'trough_index': 30, 'peak_before_index': None, 'peak_after_index': 45}
    result = classify_somatic(template, peaks_info)

    assert result['somatic'] is False
    assert result['main_peak_to_trough_ratio'] == pytest.approx(0.9)


def test_classify_somatic_param_override():
    """
    Description
    -----------
    Threshold overrides via ``params`` change the decision: raising the condition-B
    threshold above the peak/trough ratio reclassifies the condition-B unit somatic.
    """
    template = np.zeros(61)
    template[30] = -5.0
    template[45] = 4.5
    peaks_info = {'trough_index': 30, 'peak_before_index': None, 'peak_after_index': 45}

    assert classify_somatic(template, peaks_info)['somatic'] is False
    relaxed = classify_somatic(template, peaks_info, params={'max_main_peak_to_trough_ratio': 0.95})
    assert relaxed['somatic'] is True


_FS = 30000.0


def test_get_exp_decay_recovers_known_decay_constant():
    """
    Description
    -----------
    With per-channel peak amplitudes following ``A * exp(-decay * d)``
    over channel distance ``d``, :func:`get_exp_decay` must recover the
    known decay constant from the curve fit.
    """
    n_channels = 20
    ys = np.arange(n_channels) * 30.0
    channel_locations = np.column_stack([np.zeros(n_channels), ys])
    decay_true = 0.01
    amplitudes = 100.0 * np.exp(-decay_true * ys)
    template = np.vstack([np.zeros(n_channels), amplitudes])

    decay = get_exp_decay(template, channel_locations,
                          exp_peak_function="ptp", min_r2_exp_decay=0.5)
    assert decay == pytest.approx(decay_true, rel=0.05)


def test_get_spread_is_depth_extent_above_threshold():
    """
    Description
    -----------
    Spread is the depth extent of channels whose (normalized) ptp
    amplitude exceeds ``spread_threshold``. With smoothing disabled and
    normalized amplitudes ``[0.1, 0.2, 0.8, 1.0, 0.3, 0.1]`` at depths
    ``0..100`` µm, only depths 40/60/80 clear a threshold of ``0.2``, so
    the spread is ``80 - 40 = 40`` µm.
    """
    depths = np.array([0.0, 20.0, 40.0, 60.0, 80.0, 100.0])
    channel_locations = np.column_stack([np.zeros(6), depths])
    amplitudes = np.array([1.0, 2.0, 8.0, 10.0, 3.0, 1.0])
    template = np.vstack([np.zeros(6), amplitudes])

    spread = get_spread(template, channel_locations, _FS,
                        depth_direction="y", spread_threshold=0.2,
                        spread_smooth_um=0, column_range=None)
    assert spread == pytest.approx(40.0)


def test_compute_amplitude_cv_bins_temporally_and_returns_median_and_range():
    """
    Description
    -----------
    With 50 spikes laid out as 10 temporal bins of 5 spikes each, and
    every bin carrying the amplitudes ``[8, 9, 10, 11, 12]``, each bin's
    CV is ``std([8,9,10,11,12]) / mean(all) = sqrt(2) / 10``. The median
    over the 10 identical bins is that value, and the inter-percentile
    range is zero.
    """
    n_samples_total, fs = 10000, 1000.0
    sample_indices = np.concatenate([
        bin_index * 1000 + np.array([100, 200, 300, 400, 500]) for bin_index in range(10)
    ])
    amplitudes = np.tile([8.0, 9.0, 10.0, 11.0, 12.0], 10)

    cv_median, cv_range = compute_amplitude_cv(
        amplitudes, sample_indices, n_samples_total, fs,
        average_num_spikes_per_bin=5, percentiles=(5, 95), min_num_bins=10)

    assert cv_median == pytest.approx(np.sqrt(2.0) / 10.0)
    assert cv_range == pytest.approx(0.0)


def test_compute_amplitude_cv_is_nan_below_min_num_bins():
    """
    Description
    -----------
    When the temporal binning yields fewer than ``min_num_bins`` bins,
    both outputs are ``NaN``.
    """
    sample_indices = np.array([100, 200, 300, 400, 500])
    amplitudes = np.array([8.0, 9.0, 10.0, 11.0, 12.0])
    cv_median, cv_range = compute_amplitude_cv(
        amplitudes, sample_indices, n_samples_total=10000, sampling_frequency=1000.0,
        average_num_spikes_per_bin=5, min_num_bins=10)
    assert np.isnan(cv_median)
    assert np.isnan(cv_range)


def test_compute_sd_ratio_is_amplitude_sd_over_noise_sd():
    """
    Description
    -----------
    With drift correction, the amplitude SD estimate is
    ``std(diff(amplitudes)) / sqrt(2)``. For amplitudes alternating
    ``0, 2`` the diffs are all ``±2`` so that estimate is ``sqrt(2)``;
    with ``noise_level = sqrt(2)`` and no template correction the SD
    ratio is exactly ``1.0``. Spikes are spaced well beyond the censored
    period, so none are removed.
    """
    amplitudes = np.array([0.0, 2.0] * 10 + [0.0])  # 21 spikes -> 20 diffs all ±2
    sample_indices = np.arange(21) * 10             # 10-sample spacing >> censored period

    sd_ratio = compute_sd_ratio(
        amplitudes, sample_indices, noise_level=np.sqrt(2.0),
        template_best_channel=np.zeros(5), n_spikes_full=21, n_samples_total=10000,
        sampling_frequency=1000.0, correct_for_template_itself=False)
    assert sd_ratio == pytest.approx(1.0)


def test_compute_sd_ratio_template_correction_subtracts_template_variance():
    """
    Description
    -----------
    With ``correct_for_template_itself`` the channel-noise variance has
    the unit template's own contribution subtracted:
    ``std_noise = sqrt(noise**2 - template_variance)``. With a constant
    template ``[1,1,1,1]``, ``n_spikes_full = 10`` and
    ``n_samples_total = 1000``, ``p = 4*10/1000 = 0.04`` and
    ``template_variance = 0.04 - 0.04**2 = 0.0384``; choosing
    ``noise_level = sqrt(1.0384)`` makes ``std_noise = 1.0`` exactly, so
    the SD ratio equals the amplitude SD estimate (``sqrt(2)``).
    """
    amplitudes = np.array([0.0, 2.0] * 10 + [0.0])
    sample_indices = np.arange(21) * 10

    sd_ratio = compute_sd_ratio(
        amplitudes, sample_indices, noise_level=np.sqrt(1.0384),
        template_best_channel=np.ones(4), n_spikes_full=10, n_samples_total=1000,
        sampling_frequency=1000.0, correct_for_template_itself=True)
    assert sd_ratio == pytest.approx(np.sqrt(2.0))


def test_transform_column_range_restricts_to_columns_near_peak():
    """
    Description
    -----------
    With a non-``None`` ``column_range`` the template and locations are
    restricted to channels whose column coordinate is within that range
    of the peak channel's column. On a two-column layout (x = 0 / 50)
    with the peak at x = 0 and range 10, only the two x = 0 channels
    survive.
    """

    template = np.zeros((5, 4))
    template[0, 0], template[4, 0] = -5.0, 5.0     # channel 0 is the peak
    channel_locations = np.array([[0.0, 0.0], [0.0, 20.0], [50.0, 0.0], [50.0, 20.0]])

    t_out, loc_out = transform_column_range(template, channel_locations, column_range=10.0)
    assert t_out.shape == (5, 2)
    np.testing.assert_array_equal(loc_out[:, 0], [0.0, 0.0])


def test_get_exp_decay_min_peak_function_recovers_decay():
    """
    Description
    -----------
    With ``exp_peak_function="min"`` the per-channel amplitude is the
    absolute trough; a template whose troughs decay as
    ``A * exp(-decay * d)`` recovers the known decay constant.
    """

    n_channels = 20
    ys = np.arange(n_channels) * 30.0
    channel_locations = np.column_stack([np.zeros(n_channels), ys])
    decay_true = 0.01
    amplitudes = 100.0 * np.exp(-decay_true * ys)
    template = np.vstack([np.zeros(n_channels), -amplitudes])

    decay = get_exp_decay(template, channel_locations,
                          exp_peak_function="min", min_r2_exp_decay=0.5)
    assert decay == pytest.approx(decay_true, rel=0.05)


def test_get_exp_decay_is_nan_when_fit_is_poor():
    """
    Description
    -----------
    A flat (no-decay) amplitude profile cannot be explained by an
    exponential, so the fit's R² falls below ``min_r2_exp_decay`` (or
    the fit fails outright) and the function returns NaN.
    """

    n_channels = 12
    ys = np.arange(n_channels) * 30.0
    channel_locations = np.column_stack([np.zeros(n_channels), ys])
    template = np.vstack([np.zeros(n_channels), np.full(n_channels, 100.0)])

    decay = get_exp_decay(template, channel_locations,
                          exp_peak_function="ptp", min_r2_exp_decay=0.99)
    assert np.isnan(decay)


def test_get_spread_applies_gaussian_smoothing():
    """
    Description
    -----------
    With ``spread_smooth_um > 0`` the depth amplitude profile is
    Gaussian-smoothed before thresholding; the function still returns a
    finite non-negative spread.
    """

    depths = np.array([0.0, 20.0, 40.0, 60.0, 80.0, 100.0])
    channel_locations = np.column_stack([np.zeros(6), depths])
    amplitudes = np.array([1.0, 2.0, 8.0, 10.0, 3.0, 1.0])
    template = np.vstack([np.zeros(6), amplitudes])

    spread = get_spread(template, channel_locations, _FS,
                        depth_direction="y", spread_threshold=0.2,
                        spread_smooth_um=10.0, column_range=None)
    assert np.isfinite(spread)
    assert spread >= 0.0


def test_compute_amplitude_cv_empty_amplitudes_is_nan():
    """
    Description
    -----------
    With no spikes the coefficient-of-variation pair is ``(NaN, NaN)``.
    """

    cv_median, cv_range = compute_amplitude_cv(
        np.array([]), np.array([]), n_samples_total=1000,
        sampling_frequency=1000.0, average_num_spikes_per_bin=5, min_num_bins=10)
    assert np.isnan(cv_median)
    assert np.isnan(cv_range)


def test_compute_amplitude_cv_sub_sample_bin_is_nan():
    """
    Description
    -----------
    When the firing rate is so high that the temporal bin shrinks below
    one sample, the binning is degenerate and the function returns
    ``(NaN, NaN)``: 20 spikes over a 10-sample recording with one spike
    per bin gives a sub-sample bin.
    """

    amplitudes = np.full(20, 5.0)
    sample_indices = np.arange(20) % 10
    cv_median, cv_range = compute_amplitude_cv(
        amplitudes, sample_indices, n_samples_total=10,
        sampling_frequency=1000.0, average_num_spikes_per_bin=1, min_num_bins=10)
    assert np.isnan(cv_median)
    assert np.isnan(cv_range)


def test_compute_sd_ratio_empty_amplitudes_is_nan():
    """
    Description
    -----------
    With no spikes the SD ratio is ``NaN``.
    """

    sd_ratio = compute_sd_ratio(
        np.array([]), np.array([]), noise_level=1.0,
        template_best_channel=np.zeros(4), n_spikes_full=0, n_samples_total=1000,
        sampling_frequency=1000.0)
    assert np.isnan(sd_ratio)


def test_compute_sd_ratio_single_surviving_spike_is_zero():
    """
    Description
    -----------
    When all but one spike are removed as duplicates within the
    censored period, a single amplitude survives and the SD ratio is
    exactly ``0.0`` (no spread on one sample). Two spikes 2 samples
    apart fall inside the 4-sample censored window at 1 kHz.
    """

    sd_ratio = compute_sd_ratio(
        np.array([5.0, 5.0]), np.array([0, 2]), noise_level=1.0,
        template_best_channel=np.zeros(4), n_spikes_full=2, n_samples_total=1000,
        sampling_frequency=1000.0)
    assert sd_ratio == 0.0


def test_compute_sd_ratio_without_drift_correction_uses_plain_std():
    """
    Description
    -----------
    With ``correct_for_drift=False`` and no template correction the
    unit amplitude SD is the plain ``std`` of the (uncensored)
    amplitudes; choosing ``noise_level`` equal to that std makes the SD
    ratio exactly ``1.0``. Spikes are spaced beyond the censored
    period, so none are removed.
    """

    amplitudes = np.array([0.0, 2.0] * 10 + [0.0])
    sample_indices = np.arange(21) * 10
    plain_std = float(np.std(amplitudes))

    sd_ratio = compute_sd_ratio(
        amplitudes, sample_indices, noise_level=plain_std,
        template_best_channel=np.zeros(4), n_spikes_full=21, n_samples_total=10000,
        sampling_frequency=1000.0, correct_for_drift=False,
        correct_for_template_itself=False)
    assert sd_ratio == pytest.approx(1.0)


def _shank_grouped_probe():
    """
    Description
    -----------
    Geometry of a small two-shank probe whose recording channels
    alternate between the shanks, stated by recording channel number,
    together with the channel map of a probe file that lists the
    electrodes grouped by shank (all of shank 1, then all of shank 2).

    Returns
    -------
    tuple
        ``(positions, shanks, channel_map)``: ``(6, 2)`` positions and
        ``(6,)`` shank labels indexed by recording channel number, and
        the recording channel number of each Kilosort row.
    """
    positions = np.array([[27.0, 0.0], [277.0, 0.0], [27.0, 15.0], [277.0, 15.0], [27.0, 30.0], [277.0, 30.0]])
    shanks = np.array([1, 2, 1, 2, 1, 2])
    channel_map = [0, 2, 4, 1, 3, 5]
    return positions, shanks, channel_map


def test_load_kilosort_geometry_identity_map_returns_files_unchanged(tmp_path):
    """
    Description
    -----------
    When Kilosort's rows are in recording order the reader returns the
    two geometry files as they are on disk.
    """
    positions, shanks, _ = _shank_grouped_probe()
    ks_dir = write_kilosort_geometry(tmp_path / "kilosort4", positions, shanks)

    loaded_positions, loaded_shanks = load_kilosort_geometry_by_recording_channel(ks_dir)

    np.testing.assert_array_equal(loaded_positions, np.load(ks_dir / "channel_positions.npy"))
    np.testing.assert_array_equal(loaded_shanks, np.load(ks_dir / "channel_shanks.npy"))
    np.testing.assert_array_equal(loaded_positions, positions)


def test_load_kilosort_geometry_translates_a_shank_grouped_map(tmp_path):
    """
    Description
    -----------
    With a probe file that lists the electrodes grouped by shank, row
    ``i`` of Kilosort's geometry files describes recording channel
    ``channel_map[i]``, not recording channel ``i``. The reader must
    return the geometry indexed by recording channel number: recording
    channel 1 sits on shank 2 at lateral 277 um, while row 1 of the file
    on disk is recording channel 2 on shank 1.
    """
    positions, shanks, channel_map = _shank_grouped_probe()
    ks_dir = write_kilosort_geometry(tmp_path / "kilosort4", positions, shanks, channel_map)

    on_disk_positions = np.load(ks_dir / "channel_positions.npy")
    assert on_disk_positions[1].tolist() == [27.0, 15.0]

    loaded_positions, loaded_shanks = load_kilosort_geometry_by_recording_channel(ks_dir)

    np.testing.assert_array_equal(loaded_positions, positions)
    np.testing.assert_array_equal(loaded_shanks, shanks)
    assert loaded_positions[1].tolist() == [277.0, 0.0]
    assert int(loaded_shanks[1]) == 2


def test_load_kilosort_geometry_rejects_an_incomplete_channel_map(tmp_path):
    """
    Description
    -----------
    A channel map that repeats one recording channel and omits another
    cannot assign a position to every recording channel, so the reader
    must raise instead of returning a silently misaligned array.
    """
    positions, shanks, _ = _shank_grouped_probe()
    ks_dir = write_kilosort_geometry(tmp_path / "kilosort4", positions, shanks)
    np.save(ks_dir / "channel_map.npy", np.array([0, 1, 2, 3, 4, 4]))

    with pytest.raises(ValueError, match="not a complete re-ordering"):
        load_kilosort_geometry_by_recording_channel(ks_dir)


def test_load_kilosort_geometry_rejects_files_of_different_length(tmp_path):
    """
    Description
    -----------
    The three files must describe the same number of channels; a
    position file with one row fewer than the channel map raises.
    """
    positions, shanks, _ = _shank_grouped_probe()
    ks_dir = write_kilosort_geometry(tmp_path / "kilosort4", positions, shanks)
    np.save(ks_dir / "channel_positions.npy", positions[:-1])

    with pytest.raises(ValueError, match="disagree on the number of channels"):
        load_kilosort_geometry_by_recording_channel(ks_dir)


def test_check_kilosort_sampling_rate_against_recording(tmp_path):
    """
    Description
    -----------
    ``params.py`` must carry the recording's sampling rate. The check
    passes when the two are the same number, raises (naming the session
    and both rates) when ``params.py`` holds the nominal 30000 Hz or
    another headstage's rate, and raises when the file has no
    ``sample_rate`` line at all.
    """
    params_path = tmp_path / "params.py"
    params_path.write_text("n_channels_dat = 385\nsample_rate = 30000.207531380755\ndtype = 'int16'\n")
    check_kilosort_sampling_rate_against_recording(tmp_path, 30000.207531380755, "20250101 imec0")

    for wrong_rate in ("30000.0", "30000.34695140823"):
        params_path.write_text(f"n_channels_dat = 385\nsample_rate = {wrong_rate}\n")
        with pytest.raises(ValueError, match=f"20250101 imec0: sample_rate in .*params.py is {wrong_rate} Hz"):
            check_kilosort_sampling_rate_against_recording(tmp_path, 30000.207531380755, "20250101 imec0")

    params_path.write_text("n_channels_dat = 385\n")
    with pytest.raises(ValueError, match="holds 0 sample_rate lines"):
        check_kilosort_sampling_rate_against_recording(tmp_path, 30000.207531380755, "20250101 imec0")


def test_check_kilosort_geometry_against_recording_passes_on_equal_positions():
    """
    Description
    -----------
    Identical positions on every channel pass without raising.
    """
    positions, _, _ = _shank_grouped_probe()
    check_kilosort_geometry_against_recording(positions, positions.copy(), "20250101 imec0")


def test_check_kilosort_geometry_against_recording_raises_on_any_mismatch():
    """
    Description
    -----------
    One channel whose Kilosort position is not the recorded electrode's
    position is enough to stop: the message names the session, the
    number of mismatched channels and the first of them. A different
    number of channels raises as well.
    """
    positions, _, _ = _shank_grouped_probe()
    wrong = positions.copy()
    wrong[3] = [27.0, 15.0]

    with pytest.raises(ValueError, match=r"20250101 imec0: .* on 1 of 6 channels \(first: recording channel 3"):
        check_kilosort_geometry_against_recording(wrong, positions, "20250101 imec0")
    with pytest.raises(ValueError, match="Kilosort describes 5 channels"):
        check_kilosort_geometry_against_recording(positions[:-1], positions, "20250101 imec0")


def test_load_kilosort_template_peak_recording_channels_translates_rows_and_weights_merged_templates(tmp_path):
    """
    Description
    -----------
    The template peak is found on the Kilosort-row axis of
    ``templates.npy`` and must be returned as a recording channel
    number. With a shank-grouped channel map, a template peaking on
    Kilosort row 1 belongs to recording channel 2. A cluster merged from
    two templates takes the spike-count-weighted mean amplitude: with
    three spikes from the template peaking on row 4 and one from the
    template peaking on row 1, the peak is row 4, recording channel 3.
    """
    positions, shanks, channel_map = _shank_grouped_probe()
    ks_dir = write_kilosort_geometry(tmp_path / "kilosort4", positions, shanks, channel_map)
    templates = np.zeros((2, 5, 6), dtype=np.float32)
    templates[0, 2, 1] = -10.0
    templates[1, 2, 4] = -10.0
    np.save(ks_dir / "templates.npy", templates)
    np.save(ks_dir / "spike_templates.npy", np.array([0, 0, 1, 1, 1, 0]))
    np.save(ks_dir / "spike_clusters.npy", np.array([7, 7, 9, 9, 9, 9]))

    assert load_kilosort_template_peak_recording_channels(ks_dir) == {7: 2, 9: 3}


def test_check_unit_locations_against_kilosort_template_peaks_counts_and_stops():
    """
    Description
    -----------
    Units located at their template peak electrode pass with a median
    distance of zero, and the first return value counts the units whose
    assigned electrode is farther than the report distance. A unit
    assigned to a different shank than its template peak stops the run.
    So does a median distance above the tolerated one between the
    triangulated brain locations and the template peak electrodes, even
    when every assigned electrode is the template peak electrode: that
    is what electrode positions indexed in the wrong numbering produce.
    A unit without a location (NaN) is left out of the median.
    """
    positions = np.column_stack([np.repeat([27.0, 277.0], 20), np.tile(np.arange(20) * 15.0, 2)])
    shanks = np.repeat([1, 2], 20)
    brain_coordinates = np.column_stack([positions[:, 0], np.zeros(40), -positions[:, 1]])
    template_peak = {cluster_id: cluster_id for cluster_id in range(40)}
    at_peak = {cluster_id: brain_coordinates[cluster_id].copy() for cluster_id in range(40)}
    label = "20250101 imec0"

    assert check_unit_locations_against_kilosort_template_peaks(
        dict(template_peak), at_peak, template_peak, positions, shanks, brain_coordinates, label) == (0, 0.0)

    one_far = dict(template_peak)
    one_far[0] = 10
    without_location = dict(at_peak)
    without_location[5] = np.full(3, np.nan)
    assert check_unit_locations_against_kilosort_template_peaks(
        one_far, without_location, template_peak, positions, shanks, brain_coordinates, label) == (1, 0.0)

    other_shank = dict(template_peak)
    other_shank[3] = 23
    with pytest.raises(ValueError, match="20250101 imec0: 1 of 40 units are assigned to an electrode on a different shank"):
        check_unit_locations_against_kilosort_template_peaks(
            other_shank, at_peak, template_peak, positions, shanks, brain_coordinates, label)

    displaced = {cluster_id: location + np.array([0.0, 0.0, 300.0 if cluster_id < 25 else 0.0]) for cluster_id, location in at_peak.items()}
    with pytest.raises(ValueError, match=r"median distance .* is 300 um"):
        check_unit_locations_against_kilosort_template_peaks(
            dict(template_peak), displaced, template_peak, positions, shanks, brain_coordinates, label)


def test_only_designated_modules_load_kilosort_geometry_files_directly():
    """
    Description
    -----------
    ``channel_positions.npy`` and ``channel_shanks.npy`` are in Kilosort
    row order, while phy's channel, the unit file names, the recording
    and the catalog use recording channel numbers. A module that loads
    either file itself and indexes it with a recording channel number
    reads the geometry of a different electrode whenever the two
    numberings differ. This test parses every source module and fails
    when a ``load`` call names one of the two files outside the modules
    listed here: the shared reader, and the two modules that pair the
    files with other Kilosort-row data (Kilosort's own templates; the
    alignment export, which translates through ``channel_map.npy``
    itself).
    """
    allowed_modules = {
        "neuropixels/spikeinterface_helpers.py",
        "neuropixels/histology_ibl_alignment_export.py",
        "visualizations/make_anatomy_figures.py",
    }
    geometry_files = {"channel_positions.npy", "channel_shanks.npy"}
    source_root = Path(__file__).resolve().parents[2] / "src" / "usv_playpen"

    offenders = []
    for module_path in sorted(source_root.rglob("*.py")):
        relative_path = module_path.relative_to(source_root).as_posix()
        if relative_path in allowed_modules:
            continue
        tree = ast.parse(module_path.read_text())
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            function = node.func
            function_name = function.attr if isinstance(function, ast.Attribute) else (function.id if isinstance(function, ast.Name) else "")
            if function_name != "load":
                continue
            named_files = {constant.value for constant in ast.walk(node) if isinstance(constant, ast.Constant) and isinstance(constant.value, str)}
            if named_files & geometry_files:
                offenders.append(f"{relative_path}:{node.lineno}")

    assert offenders == [], (
        "These modules load Kilosort's row-ordered geometry files directly; use "
        f"spikeinterface_helpers.load_kilosort_geometry_by_recording_channel instead: {offenders}"
    )
