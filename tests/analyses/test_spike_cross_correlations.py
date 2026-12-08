"""
@author: bartulem
Tests for ``usv_playpen.analyses.spike_cross_correlations``.

Coverage: the correlogram counts against a brute-force count of every spike
pair, for even, odd and one-sample bin widths and for a window of a single bin;
the lag sign (a target that fires after the reference lands at positive lags);
which sample lags each bin holds, and that every bin holds the same number of
them; exact mirroring of the histogram when reference and target are swapped
(odd bin widths); additivity across sessions; the input checks (unsorted
spikes, pair indices out of range, non-positive bin width, negative window);
the bin-center lag axis; the conversion of spike seconds to sorted sample
indices; the listing of unit pairs; reading a probe's calibrated sampling rate
from a session's metadata file (including a missing headstage entry and an
uncalibrated headstage); and loading the seconds row of unit files.

Also: which columns a lag range selects; the hollow-Gaussian baseline (a flat
correlogram stays flat, an excluded bin reaches no baseline, a fully hollow
kernel leaves a bin out of its own baseline); the two Poisson tail
probabilities against closed-form values; the monosynaptic test on constructed
correlograms (planted excitation in either direction, planted inhibition, an
entry too sparse to show inhibition, a zero-lag pile-up, shared fast drive);
the interval-jitter band on a time-locked and on an independent pair; the
comparison of camera pulses across probes; reading camera pulses from a synchronization
file; listing units by curation label; the catalog checks (missing file,
missing column, rows of the right day and animal) and the catalog filters with
their recorded reasons; the shipped ``spike_cross_correlations`` settings
block; the day runner end to end on a synthetic recording day (outputs, the
planted connection, catalog filters, sessions of two dates); and the
command-line entry, including that every option overrides its own settings key.
"""

from __future__ import annotations

import configparser
import copy
import json
import pathlib

import numpy as np
import polars as pls
import pytest
from click.testing import CliRunner
from scipy.stats import poisson

from usv_playpen.analyses import spike_cross_correlations as scc


def _monosynaptic_test_arguments() -> dict[str, object]:
    """
    Description
    -----------
    Returns the keyword arguments the monosynaptic-coupling tests pass to
    ``evaluate_monosynaptic_coupling``: a 50 ms half window of 0.4 ms bins and
    the thresholds of the shipped settings. A fresh dictionary is built on
    every use so that a test changing one value cannot affect another test.

    Parameters
    ----------

    Returns
    -------
    arguments (dict[str, object])
        Keyword arguments of ``evaluate_monosynaptic_coupling`` other than the
        correlograms, the pair indices and the unit spike counts.
    """

    return {
        "half_window_bins": 125,
        "bin_width_s": 0.0004,
        "kernel_sd_s": 0.01,
        "kernel_truncation_sd": 3.0,
        "hollow_fraction": 0.6,
        "synaptic_lag_range_s": [0.0008, 0.0028],
        "anticausal_span_s": 0.002,
        "adjacent_bin_alpha": 0.01,
        "causal_alpha": 0.01,
        "synchrony_alpha": 0.01,
        "zero_lag_excess_ratio": 2.0,
        "fdr_q": 0.05,
    }


def _session_names() -> list[str]:
    """
    Description
    -----------
    Returns the names of the two synthetic recording sessions the on-disk
    fixtures of this module are written under.

    Parameters
    ----------

    Returns
    -------
    session_names (list[str])
        Two session names of one recording day.
    """

    return ["20250101_100000", "20250101_110000"]


def _session_samples() -> int:
    """
    Description
    -----------
    Returns the length, in samples, of every synthetic recording session of
    this module (200 s at 30 kHz).

    Parameters
    ----------

    Returns
    -------
    n_samples (int)
        Number of samples per synthetic session.
    """

    return 6_000_000


def _toy_units(seed: int = 0) -> list[np.ndarray]:
    """
    Description
    -----------
    Builds four units with random, sorted spike sample indices of very
    different spike counts.

    Parameters
    ----------
    seed (int)
        Seed of the random generator.

    Returns
    -------
    units (list[np.ndarray])
        One sorted int64 array of sample indices per unit.
    """

    rng = np.random.default_rng(seed)
    return [np.sort(rng.integers(0, 600_000, size=n_spikes)).astype(np.int64) for n_spikes in (300, 700, 40, 1100)]


def _brute_force_counts(reference: np.ndarray, target: np.ndarray, bin_width_samples: int, half_window_bins: int) -> np.ndarray:
    """
    Description
    -----------
    Counts spike pairs per lag bin from the full table of time differences,
    with the same bin definition as the module (bin ``k`` starts at lag
    ``k * bin_width_samples - bin_width_samples // 2``).

    Parameters
    ----------
    reference (np.ndarray)
        Sample indices of the reference unit.
    target (np.ndarray)
        Sample indices of the target unit.
    bin_width_samples (int)
        The bin width, in samples.
    half_window_bins (int)
        The number of bins on each side of the central bin.

    Returns
    -------
    counts (np.ndarray)
        ``(2 * half_window_bins + 1,)`` array of spike-pair counts.
    """

    lowest_lag = -half_window_bins * bin_width_samples - bin_width_samples // 2
    lags = np.subtract.outer(target, reference).ravel()
    bins = (lags - lowest_lag) // bin_width_samples
    inside = (bins >= 0) & (bins <= 2 * half_window_bins)
    return np.bincount(bins[inside], minlength=2 * half_window_bins + 1)


@pytest.mark.parametrize(("bin_width_samples", "half_window_bins"), [(12, 50), (13, 20), (1, 5), (7, 0)])
def test_correlograms_match_brute_force(bin_width_samples: int, half_window_bins: int) -> None:
    """The compiled counts must equal a brute-force count of every spike pair."""

    units = _toy_units()
    pairs = scc.all_unit_pairs(len(units))
    counts = scc.compute_pair_correlograms(units, pairs, bin_width_samples, half_window_bins)
    assert counts.shape == (pairs.shape[0], 2 * half_window_bins + 1)
    assert counts.dtype == np.int32
    for row, (reference, target) in enumerate(pairs):
        expected = _brute_force_counts(units[reference], units[target], bin_width_samples, half_window_bins)
        assert np.array_equal(counts[row], expected)


def test_target_firing_after_reference_lands_at_positive_lag() -> None:
    """The lag sign is the convention every reading of direction rests on: a target firing after the reference sits at positive lags."""

    reference = np.arange(1000, 500_000, 5000, dtype=np.int64)
    target = reference + 30
    counts = scc.compute_pair_correlograms([reference, target], np.array([[0, 1]]), 12, 10)[0]
    assert counts.sum() == reference.size
    assert counts[10 + 3] == reference.size
    swapped = scc.compute_pair_correlograms([reference, target], np.array([[1, 0]]), 12, 10)[0]
    assert swapped[10 - 2] == reference.size


@pytest.mark.parametrize("bin_width_samples", [12, 13])
def test_every_bin_holds_the_same_sample_lags(bin_width_samples: int) -> None:
    """Bins holding unequal numbers of sample lags would create a spurious excess at zero lag."""

    half_window_bins = 4
    reference = np.array([10_000], dtype=np.int64)
    span = (half_window_bins + 2) * bin_width_samples
    target = np.arange(10_000 - span, 10_000 + span + 1, dtype=np.int64)
    counts = scc.compute_pair_correlograms([reference, target], np.array([[0, 1]]), bin_width_samples, half_window_bins)[0]
    assert np.all(counts == bin_width_samples)

    for bin_number in (-half_window_bins, 0, half_window_bins):
        first_lag = bin_number * bin_width_samples - bin_width_samples // 2
        for lag, expected_bin in ((first_lag, bin_number), (first_lag + bin_width_samples - 1, bin_number)):
            single = scc.compute_pair_correlograms(
                [reference, np.array([10_000 + lag], dtype=np.int64)], np.array([[0, 1]]), bin_width_samples, half_window_bins
            )[0]
            assert single[half_window_bins + expected_bin] == 1
            assert single.sum() == 1


def test_swapping_reference_and_target_mirrors_odd_width_histograms() -> None:
    """Each pair is counted once and read in both directions, so swapping the two units must mirror the histogram exactly."""

    units = _toy_units(seed=1)
    pairs = scc.all_unit_pairs(len(units))
    forward = scc.compute_pair_correlograms(units, pairs, 13, 25)
    backward = scc.compute_pair_correlograms(units, pairs[:, ::-1], 13, 25)
    assert np.array_equal(backward, forward[:, ::-1])


def test_sessions_pool_by_addition() -> None:
    """Sessions are pooled by adding their correlograms, so no spike pair may span two sessions."""

    first, second = _toy_units(seed=2), _toy_units(seed=3)
    pairs = scc.all_unit_pairs(len(first))
    separate = scc.compute_pair_correlograms(first, pairs, 12, 30) + scc.compute_pair_correlograms(second, pairs, 12, 30)
    joined = [np.concatenate((one, other + 10_000_000)) for one, other in zip(first, second, strict=True)]
    assert np.array_equal(scc.compute_pair_correlograms(joined, pairs, 12, 30), separate)


def test_correlogram_inputs_are_rejected_when_malformed() -> None:
    """Malformed inputs must raise instead of producing a wrong histogram, while empty inputs stay valid."""

    units = _toy_units()
    pairs = scc.all_unit_pairs(len(units))
    with pytest.raises(ValueError, match="not sorted"):
        scc.compute_pair_correlograms([units[0][::-1], units[1]], np.array([[0, 1]]), 12, 5)
    with pytest.raises(ValueError, match="outside"):
        scc.compute_pair_correlograms(units, np.array([[0, len(units)]]), 12, 5)
    with pytest.raises(ValueError, match="bin_width_samples"):
        scc.compute_pair_correlograms(units, pairs, 0, 5)
    with pytest.raises(ValueError, match="half_window_bins"):
        scc.compute_pair_correlograms(units, pairs, 12, -1)

    assert scc.compute_pair_correlograms(units, np.zeros((0, 2), dtype=np.int64), 12, 5).shape == (0, 11)
    silent = scc.compute_pair_correlograms([units[0], np.zeros(0, dtype=np.int64)], np.array([[0, 1]]), 12, 5)
    assert silent.sum() == 0


def test_lag_axis_holds_bin_centers_in_seconds() -> None:
    """The lag axis must name the true center of each bin for odd and for even bin widths."""

    odd = scc.correlogram_lag_axis(13, 2, 1.0)
    assert np.allclose(odd, [-26.0, -13.0, 0.0, 13.0, 26.0])
    even = scc.correlogram_lag_axis(12, 2, 1.0)
    assert np.allclose(even, [-24.5, -12.5, -0.5, 11.5, 23.5])
    assert np.allclose(scc.correlogram_lag_axis(12, 1, 30000.0), np.array([-12.5, -0.5, 11.5]) / 30000.0)


def test_spike_seconds_to_samples_recovers_and_sorts() -> None:
    """Spike seconds must convert back to the exact sample indices, sorted, or lags stop being whole samples."""

    sampling_rate = 30000.27280334728
    original = np.array([5_000_123, 17, 36_000_000, 899], dtype=np.int64)
    recovered = scc.spike_seconds_to_samples(original / sampling_rate, sampling_rate)
    assert recovered.dtype == np.int64
    assert np.array_equal(recovered, np.sort(original))


def test_all_unit_pairs_lists_each_unordered_pair_once() -> None:
    """Every unordered pair must be analyzed once, with the lower index as the reference."""

    assert np.array_equal(scc.all_unit_pairs(3), [[0, 1], [0, 2], [1, 2]])
    assert scc.all_unit_pairs(1).shape == (0, 2)
    assert scc.all_unit_pairs(40).shape == (780, 2)


def test_read_probe_sampling_rate_returns_the_calibrated_rate_or_raises(tmp_path: pathlib.Path) -> None:
    """A probe without a calibrated sampling rate must raise instead of falling back to a nominal rate."""

    calibration_config = configparser.ConfigParser()
    calibration_config.read(pathlib.Path(scc.__file__).parent.parent / "_config" / "calibrated_sample_rates_imec.ini")
    headstage, expected_rate = next(iter(calibration_config["CalibratedHeadStages"].items()))

    probe_directory = tmp_path / "ephys" / "imec0"
    probe_directory.mkdir(parents=True)
    metadata_file = probe_directory / "session.imec0.ap.meta"
    metadata_file.write_text(f"imSampRate=30000\nimDatHs_sn={headstage}\nnSavedChans=385\n")
    assert scc.read_probe_sampling_rate(tmp_path, "imec0") == float(expected_rate)

    metadata_file.write_text("imSampRate=30000\nnSavedChans=385\n")
    with pytest.raises(ValueError, match="imDatHs_sn"):
        scc.read_probe_sampling_rate(tmp_path, "imec0")

    metadata_file.write_text("imDatHs_sn=1\n")
    with pytest.raises(ValueError, match="calibrated_sample_rates_imec"):
        scc.read_probe_sampling_rate(tmp_path, "imec0")


def test_load_unit_spike_seconds_returns_the_seconds_row(tmp_path: pathlib.Path) -> None:
    """Spike files hold seconds and frames; only the seconds row may be read, from the right probe folder."""

    stored = {
        "imec0_cl0001_ch018_good": np.array([[0.5, 1.5, 2.5], [75.0, 225.0, 375.0]]),
        "imec1_cl0007_ch120_good": np.array([[0.25, 3.0], [38.0, 450.0]]),
    }
    for unit_id, unit_array in stored.items():
        unit_directory = tmp_path / "ephys" / unit_id.split("_")[0] / "cluster_data"
        unit_directory.mkdir(parents=True, exist_ok=True)
        np.save(unit_directory / f"{unit_id}.npy", unit_array)

    loaded = scc.load_unit_spike_seconds(tmp_path, list(stored))
    assert list(loaded) == list(stored)
    for unit_id, unit_array in stored.items():
        assert np.array_equal(loaded[unit_id], unit_array[0])


def test_lag_bin_columns_cover_the_requested_lag_range() -> None:
    """The short-latency range must select exactly the bins whose lag lies in it, both ends included."""

    assert np.array_equal(scc.lag_bin_columns(0.0004, 50, 0.0008, 0.0028), 50 + np.arange(2, 8))
    assert np.array_equal(scc.lag_bin_columns(0.0004, 50, -0.002, 0.0), 50 + np.arange(-5, 1))
    assert np.array_equal(scc.lag_bin_columns(0.0004, 3, 0.0008, 0.0028), 3 + np.arange(2, 4))
    assert scc.baseline_padding_bins(25.0, 3.0) == 75
    assert scc.baseline_padding_bins(2.5, 3.0) == 8


def test_hollow_gaussian_baseline_is_flat_on_flat_counts_and_skips_excluded_bins() -> None:
    """The baseline must leave flat counts flat and take nothing from an excluded bin."""

    flat = np.full((2, 251), 40.0)
    assert np.allclose(scc.hollow_gaussian_baseline(flat, 25.0, 3.0, 0.6, np.array([125])), 40.0)
    assert np.allclose(scc.hollow_gaussian_baseline(flat, 25.0, 3.0, 0.6, np.array([], dtype=np.int64)), 40.0)

    piled = flat.copy()
    piled[:, 125] = 5000.0
    assert np.allclose(scc.hollow_gaussian_baseline(piled, 25.0, 3.0, 0.6, np.array([125])), 40.0)
    lifted = scc.hollow_gaussian_baseline(piled, 25.0, 3.0, 0.6, np.array([], dtype=np.int64))
    assert lifted[0, 129] > 100.0
    assert lifted[0, 129] > lifted[0, 160] > 40.0

    lone = np.zeros((1, 251))
    lone[0, 60] = 10.0
    assert scc.hollow_gaussian_baseline(lone, 25.0, 3.0, 1.0, np.array([125]))[0, 60] == 0.0
    assert scc.hollow_gaussian_baseline(lone, 25.0, 3.0, 0.0, np.array([125]))[0, 60] > 0.0


def test_poisson_tail_probabilities_match_closed_form_values() -> None:
    """The continuity-corrected tails are the basis of every p-value, so they must match the Poisson distribution directly."""

    observed = np.array([0, 3, 10, 0])
    expected = np.array([2.0, 2.0, 2.0, 0.0])
    upper, lower = scc.poisson_tail_probabilities(observed, expected)
    assert np.allclose(upper + lower, 1.0)
    assert np.isclose(lower[0], 0.5 * np.exp(-2.0))
    assert np.isclose(upper[1], poisson.sf(2, 2.0) - 0.5 * poisson.pmf(3, 2.0))
    assert upper[2] < 1e-4
    assert np.isclose(upper[3], 0.5)
    assert np.isclose(lower[3], 0.5)


def _constructed_correlograms() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Description
    -----------
    Builds six correlograms with known content around a flat Poisson
    background of 60 counts per bin: (0) excitation from the first unit to the
    second, (1) excitation from the second unit to the first, (2) inhibition
    from the first unit to the second, (3) a pair with almost no spike pairs,
    (4) a zero-lag pile-up, (5) shared fast drive (an excess in the three bins
    around zero).

    Parameters
    ----------

    Returns
    -------
    lag_counts (np.ndarray)
        ``(6, 251)`` array of counts.
    pair_indices (np.ndarray)
        ``(6, 2)`` array of unit indices.
    unit_spike_counts (np.ndarray)
        Spike count of each of the twelve units.
    """

    rng = np.random.default_rng(11)
    center = _monosynaptic_test_arguments()["half_window_bins"]
    lag_counts = rng.poisson(60.0, size=(6, 2 * center + 1))
    lag_counts[0, [center + 3, center + 4]] += 80
    lag_counts[1, [center - 3, center - 4]] += 80
    lag_counts[2, center + 3:center + 6] = rng.poisson(12.0, size=3)
    lag_counts[3] = rng.poisson(0.05, size=2 * center + 1)
    lag_counts[4, center] = 5000
    lag_counts[5, center - 1:center + 2] += 80
    pair_indices = np.arange(12).reshape(6, 2)
    unit_spike_counts = np.full(12, 4000)
    return lag_counts, pair_indices, unit_spike_counts


def test_monosynaptic_test_labels_constructed_correlograms_correctly() -> None:
    """Planted excitation and inhibition must be found in the planted direction only, and synchrony or a zero-lag pile-up must couple nothing."""

    lag_counts, pair_indices, unit_spike_counts = _constructed_correlograms()
    results = scc.evaluate_monosynaptic_coupling(lag_counts, pair_indices, unit_spike_counts, **_monosynaptic_test_arguments())
    n_pairs = lag_counts.shape[0]

    assert np.array_equal(np.flatnonzero(results["excitation_coupled"]), [0, n_pairs + 1])
    assert np.array_equal(np.flatnonzero(results["inhibition_coupled"]), [2])
    assert results["presynaptic_unit"][0] == 0
    assert results["postsynaptic_unit"][0] == 1
    assert results["presynaptic_unit"][n_pairs + 1] == 3
    assert results["postsynaptic_unit"][n_pairs + 1] == 2

    for entry in (0, n_pairs + 1):
        assert round(results["excitation_lag_s"][entry] / 0.0004) in (3, 4)
        assert results["excitation_q"][entry] < 1e-6
        assert results["excitation_adjacent"][entry]
        assert results["excitation_causal_p"][entry] < 0.01
        assert 0.03 < results["strength"][entry] < 0.05
    assert results["strength"][2] < 0.0

    assert np.isnan(results["inhibition_p"][3])
    assert np.isnan(results["inhibition_p"][n_pairs + 3])
    assert np.isnan(results["inhibition_q"][3])
    assert np.all(np.isfinite(results["excitation_p"]))

    assert results["zero_lag_excess"][4]
    assert not results["zero_lag_excess"][0]
    assert results["zero_lag_count"][4] == 5000
    assert 40.0 < results["zero_lag_baseline"][4] < 80.0
    assert results["synchronous"][5]
    assert not results["synchronous"][0]
    assert results["excitation_causal_p"][5] > 0.01
    assert results["excitation_causal_p"][n_pairs + 5] > 0.01


def test_monosynaptic_test_rejects_a_range_outside_the_window() -> None:
    """A short-latency range without a free bin on its far side cannot be tested and must raise."""

    lag_counts, pair_indices, unit_spike_counts = _constructed_correlograms()
    settings = _monosynaptic_test_arguments()
    settings["half_window_bins"] = 7
    with pytest.raises(ValueError, match="short-latency range"):
        scc.evaluate_monosynaptic_coupling(lag_counts[:, 118:133], pair_indices, unit_spike_counts, **settings)


def test_interval_jitter_band_is_exceeded_by_a_time_locked_pair_only() -> None:
    """Only timing finer than the jitter window may exceed the band; an independent pair must stay inside it."""

    rng = np.random.default_rng(5)
    presynaptic = [np.sort(rng.choice(_session_samples(), size=4000, replace=False)).astype(np.int64) for _ in range(2)]
    independent = [np.sort(rng.choice(_session_samples(), size=4000, replace=False)).astype(np.int64) for _ in range(2)]
    driven = [np.sort(np.concatenate((background[:2000], spikes[::5] + 48))) for background, spikes in zip(independent, presynaptic, strict=True)]

    locked_band = scc.interval_jitter_band(presynaptic, driven, 12, np.arange(2, 8), 150, 100, 0.99, np.random.default_rng(1))
    assert locked_band["observed_largest"] > locked_band["upper_threshold"]
    assert locked_band["observed_largest"] >= 1600
    assert locked_band["lower_threshold"] <= locked_band["upper_threshold"]

    free_band = scc.interval_jitter_band(presynaptic, independent, 12, np.arange(2, 8), 150, 100, 0.99, np.random.default_rng(1))
    assert free_band["observed_largest"] <= free_band["upper_threshold"]
    assert free_band["observed_smallest"] >= free_band["lower_threshold"]

    empty_band = scc.interval_jitter_band([np.zeros(0, dtype=np.int64)], [independent[0]], 12, np.arange(2, 8), 150, 10, 0.99, np.random.default_rng(1))
    assert empty_band["observed_largest"] == 0.0
    assert empty_band["upper_threshold"] == 0.0


def test_measure_probe_alignment_reports_offset_and_drift() -> None:
    """Lags across probes are only as good as the alignment of the probes, so offset and drift must be reported over the video period, and a probe that did not record all of it flagged."""

    # 20 pulses before the video, a long pause, then a pulse every 200 samples; the video holds 400 frames,
    # so its period is the 401 pulses that follow the pause and the remaining pulses come after its end.
    pulses = np.concatenate((np.arange(100, 4_100, 200), np.arange(50_000, 150_000, 200))).astype(np.int64)
    n_video_frames = 400
    np.testing.assert_array_equal(scc.video_period_pulses(pulses, n_video_frames), pulses[20:421])
    assert scc.measure_probe_alignment({"imec0": pulses, "imec1": pulses.copy()}, n_video_frames)["worst_offset_samples"] == 0.0

    shifted = scc.measure_probe_alignment({"imec0": pulses, "imec1": pulses + 1}, n_video_frames)
    assert shifted["worst_offset_samples"] == 1.0
    assert shifted["offset_drift_samples"] == 0.0
    assert shifted["n_probes"] == 2
    assert shifted["n_pulses"] == n_video_frames + 1

    # a drift that reaches 6 samples only after the video has ended is measured over the video period alone
    drift = np.zeros(pulses.size, dtype=np.int64)
    drift[20:421] = np.linspace(0, 3, 401).astype(np.int64)
    drift[421:] = 6
    drifting = scc.measure_probe_alignment({"imec0": pulses, "imec1": pulses + drift}, n_video_frames)
    assert drifting["worst_offset_samples"] == 3.0
    assert drifting["offset_drift_samples"] == 3.0

    # a recording that ends a few pulses earlier on one probe, after the video, changes nothing
    shorter_after_video = scc.measure_probe_alignment({"imec0": pulses, "imec1": pulses[:-3] + 1}, n_video_frames)
    assert shorter_after_video["worst_offset_samples"] == 1.0
    assert shorter_after_video["n_pulses"] == n_video_frames + 1

    # a probe whose recording stops before the video ends cannot be paired
    cut_inside_video = scc.measure_probe_alignment({"imec0": pulses, "imec1": pulses[:300]}, n_video_frames)
    assert np.isnan(cut_inside_video["worst_offset_samples"])
    assert np.isnan(cut_inside_video["offset_drift_samples"])
    assert scc.video_period_pulses(pulses[:300], n_video_frames).size == 0
    assert scc.video_period_pulses(pulses[:1], n_video_frames).size == 0

    single = scc.measure_probe_alignment({"imec0": pulses}, n_video_frames)
    assert single["n_probes"] == 1
    assert single["worst_offset_samples"] == 0.0


def _write_session(
    session_root: pathlib.Path,
    unit_samples: dict[str, np.ndarray],
    sampling_rate: float,
    headstage: str,
) -> None:
    """
    Description
    -----------
    Writes the files of one synthetic single-probe session: the SpikeGLX
    metadata file, the synchronization channel with one camera pulse every 200
    samples, the camera frame count file (29,000 video frames, fewer than the
    pulses in the channel) and one unit file per unit.

    Parameters
    ----------
    session_root (pathlib.Path)
        The session directory to create.
    unit_samples (dict[str, np.ndarray])
        Unit identifier -> spike sample indices.
    sampling_rate (float)
        The sampling rate the seconds row is computed with.
    headstage (str)
        Headstage serial number written to the metadata file.

    Returns
    -------
    None
    """

    probe_directory = session_root / "ephys" / "imec0"
    (probe_directory / "cluster_data").mkdir(parents=True)
    (probe_directory / f"{session_root.name}.imec0.ap.meta").write_text(f"imDatHs_sn={headstage}\n")
    sync_channel = np.zeros(_session_samples(), dtype=np.int16)
    for offset in range(100):
        sync_channel[150 + offset::200] = 64
    sync_channel[_session_samples() // 2:] |= 8
    sync_channel[75::1000] |= 128
    np.save(probe_directory / f"{session_root.name}_imec0_sync_ch_data.npy", sync_channel)
    (session_root / "video").mkdir(parents=True)
    (session_root / "video" / f"{session_root.name}_camera_frame_count_dict.json").write_text(
        json.dumps({"total_frame_number_least": 29_000, "total_video_time_least": 29_000 / 150.0}))
    for unit_id, samples in unit_samples.items():
        seconds = np.sort(samples) / sampling_rate
        np.save(probe_directory / "cluster_data" / f"{unit_id}.npy", np.vstack((seconds, np.round(seconds * 150.0))))


def _synthetic_day(tmp_path: pathlib.Path) -> list[pathlib.Path]:
    """
    Description
    -----------
    Writes a synthetic recording day of two sessions with five units: a driver
    (``cl0001``), a unit that fires 40 to 56 samples after 15 % of the
    driver's spikes (``cl0002``; the spread matters, because a connection
    whose lag is the same sample every time fills a single bin and fails the
    adjacent-bin condition), an independent unit (``cl0003``), a unit with too
    few spikes (``cl0005``) and a unit with another curation label
    (``cl0006``).

    Parameters
    ----------
    tmp_path (pathlib.Path)
        Directory the sessions are written under.

    Returns
    -------
    session_roots (list[pathlib.Path])
        The two session directories.
    """

    calibration_config = configparser.ConfigParser()
    calibration_config.read(pathlib.Path(scc.__file__).parent.parent / "_config" / "calibrated_sample_rates_imec.ini")
    headstage, sampling_rate = next(iter(calibration_config["CalibratedHeadStages"].items()))
    rng = np.random.default_rng(21)
    session_roots = []
    for session_name in _session_names():
        driver = np.sort(rng.choice(_session_samples() - 1000, size=4000, replace=False))
        driven = driver[rng.random(driver.size) < 0.15]
        follower = np.concatenate((rng.choice(_session_samples(), size=2000, replace=False), driven + rng.integers(40, 57, size=driven.size)))
        unit_samples = {
            "imec0_cl0001_ch001_good": driver,
            "imec0_cl0002_ch002_good": np.unique(follower),
            "imec0_cl0003_ch040_good": rng.choice(_session_samples(), size=3000, replace=False),
            "imec0_cl0005_ch090_good": rng.choice(_session_samples(), size=30, replace=False),
            "imec0_cl0006_ch095_mua": rng.choice(_session_samples(), size=3000, replace=False),
        }
        session_root = tmp_path / session_name
        _write_session(session_root, unit_samples, float(sampling_rate), headstage)
        session_roots.append(session_root)
    return session_roots


def _shipped_settings() -> dict:
    """
    Description
    -----------
    Loads the shipped ``spike_cross_correlations`` settings block, with fewer
    jitter draws and no catalog so that a test run is quick and self-contained.

    Parameters
    ----------

    Returns
    -------
    settings (dict)
        The settings block.
    """

    settings_file = pathlib.Path(scc.__file__).parent.parent / "_parameter_settings" / "analyses_settings.json"
    with settings_file.open() as settings_handle:
        settings = copy.deepcopy(json.load(settings_handle)["spike_cross_correlations"])
    settings["unit_selection"]["catalog_path"] = ""
    settings["unit_selection"]["require_somatic"] = False
    settings["monosynaptic"]["jitter"]["n_draws"] = 50
    settings["monosynaptic"]["n_stored_uncoupled_pairs"] = 1
    return settings


def test_shipped_settings_block_holds_every_key_the_runner_reads() -> None:
    """The shipped settings block must hold every key the day runner reads, with the agreed starting values."""

    settings = _shipped_settings()
    assert set(settings) == {"seed", "unit_selection", "probe_alignment", "correlogram", "monosynaptic"}
    assert settings["probe_alignment"] == {"camera_sync_bit_position": 6}
    assert set(settings["unit_selection"]) == {
        "cluster_groups", "min_spikes", "catalog_path", "require_somatic", "brain_areas", "max_sync_spike_2",
    }
    assert settings["correlogram"] == {"bin_width_s": 0.0004, "half_window_s": 0.02}
    assert set(settings["monosynaptic"]) == {
        "kernel_sd_s", "kernel_truncation_sd", "hollow_fraction", "synaptic_lag_range_s", "anticausal_span_s", "adjacent_bin_alpha", "causal_alpha",
        "synchrony_alpha", "zero_lag_excess_ratio", "fdr_q", "n_stored_uncoupled_pairs", "jitter",
    }
    assert settings["monosynaptic"]["synaptic_lag_range_s"] == [0.0008, 0.0028]
    assert settings["monosynaptic"]["kernel_sd_s"] == 0.01
    assert settings["monosynaptic"]["hollow_fraction"] == 0.6
    assert set(settings["monosynaptic"]["jitter"]) == {"window_s", "n_draws", "band_level"}
    assert settings["unit_selection"]["min_spikes"] == 100


def test_session_readers_find_camera_pulses_and_units(tmp_path: pathlib.Path) -> None:
    """Camera pulses must be read from the camera bit alone, and units listed by their curation label."""

    session_root = _synthetic_day(tmp_path)[0]
    pulses = scc.read_sync_pulse_samples(session_root, "imec0", 6)
    assert pulses.size == _session_samples() // 200
    assert np.all(np.diff(pulses) == 200)
    assert pulses[0] == 149

    assert scc.read_video_frame_count(session_root) == 29_000

    good_units = scc.list_session_units(session_root, ["good"])
    assert len(good_units) == 4
    assert all(unit_id.endswith("_good") for unit_id in good_units)
    assert scc.list_session_units(session_root, ["mua"]) == ["imec0_cl0006_ch095_mua"]
    assert len(scc.list_session_units(session_root, ["good", "mua"])) == 5


def _write_catalog(catalog_path: pathlib.Path, drop_column: str | None = None) -> None:
    """
    Description
    -----------
    Writes a small unit catalog for the synthetic day: the driver, follower
    and independent unit of the first animal (the independent unit not
    somatic and with a high synchrony value), plus one unit of another animal
    recorded on the same date in other sessions.

    Parameters
    ----------
    catalog_path (pathlib.Path)
        Where the catalog CSV is written.
    drop_column (str | None)
        A column to leave out of the catalog, or None to write all of them.

    Returns
    -------
    None
    """

    sessions = str(_session_names())
    catalog = pls.DataFrame({
        "rec_date": ["20250101"] * 4,
        "mouse_id": ["1", "1", "1", "2"],
        "rec_sessions": [sessions, sessions, sessions, "['20250101_180000']"],
        "unit_id": ["imec0_cl0001_ch001_good", "imec0_cl0002_ch002_good", "imec0_cl0003_ch040_good", "imec0_cl0001_ch001_good"],
        "somatic": ["True", "True", "False", "True"],
        "brain_area": ["PAG", "PAG", "SCdw", "CENT2"],
        "spiking_profile": ["RS", "FS", "RS", "RS"],
        "sync_spike_2": ["0.05", "0.04", "0.80", "0.02"],
        "loc_ap": ["0", "30", "0", "500"],
        "loc_ml": ["0", "40", "0", "500"],
        "loc_dv": ["0", "0", "100", "500"],
    })
    if drop_column is not None:
        catalog = catalog.drop(drop_column)
    catalog.write_csv(catalog_path)


def test_catalog_filters_drop_units_and_record_the_reason(tmp_path: pathlib.Path) -> None:
    """A catalog filter must raise on a missing catalog or column, and record why each unit was dropped."""

    with pytest.raises(FileNotFoundError, match="does not exist"):
        scc.load_catalog_rows(tmp_path / "absent.csv", _session_names(), ["somatic"])

    incomplete_catalog = tmp_path / "incomplete.csv"
    _write_catalog(incomplete_catalog, drop_column="sync_spike_2")
    with pytest.raises(ValueError, match="sync_spike_2"):
        scc.load_catalog_rows(incomplete_catalog, _session_names(), ["somatic", "sync_spike_2"])
    assert len(scc.load_catalog_rows(incomplete_catalog, _session_names(), ["somatic"])) == 3

    catalog_path = tmp_path / "unit_catalog.csv"
    _write_catalog(catalog_path)
    catalog_rows = scc.load_catalog_rows(catalog_path, _session_names(), ["somatic", "brain_area", "sync_spike_2"])
    assert sorted(catalog_rows) == ["imec0_cl0001_ch001_good", "imec0_cl0002_ch002_good", "imec0_cl0003_ch040_good"]
    assert catalog_rows["imec0_cl0001_ch001_good"]["brain_area"] == "PAG"

    candidates = [*sorted(catalog_rows), "imec0_cl0009_ch200_good"]
    kept, dropped = scc.select_units_by_catalog(candidates, catalog_rows, False, [], None)
    assert kept == sorted(catalog_rows)
    assert dropped["not_in_catalog"] == ["imec0_cl0009_ch200_good"]

    kept, dropped = scc.select_units_by_catalog(candidates, catalog_rows, True, [], None)
    assert kept == ["imec0_cl0001_ch001_good", "imec0_cl0002_ch002_good"]
    assert dropped["not_somatic"] == ["imec0_cl0003_ch040_good"]

    kept, dropped = scc.select_units_by_catalog(candidates, catalog_rows, False, ["SCdw"], None)
    assert kept == ["imec0_cl0003_ch040_good"]
    assert len(dropped["brain_area"]) == 2

    kept, dropped = scc.select_units_by_catalog(candidates, catalog_rows, False, [], 0.3)
    assert kept == ["imec0_cl0001_ch001_good", "imec0_cl0002_ch002_good"]
    assert dropped["sync_spike_2"] == ["imec0_cl0003_ch040_good"]


def test_day_runner_recovers_the_planted_connection_end_to_end(tmp_path: pathlib.Path) -> None:
    """The whole run must find the planted connection and nothing else, write its three files, and refuse sessions of two dates."""

    session_roots = _synthetic_day(tmp_path / "data")
    settings = _shipped_settings()
    messages = []
    summary = scc.compute_spike_cross_correlations(session_roots, tmp_path / "output", settings, message_output=messages.append)

    assert summary["recording_date"] == "20250101"
    assert summary["n_units_listed"] == 4
    assert summary["n_units_below_min_spikes"] == 1
    assert summary["n_units_analyzed"] == 3
    assert summary["n_pairs"] == 3
    assert summary["bin_width_samples"] == 12
    assert summary["probe_alignment"][_session_names()[0]]["worst_offset_samples"] == 0.0
    assert summary["excitation"]["n_coupled"] == 1
    assert summary["excitation"]["n_coupled_above_jitter"] == 1
    assert summary["inhibition"]["n_coupled"] == 0
    assert messages

    stem = tmp_path / "output" / "20250101_spike_cross_correlations"
    pair_table = pls.read_parquet(f"{stem}_pairs.parquet")
    assert pair_table.height == 6
    coupled = pair_table.filter(pls.col("excitation_coupled"))
    assert coupled["presynaptic_unit"].to_list() == ["imec0_cl0001_ch001_good"]
    assert coupled["postsynaptic_unit"].to_list() == ["imec0_cl0002_ch002_good"]
    assert round(coupled["excitation_lag_s"][0] / 0.0004) == 4
    assert coupled["excitation_above_jitter"][0] is True
    assert coupled["excitation_sessions_agreeing"][0] == 2
    assert coupled["sessions_with_spikes"][0] == 2
    assert 0.10 < coupled["strength"][0] < 0.16
    assert "presynaptic_brain_area" not in pair_table.columns

    stored = np.load(f"{stem}_correlograms.npz")
    assert stored["pooled_counts"].shape == (2, 251)
    assert stored["session_counts"].shape == (2, 2, 251)
    assert np.array_equal(stored["session_counts"].sum(axis=0), stored["pooled_counts"])
    assert stored["has_coupled_entry"].tolist() == [True, False]
    assert int(stored["tested_half_window_bins"]) == 50
    with pathlib.Path(f"{stem}_summary.json").open() as summary_handle:
        assert json.load(summary_handle)["n_pairs"] == 3

    catalog_path = tmp_path / "unit_catalog.csv"
    _write_catalog(catalog_path)
    annotated_settings = copy.deepcopy(settings)
    annotated_settings["unit_selection"]["catalog_path"] = str(catalog_path)
    annotated_settings["unit_selection"]["require_somatic"] = True
    annotated_summary = scc.compute_spike_cross_correlations(session_roots, tmp_path / "annotated", annotated_settings, message_output=messages.append)
    assert annotated_summary["n_units_analyzed"] == 2
    assert annotated_summary["units_dropped_by_catalog"]["not_somatic"] == ["imec0_cl0003_ch040_good"]
    annotated_table = pls.read_parquet(tmp_path / "annotated" / "20250101_spike_cross_correlations_pairs.parquet")
    assert annotated_table.height == 2
    assert set(annotated_table["presynaptic_brain_area"].to_list()) == {"PAG"}
    assert np.allclose(annotated_table["distance_um"].to_numpy(), 50.0)

    absent_settings = copy.deepcopy(settings)
    absent_settings["unit_selection"]["catalog_path"] = str(tmp_path / "absent.csv")
    absent_settings["unit_selection"]["max_sync_spike_2"] = 0.3
    with pytest.raises(FileNotFoundError, match="does not exist"):
        scc.compute_spike_cross_correlations(session_roots, tmp_path / "absent", absent_settings, message_output=messages.append)

    other_day = tmp_path / "data" / "20250102_100000"
    other_day.mkdir()
    with pytest.raises(ValueError, match="run each day on its own"):
        scc.compute_spike_cross_correlations([*session_roots, other_day], tmp_path / "mixed", settings, message_output=messages.append)


def test_command_line_entry_documents_options_and_requires_sessions() -> None:
    """The command must document its options and refuse to run without a session directory."""

    runner = CliRunner()
    help_result = runner.invoke(scc.compute_spike_cross_correlations_cli, ["--help"])
    assert help_result.exit_code == 0
    assert "--session-root" in help_result.output
    missing_result = runner.invoke(scc.compute_spike_cross_correlations_cli, ["--output-directory", "anywhere"])
    assert missing_result.exit_code != 0


def test_command_line_options_override_their_settings_keys(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Every option must land on its own settings key, nested ones included, without touching the others."""

    received = {}

    def record_call(session_roots: list[pathlib.Path], output_directory: pathlib.Path, settings: dict, message_output: object) -> dict:
        received["session_roots"] = session_roots
        received["output_directory"] = output_directory
        received["settings"] = settings
        received["message_output"] = message_output
        return {}

    monkeypatch.setattr(scc, "compute_spike_cross_correlations", record_call)
    session_root = tmp_path / "20250101_120000"
    session_root.mkdir()
    result = CliRunner().invoke(scc.compute_spike_cross_correlations_cli, [
        "--session-root", str(session_root), "--output-directory", str(tmp_path / "output"), "--catalog-path", "catalog.csv",
        "--min-spikes", "7", "--require-somatic", "--max-sync-spike-2", "0.3", "--fdr-q", "0.1", "--n-draws", "5",
    ])
    assert result.exit_code == 0, result.output

    shipped = _shipped_settings()
    settings = received["settings"]
    assert received["session_roots"] == [session_root]
    assert received["output_directory"] == tmp_path / "output"
    assert callable(received["message_output"])
    assert settings["unit_selection"]["catalog_path"] == "catalog.csv"
    assert settings["unit_selection"]["min_spikes"] == 7
    assert settings["unit_selection"]["require_somatic"] is True
    assert settings["unit_selection"]["max_sync_spike_2"] == pytest.approx(0.3)
    assert settings["monosynaptic"]["fdr_q"] == pytest.approx(0.1)
    assert settings["monosynaptic"]["jitter"]["n_draws"] == 5
    assert settings["unit_selection"]["cluster_groups"] == shipped["unit_selection"]["cluster_groups"]
    assert settings["correlogram"] == shipped["correlogram"]
    assert settings["probe_alignment"] == shipped["probe_alignment"]
