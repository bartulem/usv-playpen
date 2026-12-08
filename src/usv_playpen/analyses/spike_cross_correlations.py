"""
@author: bartulem
Spike-time cross-correlograms between pairs of simultaneously recorded units.

The correlogram of a pair is a histogram of the time differences between every
spike of one unit (the reference) and every spike of the other (the target)
that fall within a short window. It is built here directly from the sorted
spike times, never from densely binned spike trains, so its cost follows the
number of nearby spike pairs and not the length of the recording.

Lag convention, used everywhere in this module: ``lag = t(target) - t(reference)``.
A peak at a positive lag therefore means that the reference unit fires first.
Each unordered pair is counted once, with the lower-indexed unit as the
reference, and is read in both directions from that one histogram.

Bins live on the sample grid of the recording. Spike times are stored as
multiples of one sampling period, so the lag between two units of one probe is
a whole number of samples. A bin width that is not a whole number of samples
makes neighboring bins hold different numbers of possible lags (with bins of
0.4 ms rounded to the nearest bin, the central one holds 13 sample lags and
its neighbors 12, an 8 % excess at zero lag that has nothing to do with the
units). Bins are therefore defined as a whole number of samples and every bin
holds exactly that many lags.

Putative monosynaptic coupling is read from the correlogram the way English et
al. (2017, Neuron 96:505) read it. Slow co-modulation of the two units is
estimated by smoothing the correlogram with a partially hollow Gaussian, and a
connection shows as a count in the short-latency bins on one side of zero that
is (i) higher than that slow baseline and (ii) higher than the largest count
on the other side of zero, the second condition separating a directed
connection from drive the two units share. Both are Poisson tail probabilities
with a continuity correction. Three things are added to that procedure here:
the central bin is left out of the smoothing, because unit pairs that share
spikes on the same sample (one neuron detected as two units, or an electrical
transient sorted as units) would otherwise lift the baseline of every nearby
lag; the smallest probability across the short-latency bins is
Bonferroni-corrected for the number of those bins and the resulting values go
through the Benjamini-Hochberg procedure across all tested directed pairs; and
the same reading is made on the lower tail for inhibition, which the cited
study did not cover.

Clusters made of a periodic electrical signal picked up by the probe (the camera
synchronization pulse, the mains supply) line up sharply at short lags whatever
the true relation between them. They are not looked for here: they are to be
labeled as noise in the curated sort, which removes them from the exported
spike files this module reads.

``compute_spike_cross_correlations`` runs one recording day (all sessions sorted
together) and writes a table of directed pairs, the correlograms of the coupled
pairs and a summary; ``compute-spike-cross-correlations`` is its command-line
entry.
"""

from __future__ import annotations

import configparser
import json
import pathlib
from collections.abc import Callable

import click
import numpy as np
import polars as pls
from click.core import ParameterSource
from numba import njit, prange
from scipy.ndimage import convolve1d
from scipy.stats import false_discovery_control, poisson

from ..cli_utils import modify_settings_json_for_cli
from ..neural_modeling.neural_significance import benjamini_hochberg
from ..os_utils import atomic_output_path, configure_path, first_match_or_raise


def read_probe_sampling_rate(
    session_root: pathlib.Path,
    probe_id: str,
) -> float:
    """
    Description
    -----------
    Returns the calibrated sampling rate of one probe in one session. The
    session's SpikeGLX metadata file names the headstage the probe was recorded
    with (``imDatHs_sn``), and the packaged calibration file holds the measured
    sampling rate of every headstage. This is the same rate the spike times of
    the session were divided by when they were converted to seconds, so
    multiplying the stored seconds by it recovers the original sample indices.

    Parameters
    ----------
    session_root (pathlib.Path)
        The session directory (the one that holds ``ephys``).
    probe_id (str)
        The probe folder name, e.g. ``"imec0"``.

    Returns
    -------
    sampling_rate (float)
        The calibrated sampling rate of the probe's headstage, in Hz.
    """

    metadata_file = first_match_or_raise(
        root=pathlib.Path(session_root) / "ephys" / probe_id,
        pattern="*.ap.meta",
        recursive=False,
        label=f"SpikeGLX metadata file of {probe_id}",
    )

    headstage_serial_number = None
    with metadata_file.open() as metadata_handle:
        for metadata_line in metadata_handle:
            key, _, value = metadata_line.strip().partition("=")
            if key == "imDatHs_sn":
                headstage_serial_number = value
                break

    if headstage_serial_number is None:
        error_message = (
            f"read_probe_sampling_rate: {metadata_file} holds no 'imDatHs_sn' entry, so the headstage "
            f"the probe was recorded with (and with it the calibrated sampling rate) cannot be identified."
        )
        raise ValueError(error_message)

    calibration_config = configparser.ConfigParser()
    calibration_config.read(pathlib.Path(__file__).parent.parent / "_config" / "calibrated_sample_rates_imec.ini")
    if headstage_serial_number not in calibration_config["CalibratedHeadStages"]:
        error_message = (
            f"read_probe_sampling_rate: headstage {headstage_serial_number} (from {metadata_file}) has no "
            f"entry in calibrated_sample_rates_imec.ini; add its calibrated sampling rate there."
        )
        raise ValueError(error_message)

    return float(calibration_config["CalibratedHeadStages"][headstage_serial_number])


def load_unit_spike_seconds(
    session_root: pathlib.Path,
    unit_ids: list[str],
) -> dict[str, np.ndarray]:
    """
    Description
    -----------
    Loads the spike times of the requested units of one session. Each unit
    file is a ``(2, n_spikes)`` array whose first row holds the spike times in
    seconds from the start of tracking; only that row is returned. The probe a
    unit belongs to is the prefix of its identifier (``imec0_cl0001_ch018_good``
    is on ``imec0``).

    Parameters
    ----------
    session_root (pathlib.Path)
        The session directory (the one that holds ``ephys``).
    unit_ids (list[str])
        Unit identifiers, i.e. the stems of the files in ``cluster_data``.

    Returns
    -------
    spike_seconds (dict[str, np.ndarray])
        Unit identifier -> 1D array of spike times (s), in the order given.
    """

    spike_seconds = {}
    for unit_id in unit_ids:
        probe_id = unit_id.split("_")[0]
        unit_file = pathlib.Path(session_root) / "ephys" / probe_id / "cluster_data" / f"{unit_id}.npy"
        spike_seconds[unit_id] = np.load(unit_file)[0]
    return spike_seconds


def spike_seconds_to_samples(
    spike_seconds: np.ndarray,
    sampling_rate: float,
) -> np.ndarray:
    """
    Description
    -----------
    Converts spike times in seconds to sample indices on a grid of the given
    sampling rate, and returns them sorted. For a unit whose probe was recorded
    at that rate this recovers the original sample indices exactly; for a unit
    of a probe recorded at a slightly different calibrated rate it places each
    spike on the nearest sample of the common grid (an error of at most half a
    sample).

    Parameters
    ----------
    spike_seconds (np.ndarray)
        1D array of spike times (s).
    sampling_rate (float)
        The sampling rate of the grid (Hz).

    Returns
    -------
    spike_samples (np.ndarray)
        1D int64 array of sorted sample indices.
    """

    spike_samples = np.rint(np.asarray(spike_seconds, dtype=np.float64) * sampling_rate).astype(np.int64)
    spike_samples.sort()
    return spike_samples


def all_unit_pairs(n_units: int) -> np.ndarray:
    """
    Description
    -----------
    Lists every unordered pair of units once, with the lower index first. The
    first unit of each pair is the reference of its correlogram and the second
    is the target.

    Parameters
    ----------
    n_units (int)
        The number of units.

    Returns
    -------
    pair_indices (np.ndarray)
        ``(n_units * (n_units - 1) / 2, 2)`` int64 array of unit indices.
    """

    reference_indices, target_indices = np.triu_indices(n_units, k=1)
    return np.column_stack((reference_indices, target_indices)).astype(np.int64)


def correlogram_lag_axis(
    bin_width_samples: int,
    half_window_bins: int,
    sampling_rate: float,
) -> np.ndarray:
    """
    Description
    -----------
    Returns the lag at the center of every correlogram bin. Bin ``k`` (counted
    from the central bin, ``k = 0``) holds the lags from
    ``k * bin_width_samples - bin_width_samples // 2`` to
    ``k * bin_width_samples - bin_width_samples // 2 + bin_width_samples - 1``
    samples, both included. With an odd bin width the bins are centered on
    whole multiples of the bin width; with an even one (12 samples for 0.4 ms
    at 30 kHz) every center sits half a sample below such a multiple, because a
    bin of an even number of sample lags cannot be centered on a sample.

    Parameters
    ----------
    bin_width_samples (int)
        The bin width, in samples.
    half_window_bins (int)
        The number of bins on each side of the central bin.
    sampling_rate (float)
        The sampling rate of the sample grid (Hz).

    Returns
    -------
    lag_centers (np.ndarray)
        ``(2 * half_window_bins + 1,)`` array of bin-center lags (s).
    """

    bin_numbers = np.arange(-half_window_bins, half_window_bins + 1)
    first_lag_in_bin = bin_numbers * bin_width_samples - bin_width_samples // 2
    return (first_lag_in_bin + (bin_width_samples - 1) / 2.0) / sampling_rate


@njit(parallel=True, cache=True)
def count_pair_lags(
    spike_samples: np.ndarray,
    unit_bounds: np.ndarray,
    pair_indices: np.ndarray,
    bin_width_samples: int,
    half_window_bins: int,
) -> np.ndarray:
    """
    Description
    -----------
    Counts, for every requested pair of units, the spike pairs at each lag.
    For one pair it walks through the reference unit's spikes in order while a
    pointer into the target unit's spikes trails behind, so every reference
    spike only visits the target spikes that fall inside the window. Pairs are
    processed in parallel.

    Parameters
    ----------
    spike_samples (np.ndarray)
        1D int64 array holding the sorted spike sample indices of every unit,
        one unit after the other.
    unit_bounds (np.ndarray)
        ``(n_units + 1,)`` int64 array; the spikes of unit ``u`` are
        ``spike_samples[unit_bounds[u]:unit_bounds[u + 1]]``.
    pair_indices (np.ndarray)
        ``(n_pairs, 2)`` int64 array of (reference, target) unit indices.
    bin_width_samples (int)
        The bin width, in samples.
    half_window_bins (int)
        The number of bins on each side of the central bin.

    Returns
    -------
    lag_counts (np.ndarray)
        ``(n_pairs, 2 * half_window_bins + 1)`` int32 array of spike-pair
        counts; column ``half_window_bins`` is the central bin and
        ``lag = t(target) - t(reference)``.
    """

    n_pairs = pair_indices.shape[0]
    lag_counts = np.zeros((n_pairs, 2 * half_window_bins + 1), dtype=np.int32)
    lowest_lag = -half_window_bins * bin_width_samples - bin_width_samples // 2
    highest_lag = lowest_lag + (2 * half_window_bins + 1) * bin_width_samples - 1

    for pair_number in prange(n_pairs):
        reference_unit = pair_indices[pair_number, 0]
        target_unit = pair_indices[pair_number, 1]
        target_stop = unit_bounds[target_unit + 1]
        trailing_position = unit_bounds[target_unit]

        for reference_position in range(unit_bounds[reference_unit], unit_bounds[reference_unit + 1]):
            reference_sample = spike_samples[reference_position]

            while trailing_position < target_stop and spike_samples[trailing_position] - reference_sample < lowest_lag:
                trailing_position += 1

            target_position = trailing_position
            while target_position < target_stop:
                lag = spike_samples[target_position] - reference_sample
                if lag > highest_lag:
                    break
                lag_counts[pair_number, (lag - lowest_lag) // bin_width_samples] += 1
                target_position += 1

    return lag_counts


def compute_pair_correlograms(
    unit_spike_samples: list[np.ndarray],
    pair_indices: np.ndarray,
    bin_width_samples: int,
    half_window_bins: int,
) -> np.ndarray:
    """
    Description
    -----------
    Computes the correlograms of the requested unit pairs of one session.
    Lays the units' spike sample indices end to end, as the compiled counting
    routine needs them, and checks on the way that every unit's spikes are
    sorted (the counting routine silently miscounts unsorted spikes).

    Correlograms of the same pair from several sessions of one recording day
    are pooled by adding them: every session contributes its own spike pairs
    and none are shared.

    Parameters
    ----------
    unit_spike_samples (list[np.ndarray])
        One sorted 1D int64 array of spike sample indices per unit.
    pair_indices (np.ndarray)
        ``(n_pairs, 2)`` array of (reference, target) indices into
        ``unit_spike_samples``.
    bin_width_samples (int)
        The bin width, in samples; at least 1.
    half_window_bins (int)
        The number of bins on each side of the central bin; at least 0.

    Returns
    -------
    lag_counts (np.ndarray)
        ``(n_pairs, 2 * half_window_bins + 1)`` int32 array of spike-pair
        counts, with ``lag = t(target) - t(reference)``.
    """

    if bin_width_samples < 1:
        error_message = f"compute_pair_correlograms: bin_width_samples is {bin_width_samples}; a bin holds at least one sample."
        raise ValueError(error_message)
    if half_window_bins < 0:
        error_message = f"compute_pair_correlograms: half_window_bins is {half_window_bins}; it cannot be negative."
        raise ValueError(error_message)

    for unit_number, one_unit_samples in enumerate(unit_spike_samples):
        if one_unit_samples.size > 1 and np.any(np.diff(one_unit_samples) < 0):
            error_message = (
                f"compute_pair_correlograms: the spikes of unit {unit_number} are not sorted in time; "
                f"sort them first (spike_seconds_to_samples does)."
            )
            raise ValueError(error_message)

    pair_indices = np.ascontiguousarray(pair_indices, dtype=np.int64).reshape(-1, 2)
    n_units = len(unit_spike_samples)
    if pair_indices.size and (pair_indices.min() < 0 or pair_indices.max() >= n_units):
        error_message = f"compute_pair_correlograms: pair_indices refers to units outside 0..{n_units - 1}."
        raise ValueError(error_message)

    unit_bounds = np.zeros(n_units + 1, dtype=np.int64)
    unit_bounds[1:] = np.cumsum([one_unit_samples.size for one_unit_samples in unit_spike_samples])
    if n_units:
        spike_samples = np.concatenate([np.asarray(one_unit_samples, dtype=np.int64) for one_unit_samples in unit_spike_samples])
    else:
        spike_samples = np.zeros(0, dtype=np.int64)

    return count_pair_lags(spike_samples, unit_bounds, pair_indices, int(bin_width_samples), int(half_window_bins))


def lag_bin_columns(
    bin_width_s: float,
    half_window_bins: int,
    lowest_lag_s: float,
    highest_lag_s: float,
) -> np.ndarray:
    """
    Description
    -----------
    Returns the correlogram columns whose bins fall in a lag range, both ends
    included. A bin is placed by its nominal lag, its bin number times the bin
    width (bin 2 of 0.4 ms bins is "0.8 ms"), so that a range such as 0.8 to
    2.8 ms picks the same six bins on either side of zero.

    Parameters
    ----------
    bin_width_s (float)
        The bin width (s).
    half_window_bins (int)
        The number of bins on each side of the central bin.
    lowest_lag_s (float)
        Lower end of the lag range (s); negative for lags before zero.
    highest_lag_s (float)
        Upper end of the lag range (s).

    Returns
    -------
    columns (np.ndarray)
        1D int64 array of column indices into a correlogram row.
    """

    tolerance = 1e-6
    lowest_bin = int(np.ceil(lowest_lag_s / bin_width_s - tolerance))
    highest_bin = int(np.floor(highest_lag_s / bin_width_s + tolerance))
    lowest_bin = max(lowest_bin, -half_window_bins)
    highest_bin = min(highest_bin, half_window_bins)
    return np.arange(lowest_bin, highest_bin + 1, dtype=np.int64) + half_window_bins


def baseline_padding_bins(kernel_sd_bins: float, kernel_truncation_sd: float) -> int:
    """
    Description
    -----------
    Returns how many bins the smoothing kernel reaches on each side of its
    center (``kernel_truncation_sd`` standard deviations). A correlogram computed this many bins
    wider than the window that is tested has, inside that window, a baseline
    that comes from counted lags only and never from the reflected edge.

    Parameters
    ----------
    kernel_sd_bins (float)
        Standard deviation of the smoothing kernel, in bins.
    kernel_truncation_sd (float)
        Number of standard deviations at which the kernel is cut off.

    Returns
    -------
    padding_bins (int)
        The kernel half-length, in bins.
    """

    return int(np.ceil(kernel_truncation_sd * kernel_sd_bins))


def hollow_gaussian_baseline(
    lag_counts: np.ndarray,
    kernel_sd_bins: float,
    kernel_truncation_sd: float,
    hollow_fraction: float,
    excluded_columns: np.ndarray,
) -> np.ndarray:
    """
    Description
    -----------
    Estimates the slowly varying part of each correlogram by smoothing it with
    a partially hollow Gaussian: a Gaussian whose central weight is reduced by
    ``hollow_fraction``, so that the count of a bin contributes less to its own
    baseline than a plain Gaussian would let it. The kernel is cut at
    ``kernel_truncation_sd`` standard deviations and the correlogram is
    reflected at its two ends.

    The bins in ``excluded_columns`` contribute to no bin's baseline (their
    weight is zero and the remaining weights are rescaled to sum to one); their
    own baseline is the weighted average of their neighbors.

    Parameters
    ----------
    lag_counts (np.ndarray)
        ``(n_pairs, n_bins)`` array of spike-pair counts.
    kernel_sd_bins (float)
        Standard deviation of the Gaussian, in bins.
    kernel_truncation_sd (float)
        Number of standard deviations at which the Gaussian is cut off.
    hollow_fraction (float)
        The fraction by which the central weight of the kernel is reduced;
        0 gives a plain Gaussian, 1 leaves a bin out of its own baseline.
    excluded_columns (np.ndarray)
        Columns left out of every baseline; may be empty.

    Returns
    -------
    baseline (np.ndarray)
        ``(n_pairs, n_bins)`` float64 array of expected counts.
    """

    half_length = baseline_padding_bins(kernel_sd_bins, kernel_truncation_sd)
    kernel_offsets = np.arange(-half_length, half_length + 1)
    kernel = np.exp(-0.5 * (kernel_offsets / kernel_sd_bins) ** 2)
    kernel[half_length] *= 1.0 - hollow_fraction

    included = np.ones(lag_counts.shape[-1], dtype=np.float64)
    included[np.asarray(excluded_columns, dtype=np.int64)] = 0.0

    weighted_counts = convolve1d(lag_counts * included, kernel, axis=-1, mode="reflect")
    weight_totals = convolve1d(included, kernel, mode="reflect")
    return weighted_counts / weight_totals


def poisson_tail_probabilities(
    observed_counts: np.ndarray,
    expected_counts: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Description
    -----------
    Returns, for every bin, the probability of a count at least as high as the
    observed one and the probability of a count at least as low, under a
    Poisson distribution with the expected count as its mean. Both carry the
    continuity correction of English et al. (2017): half of the probability of
    the observed count itself is taken off, so the two values of a bin sum to
    one.

    Parameters
    ----------
    observed_counts (np.ndarray)
        Observed spike-pair counts.
    expected_counts (np.ndarray)
        Expected counts, same shape (or broadcastable).

    Returns
    -------
    upper_tail (np.ndarray)
        P(count >= observed) - 0.5 * P(count = observed).
    lower_tail (np.ndarray)
        P(count <= observed) - 0.5 * P(count = observed).
    """

    expected_counts = np.maximum(np.asarray(expected_counts, dtype=np.float64), 1e-12)
    half_point_mass = 0.5 * poisson.pmf(observed_counts, expected_counts)
    upper_tail = poisson.sf(observed_counts - 1, expected_counts) - half_point_mass
    lower_tail = poisson.cdf(observed_counts, expected_counts) - half_point_mass
    return np.clip(upper_tail, 0.0, 1.0), np.clip(lower_tail, 0.0, 1.0)


def evaluate_monosynaptic_coupling(
    lag_counts: np.ndarray,
    pair_indices: np.ndarray,
    unit_spike_counts: np.ndarray,
    half_window_bins: int,
    bin_width_s: float,
    kernel_sd_s: float,
    kernel_truncation_sd: float,
    hollow_fraction: float,
    synaptic_lag_range_s: list[float],
    anticausal_span_s: float,
    adjacent_bin_alpha: float,
    causal_alpha: float,
    synchrony_alpha: float,
    zero_lag_excess_ratio: float,
    fdr_q: float,
) -> dict[str, np.ndarray]:
    """
    Description
    -----------
    Tests every directed pair of units for a short-latency excess (putative
    excitation) and a short-latency deficit (putative inhibition) of the
    target's spikes after the reference's spikes.

    Each unordered pair gives two directed entries: the first unit as the
    presynaptic one (read at the positive lags of its correlogram) and the
    second unit as the presynaptic one (read at the negative lags, i.e. on the
    reversed correlogram). The output arrays hold the first-unit-presynaptic
    entries of all pairs first, then the second-unit-presynaptic entries.

    For one directed entry:

    1. The baseline is the hollow-Gaussian smoothing of the correlogram with
       the central bin left out.
    2. In the short-latency bins on the causal side, the bin with the smallest
       upper-tail probability against the baseline is the peak. Its
       probability times the number of those bins (Bonferroni) is the entry's
       excitation p-value.
    3. The peak must come with a neighboring bin whose own upper-tail
       probability is below ``adjacent_bin_alpha`` (and be below it itself).
    4. The peak count must be higher than the largest count on the other side
       of zero (lags from ``-anticausal_span_s`` to zero, the central bin
       included): its upper-tail probability under a Poisson with that largest
       count as the mean must be below ``causal_alpha``.
    5. Steps 2 to 4 are repeated on the lower tail for inhibition, with the
       smallest count on the other side of zero in step 4. An entry whose
       baseline is so low that not even an empty bin could reach ``fdr_q``
       after the Bonferroni step cannot show inhibition; its inhibition
       p-value is NaN ("untestable") and it stays out of the
       Benjamini-Hochberg family.
    6. All excitation and inhibition p-values go through one
       Benjamini-Hochberg procedure at ``fdr_q``. An entry is coupled when it
       is rejected there and passes steps 3 and 4.
    7. Strength is the count in the short-latency bins above the baseline,
       per presynaptic spike (the spike transmission probability of English
       et al. when positive).

    Separately, per unordered pair: synchrony (two consecutive bins among
    those closer to zero than the short-latency range, each with an
    upper-tail probability below ``synchrony_alpha``), and a flag for a
    central bin that holds at least ``zero_lag_excess_ratio`` times its
    baseline with an upper-tail probability below ``synchrony_alpha``.

    Parameters
    ----------
    lag_counts (np.ndarray)
        ``(n_pairs, 2 * half_window_bins + 1)`` array of pooled spike-pair
        counts with ``lag = t(second unit) - t(first unit)``.
    pair_indices (np.ndarray)
        ``(n_pairs, 2)`` array of (first, second) unit indices.
    unit_spike_counts (np.ndarray)
        Pooled number of spikes of every unit.
    half_window_bins (int)
        The number of bins on each side of the central bin.
    bin_width_s (float)
        The bin width (s).
    kernel_sd_s (float)
        Standard deviation of the smoothing Gaussian (s).
    kernel_truncation_sd (float)
        Number of standard deviations at which the smoothing Gaussian is cut
        off.
    hollow_fraction (float)
        The fraction by which the central kernel weight is reduced.
    synaptic_lag_range_s (list[float])
        Lower and upper end of the short-latency lag range (s), as positive
        lags.
    anticausal_span_s (float)
        How far before zero the anticausal side reaches (s).
    adjacent_bin_alpha (float)
        Per-bin probability the peak (or trough) and one of its neighbors
        must both be below.
    causal_alpha (float)
        Probability the comparison with the anticausal side must be below.
    synchrony_alpha (float)
        Per-bin probability two consecutive near-zero bins must be below.
    zero_lag_excess_ratio (float)
        Central-bin count over its baseline at or above which a pair is
        flagged.
    fdr_q (float)
        The false-discovery rate of the Benjamini-Hochberg procedure.

    Returns
    -------
    results (dict[str, np.ndarray])
        Per directed entry (length ``2 * n_pairs``): ``presynaptic_unit``,
        ``postsynaptic_unit``, ``pair_number``, and for each of
        ``excitation`` / ``inhibition`` the keys ``<sign>_lag_s``,
        ``<sign>_count``, ``<sign>_baseline``, ``<sign>_p``, ``<sign>_q``,
        ``<sign>_adjacent``, ``<sign>_causal_p``, ``<sign>_coupled``; and
        ``synaptic_excess``, ``strength``. Per unordered pair (length
        ``n_pairs``): ``synchronous``, ``zero_lag_count``,
        ``zero_lag_baseline``, ``zero_lag_excess``.
    """

    lag_counts = np.asarray(lag_counts)
    pair_indices = np.asarray(pair_indices, dtype=np.int64).reshape(-1, 2)
    n_pairs = lag_counts.shape[0]
    central_column = half_window_bins

    baseline = hollow_gaussian_baseline(
        lag_counts=lag_counts.astype(np.float64),
        kernel_sd_bins=kernel_sd_s / bin_width_s,
        kernel_truncation_sd=kernel_truncation_sd,
        hollow_fraction=hollow_fraction,
        excluded_columns=np.array([central_column]),
    )

    synaptic_columns = lag_bin_columns(bin_width_s, half_window_bins, synaptic_lag_range_s[0], synaptic_lag_range_s[1])
    anticausal_columns = lag_bin_columns(bin_width_s, half_window_bins, -anticausal_span_s, 0.0)
    n_synaptic_bins = synaptic_columns.size
    if n_synaptic_bins == 0 or synaptic_columns[0] <= central_column or synaptic_columns[-1] >= 2 * half_window_bins:
        error_message = (
            f"evaluate_monosynaptic_coupling: the short-latency range {synaptic_lag_range_s} s must lie at positive lags "
            f"and leave one bin free on its far side within the +-{half_window_bins}-bin window of {bin_width_s} s bins."
        )
        raise ValueError(error_message)
    extended_columns = np.arange(synaptic_columns[0] - 1, synaptic_columns[-1] + 2)

    directed_counts = np.concatenate((lag_counts, lag_counts[:, ::-1]), axis=0)
    directed_baseline = np.concatenate((baseline, baseline[:, ::-1]), axis=0)
    presynaptic_unit = np.concatenate((pair_indices[:, 0], pair_indices[:, 1]))
    postsynaptic_unit = np.concatenate((pair_indices[:, 1], pair_indices[:, 0]))
    entry_rows = np.arange(2 * n_pairs)

    extended_counts = directed_counts[:, extended_columns]
    extended_baseline = directed_baseline[:, extended_columns]
    upper_tail, lower_tail = poisson_tail_probabilities(extended_counts, extended_baseline)
    anticausal_counts = directed_counts[:, anticausal_columns]
    lag_of_column = (extended_columns - central_column) * bin_width_s

    results = {
        "presynaptic_unit": presynaptic_unit,
        "postsynaptic_unit": postsynaptic_unit,
        "pair_number": np.concatenate((np.arange(n_pairs), np.arange(n_pairs))),
    }

    synaptic_excess = (extended_counts[:, 1:-1] - extended_baseline[:, 1:-1]).sum(axis=1)
    results["synaptic_excess"] = synaptic_excess
    results["strength"] = synaptic_excess / np.maximum(unit_spike_counts[presynaptic_unit], 1)

    lowest_attainable_inhibition_p = n_synaptic_bins * 0.5 * np.exp(-extended_baseline[:, 1:-1].max(axis=1))
    sign_tails = {"excitation": upper_tail, "inhibition": lower_tail}
    for sign_name, tail in sign_tails.items():
        extreme_position = 1 + np.argmin(tail[:, 1:-1], axis=1)
        extreme_p = tail[entry_rows, extreme_position]
        neighbor_p = np.minimum(tail[entry_rows, extreme_position - 1], tail[entry_rows, extreme_position + 1])
        extreme_count = extended_counts[entry_rows, extreme_position]

        if sign_name == "excitation":
            causal_p = poisson_tail_probabilities(extreme_count, anticausal_counts.max(axis=1))[0]
            entry_p = np.minimum(1.0, n_synaptic_bins * extreme_p)
        else:
            causal_p = poisson_tail_probabilities(extreme_count, anticausal_counts.min(axis=1))[1]
            entry_p = np.minimum(1.0, n_synaptic_bins * extreme_p)
            entry_p[lowest_attainable_inhibition_p > fdr_q] = np.nan

        results[f"{sign_name}_lag_s"] = lag_of_column[extreme_position]
        results[f"{sign_name}_count"] = extreme_count
        results[f"{sign_name}_baseline"] = extended_baseline[entry_rows, extreme_position]
        results[f"{sign_name}_p"] = entry_p
        results[f"{sign_name}_adjacent"] = (extreme_p < adjacent_bin_alpha) & (neighbor_p < adjacent_bin_alpha)
        results[f"{sign_name}_causal_p"] = causal_p

    family_p = np.concatenate((results["excitation_p"], results["inhibition_p"]))
    rejected, _, _ = benjamini_hochberg(family_p, fdr_q)
    family_q = np.full(family_p.size, np.nan)
    testable = np.isfinite(family_p)
    if testable.any():
        family_q[testable] = false_discovery_control(family_p[testable], method="bh")
    for sign_number, sign_name in enumerate(sign_tails):
        sign_slice = slice(sign_number * 2 * n_pairs, (sign_number + 1) * 2 * n_pairs)
        results[f"{sign_name}_q"] = family_q[sign_slice]
        results[f"{sign_name}_coupled"] = (
            rejected[sign_slice] & results[f"{sign_name}_adjacent"] & (results[f"{sign_name}_causal_p"] < causal_alpha)
        )

    near_zero_columns = np.arange(2 * central_column - synaptic_columns[0] + 1, synaptic_columns[0])
    near_zero_upper_tail = poisson_tail_probabilities(lag_counts[:, near_zero_columns], baseline[:, near_zero_columns])[0]
    below_alpha = near_zero_upper_tail < synchrony_alpha
    results["synchronous"] = (below_alpha[:, 1:] & below_alpha[:, :-1]).any(axis=1)

    zero_lag_count = lag_counts[:, central_column]
    zero_lag_baseline = baseline[:, central_column]
    zero_lag_upper_tail = near_zero_upper_tail[:, central_column - near_zero_columns[0]]
    results["zero_lag_count"] = zero_lag_count
    results["zero_lag_baseline"] = zero_lag_baseline
    results["zero_lag_excess"] = (zero_lag_count >= zero_lag_excess_ratio * zero_lag_baseline) & (zero_lag_upper_tail < synchrony_alpha)

    return results


def read_sync_pulse_samples(
    session_root: pathlib.Path,
    probe_id: str,
    camera_sync_bit_position: int,
) -> np.ndarray:
    """
    Description
    -----------
    Returns the sample index of every camera pulse a probe recorded in one
    session: the rises of the camera signal in the probe's stored
    synchronization channel (``<session>_<probe>_sync_ch_data.npy``), in
    samples from the start of that session's recording. The stored channel is
    the SpikeGLX status word; the camera signal is one bit of it and the other
    bits are hardware error flags that can stay high or flicker, so only the
    camera bit is read.

    Parameters
    ----------
    session_root (pathlib.Path)
        The session directory (the one that holds ``ephys``).
    probe_id (str)
        The probe folder name, e.g. ``"imec0"``.
    camera_sync_bit_position (int)
        Position of the camera signal's bit in the stored status word (bit 0
        is the least significant).

    Returns
    -------
    pulse_samples (np.ndarray)
        1D int64 array of the last sample before each rise.
    """

    sync_file = first_match_or_raise(
        root=pathlib.Path(session_root) / "ephys" / probe_id,
        pattern="*_sync_ch_data.npy",
        recursive=False,
        label=f"synchronization channel file of {probe_id}",
    )
    camera_signal = (np.asarray(np.load(sync_file, mmap_mode="r")) >> int(camera_sync_bit_position)) & 1
    return np.flatnonzero(camera_signal[1:] > camera_signal[:-1]).astype(np.int64)


def read_video_frame_count(session_root: pathlib.Path) -> int:
    """
    Description
    -----------
    Returns the number of video frames of one session: the
    ``total_frame_number_least`` entry of its
    ``*_camera_frame_count_dict.json``, the frame count the pipeline's
    synchronization of the probes to the video uses.

    Parameters
    ----------
    session_root (pathlib.Path)
        The session directory (the one that holds ``video``).

    Returns
    -------
    n_video_frames (int)
        Number of video frames of the session.
    """

    frame_count_file = first_match_or_raise(
        root=pathlib.Path(session_root),
        pattern="*_camera_frame_count_dict.json",
        recursive=True,
        label="camera frame count JSON",
    )
    with pathlib.Path(frame_count_file).open() as frame_count_input_file:
        return int(json.load(frame_count_input_file)["total_frame_number_least"])


def video_period_pulses(pulse_samples: np.ndarray, n_video_frames: int) -> np.ndarray:
    """
    Description
    -----------
    Returns the camera pulses of the video period of one probe, found the way
    the pipeline's synchronization of the probes to the video finds it: the
    video starts at the pulse that ends the longest pause between two
    consecutive pulses, and it ends ``n_video_frames`` pulses later. The
    camera trigger also runs before the video starts and keeps running after
    it ends; those pulses fall outside the stretch the stored spikes come from
    and are left out, so a recording that stops a few samples earlier on one
    probe than on another, and so misses a late pulse, does not matter.

    Parameters
    ----------
    pulse_samples (np.ndarray)
        Sample index of every camera pulse on the probe.
    n_video_frames (int)
        Number of video frames of the session.

    Returns
    -------
    video_pulse_samples (np.ndarray)
        The ``n_video_frames + 1`` pulses from the start to the end of the
        video, or an empty array when the probe recorded fewer pulses than
        that after the start of the video.
    """

    if pulse_samples.size < 2:
        return np.zeros(0, dtype=np.int64)
    video_start_pulse = int(np.argmax(np.diff(pulse_samples))) + 1
    if video_start_pulse + n_video_frames >= pulse_samples.size:
        return np.zeros(0, dtype=np.int64)
    return pulse_samples[video_start_pulse:video_start_pulse + n_video_frames + 1]


def measure_probe_alignment(
    pulse_samples_by_probe: dict[str, np.ndarray],
    n_video_frames: int,
) -> dict[str, float]:
    """
    Description
    -----------
    Measures how far apart the probes of one session place the same camera
    pulses. Every probe records the same pulse train, so the difference between
    the sample indices one probe and another give to each pulse is the
    misalignment of their time axes, pulse by pulse. The comparison covers the
    pulses of the video period (:func:`video_period_pulses`), the stretch the
    stored spikes come from.

    Parameters
    ----------
    pulse_samples_by_probe (dict[str, np.ndarray])
        Probe identifier -> sample index of every camera pulse on that probe.
    n_video_frames (int)
        Number of video frames of the session.

    Returns
    -------
    alignment (dict[str, float])
        ``n_probes``, ``n_pulses`` (pulses of the video period on the first
        probe), ``worst_offset_samples`` (largest absolute difference between
        the first probe and any other probe, over the pulses of the video
        period) and ``offset_drift_samples`` (largest change of that
        difference between the first and the last of those pulses). The two
        offsets are 0 for a single probe and NaN when a probe did not record
        the whole video period, in which case its pulses cannot be paired.
    """

    probe_ids = sorted(pulse_samples_by_probe)
    first_probe_pulses = video_period_pulses(pulse_samples_by_probe[probe_ids[0]], n_video_frames)
    worst_offset, offset_drift = 0.0, 0.0
    for probe_id in probe_ids[1:]:
        other_probe_pulses = video_period_pulses(pulse_samples_by_probe[probe_id], n_video_frames)
        if other_probe_pulses.size != first_probe_pulses.size or first_probe_pulses.size == 0:
            worst_offset, offset_drift = np.nan, np.nan
            break
        offsets = other_probe_pulses - first_probe_pulses
        worst_offset = max(worst_offset, float(np.abs(offsets).max()))
        offset_drift = max(offset_drift, float(abs(offsets[-1] - offsets[0])))

    return {
        "n_probes": len(probe_ids),
        "n_pulses": int(first_probe_pulses.size),
        "worst_offset_samples": worst_offset,
        "offset_drift_samples": offset_drift,
    }


def list_session_units(
    session_root: pathlib.Path,
    cluster_groups: list[str],
) -> list[str]:
    """
    Description
    -----------
    Lists the units of one session whose curation label is among the requested
    ones. The label is the last part of a unit file's name
    (``imec0_cl0001_ch018_good`` is a ``good`` unit), so no catalog is needed.

    Parameters
    ----------
    session_root (pathlib.Path)
        The session directory (the one that holds ``ephys``).
    cluster_groups (list[str])
        Curation labels to keep, e.g. ``["good"]``.

    Returns
    -------
    unit_ids (list[str])
        Sorted unit identifiers across all probes of the session.
    """

    unit_ids = [
        unit_file.stem
        for unit_file in (pathlib.Path(session_root) / "ephys").glob("*/cluster_data/*.npy")
        if unit_file.stem.rsplit("_", 1)[-1] in cluster_groups
    ]
    return sorted(unit_ids)


def load_catalog_rows(
    catalog_path: pathlib.Path,
    session_names: list[str],
    required_columns: list[str],
) -> dict[str, dict]:
    """
    Description
    -----------
    Reads the unit catalog rows of one recording day, after checking that the
    catalog file exists and holds every column that is asked of it. The rows
    of the day are those whose ``rec_date`` is the date of the sessions and
    whose ``rec_sessions`` names at least one of them, which keeps two animals
    recorded on the same date apart.

    Parameters
    ----------
    catalog_path (pathlib.Path)
        Path to the unit catalog CSV.
    session_names (list[str])
        Names of the day's session directories (``YYYYMMDD_HHMMSS``).
    required_columns (list[str])
        Catalog columns the caller is going to read, beyond the key columns.

    Returns
    -------
    catalog_rows (dict[str, dict])
        Unit identifier -> catalog row (every value a string or None).
    """

    catalog_path = pathlib.Path(configure_path(str(catalog_path)))
    if not catalog_path.is_file():
        error_message = (
            f"load_catalog_rows: the unit catalog {catalog_path} does not exist. Unit filters that read the catalog "
            f"(somatic, brain area, synchrony ceiling) need it; point 'catalog_path' at the catalog or switch those filters off."
        )
        raise FileNotFoundError(error_message)

    catalog = pls.read_csv(catalog_path, infer_schema_length=0)
    key_columns = ["rec_date", "rec_sessions", "unit_id"]
    missing_columns = [column for column in [*key_columns, *required_columns] if column not in catalog.columns]
    if missing_columns:
        error_message = (
            f"load_catalog_rows: the unit catalog {catalog_path} has no column(s) {missing_columns}; "
            f"switch off the unit filters that need them or use a catalog that holds them."
        )
        raise ValueError(error_message)

    recording_date = session_names[0].split("_")[0]
    catalog_rows = {}
    for catalog_row in catalog.filter(pls.col("rec_date") == recording_date).iter_rows(named=True):
        if any(session_name in str(catalog_row["rec_sessions"]) for session_name in session_names):
            catalog_rows[catalog_row["unit_id"]] = catalog_row
    return catalog_rows


def select_units_by_catalog(
    unit_ids: list[str],
    catalog_rows: dict[str, dict],
    require_somatic: bool,
    brain_areas: list[str],
    max_sync_spike_2: float | None,
) -> tuple[list[str], dict[str, list[str]]]:
    """
    Description
    -----------
    Applies the catalog-based unit filters and records why each dropped unit
    was dropped. A unit without a catalog row cannot be judged and is dropped.

    Parameters
    ----------
    unit_ids (list[str])
        Candidate unit identifiers.
    catalog_rows (dict[str, dict])
        Output of :func:`load_catalog_rows`.
    require_somatic (bool)
        If True, keep only units the catalog marks as somatic.
    brain_areas (list[str])
        Brain areas to keep; an empty list keeps every area.
    max_sync_spike_2 (float | None)
        If given, drop units whose catalog ``sync_spike_2`` (the share of
        their spikes that coincide with a spike of another unit) is at or above
        this value, or missing.

    Returns
    -------
    kept_units (list[str])
        The units that pass every active filter, in the order given.
    dropped_units (dict[str, list[str]])
        Reason -> units dropped for that reason (the first failing filter).
    """

    kept_units = []
    dropped_units = {"not_in_catalog": [], "not_somatic": [], "brain_area": [], "sync_spike_2": []}
    for unit_id in unit_ids:
        if unit_id not in catalog_rows:
            dropped_units["not_in_catalog"].append(unit_id)
            continue
        catalog_row = catalog_rows[unit_id]
        if require_somatic and str(catalog_row["somatic"]).strip().lower() != "true":
            dropped_units["not_somatic"].append(unit_id)
            continue
        if brain_areas and catalog_row["brain_area"] not in brain_areas:
            dropped_units["brain_area"].append(unit_id)
            continue
        if max_sync_spike_2 is not None:
            sync_value = catalog_row["sync_spike_2"]
            if sync_value in (None, "") or not float(sync_value) < max_sync_spike_2:
                dropped_units["sync_spike_2"].append(unit_id)
                continue
        kept_units.append(unit_id)
    return kept_units, dropped_units


def interval_jitter_band(
    presynaptic_samples: list[np.ndarray],
    postsynaptic_samples: list[np.ndarray],
    bin_width_samples: int,
    synaptic_bin_numbers: np.ndarray,
    jitter_window_samples: int,
    n_draws: int,
    band_level: float,
    rng: np.random.Generator,
) -> dict[str, float]:
    """
    Description
    -----------
    Builds, for one directed pair, the range the short-latency counts take
    when all timing finer than ``jitter_window_samples`` is removed from the
    presynaptic spike train (interval jitter). Time is cut into consecutive
    windows of that width; in each draw every presynaptic spike is moved to a
    random sample of the window it lies in, which keeps the number of spikes
    in every window, and with it every rate change slower than the window,
    exactly as observed. The correlogram is recomputed for each draw (per
    session, then added across sessions).

    Across the draws, the largest and the smallest count among the
    short-latency bins give two distributions. Their ``band_level`` and
    ``1 - band_level`` quantiles are thresholds that hold for all
    short-latency bins at once: an observed count above the upper one (or
    below the lower one) in any of those bins is not explained by structure
    slower than the jitter window. The observed largest and smallest counts
    are returned with them, computed with the presynaptic unit as the
    reference exactly as the draws are.

    Parameters
    ----------
    presynaptic_samples (list[np.ndarray])
        One sorted int64 array of spike sample indices per session.
    postsynaptic_samples (list[np.ndarray])
        The same for the postsynaptic unit, sessions in the same order.
    bin_width_samples (int)
        The bin width, in samples.
    synaptic_bin_numbers (np.ndarray)
        The short-latency bins as positive bin numbers (2 to 7 for 0.8 to
        2.8 ms at 0.4 ms bins).
    jitter_window_samples (int)
        Width of the jitter windows, in samples.
    n_draws (int)
        Number of jittered spike trains.
    band_level (float)
        Quantile of the simultaneous band, e.g. 0.99.
    rng (np.random.Generator)
        Random generator.

    Returns
    -------
    band (dict[str, float])
        ``upper_threshold`` (the ``band_level`` quantile of the per-draw
        largest short-latency count), ``lower_threshold`` (the
        ``1 - band_level`` quantile of the per-draw smallest one),
        ``observed_largest`` and ``observed_smallest``.
    """

    half_window_bins = int(np.max(synaptic_bin_numbers))
    synaptic_columns = np.asarray(synaptic_bin_numbers, dtype=np.int64) + half_window_bins
    draw_counts = np.zeros((n_draws, synaptic_columns.size), dtype=np.int64)
    observed_counts = np.zeros(synaptic_columns.size, dtype=np.int64)

    for one_session_presynaptic, one_session_postsynaptic in zip(presynaptic_samples, postsynaptic_samples, strict=True):
        if one_session_presynaptic.size == 0 or one_session_postsynaptic.size == 0:
            continue
        observed_counts += compute_pair_correlograms(
            [one_session_presynaptic, one_session_postsynaptic], np.array([[0, 1]]), bin_width_samples, half_window_bins
        )[0, synaptic_columns]
        window_starts = (one_session_presynaptic // jitter_window_samples) * jitter_window_samples
        draws_per_batch = max(1, min(n_draws, 20_000_000 // one_session_presynaptic.size))
        for batch_start in range(0, n_draws, draws_per_batch):
            batch_size = min(draws_per_batch, n_draws - batch_start)
            jittered = window_starts + rng.integers(0, jitter_window_samples, size=(batch_size, one_session_presynaptic.size))
            jittered.sort(axis=1)
            batch_units = [one_session_postsynaptic, *jittered]
            batch_pairs = np.column_stack((np.arange(1, batch_size + 1), np.zeros(batch_size, dtype=np.int64)))
            batch_counts = compute_pair_correlograms(batch_units, batch_pairs, bin_width_samples, half_window_bins)
            draw_counts[batch_start:batch_start + batch_size] += batch_counts[:, synaptic_columns]

    return {
        "upper_threshold": float(np.quantile(draw_counts.max(axis=1), band_level)),
        "lower_threshold": float(np.quantile(draw_counts.min(axis=1), 1.0 - band_level)),
        "observed_largest": float(observed_counts.max()),
        "observed_smallest": float(observed_counts.min()),
    }


def compute_spike_cross_correlations(
    session_roots: list[pathlib.Path],
    output_directory: pathlib.Path,
    settings: dict,
    message_output: Callable = print,
) -> dict:
    """
    Description
    -----------
    Runs the pairwise spike cross-correlation analysis on one recording day:
    all sessions that were spike-sorted together, so that a unit identifier
    means the same unit in each of them.

    In order, it (1) lists the units with a requested curation label in any
    of the sessions and applies the catalog filters that are switched on
    (after checking the catalog holds what they need); (2) loads every unit's
    spikes on one common sample grid and drops units with fewer than
    ``min_spikes`` spikes over the day; (3) compares the camera pulses across
    the probes of every session to report how well their time axes agree;
    (4) computes the correlogram of every remaining pair per session and adds
    the sessions; (5) tests every directed pair for short-latency excitation
    and inhibition; (6) for the coupled entries, compares the short-latency
    counts with an interval-jitter band and counts the sessions that agree in
    sign with the pooled result; and (7) writes three files named after the
    recording date:
    ``<date>_spike_cross_correlations_pairs.parquet`` (one row per directed
    pair), ``<date>_spike_cross_correlations_correlograms.npz`` (lag axis and
    the pooled and per-session correlograms of the pairs with a coupled entry,
    plus a fixed random sample of the other pairs) and
    ``<date>_spike_cross_correlations_summary.json`` (settings, unit and pair
    tallies, probe alignment).

    Parameters
    ----------
    session_roots (list[pathlib.Path])
        The session directories of one recording day.
    output_directory (pathlib.Path)
        Directory the three output files are written to; created if missing.
    settings (dict)
        The ``spike_cross_correlations`` settings block.
    message_output (Callable)
        Function that receives progress messages; defaults to ``print``.

    Returns
    -------
    summary (dict)
        The content of the summary file.
    """

    session_roots = sorted(pathlib.Path(session_root) for session_root in session_roots)
    session_names = [session_root.name for session_root in session_roots]
    recording_dates = {session_name.split("_")[0] for session_name in session_names}
    if len(recording_dates) != 1:
        error_message = (
            f"compute_spike_cross_correlations: the sessions span {sorted(recording_dates)}. Units are sorted per recording "
            f"day, so a unit identifier does not mean the same unit on two days; run each day on its own."
        )
        raise ValueError(error_message)
    recording_date = recording_dates.pop()

    unit_settings = settings["unit_selection"]
    correlogram_settings = settings["correlogram"]
    test_settings = settings["monosynaptic"]
    jitter_settings = test_settings["jitter"]
    rng = np.random.default_rng(settings["seed"])

    session_unit_lists = [list_session_units(session_root, unit_settings["cluster_groups"]) for session_root in session_roots]
    unit_ids = sorted(set().union(*session_unit_lists))
    summary = {
        "recording_date": recording_date,
        "sessions": session_names,
        "settings": settings,
        "n_units_listed": len(unit_ids),
    }
    message_output(f"{recording_date}: {len(session_names)} session(s), {len(unit_ids)} unit(s) labeled {unit_settings['cluster_groups']}.")

    catalog_filter_columns = []
    if unit_settings["require_somatic"]:
        catalog_filter_columns.append("somatic")
    if unit_settings["brain_areas"]:
        catalog_filter_columns.append("brain_area")
    if unit_settings["max_sync_spike_2"] is not None:
        catalog_filter_columns.append("sync_spike_2")

    catalog_rows = {}
    annotation_columns = []
    if catalog_filter_columns:
        catalog_rows = load_catalog_rows(unit_settings["catalog_path"], session_names, catalog_filter_columns)
        unit_ids, dropped_by_catalog = select_units_by_catalog(
            unit_ids=unit_ids,
            catalog_rows=catalog_rows,
            require_somatic=unit_settings["require_somatic"],
            brain_areas=unit_settings["brain_areas"],
            max_sync_spike_2=unit_settings["max_sync_spike_2"],
        )
        summary["units_dropped_by_catalog"] = dropped_by_catalog
        message_output(f"Catalog filters {catalog_filter_columns} keep {len(unit_ids)} unit(s).")
    elif unit_settings["catalog_path"] and pathlib.Path(configure_path(unit_settings["catalog_path"])).is_file():
        catalog_rows = load_catalog_rows(unit_settings["catalog_path"], session_names, [])
    if catalog_rows:
        first_row = next(iter(catalog_rows.values()))
        annotation_columns = [column for column in ["brain_area", "spiking_profile", "loc_ap", "loc_ml", "loc_dv"] if column in first_row]

    probe_ids = sorted({unit_id.split("_")[0] for unit_id in unit_ids})
    sampling_rates = {
        session_name: {probe_id: read_probe_sampling_rate(session_root, probe_id) for probe_id in probe_ids}
        for session_name, session_root in zip(session_names, session_roots, strict=True)
    }
    grid_sampling_rate = sampling_rates[session_names[0]][probe_ids[0]]
    summary["sampling_rates"] = sampling_rates
    summary["grid_sampling_rate"] = grid_sampling_rate

    session_unit_samples = []
    for session_root, session_unit_list in zip(session_roots, session_unit_lists, strict=True):
        units_present = set(session_unit_list)
        spike_seconds = load_unit_spike_seconds(session_root, [unit_id for unit_id in unit_ids if unit_id in units_present])
        session_unit_samples.append([
            spike_seconds_to_samples(spike_seconds[unit_id], grid_sampling_rate) if unit_id in units_present else np.zeros(0, dtype=np.int64)
            for unit_id in unit_ids
        ])

    unit_spike_counts = np.array([sum(one_session[unit_number].size for one_session in session_unit_samples) for unit_number in range(len(unit_ids))], dtype=np.int64)
    enough_spikes = unit_spike_counts >= unit_settings["min_spikes"]
    summary["n_units_below_min_spikes"] = int((~enough_spikes).sum())

    alignment = {}
    for session_name, session_root in zip(session_names, session_roots, strict=True):
        alignment[session_name] = measure_probe_alignment({
            probe_id: read_sync_pulse_samples(session_root, probe_id, settings["probe_alignment"]["camera_sync_bit_position"])
            for probe_id in probe_ids
        }, read_video_frame_count(session_root))
    summary["probe_alignment"] = alignment
    worst_offsets = [alignment[session_name]["worst_offset_samples"] for session_name in session_names]
    message_output(f"Camera pulses across probes: worst offset per session {worst_offsets} sample(s).")

    kept_numbers = np.flatnonzero(enough_spikes)
    unit_ids = [unit_ids[unit_number] for unit_number in kept_numbers]
    session_unit_samples = [[one_session[unit_number] for unit_number in kept_numbers] for one_session in session_unit_samples]
    unit_spike_counts = unit_spike_counts[kept_numbers]
    summary["n_units_analyzed"] = len(unit_ids)

    bin_width_samples = round(correlogram_settings["bin_width_s"] * grid_sampling_rate)
    bin_width_s = bin_width_samples / grid_sampling_rate
    tested_half_window_bins = round(correlogram_settings["half_window_s"] / correlogram_settings["bin_width_s"])
    half_window_bins = tested_half_window_bins + baseline_padding_bins(test_settings["kernel_sd_s"] / correlogram_settings["bin_width_s"], test_settings["kernel_truncation_sd"])
    pair_indices = all_unit_pairs(len(unit_ids))
    n_pairs = pair_indices.shape[0]
    summary["bin_width_samples"] = bin_width_samples
    summary["bin_width_s"] = bin_width_s
    summary["n_pairs"] = int(n_pairs)
    summary["n_directed_entries"] = int(2 * n_pairs)
    message_output(f"{len(unit_ids)} unit(s) analyzed, {n_pairs:,} pair(s); bins of {bin_width_samples} samples ({1e3 * bin_width_s:.4f} ms).")

    pooled_counts = np.zeros((n_pairs, 2 * half_window_bins + 1), dtype=np.int64)
    for one_session_samples in session_unit_samples:
        pooled_counts += compute_pair_correlograms(one_session_samples, pair_indices, bin_width_samples, half_window_bins)

    results = evaluate_monosynaptic_coupling(
        lag_counts=pooled_counts,
        pair_indices=pair_indices,
        unit_spike_counts=unit_spike_counts,
        half_window_bins=half_window_bins,
        bin_width_s=correlogram_settings["bin_width_s"],
        kernel_sd_s=test_settings["kernel_sd_s"],
        kernel_truncation_sd=test_settings["kernel_truncation_sd"],
        hollow_fraction=test_settings["hollow_fraction"],
        synaptic_lag_range_s=test_settings["synaptic_lag_range_s"],
        anticausal_span_s=test_settings["anticausal_span_s"],
        adjacent_bin_alpha=test_settings["adjacent_bin_alpha"],
        causal_alpha=test_settings["causal_alpha"],
        synchrony_alpha=test_settings["synchrony_alpha"],
        zero_lag_excess_ratio=test_settings["zero_lag_excess_ratio"],
        fdr_q=test_settings["fdr_q"],
    )

    n_entries = 2 * n_pairs
    synaptic_bin_numbers = lag_bin_columns(
        correlogram_settings["bin_width_s"], half_window_bins, test_settings["synaptic_lag_range_s"][0], test_settings["synaptic_lag_range_s"][1]
    ) - half_window_bins
    jitter_window_samples = round(jitter_settings["window_s"] * grid_sampling_rate)
    kernel_sd_bins = test_settings["kernel_sd_s"] / correlogram_settings["bin_width_s"]
    n_sessions = len(session_names)

    above_jitter = {sign_name: np.full(n_entries, None, dtype=object) for sign_name in ("excitation", "inhibition")}
    sessions_agreeing = {sign_name: np.full(n_entries, None, dtype=object) for sign_name in ("excitation", "inhibition")}
    sessions_with_spikes = np.full(n_entries, None, dtype=object)
    coupled_entries = np.flatnonzero(results["excitation_coupled"] | results["inhibition_coupled"])
    for entry_number in coupled_entries:
        presynaptic_number = int(results["presynaptic_unit"][entry_number])
        postsynaptic_number = int(results["postsynaptic_unit"][entry_number])
        presynaptic_sessions = [one_session[presynaptic_number] for one_session in session_unit_samples]
        postsynaptic_sessions = [one_session[postsynaptic_number] for one_session in session_unit_samples]

        band = interval_jitter_band(
            presynaptic_samples=presynaptic_sessions,
            postsynaptic_samples=postsynaptic_sessions,
            bin_width_samples=bin_width_samples,
            synaptic_bin_numbers=synaptic_bin_numbers,
            jitter_window_samples=jitter_window_samples,
            n_draws=jitter_settings["n_draws"],
            band_level=jitter_settings["band_level"],
            rng=rng,
        )
        session_excess = []
        for one_presynaptic, one_postsynaptic in zip(presynaptic_sessions, postsynaptic_sessions, strict=True):
            if one_presynaptic.size == 0 or one_postsynaptic.size == 0:
                continue
            session_counts = compute_pair_correlograms([one_presynaptic, one_postsynaptic], np.array([[0, 1]]), bin_width_samples, half_window_bins)
            session_baseline = hollow_gaussian_baseline(session_counts.astype(np.float64), kernel_sd_bins, test_settings["kernel_truncation_sd"], test_settings["hollow_fraction"], np.array([half_window_bins]))
            synaptic_columns = synaptic_bin_numbers + half_window_bins
            session_excess.append(float((session_counts[0, synaptic_columns] - session_baseline[0, synaptic_columns]).sum()))
        sessions_with_spikes[entry_number] = len(session_excess)

        if results["excitation_coupled"][entry_number]:
            above_jitter["excitation"][entry_number] = bool(band["observed_largest"] > band["upper_threshold"])
            sessions_agreeing["excitation"][entry_number] = int(sum(excess > 0 for excess in session_excess))
        if results["inhibition_coupled"][entry_number]:
            above_jitter["inhibition"][entry_number] = bool(band["observed_smallest"] < band["lower_threshold"])
            sessions_agreeing["inhibition"][entry_number] = int(sum(excess < 0 for excess in session_excess))

    presynaptic_ids = [unit_ids[unit_number] for unit_number in results["presynaptic_unit"]]
    postsynaptic_ids = [unit_ids[unit_number] for unit_number in results["postsynaptic_unit"]]
    presynaptic_probes = [unit_id.split("_")[0] for unit_id in presynaptic_ids]
    postsynaptic_probes = [unit_id.split("_")[0] for unit_id in postsynaptic_ids]
    pair_of_entry = results["pair_number"]
    table_columns = {
        "rec_date": [recording_date] * n_entries,
        "presynaptic_unit": presynaptic_ids,
        "postsynaptic_unit": postsynaptic_ids,
        "presynaptic_probe": presynaptic_probes,
        "postsynaptic_probe": postsynaptic_probes,
        "same_probe": [first == second for first, second in zip(presynaptic_probes, postsynaptic_probes, strict=True)],
        "n_presynaptic_spikes": unit_spike_counts[results["presynaptic_unit"]],
        "n_postsynaptic_spikes": unit_spike_counts[results["postsynaptic_unit"]],
        "n_sessions": [n_sessions] * n_entries,
    }
    for sign_name in ("excitation", "inhibition"):
        for key in ("lag_s", "count", "baseline", "p", "q", "adjacent", "causal_p", "coupled"):
            table_columns[f"{sign_name}_{key}"] = results[f"{sign_name}_{key}"]
        table_columns[f"{sign_name}_above_jitter"] = pls.Series(above_jitter[sign_name].tolist(), dtype=pls.Boolean)
        table_columns[f"{sign_name}_sessions_agreeing"] = pls.Series(sessions_agreeing[sign_name].tolist(), dtype=pls.Int64)
    table_columns["sessions_with_spikes"] = pls.Series(sessions_with_spikes.tolist(), dtype=pls.Int64)
    table_columns["synaptic_excess"] = results["synaptic_excess"]
    table_columns["strength"] = results["strength"]
    table_columns["synchronous"] = results["synchronous"][pair_of_entry]
    table_columns["zero_lag_count"] = results["zero_lag_count"][pair_of_entry]
    table_columns["zero_lag_baseline"] = results["zero_lag_baseline"][pair_of_entry]
    table_columns["zero_lag_excess"] = results["zero_lag_excess"][pair_of_entry]

    if annotation_columns:
        for side_name, side_ids in (("presynaptic", presynaptic_ids), ("postsynaptic", postsynaptic_ids)):
            for column in ("brain_area", "spiking_profile"):
                if column in annotation_columns:
                    table_columns[f"{side_name}_{column}"] = [catalog_rows[unit_id][column] if unit_id in catalog_rows else None for unit_id in side_ids]
        if all(column in annotation_columns for column in ("loc_ap", "loc_ml", "loc_dv")):
            unit_positions = np.full((len(unit_ids), 3), np.nan)
            for unit_number, unit_id in enumerate(unit_ids):
                if unit_id in catalog_rows and all(catalog_rows[unit_id][column] not in (None, "") for column in ("loc_ap", "loc_ml", "loc_dv")):
                    unit_positions[unit_number] = [float(catalog_rows[unit_id][column]) for column in ("loc_ap", "loc_ml", "loc_dv")]
            table_columns["distance_um"] = np.linalg.norm(
                unit_positions[results["presynaptic_unit"]] - unit_positions[results["postsynaptic_unit"]], axis=1
            )

    pair_table = pls.DataFrame(table_columns)

    pairs_with_coupling = np.unique(pair_of_entry[coupled_entries])
    other_pairs = np.setdiff1d(np.arange(n_pairs), pairs_with_coupling)
    sampled_pairs = np.sort(rng.choice(other_pairs, size=min(test_settings["n_stored_uncoupled_pairs"], other_pairs.size), replace=False))
    stored_pairs = np.concatenate((pairs_with_coupling, sampled_pairs)).astype(np.int64)
    stored_session_counts = np.zeros((n_sessions, stored_pairs.size, 2 * half_window_bins + 1), dtype=np.int32)
    for session_number, one_session_samples in enumerate(session_unit_samples):
        stored_session_counts[session_number] = compute_pair_correlograms(one_session_samples, pair_indices[stored_pairs], bin_width_samples, half_window_bins)

    output_directory = pathlib.Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    output_stem = f"{recording_date}_spike_cross_correlations"
    with atomic_output_path(output_directory / f"{output_stem}_pairs.parquet") as temporary_table_path:
        pair_table.write_parquet(temporary_table_path)
    with atomic_output_path(output_directory / f"{output_stem}_correlograms.npz") as temporary_correlogram_path, pathlib.Path(temporary_correlogram_path).open("wb") as correlogram_file:
        np.savez_compressed(
            correlogram_file,
            lag_centers_s=correlogram_lag_axis(bin_width_samples, half_window_bins, grid_sampling_rate),
            tested_half_window_bins=tested_half_window_bins,
            first_unit=np.array([unit_ids[unit_number] for unit_number in pair_indices[stored_pairs, 0]]),
            second_unit=np.array([unit_ids[unit_number] for unit_number in pair_indices[stored_pairs, 1]]),
            has_coupled_entry=np.isin(stored_pairs, pairs_with_coupling),
            pooled_counts=pooled_counts[stored_pairs].astype(np.int32),
            session_counts=stored_session_counts,
            sessions=np.array(session_names),
            unit_ids=np.array(unit_ids),
            unit_spike_counts=unit_spike_counts,
        )

    same_probe = np.array(table_columns["same_probe"])
    summary["n_inhibition_testable"] = int(np.isfinite(results["inhibition_p"]).sum())
    summary["n_pairs_synchronous"] = int(results["synchronous"].sum())
    summary["n_pairs_zero_lag_excess"] = int(results["zero_lag_excess"].sum())
    for sign_name in ("excitation", "inhibition"):
        coupled = results[f"{sign_name}_coupled"]
        confirmed = np.array([value is True for value in above_jitter[sign_name]])
        summary[sign_name] = {
            "n_rejected_by_bh": int((results[f"{sign_name}_q"] <= test_settings["fdr_q"]).sum()),
            "n_coupled": int(coupled.sum()),
            "n_coupled_same_probe": int((coupled & same_probe).sum()),
            "n_coupled_across_probes": int((coupled & ~same_probe).sum()),
            "n_coupled_above_jitter": int((coupled & confirmed).sum()),
        }
        message_output(
            f"{sign_name}: {summary[sign_name]['n_coupled']} coupled directed pair(s) "
            f"({summary[sign_name]['n_coupled_same_probe']} same probe, {summary[sign_name]['n_coupled_across_probes']} across probes), "
            f"{summary[sign_name]['n_coupled_above_jitter']} above the jitter band."
        )

    with atomic_output_path(output_directory / f"{output_stem}_summary.json") as temporary_summary_path, pathlib.Path(temporary_summary_path).open("w", encoding="utf-8") as summary_file:
        json.dump(summary, summary_file, indent=2)
    message_output(f"Written: {output_directory / output_stem}_[pairs.parquet | correlograms.npz | summary.json]")

    return summary


@click.command(name="compute-spike-cross-correlations")
@click.option("--session-root", "session_roots", type=click.Path(exists=True, file_okay=False, dir_okay=True), multiple=True, required=True, help="Session root directory; give it once per session of the recording day.")
@click.option("--output-directory", "output_directory", type=click.Path(file_okay=False, dir_okay=True), required=True, help="Directory the pair table, correlograms and summary are written to.")
@click.option("--catalog-path", "catalog_path", type=str, default=None, required=False, help="Path to the unit catalog CSV.")
@click.option("--min-spikes", "min_spikes", type=int, default=None, required=False, help="Minimum number of spikes over the day for a unit to enter.")
@click.option("--require-somatic/--no-require-somatic", "require_somatic", default=None, required=False, help="Keep only units the catalog marks as somatic.")
@click.option("--max-sync-spike-2", "max_sync_spike_2", type=float, default=None, required=False, help="Drop units whose catalog sync_spike_2 is at or above this value.")
@click.option("--fdr-q", "fdr_q", type=float, default=None, required=False, help="False-discovery rate of the Benjamini-Hochberg procedure.")
@click.option("--n-draws", "n_draws", type=int, default=None, required=False, help="Number of interval-jitter draws per coupled directed pair.")
@click.pass_context
def compute_spike_cross_correlations_cli(ctx, session_roots, output_directory, **kwargs) -> None:
    """
    Description
    -----------
    A command-line tool that runs the pairwise spike cross-correlation analysis
    on one recording day and writes its pair table, correlograms and summary.

    Parameters
    ----------
    ctx (click.Context)
        The click context; its parameter sources tell which options were given on the command line.
    session_roots (tuple[str])
        The session directories of the recording day.
    output_directory (str)
        Directory the output files are written to.
    **kwargs
        The remaining command-line options; each one given on the command line overrides its settings key for this run.

    Returns
    -------
    None
    """

    provided_params = [key for key in kwargs if ctx.get_parameter_source(key) == ParameterSource.COMMANDLINE]

    analyses_settings_dict = modify_settings_json_for_cli(
        ctx=ctx,
        provided_params=provided_params,
        settings_dict="analyses_settings",
        block="spike_cross_correlations",
    )

    compute_spike_cross_correlations(
        session_roots=[pathlib.Path(session_root) for session_root in session_roots],
        output_directory=pathlib.Path(output_directory),
        settings=analyses_settings_dict["spike_cross_correlations"],
        message_output=print,
    )
