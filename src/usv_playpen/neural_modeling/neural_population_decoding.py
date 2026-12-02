"""
@author: bartulem
Population content decoding by unit category: how well a recording day's simultaneously recorded units of
one category decode vocal content, relative to the behaviour-only prediction.

This module holds the computation; ``main_neural_population_dispatcher`` drives it one recording day at
a time over a finished cohort run. Its first measurement is the repertoire similarity across a day's
sessions. Every spike decoder here is held out by session, so a held-out session faces a prior and a
training set built from the day's other sessions, and the male does not vocalize the same in every
session. Per session, against the pool of the day's other sessions: the Jensen-Shannon divergence of
torus occupancy (the identity decoder's own wrapped-Gaussian kernel density on its grid), the divergence
of the acoustic-category frequencies, the fraction of the session's USVs that fall in cells the pool's
occupancy masks at decode time, and the partner condition the session was recorded under. Two
yardsticks say what a divergence means: the divergence between two random halves of the same session
(sampling noise, at a smaller count than the comparison's), and between a random subset of the pool of
the session's size and the rest of the pool (sampling noise at exactly the comparison's sizes, under a
shared repertoire). The divergence between whole days says what genuinely different repertoires look
like.

The USVs a day contributes are the ones every unit recorded on it is scored on: the recorded male's
analysed USVs in the day's vocal sessions, with a torus position and a clean pre-onset window
(:func:`neural_design_assembly.session_focal_vocalizations`, the one definition shared with the
per-unit vocal-event assembler). Units tested on blocks of a single session do not join a population,
since a population's columns must be present in every held-out session.

Exports: :func:`day_vocal_sessions`, :func:`assemble_day_vocalizations`, :func:`occupancy_density`,
:func:`jensen_shannon_divergence`, :func:`category_frequencies`, :func:`masked_fraction`,
:func:`session_conditions`, :func:`repertoire_similarity`, :func:`between_day_divergence` and
:func:`similarity_rows`.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.special import rel_entr

from ..os_utils import configure_path
from .neural_cohort import load_courtship_session_ids
from .neural_design_assembly import (
    BLOCK_TAG,
    session_focal_vocalizations,
    session_timebase,
)
from .neural_vocal_decoding import torus_cell_index, torus_grid, torus_occupancy

#: The fewest USVs a session needs for its two random halves to carry a density each.
MIN_SPLIT_HALF_USVS = 4


def day_vocal_sessions(cohort: list, rec_date) -> dict:
    """
    Description
    -----------
    The recording day as a population sees it: its animal, its vocal sessions and how many of its units
    could never join a population.

    The vocal sessions are the union, over the day's units recorded in several sessions, of the sessions
    the cohort builder admitted to the vocal side (at least ``cohort.min_emitter_usvs_per_session``
    analysed USVs). Units tested on blocks of a single session are counted and set aside: a population's
    columns must be present in every held-out session, and a block unit's one session is not a fold.

    Parameters
    ----------
    cohort (list)
        The run's cohort records (``cohort_manifest.json``, ``units``).
    rec_date (int | str)
        The recording day, ``YYYYMMDD``.

    Returns
    -------
    day (dict)
        ``rec_date`` (as a string), ``mouse_id``, ``vocal_sessions``, ``recorded_sessions``, ``n_units``
        and ``n_block_units``.
    """

    day = str(rec_date)
    records = [record for record in cohort if str(record["rec_date"]) == day]
    if not records:
        msg = f"no cohort unit was recorded on {day}."
        raise ValueError(msg)
    mice = sorted({record["mouse_id"] for record in records})
    if len(mice) != 1:
        msg = f"recording day {day} holds units of several animals ({mice}); a day is one animal."
        raise ValueError(msg)
    session_records = [record for record in records if record["block_split"] is None]
    vocal_sessions: set = set()
    recorded_sessions: set = set()
    for record in session_records:
        vocal_sessions.update(record["vocal_sessions"])
    for record in records:
        recorded_sessions.update(record["recorded_sessions"])
    return {"rec_date": day, "mouse_id": mice[0],
            "vocal_sessions": sorted(vocal_sessions),
            "recorded_sessions": sorted(recorded_sessions),
            "n_units": len(records),
            "n_block_units": len(records) - len(session_records)}


def assemble_day_vocalizations(day: dict, data_root: str, settings: dict, pre_offset: float) -> dict:
    """
    Description
    -----------
    The USVs of a recording day's vocal sessions that the vocal-decoding analyses score, without any
    unit's spikes: positions, labels and onsets, session by session.

    Mirrors the per-unit vocal-event assembler USV for USV -- the same analysed set, the same torus
    position requirement and the same clean pre-onset filter, through the shared
    :func:`neural_design_assembly.session_focal_vocalizations` -- so a unit's stored identity events are
    a subset of these rows selected by its sessions, and a population's columns can be counted over the
    onsets returned here.

    Parameters
    ----------
    day (dict)
        Output of :func:`day_vocal_sessions`; ``mouse_id`` and ``vocal_sessions`` are read.
    data_root (str)
        The ``Data`` root.
    settings (dict)
        The whole neural-modeling settings dict; ``vocalizations`` and ``vocal_decoding`` are read.
    pre_offset (float)
        How far before onset the spike window starts, in seconds (``vocalizations.spike_window``).

    Returns
    -------
    events (dict)
        ``positions`` (``(n, 2)``), ``category_labels``, ``region_labels``, ``vocalization_start``,
        ``vocalization_stop``, ``session_index`` (the slot of each USV's session in ``session_ids``),
        ``session_ids`` and ``per_session`` bookkeeping (duration, frame rate, how many USVs the session
        held and how many each filter dropped).
    """

    sessions = list(day["vocal_sessions"])
    blocks = [session_id for session_id in sessions if BLOCK_TAG in session_id]
    if blocks:
        msg = f"a day population is assembled over whole sessions, not blocks; got {blocks}."
        raise ValueError(msg)

    positions_parts, category_parts, region_parts = [], [], []
    starts_parts, stops_parts, index_parts = [], [], []
    per_session: dict = {}
    for slot, session_id in enumerate(sessions):
        track_names, frame_rate, n_frames = session_timebase(data_root, session_id)
        vocalizations = session_focal_vocalizations(data_root, session_id, track_names, day["mouse_id"],
                                                    settings, pre_offset)
        keep = vocalizations["finite"] & vocalizations["clean"]
        positions_parts.append(vocalizations["positions"][keep])
        category_parts.append(vocalizations["category_labels"][keep])
        region_parts.append(vocalizations["region_labels"][keep])
        starts_parts.append(vocalizations["starts"][keep])
        stops_parts.append(vocalizations["stops"][keep])
        index_parts.append(np.full(int(keep.sum()), slot, dtype=np.int64))
        per_session[session_id] = {
            "slot": slot, "duration_seconds": n_frames / frame_rate, "frame_rate": frame_rate,
            "n_focal_vocalizations": int(vocalizations["starts"].size), "n_events": int(keep.sum()),
            "n_dropped_unclean": int((~vocalizations["clean"]).sum()),
            "n_dropped_missing_position": int((~vocalizations["finite"]).sum()),
        }

    return {
        "positions": (np.vstack(positions_parts) if positions_parts
                      else np.empty((0, 2), dtype=np.float64)),
        "category_labels": (np.concatenate(category_parts) if category_parts
                            else np.empty(0, dtype=np.float64)),
        "region_labels": (np.concatenate(region_parts) if region_parts
                          else np.empty(0, dtype=np.float64)),
        "vocalization_start": (np.concatenate(starts_parts) if starts_parts
                               else np.empty(0, dtype=np.float64)),
        "vocalization_stop": (np.concatenate(stops_parts) if stops_parts
                              else np.empty(0, dtype=np.float64)),
        "session_index": (np.concatenate(index_parts) if index_parts
                          else np.empty(0, dtype=np.int64)),
        "session_ids": sessions,
        "per_session": per_session,
    }


def occupancy_density(positions: np.ndarray, grid_positions: np.ndarray, bandwidth: float,
                      period: float) -> np.ndarray:
    """
    Description
    -----------
    The identity decoder's kernel occupancy of a set of USVs, normalised to a probability over the grid
    cells.

    The same wrapped-Gaussian kernel and grid as the decoder's prior (:func:`torus_occupancy`), so a
    divergence between two densities is a divergence between the priors the decoder would build from
    the two sets.

    Parameters
    ----------
    positions (np.ndarray)
        ``(n_events, 2)`` torus positions; at least one.
    grid_positions (np.ndarray)
        ``(n_cells, 2)`` grid cell centres (:func:`torus_grid`).
    bandwidth (float)
        Kernel bandwidth (``vocal_decoding.tuning_surface.kde_bandwidth``).
    period (float)
        Per-axis wrap period of the torus.

    Returns
    -------
    density (np.ndarray)
        ``(n_cells,)`` non-negative weights summing to one.
    """

    positions = np.asarray(positions, dtype=np.float64)
    if positions.ndim != 2 or positions.shape[0] == 0:
        msg = f"a density needs at least one position of shape (n, 2); got shape {positions.shape}."
        raise ValueError(msg)
    occupancy = torus_occupancy(positions, grid_positions, bandwidth, period)
    return occupancy / occupancy.sum()


def jensen_shannon_divergence(p: np.ndarray, q: np.ndarray) -> float:
    """
    Description
    -----------
    Jensen-Shannon divergence between two distributions over the same support, in nats.

    Each argument is normalised to sum to one, so unnormalised weights (kernel occupancies, counts) are
    accepted. Symmetric, zero for identical distributions and at most ``log 2`` for disjoint ones;
    cells where one distribution is zero contribute nothing from that side (``0 log 0 = 0``).

    Parameters
    ----------
    p (np.ndarray)
        Non-negative weights, at least one positive.
    q (np.ndarray)
        Non-negative weights over the same cells, at least one positive.

    Returns
    -------
    divergence (float)
        The divergence in nats.
    """

    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    if p.shape != q.shape:
        msg = f"the two distributions must share one support; got shapes {p.shape} and {q.shape}."
        raise ValueError(msg)
    if np.any(p < 0.0) or np.any(q < 0.0):
        msg = "weights must be non-negative."
        raise ValueError(msg)
    if p.sum() <= 0.0 or q.sum() <= 0.0:
        msg = "each distribution needs at least one positive weight."
        raise ValueError(msg)
    p = p / p.sum()
    q = q / q.sum()
    mixture = 0.5 * (p + q)
    return float(0.5 * (rel_entr(p, mixture).sum() + rel_entr(q, mixture).sum()))


def category_frequencies(labels: np.ndarray, categories: list) -> tuple[np.ndarray, np.ndarray]:
    """
    Description
    -----------
    How many USVs fall in each acoustic category, and the frequencies those counts make.

    Labels that are not finite (USVs whose summary carries no category) are left out of both. A finite
    label outside ``categories`` is refused, so a category list built from one set of days cannot
    silently drop a category present in another.

    Parameters
    ----------
    labels (np.ndarray)
        Per-USV category labels, NaN where absent.
    categories (list)
        The category values to count, in the order the counts are returned.

    Returns
    -------
    counts (np.ndarray)
        ``(n_categories,)`` integer counts.
    frequencies (np.ndarray)
        ``counts / counts.sum()``, or NaN throughout when no USV carries a label.
    """

    labels = np.asarray(labels, dtype=np.float64)
    finite = labels[np.isfinite(labels)]
    unknown = sorted(set(finite.tolist()) - {float(c) for c in categories})
    if unknown:
        msg = f"labels {unknown} are not among the categories {list(categories)}."
        raise ValueError(msg)
    counts = np.array([int(np.sum(finite == float(category))) for category in categories], dtype=np.int64)
    total = int(counts.sum())
    frequencies = (counts / total if total > 0 else np.full(len(categories), np.nan))
    return counts, frequencies


def masked_fraction(positions: np.ndarray, train_positions: np.ndarray, grid_positions: np.ndarray,
                    grid_n: int, bandwidth: float, min_occupancy: float, period: float) -> float:
    """
    Description
    -----------
    The share of a held-out set's USVs that the decoder would exclude, because their true cell is masked
    under the training set's occupancy.

    This is the identity decoder's own view of a repertoire shift: the mask is the training occupancy
    thresholded at ``decode_grid_min_occupancy``, exactly as :func:`decoding_context` builds it, and a
    held-out USV whose true position falls in a masked cell is scored by no decoder on the day.

    Parameters
    ----------
    positions (np.ndarray)
        ``(n_held_out, 2)`` held-out torus positions.
    train_positions (np.ndarray)
        ``(n_train, 2)`` training torus positions.
    grid_positions (np.ndarray)
        ``(grid_n ** 2, 2)`` grid cell centres.
    grid_n (int)
        Cells per dimension.
    bandwidth (float)
        Kernel bandwidth of the occupancy.
    min_occupancy (float)
        The mask threshold on the kernel-weighted occupancy.
    period (float)
        Per-axis wrap period of the torus.

    Returns
    -------
    fraction (float)
        Masked share of the held-out USVs, NaN when there are none.
    """

    positions = np.asarray(positions, dtype=np.float64)
    if positions.shape[0] == 0:
        return float("nan")
    occupancy = torus_occupancy(np.asarray(train_positions, dtype=np.float64), grid_positions, bandwidth,
                                period)
    mask = occupancy >= min_occupancy
    cells = torus_cell_index(positions, grid_n, period)
    return float(np.mean(~mask[cells]))


def session_conditions(session_ids: list, session_list_files: list) -> dict:
    """
    Description
    -----------
    Which session list each session came from, as the label of its partner condition.

    The cohort's sessions are the union of the session lists in ``paths.session_list_files`` (one per
    partner condition), so the list a session appears in is its condition. The label is the list file's
    stem. A session found in two lists, or in none, is refused.

    Parameters
    ----------
    session_ids (list)
        Session directory basenames.
    session_list_files (list)
        The session-list ``.txt`` paths, as the settings carry them.

    Returns
    -------
    conditions (dict)
        ``session_id -> label``.
    """

    membership: dict = {}
    for list_file in session_list_files:
        label = Path(configure_path(list_file)).stem
        for session_id in load_courtship_session_ids([list_file]):
            if session_id in membership:
                membership[session_id].append(label)
            else:
                membership[session_id] = [label]
    conditions = {}
    for session_id in session_ids:
        if session_id not in membership:
            msg = f"session {session_id} appears in none of the session lists {list(session_list_files)}."
            raise ValueError(msg)
        if len(membership[session_id]) != 1:
            msg = f"session {session_id} appears in several session lists: {membership[session_id]}."
            raise ValueError(msg)
        conditions[session_id] = membership[session_id][0]
    return conditions


def _quantile_summary(values: list) -> dict:
    """
    Description
    -----------
    Median and interquartile range of a set of draws, NaN throughout when there are none.

    Parameters
    ----------
    values (list)
        The draws.

    Returns
    -------
    summary (dict)
        ``median``, ``q25``, ``q75``.
    """

    finite = np.asarray([value for value in values if np.isfinite(value)], dtype=np.float64)
    if finite.size == 0:
        return {"median": float("nan"), "q25": float("nan"), "q75": float("nan")}
    return {"median": float(np.median(finite)),
            "q25": float(np.quantile(finite, 0.25)),
            "q75": float(np.quantile(finite, 0.75))}


def repertoire_similarity(events: dict, settings: dict, population_settings: dict, conditions: dict,
                          categories: list, rng) -> dict:
    """
    Description
    -----------
    How similar each session's repertoire is to the pool of the day's other sessions, in the decoder's
    own terms, with the two sampling yardsticks that say what a value means.

    Per session: the Jensen-Shannon divergence between its torus occupancy density and the pool's
    (``js_occupancy``), between its acoustic-category frequencies and the pool's (``js_category``), its
    category counts, the share of its USVs the pool's occupancy mask would exclude (``masked_fraction``),
    its USV count and its partner condition. The ``split_half`` yardstick is the divergence between two
    random halves of the session itself, repeated ``repertoire.yardstick_draws`` times -- sampling noise
    alone, at half the session's count, so it over-states the noise of the comparison. The
    ``pool_subsample`` yardstick draws a subset of the pool of the session's size and measures its
    divergence from the rest of the pool -- sampling noise at exactly the comparison's two sizes, under
    the hypothesis that the session was drawn from the pool's repertoire. A session divergence well above
    its pool-subsample median is a repertoire shift, not sampling.

    The grid, bandwidth and mask threshold are the identity decoder's (``vocal_decoding.tuning_surface``),
    so what is measured is the shift between the priors the decoder builds. The day's pooled density and
    category frequencies are returned for the between-day comparison.

    Parameters
    ----------
    events (dict)
        Output of :func:`assemble_day_vocalizations`.
    settings (dict)
        The whole neural-modeling settings dict; ``vocal_decoding.tuning_surface`` and
        ``vocalizations.torus_period`` are read.
    population_settings (dict)
        The population settings; ``repertoire.yardstick_draws`` is read.
    conditions (dict)
        ``session_id -> partner condition label`` (:func:`session_conditions`).
    categories (list)
        The acoustic categories to count, common to every day compared.
    rng (numpy.random.Generator)
        Draws the yardsticks' random splits.

    Returns
    -------
    similarity (dict)
        ``session_ids``, ``categories``, the grid, bandwidth, mask threshold and draw count used,
        ``per_session`` (one entry per session with the readings above and both yardsticks),
        ``session_densities`` (each session's density over the grid), ``day_density`` and
        ``day_category_counts`` / ``day_category_frequencies`` over every USV of the day.
    """

    surface = settings["vocal_decoding"]["tuning_surface"]
    period = settings["vocalizations"]["torus_period"]
    grid_n = surface["grid_n"]
    bandwidth = surface["kde_bandwidth"]
    min_occupancy = surface["decode_grid_min_occupancy"]
    n_draws = population_settings["repertoire"]["yardstick_draws"]
    grid_positions, _cell_area = torus_grid(grid_n, period)

    session_ids = list(events["session_ids"])
    if len(session_ids) < 2:
        msg = f"the similarity compares each session with the day's others; got {len(session_ids)} session(s)."
        raise ValueError(msg)
    positions = np.asarray(events["positions"], dtype=np.float64)
    labels = np.asarray(events["category_labels"], dtype=np.float64)
    session_index = np.asarray(events["session_index"])
    rows_by_slot = {slot: np.flatnonzero(session_index == slot) for slot in range(len(session_ids))}
    empty = [session_ids[slot] for slot, rows in rows_by_slot.items() if rows.size == 0]
    if empty:
        msg = f"sessions {empty} contribute no USV; a vocal session always holds some."
        raise ValueError(msg)

    def occupancy_divergence(rows_a: np.ndarray, rows_b: np.ndarray) -> float:
        return jensen_shannon_divergence(
            occupancy_density(positions[rows_a], grid_positions, bandwidth, period),
            occupancy_density(positions[rows_b], grid_positions, bandwidth, period))

    def category_divergence(rows_a: np.ndarray, rows_b: np.ndarray) -> float:
        # NaN when the summaries carry no category at all, or one side has no labelled USV.
        _counts_a, freq_a = category_frequencies(labels[rows_a], categories)
        _counts_b, freq_b = category_frequencies(labels[rows_b], categories)
        if freq_a.size == 0 or not (np.all(np.isfinite(freq_a)) and np.all(np.isfinite(freq_b))):
            return float("nan")
        return jensen_shannon_divergence(freq_a, freq_b)

    per_session: dict = {}
    session_densities: dict = {}
    all_rows = np.arange(positions.shape[0])
    for slot, session_id in enumerate(session_ids):
        rows = rows_by_slot[slot]
        pool = np.setdiff1d(all_rows, rows, assume_unique=True)
        counts, _frequencies = category_frequencies(labels[rows], categories)
        session_densities[session_id] = occupancy_density(positions[rows], grid_positions, bandwidth, period)

        split_occupancy, split_category = [], []
        if rows.size >= MIN_SPLIT_HALF_USVS:
            for _draw in range(n_draws):
                shuffled = rng.permutation(rows)
                half_a, half_b = shuffled[: rows.size // 2], shuffled[rows.size // 2:]
                split_occupancy.append(occupancy_divergence(half_a, half_b))
                split_category.append(category_divergence(half_a, half_b))
        subsample_occupancy, subsample_category = [], []
        if 0 < rows.size < pool.size:
            for _draw in range(n_draws):
                shuffled = rng.permutation(pool)
                subset, rest = shuffled[: rows.size], shuffled[rows.size:]
                subsample_occupancy.append(occupancy_divergence(subset, rest))
                subsample_category.append(category_divergence(subset, rest))

        per_session[session_id] = {
            "slot": slot,
            "condition": conditions[session_id],
            "n_usvs": int(rows.size),
            "n_pool_usvs": int(pool.size),
            "js_occupancy": occupancy_divergence(rows, pool),
            "js_category": category_divergence(rows, pool),
            "category_counts": counts.tolist(),
            "masked_fraction": masked_fraction(positions[rows], positions[pool], grid_positions, grid_n,
                                              bandwidth, min_occupancy, period),
            "split_half": {"js_occupancy": _quantile_summary(split_occupancy),
                           "js_category": _quantile_summary(split_category)},
            "pool_subsample": {"js_occupancy": _quantile_summary(subsample_occupancy),
                               "js_category": _quantile_summary(subsample_category)},
        }

    day_counts, day_frequencies = category_frequencies(labels, categories)
    return {"session_ids": session_ids, "categories": list(categories),
            "grid_n": grid_n, "kde_bandwidth": bandwidth, "decode_grid_min_occupancy": min_occupancy,
            "yardstick_draws": n_draws,
            "per_session": per_session,
            "session_densities": session_densities,
            "day_density": occupancy_density(positions, grid_positions, bandwidth, period),
            "day_category_counts": day_counts,
            "day_category_frequencies": day_frequencies}


def between_day_divergence(day_densities: dict, day_frequencies: dict) -> dict:
    """
    Description
    -----------
    The Jensen-Shannon divergence between every pair of recording days, on torus occupancy and on
    category frequencies: the scale of genuinely different repertoires, against which a within-day
    session divergence is read.

    Parameters
    ----------
    day_densities (dict)
        ``rec_date -> density over the grid`` (``day_density`` of :func:`repertoire_similarity`).
    day_frequencies (dict)
        ``rec_date -> category frequencies`` over one common category list; a day with no labelled USV
        carries NaN (or an empty array, when no day has a category column) and gets NaN against every
        other day.

    Returns
    -------
    between (dict)
        ``days`` (sorted), ``js_occupancy`` and ``js_category`` (``(n_days, n_days)`` symmetric
        matrices with a zero diagonal), and ``off_diagonal_median`` for each.
    """

    days = sorted(day_densities)
    if set(days) != set(day_frequencies):
        msg = "the densities and frequencies must cover the same days."
        raise ValueError(msg)
    n_days = len(days)
    js_occupancy = np.zeros((n_days, n_days), dtype=np.float64)
    js_category = np.zeros((n_days, n_days), dtype=np.float64)
    for i in range(n_days):
        for j in range(i + 1, n_days):
            js_occupancy[i, j] = js_occupancy[j, i] = jensen_shannon_divergence(
                day_densities[days[i]], day_densities[days[j]])
            freq_i = np.asarray(day_frequencies[days[i]], dtype=np.float64)
            freq_j = np.asarray(day_frequencies[days[j]], dtype=np.float64)
            js_category[i, j] = js_category[j, i] = (
                jensen_shannon_divergence(freq_i, freq_j)
                if freq_i.size > 0 and np.all(np.isfinite(freq_i)) and np.all(np.isfinite(freq_j))
                else float("nan"))
    upper = np.triu_indices(n_days, k=1)
    return {"days": days, "js_occupancy": js_occupancy, "js_category": js_category,
            "off_diagonal_median": {
                "js_occupancy": float(np.nanmedian(js_occupancy[upper])) if n_days > 1 else float("nan"),
                "js_category": (float(np.nanmedian(js_category[upper]))
                                if n_days > 1 and np.any(np.isfinite(js_category[upper])) else float("nan"))}}


def similarity_rows(rec_date: str, similarity: dict) -> list:
    """
    Description
    -----------
    One flat row per session of a day, for the cohort-wide similarity table.

    Parameters
    ----------
    rec_date (str)
        The recording day.
    similarity (dict)
        Output of :func:`repertoire_similarity`.

    Returns
    -------
    rows (list)
        Dicts with the day, the session, its condition and counts, each divergence beside the medians
        of its two yardsticks and its ratio to the pool-subsample median, the masked fraction and one
        ``n_category_<c>`` column per category.
    """

    rows = []
    for session_id, entry in similarity["per_session"].items():
        row = {"rec_date": rec_date, "session_id": session_id, "condition": entry["condition"],
               "n_usvs": entry["n_usvs"], "n_pool_usvs": entry["n_pool_usvs"]}
        for measure in ("js_occupancy", "js_category"):
            subsample_median = entry["pool_subsample"][measure]["median"]
            row[measure] = entry[measure]
            row[f"{measure}_split_half_median"] = entry["split_half"][measure]["median"]
            row[f"{measure}_pool_subsample_median"] = subsample_median
            row[f"{measure}_over_pool_subsample"] = (entry[measure] / subsample_median
                                                    if np.isfinite(subsample_median) and subsample_median > 0
                                                    else float("nan"))
        row["masked_fraction"] = entry["masked_fraction"]
        for category, count in zip(similarity["categories"], entry["category_counts"], strict=True):
            row[f"n_category_{int(category) if float(category).is_integer() else category}"] = int(count)
        rows.append(row)
    return rows
