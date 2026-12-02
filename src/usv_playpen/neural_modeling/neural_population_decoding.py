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
per-unit vocal-event assembler). A population's members are the day's units recorded in every one of
its vocal sessions, so every held-out session sees the same columns; units tested on blocks of a single
session do not join. The day assembly (:func:`assemble_day`) then counts every member's spikes in the
analysis window around every USV, builds the behavioural history of every USV once, as the cohort
behaviour controls read it, and attaches both controls' held-out-day outputs: the torus control's
predicted position and the categorical control's base-rate-free log evidence. Every array is built
through the per-unit code paths, and :func:`check_assembly_against_unit` compares a member's rows with
what its own result file stores.

The decoder is the per-unit nested decoding's point-regression form widened from one neuron column to
a population: reduced is the torus control's predicted position, embedded as four sine/cosine columns;
full adds one column per member, its spike count in the window z-scored within each session
(:func:`population_design`); the statistic is the added pooled macro von Mises log-score of full over
reduced across the day's leave-one-session-out folds, one concentration fitted on the pooled residuals
(:func:`population_scores`, through the nested module's own fit and scorer). The population's ridge acts on
the member columns alone: the control's four columns keep the nested decoding's own ridge, so the reduced
model, the behaviour baseline, is one and the same for every population and every ridge of a day
(:func:`ridged_neural_columns`). That ridge is fixed at one value for every population; the grid curve
and the ridge tuned per fold by an inner rotation over the training sessions on that same added score
(:func:`tuned_population_scores`) are kept as a descriptor and a robustness arm, measured by
:func:`ridge_probe` for every population of a day. Populations are the consolidation table's categories,
whole and restricted to their content-branch members (:func:`population_members`).

A day's decoding (:func:`decode_populations`) scores every population alone, the non-carrier categories
as one population, every member of a listed category together, and that whole population without each
category in turn, whose difference from the whole is the category's unique contribution. The null is the
within-session circular shift of the spike trains with the control's prediction and the USV positions
fixed: counts recounted on the shifted trains (by moving the windows the other way on the session's
circle, :func:`wrapped_window_counts`), columns re-standardised, full model refitted. Its primary form
gives every member of a session the same lag, which keeps the population's internal correlations and
breaks only its alignment to the USVs; one lag per member is the noise-correlation diagnostic. The same
draws serve every population, so the unique contribution has a null of its own. Beside nats per USV every
score is read in nats per spike, over the population's spike budget in the window. The matched curves
(:func:`matched_curves`) decode random subsets of each category at sizes up to the smallest focal
category, plain and rate-matched to the focal categories' members by quantile of mean count, so categories
of different size and rate are compared on an equal footing.

Exports: :func:`day_vocal_sessions`, :func:`assemble_day_vocalizations`, :func:`population_units`,
:func:`assemble_day_kinematics`, :func:`day_spike_times`, :func:`wrapped_window_counts`,
:func:`window_counts`, :func:`day_spike_counts`, :func:`day_control_outputs`, :func:`assemble_day`,
:func:`check_assembly_against_unit`, :func:`population_members`, :func:`population_design`,
:func:`standardized_counts`, :func:`ridged_neural_columns`, :func:`population_scores`,
:func:`tuned_population_scores`, :func:`ridge_probe`, :func:`probe_rows`, :func:`full_predictions`,
:func:`added_over_reduced`, :func:`spikes_per_usv`, :func:`nats_per_spike`, :func:`session_lags`,
:func:`shift_null_draws`, :func:`null_summary`, :func:`ablation_sets`, :func:`non_carrier_name`,
:func:`decode_populations`, :func:`matched_sizes`, :func:`rate_bins`, :func:`rate_matched_draw`,
:func:`matched_curves`, :func:`decode_rows`, :func:`matched_rows`, :func:`drop_sessions`,
:func:`occupancy_density`, :func:`jensen_shannon_divergence`, :func:`category_frequencies`,
:func:`masked_fraction`, :func:`session_conditions`, :func:`repertoire_similarity`,
:func:`between_day_divergence` and :func:`similarity_rows`.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import polars as pls
from scipy.special import rel_entr

from ..modeling.manifold_metric import inverse_region_frequency_weights
from ..os_utils import configure_path
from .behaviour_control_model import (
    EMBEDDING_COLUMNS,
    category_control_evidence,
    control_predictions,
    load_control_model,
    torus_embedding,
)
from .neural_cohort import load_courtship_session_ids
from .neural_design_assembly import (
    BLOCK_TAG,
    build_zscored_feature_frames,
    load_unit_spike_frames,
    session_focal_vocalizations,
    session_timebase,
)
from .neural_nested_decoding import (
    VOCAL_TARGETS,
    _fit_predict,
    behaviour_history_design,
    nested_scores,
    nested_settings,
    no_behaviour_predictions,
    pooled_macro_score,
    reduced_model_features,
    reduced_predictions,
)
from .neural_vocal_decoding import (
    inner_rotation_splits,
    torus_cell_index,
    torus_grid,
    torus_occupancy,
)
from .neural_vocal_occurrence import counts_in_windows
from .shift_null_inference import empirical_pvalue, shift_range_seconds


def day_vocal_sessions(cohort: list, rec_date: int | str) -> dict:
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


def population_units(cohort: list, day: dict) -> dict:
    """
    Description
    -----------
    Which of a day's units can join its populations, and why the others cannot.

    A member is recorded in every one of the day's vocal sessions (its own vocal session set equals the
    day's), so the day's leave-one-session-out folds all see the same columns. A unit tested on blocks of
    a single session is set aside (``block_unit``), as is one absent from, or below the USV floor in, any
    of the day's vocal sessions (``missing_sessions``).

    Parameters
    ----------
    cohort (list)
        The run's cohort records.
    day (dict)
        Output of :func:`day_vocal_sessions`.

    Returns
    -------
    units (dict)
        ``members`` (the records, in cohort order) and ``dropped`` (``unit_uid -> reason``).
    """

    wanted = set(day["vocal_sessions"])
    members, dropped = [], {}
    for record in cohort:
        if str(record["rec_date"]) != day["rec_date"]:
            continue
        if record["block_split"] is not None:
            dropped[record["unit_uid"]] = "block_unit"
        elif set(record["vocal_sessions"]) != wanted:
            dropped[record["unit_uid"]] = "missing_sessions"
        else:
            members.append(record)
    return {"members": members, "dropped": dropped}


def assemble_day_kinematics(day: dict, data_root: str, kinematic_features: dict) -> dict:
    """
    Description
    -----------
    The z-scored behavioural feature time series of each of a day's vocal sessions, standardised per
    session, which is the scale the cohort behaviour controls were fitted at.

    One build per session, as the per-unit assembler does under its ``per_session`` standardisation,
    so a day's histories equal the ones every unit on it was given. Only what the behaviour controls read
    is kept: the series, the feature names, the frame rate and the frame count.

    Parameters
    ----------
    day (dict)
        Output of :func:`day_vocal_sessions`; ``mouse_id`` and ``vocal_sessions`` are read.
    data_root (str)
        The ``Data`` root.
    kinematic_features (dict)
        The ``kinematic_features`` block.

    Returns
    -------
    per_session (dict)
        ``{session_id: {feature_time_series, feature_names, fps, n_frames}}``.
    """

    per_session: dict = {}
    for session_id in day["vocal_sessions"]:
        frames, camera_rates, _names, _suffixes = build_zscored_feature_frames(
            session_dirs=[f"{data_root}/{session_id}"], kinematic_features=kinematic_features,
            recorded_mouse_id=day["mouse_id"])
        if session_id not in frames:
            msg = (f"no behavioural features were loaded for session {session_id} (features CSV or tracking "
                   f"file missing under {data_root}/{session_id}).")
            raise FileNotFoundError(msg)
        frame = frames[session_id]
        series = np.nan_to_num(frame.to_numpy().astype(np.float64), nan=0.0)
        per_session[session_id] = {"feature_time_series": series, "feature_names": list(frame.columns),
                                   "fps": float(camera_rates[session_id]), "n_frames": int(series.shape[0])}
    return per_session


def day_spike_times(members: list, session_ids: list, data_root: str) -> list:
    """
    Description
    -----------
    Every member's spike times in every vocal session of the day, ascending, in seconds on the session's
    tracking clock.

    Parameters
    ----------
    members (list)
        The population's cohort records (:func:`population_units`); ``unit_id`` names the spike file.
    session_ids (list)
        The day's vocal sessions, in slot order.
    data_root (str)
        The ``Data`` root.

    Returns
    -------
    spike_times (list)
        ``spike_times[row][slot]`` is the sorted spike-time array of member ``row`` in session ``slot``.
    """

    spike_times = []
    for record in members:
        per_session = []
        for session_id in session_ids:
            spike_seconds, _spike_frames = load_unit_spike_frames(data_root, session_id, record["unit_id"])
            per_session.append(np.sort(np.asarray(spike_seconds, dtype=np.float64)))
        spike_times.append(per_session)
    return spike_times


def wrapped_window_counts(spike_seconds: np.ndarray, left_edges: np.ndarray, width: float,
                          duration: float) -> np.ndarray:
    """
    Description
    -----------
    Spike counts in windows ``[left, left + width)`` laid on the session's circle: a window whose left edge
    is taken modulo ``duration`` and that runs past the session's end wraps to its start.

    Counting the original train in windows moved by ``-lag`` equals counting the train circularly shifted
    by ``+lag`` in the original windows, so a shift null recounts by moving the few windows rather than the
    many spikes.

    Parameters
    ----------
    spike_seconds (np.ndarray)
        Spike times in seconds, ascending, within ``[0, duration)``.
    left_edges (np.ndarray)
        Window start times in seconds, any real values; taken modulo ``duration``.
    width (float)
        Window width in seconds, below ``duration``.
    duration (float)
        Session duration in seconds.

    Returns
    -------
    counts (np.ndarray)
        Count per window.
    """

    times = np.asarray(spike_seconds, dtype=np.float64)
    left = np.mod(np.asarray(left_edges, dtype=np.float64), duration)
    counts = counts_in_windows(times, left, width)
    wrapping = left + width > duration
    if np.any(wrapping):
        # spikes in [left, duration) plus spikes in [0, left + width - duration)
        counts[wrapping] = ((np.searchsorted(times, duration, side="left")
                             - np.searchsorted(times, left[wrapping], side="left"))
                            + np.searchsorted(times, left[wrapping] + width - duration, side="left")
                            - np.searchsorted(times, 0.0, side="left")).astype(np.float64)
    return counts


def window_counts(spike_times: list, events: dict, pre_offset: float, width: float,
                  rows: np.ndarray | None = None, lags: np.ndarray | None = None) -> np.ndarray:
    """
    Description
    -----------
    Every member's spike count in the analysis window around the day's USVs (or the given rows of them),
    with the option of counting each member's train circularly shifted by a lag per session.

    The window is ``[onset - pre_offset, onset - pre_offset + width)``, counted by the same lookup the
    per-unit assembler uses, so a member's unshifted row equals the counts its own result file stores. A
    shifted count moves the windows by ``-lag`` on the session's circle (:func:`wrapped_window_counts`),
    which is the count of the train shifted by ``+lag``.

    Parameters
    ----------
    spike_times (list)
        Output of :func:`day_spike_times`.
    events (dict)
        Output of :func:`assemble_day_vocalizations`.
    pre_offset (float)
        How far before onset the window starts, in seconds.
    width (float)
        Window width in seconds.
    rows (np.ndarray | None)
        Event rows to count (indices into the events); None counts every event.
    lags (np.ndarray | None)
        ``(n_units, n_sessions)`` shift of each member's train in each session, in seconds; None counts the
        trains as recorded.

    Returns
    -------
    counts (np.ndarray)
        ``(n_units, n_rows)`` spike counts.
    """

    starts = np.asarray(events["vocalization_start"], dtype=np.float64)
    session_index = np.asarray(events["session_index"])
    rows = np.arange(starts.size) if rows is None else np.asarray(rows, dtype=np.int64)
    counts = np.zeros((len(spike_times), rows.size), dtype=np.float64)
    for slot, session_id in enumerate(events["session_ids"]):
        where = np.flatnonzero(session_index[rows] == slot)
        if where.size == 0:
            continue
        left = starts[rows[where]] - pre_offset
        duration = events["per_session"][session_id]["duration_seconds"]
        for row, per_session in enumerate(spike_times):
            if lags is None:
                counts[row, where] = counts_in_windows(per_session[slot], left, width)
            else:
                counts[row, where] = wrapped_window_counts(per_session[slot], left - lags[row, slot], width, duration)
    return counts


def day_spike_counts(members: list, events: dict, data_root: str, pre_offset: float,
                     width: float) -> tuple[np.ndarray, np.ndarray]:
    """
    Description
    -----------
    Every member's spike count in the analysis window around every USV of the day, and its spike total
    per session.

    The window is ``[onset - pre_offset, onset - pre_offset + width)``, counted by the same lookup the
    per-unit assembler uses, so a member's row equals the counts its own result file stores.

    Parameters
    ----------
    members (list)
        The population's cohort records (:func:`population_units`).
    events (dict)
        Output of :func:`assemble_day_vocalizations`.
    data_root (str)
        The ``Data`` root.
    pre_offset (float)
        How far before onset the window starts, in seconds.
    width (float)
        Window width in seconds.

    Returns
    -------
    counts (np.ndarray)
        ``(n_units, n_events)`` spike counts.
    spikes_per_session (np.ndarray)
        ``(n_units, n_sessions)`` spikes in each session's whole recording.
    """

    spike_times = day_spike_times(members, events["session_ids"], data_root)
    counts = window_counts(spike_times, events, pre_offset, width)
    spikes_per_session = np.array([[int(train.size) for train in per_session] for per_session in spike_times],
                                  dtype=np.int64).reshape(len(members), len(events["session_ids"]))
    return counts, spikes_per_session


def day_control_outputs(events: dict, per_session: dict, settings: dict, held_out_day: str) -> dict:
    """
    Description
    -----------
    Both cohort behaviour controls applied to a day's USVs from the fold that did not see that day: the
    torus control's predicted position and the categorical control's base-rate-free log evidence, each
    on its own frozen features.

    The history length is ``floor(history_pre_seconds x fps)`` at each session's own camera rate, and
    the day's sessions must agree on it, as the controls' own assembly requires. The USVs kept are those
    with a full history; the two targets keep the same rows since the rule reads only onsets and frame
    counts.

    Parameters
    ----------
    events (dict)
        Output of :func:`assemble_day_vocalizations`.
    per_session (dict)
        Output of :func:`assemble_day_kinematics`.
    settings (dict)
        The whole neural-modeling settings dict.
    held_out_day (str)
        The day, ``YYYYMMDD``; the controls' fold for it must exist.

    Returns
    -------
    control (dict)
        ``kept``, ``n_lags``, ``per_session`` (events offered and kept per session), ``manifold``
        (``predicted_positions`` ``(n_kept, 2)``, ``features``, ``settings_sha256``) and ``multinomial``
        (``log_evidence`` ``(n_kept, n_classes)`` in ``classes`` order, ``classes``, ``features``,
        ``settings_sha256``).
    """

    history_seconds = settings["kinematic_encoding"]["history_pre_seconds"]
    lags = {session_id: int(np.floor(history_seconds * per_session[session_id]["fps"]))
            for session_id in events["session_ids"]}
    distinct = sorted(set(lags.values()))
    if len(distinct) != 1:
        msg = (f"the day's sessions' camera rates give history lengths of {distinct} frames for "
               f"{history_seconds} s; one design cannot hold histories of different lengths.")
        raise ValueError(msg)
    n_lags = distinct[0]

    control: dict = {"n_lags": n_lags}
    kept = None
    for target in VOCAL_TARGETS:
        artifact = load_control_model(settings, target)
        features = reduced_model_features(settings, target)
        history = behaviour_history_design(events, per_session, features, n_lags)
        if kept is None:
            kept = history["kept"]
            control["kept"] = kept
            control["per_session"] = history["per_session"]
        elif not np.array_equal(history["kept"], kept):
            msg = "the two targets kept different USVs; the history rule reads only onsets and frame counts."
            raise ValueError(msg)
        if target == "manifold":
            predicted = control_predictions(artifact, held_out_day, history["behaviour"], settings)
            control[target] = {"predicted_positions": np.asarray(predicted, dtype=np.float64),
                               "features": list(artifact["features"]),
                               "settings_sha256": artifact["settings_sha256"]}
        else:
            evidence = category_control_evidence(artifact, held_out_day, history["behaviour"], settings)
            control[target] = {"log_evidence": np.log(np.maximum(np.asarray(evidence, dtype=np.float64), 1e-300)),
                               "classes": [float(value) for value in np.asarray(artifact["classes"])],
                               "features": list(artifact["features"]),
                               "settings_sha256": artifact["settings_sha256"]}
    return control


def assemble_day(cohort: list, rec_date: int | str, data_root: str, settings: dict) -> dict:
    """
    Description
    -----------
    Everything a day's population decoders read: the day's USVs, the members, every member's spike count
    per USV, and both behaviour controls' held-out-day outputs per USV.

    Parameters
    ----------
    cohort (list)
        The run's cohort records.
    rec_date (int | str)
        The recording day.
    data_root (str)
        The ``Data`` root.
    settings (dict)
        The whole neural-modeling settings dict.

    Returns
    -------
    assembly (dict)
        ``day`` (:func:`day_vocal_sessions`), ``events`` (:func:`assemble_day_vocalizations`),
        ``unit_uids`` and ``units`` (the members' identity fields: ``unit_uid``, ``unit_id``,
        ``brain_area``, ``cluster_group``, ``somatic``), ``dropped`` (``unit_uid -> reason``), ``counts``
        ``(n_units, n_events)``, ``spikes_per_session`` ``(n_units, n_sessions)``, ``window``
        (``pre_offset_seconds``, ``width_seconds``) and ``control`` (:func:`day_control_outputs`).
    """

    window = settings["vocalizations"]["spike_window"]
    day = day_vocal_sessions(cohort, rec_date)
    events = assemble_day_vocalizations(day, data_root, settings, window["pre_offset_seconds"])
    units = population_units(cohort, day)
    counts, spikes_per_session = day_spike_counts(units["members"], events, data_root,
                                                  window["pre_offset_seconds"], window["width_seconds"])
    per_session = assemble_day_kinematics(day, data_root, settings["kinematic_features"])
    control = day_control_outputs(events, per_session, settings, day["rec_date"])
    del per_session
    return {"day": day, "events": events,
            "unit_uids": [record["unit_uid"] for record in units["members"]],
            "units": [{key: record[key] for key in ("unit_uid", "unit_id", "brain_area", "cluster_group", "somatic")}
                      for record in units["members"]],
            "dropped": units["dropped"],
            "counts": counts, "spikes_per_session": spikes_per_session,
            "window": {"pre_offset_seconds": window["pre_offset_seconds"], "width_seconds": window["width_seconds"]},
            "control": control}


def check_assembly_against_unit(assembly: dict, artifact: dict, position_tolerance: float,
                                evidence_tolerance: float, torus_period: float) -> dict:
    """
    Description
    -----------
    Compare a member's rows of a day assembly with what the unit's own result file stores: the USVs
    (onsets, offsets, positions, categories) and spike counts of its occurrence section, and the kept
    rows and control outputs of its two nested sections.

    Every one of these was computed by the per-unit pipeline from the same data, so an exact match of the
    USVs and counts, and a match within floating tolerance of the control outputs, says the day assembly
    reproduces the per-unit path member by member.

    Parameters
    ----------
    assembly (dict)
        Output of :func:`assemble_day`.
    artifact (dict)
        The unit's result file (``read_unit_artifact``).
    position_tolerance (float)
        Largest absolute difference allowed between a rebuilt torus-control prediction and the stored
        one (both float64 through one code path; ``assembly.control_position_tolerance``).
    evidence_tolerance (float)
        Largest absolute difference allowed between a rebuilt categorical log evidence and the stored
        one, which is kept in float32 (``assembly.control_evidence_tolerance``).
    torus_period (float)
        Per-axis wrap period of the torus (``vocalizations.torus_period``), so predictions on either
        side of the wrap seam are compared by distance.

    Returns
    -------
    report (dict)
        ``unit_uid``, ``passed``, and one entry per check (``usv_events``, ``counts``, ``kept``,
        ``control_manifold``, ``control_multinomial``) holding ``checked`` (whether the stored section
        allowed it), ``passed`` and, where numeric, ``max_abs_diff`` (the torus positions' largest
        wrapped distance).
    """

    identity = artifact["identity"]
    unit_uid = identity["unit_uid"]
    report: dict = {"unit_uid": unit_uid, "member": unit_uid in assembly["unit_uids"]}
    if not report["member"]:
        report["passed"] = False
        return report
    row = assembly["unit_uids"].index(unit_uid)
    events = assembly["events"]
    checks: dict = {}

    occurrence = artifact["vocal_occurrence"]
    if "usv_events" in occurrence:
        usv = occurrence["usv_events"]
        same_sessions = list(identity["vocal_sessions"]) == list(events["session_ids"])
        same_usvs = (same_sessions
                     and np.array_equal(np.asarray(usv["session_index"]), np.asarray(events["session_index"]))
                     and np.array_equal(np.asarray(usv["onset_seconds"]), np.asarray(events["vocalization_start"]))
                     and np.array_equal(np.asarray(usv["offset_seconds"]), np.asarray(events["vocalization_stop"]))
                     and np.array_equal(np.asarray(usv["positions"]), np.asarray(events["positions"]))
                     and np.array_equal(np.asarray(usv["category"]), np.asarray(events["category_labels"]),
                                        equal_nan=True))
        checks["usv_events"] = {"checked": True, "passed": bool(same_usvs)}
        stored_counts = np.asarray(usv["counts"], dtype=np.float64)
        same_counts = (stored_counts.shape == assembly["counts"][row].shape
                       and np.array_equal(stored_counts, assembly["counts"][row]))
        checks["counts"] = {"checked": True, "passed": bool(same_counts),
                            "max_abs_diff": (float(np.max(np.abs(stored_counts - assembly["counts"][row])))
                                             if stored_counts.shape == assembly["counts"][row].shape
                                             else float("nan"))}
    else:
        checks["usv_events"] = {"checked": False, "passed": True}
        checks["counts"] = {"checked": False, "passed": True}

    control = assembly["control"]
    manifold = artifact["nested_vocal_decoding_manifold"]
    if "control_predicted_positions" in manifold:
        same_kept = np.array_equal(np.asarray(manifold["kept"]), np.asarray(control["kept"]))
        checks["kept"] = {"checked": True, "passed": bool(same_kept)}
        stored = np.asarray(manifold["control_predicted_positions"], dtype=np.float64)
        rebuilt = control["manifold"]["predicted_positions"]
        if same_kept and stored.shape == rebuilt.shape:
            # Torus coordinates: a prediction just across the wrap seam differs by nearly a period in raw
            # coordinates and by almost nothing in distance.
            raw = np.abs(stored - rebuilt)
            wrapped = np.minimum(raw, torus_period - raw)
            difference = float(np.max(wrapped)) if stored.size else 0.0
            checks["control_manifold"] = {"checked": True, "passed": difference <= position_tolerance,
                                          "max_abs_diff": difference}
        else:
            checks["control_manifold"] = {"checked": True, "passed": False, "max_abs_diff": float("nan")}
    else:
        checks["kept"] = {"checked": False, "passed": True}
        checks["control_manifold"] = {"checked": False, "passed": True}

    multinomial = artifact["nested_vocal_decoding_multinomial"]
    if "control_log_evidence" in multinomial:
        same_kept = np.array_equal(np.asarray(multinomial["kept"]), np.asarray(control["kept"]))
        classes = control["multinomial"]["classes"]
        columns = [classes.index(float(value)) for value in multinomial["categories"]]
        labelled = np.asarray(multinomial["labelled"], dtype=bool)
        stored = np.asarray(multinomial["control_log_evidence"], dtype=np.float64)
        rebuilt = control["multinomial"]["log_evidence"]
        if same_kept and labelled.size == rebuilt.shape[0] and stored.shape == (int(labelled.sum()), len(columns)):
            difference = float(np.max(np.abs(stored - rebuilt[labelled][:, columns]))) if stored.size else 0.0
            checks["control_multinomial"] = {"checked": True, "passed": difference <= evidence_tolerance,
                                             "max_abs_diff": difference}
        else:
            checks["control_multinomial"] = {"checked": True, "passed": False, "max_abs_diff": float("nan")}
    else:
        checks["control_multinomial"] = {"checked": False, "passed": True}

    report.update(checks)
    report["passed"] = all(check["passed"] for check in checks.values())
    report["n_checked"] = int(sum(1 for check in checks.values() if check["checked"]))
    return report


def population_members(table: pls.DataFrame, assembly: dict, population_settings: dict) -> dict:
    """
    Description
    -----------
    The populations of a day, as member rows of its assembly: each consolidation category whole, and the
    categories with a content branch restricted to the members that meet it.

    The category is the consolidation table's; a content-branch member is one whose
    ``populations.content_branch_columns[category]`` entry contains
    ``populations.content_branch_token``. Every member must have a table row with a category, since a
    member of an assembly is a corrected multi-session unit of the run.

    Parameters
    ----------
    table (pls.DataFrame)
        The consolidation's ``neural_cohort_table.csv``.
    assembly (dict)
        Output of :func:`assemble_day`.
    population_settings (dict)
        The population settings; ``populations`` is read.

    Returns
    -------
    members (dict)
        ``population name -> member rows`` (indices into ``assembly["unit_uids"]``), the whole categories
        under their names and the content-branch subsets as ``"<category> (content)"``, every listed
        category present even when empty.
    """

    populations = population_settings["populations"]
    unit_uids = list(assembly["unit_uids"])
    rows = table.filter(pls.col("unit_uid").is_in(unit_uids))
    missing = sorted(set(unit_uids) - set(rows["unit_uid"].to_list()))
    if missing:
        msg = f"{len(missing)} members have no row in the consolidation table, e.g. {missing[:3]}."
        raise ValueError(msg)
    category_of = dict(zip(rows["unit_uid"].to_list(), rows["category"].to_list(), strict=True))
    uncategorised = sorted(uid for uid, category in category_of.items() if category is None)
    if uncategorised:
        msg = f"{len(uncategorised)} members carry no category, e.g. {uncategorised[:3]}."
        raise ValueError(msg)
    token = populations["content_branch_token"]
    members: dict = {}
    for category in populations["categories"]:
        members[category] = np.asarray([row for row, uid in enumerate(unit_uids) if category_of[uid] == category],
                                       dtype=np.int64)
        if category in populations["content_branch_categories"]:
            column = populations["content_branch_columns"][category]
            marks = dict(zip(rows["unit_uid"].to_list(), rows[column].fill_null("").to_list(), strict=True))
            members[f"{category} (content)"] = np.asarray(
                [row for row, uid in enumerate(unit_uids) if category_of[uid] == category and token in marks[uid]],
                dtype=np.int64)
    return members


def population_design(assembly: dict, unit_rows: np.ndarray, sigma_floor: float) -> dict:
    """
    Description
    -----------
    The nested design of a population: the torus control's prediction embedded as four columns, and one
    column per member, its spike count per USV z-scored within each session.

    The within-session standardisation does two jobs, neither about information: a raw count carries a
    session label through rate drift, and the ridge is scale-dependent. The spread is floored by
    ``sigma_floor``, as the per-unit nested design floors it, so a member silent in a session gives a
    constant column there rather than an enormous z. Rows are the USVs with a full behavioural history
    (the assembly's ``kept``), the ones the control predicts for.

    Parameters
    ----------
    assembly (dict)
        Output of :func:`assemble_day`.
    unit_rows (np.ndarray)
        Member rows (indices into ``assembly["unit_uids"]``); may be empty.
    sigma_floor (float)
        Floor on the per-session count spread (``nested_vocal_decoding.sigma_floor``).

    Returns
    -------
    design (dict)
        ``behaviour`` ``(n, 4)``, ``neural`` ``(n, n_units)``, ``counts`` ``(n_units, n)`` (the raw counts
        the columns were standardised from), ``positions``, ``session_index``, ``recording_index``,
        ``region_labels``, ``feature_names``, ``kept``, ``unit_rows`` and ``event_times``, in the shape the
        nested module's fit and scorers read.
    """

    kept = np.asarray(assembly["control"]["kept"], dtype=np.int64)
    events = assembly["events"]
    unit_rows = np.asarray(unit_rows, dtype=np.int64)
    session_index = np.asarray(events["session_index"])[kept]
    counts = np.asarray(assembly["counts"], dtype=np.float64)[unit_rows][:, kept]
    return {"behaviour": torus_embedding(np.asarray(assembly["control"]["manifold"]["predicted_positions"],
                                                    dtype=np.float64)),
            "neural": standardized_counts(counts, session_index, sigma_floor),
            "counts": counts,
            "positions": np.asarray(events["positions"], dtype=np.float64)[kept],
            "session_index": session_index,
            "recording_index": session_index,
            "region_labels": np.asarray(events["category_labels"], dtype=np.float64)[kept],
            "feature_names": list(EMBEDDING_COLUMNS),
            "kept": kept, "unit_rows": unit_rows,
            "event_times": np.asarray(events["vocalization_start"], dtype=np.float64)[kept]}


def standardized_counts(counts: np.ndarray, session_index: np.ndarray, sigma_floor: float) -> np.ndarray:
    """
    Description
    -----------
    The member columns of a population design: each member's counts z-scored within each session, the
    spread floored.

    Parameters
    ----------
    counts (np.ndarray)
        ``(n_units, n_events)`` spike counts.
    session_index (np.ndarray)
        ``(n_events,)`` session slot of each event.
    sigma_floor (float)
        Floor on the per-session count spread (``nested_vocal_decoding.sigma_floor``).

    Returns
    -------
    neural (np.ndarray)
        ``(n_events, n_units)`` standardised columns.
    """

    counts = np.asarray(counts, dtype=np.float64)
    session_index = np.asarray(session_index)
    neural = np.empty((counts.shape[1], counts.shape[0]), dtype=np.float64)
    for session in np.unique(session_index):
        rows = session_index == session
        centre = counts[:, rows].mean(axis=1)
        spread = np.maximum(counts[:, rows].std(axis=1), sigma_floor)
        neural[rows] = ((counts[:, rows] - centre[:, None]) / spread[:, None]).T
    return neural


def ridged_neural_columns(neural: np.ndarray, l2_reg: float, base_l2_reg: float) -> np.ndarray:
    """
    Description
    -----------
    The member columns scaled so that the estimator's uniform ridge ``base_l2_reg`` acts on them as a
    ridge of ``l2_reg``.

    A ridge penalises the squared coefficients; dividing a column by ``sqrt(l2_reg / base_l2_reg)``
    multiplies its coefficient by that factor for the same prediction, so the uniform penalty on the scaled
    coefficient equals ``l2_reg`` on the original one. The member columns carry no smoothness penalty, so
    this is exact, and the control's four columns are untouched: they keep the nested decoding's ridge,
    which keeps the reduced model independent of the population being decoded.

    Parameters
    ----------
    neural (np.ndarray)
        ``(n, n_units)`` z-scored member columns.
    l2_reg (float)
        The ridge wanted on the member columns; must be positive.
    base_l2_reg (float)
        The estimator's uniform ridge (``nested_vocal_decoding.l2_reg``); must be positive.

    Returns
    -------
    scaled (np.ndarray)
        ``(n, n_units)`` scaled columns.
    """

    if l2_reg <= 0.0 or base_l2_reg <= 0.0:
        msg = f"the ridges must be positive; got {l2_reg} on the members and {base_l2_reg} as the base."
        raise ValueError(msg)
    return np.asarray(neural, dtype=np.float64) / np.sqrt(l2_reg / base_l2_reg)


def population_scores(design: dict, nested: dict, l2_reg: float, reduced_predicted: np.ndarray | None = None) -> dict:
    """
    Description
    -----------
    The population's added score at one fixed ridge on the member columns: full (control plus every
    member) over reduced (the control alone), pooled over the day's leave-one-session-out folds, beside
    what the control itself adds over no behaviour.

    Reuses the nested module's fit and scorers, so a population of one member at the nested decoding's
    ridge is exactly that unit's point-regression descriptor. The reduced model does not depend on the
    population or its ridge, so a caller decoding several populations of a day hands its predictions in
    once.

    Parameters
    ----------
    design (dict)
        Output of :func:`population_design`.
    nested (dict)
        The ``nested_vocal_decoding`` block with the torus period merged in (``nested_settings``).
    l2_reg (float)
        The ridge on the member columns (:func:`ridged_neural_columns`).
    reduced_predicted (np.ndarray | None)
        The reduced model's pooled held-out predictions (``reduced_predictions``), or None to fit them.

    Returns
    -------
    scores (dict)
        ``nested_scores`` output (``added``, ``reduced``, ``full``, ``per_fold``,
        ``min_leave_one_fold_out``, ``n_events``, ``n_regions_scored``) plus ``no_behaviour``,
        ``behaviour_over_no_behaviour``, ``l2_reg`` and ``n_units``.
    """

    reduced = reduced_predictions(design, nested, 1) if reduced_predicted is None else reduced_predicted
    scores = nested_scores(design, nested, 1, neural=ridged_neural_columns(design["neural"], l2_reg, nested["l2_reg"]),
                           reduced_predicted=reduced)
    scores["no_behaviour"] = pooled_macro_score(no_behaviour_predictions(design, nested, 1), design["positions"],
                                                design["region_labels"], nested)
    scores["behaviour_over_no_behaviour"] = scores["reduced"] - scores["no_behaviour"]
    scores["l2_reg"] = float(l2_reg)
    scores["n_units"] = int(design["neural"].shape[1])
    return scores


def tuned_population_scores(design: dict, nested: dict, ridge_grid: list, single_session_blocks: int) -> dict:
    """
    Description
    -----------
    The population's added score with the ridge tuned per fold: for each held-out session, every grid
    value is scored by an inner rotation over the training sessions on the same added score, the best is
    kept, and the held-out session is predicted at it.

    The inner criterion is the reported statistic itself, the pooled added macro von Mises log-score with
    its concentration fitted on the inner pooled residuals. The ridge acts on the member columns alone
    (:func:`ridged_neural_columns`), so the reduced predictions are fitted once per split. Ties go to the
    larger ridge. A fold whose inner curve is entirely undefined (no region clearing the minimum on any
    inner split) takes the middle of the grid and is flagged.

    Parameters
    ----------
    design (dict)
        Output of :func:`population_design`.
    nested (dict)
        The ``nested_vocal_decoding`` block with the torus period merged in.
    ridge_grid (list)
        Ridge values to choose among (``decoder.ridge_grid``).
    single_session_blocks (int)
        Blocks a single training session is cut into for its inner rotation (``cohort.single_session_blocks``).

    Returns
    -------
    scores (dict)
        ``added``, ``reduced``, ``full``, ``no_behaviour``, ``behaviour_over_no_behaviour``, ``per_fold``
        (held-out slot, events, the chosen ridge, its inner curve and whether it was tuned),
        ``min_leave_one_fold_out``, ``ridges``, ``n_events`` and ``n_units``.
    """

    grid = [float(value) for value in ridge_grid]
    if not grid:
        msg = "the ridge grid is empty."
        raise ValueError(msg)
    behaviour, neural = design["behaviour"], design["neural"]
    scaled = {l2_reg: ridged_neural_columns(neural, l2_reg, nested["l2_reg"]) for l2_reg in grid}
    positions, regions = design["positions"], design["region_labels"]
    session_index = np.asarray(design["session_index"])
    sessions = sorted({int(s) for s in session_index})
    if len(sessions) < 2:
        msg = f"tuned_population_scores needs at least two sessions for leave-one-session-out; got {len(sessions)}."
        raise ValueError(msg)
    rows_by_session = {s: np.flatnonzero(session_index == s) for s in sessions}
    weights = inverse_region_frequency_weights(regions)
    n_features = len(design["feature_names"])

    def pooled(predictions: np.ndarray, rows: np.ndarray, block: dict) -> float:
        """The pooled macro score over the given rows."""
        return pooled_macro_score(predictions[rows], positions[rows], regions[rows], block)

    predicted_reduced = np.full_like(positions, np.nan)
    predicted_full = np.full_like(positions, np.nan)
    per_fold = []
    for held_out in sessions:
        train_sessions = [s for s in sessions if s != held_out]
        test = rows_by_session[held_out]
        train = np.concatenate([rows_by_session[s] for s in train_sessions])
        splits = inner_rotation_splits(train_sessions, rows_by_session, design["event_times"], single_session_blocks)
        scored = (np.concatenate([inner_test for _inner_train, inner_test in splits]) if splits
                  else np.empty(0, dtype=np.int64))
        inner_reduced = np.full_like(positions, np.nan)
        for inner_train, inner_test in splits:
            inner_reduced[inner_test] = _fit_predict(behaviour, None, positions, weights, inner_train, inner_test,
                                                     1, n_features, nested)
        reduced_inner = pooled(inner_reduced, scored, nested) if scored.size else float("nan")
        curve: dict = {}
        for l2_reg in grid:
            inner_full = np.full_like(positions, np.nan)
            for inner_train, inner_test in splits:
                inner_full[inner_test] = _fit_predict(behaviour, scaled[l2_reg], positions, weights, inner_train,
                                                      inner_test, 1, n_features, nested)
            curve[l2_reg] = (pooled(inner_full, scored, nested) - reduced_inner if scored.size else float("nan"))
        finite = {l2_reg: value for l2_reg, value in curve.items() if np.isfinite(value)}
        if finite:
            best = max(finite.values())
            chosen = max(l2_reg for l2_reg, value in finite.items() if value == best)
        else:
            chosen = grid[len(grid) // 2]
        predicted_reduced[test] = _fit_predict(behaviour, None, positions, weights, train, test, 1, n_features, nested)
        predicted_full[test] = _fit_predict(behaviour, scaled[chosen], positions, weights, train, test, 1, n_features,
                                            nested)
        per_fold.append({"held_out": held_out, "n_events": int(test.size), "l2_reg": chosen,
                         "inner_curve": curve, "tuned": bool(finite)})

    everything = np.arange(positions.shape[0])
    reduced_score = pooled(predicted_reduced, everything, nested)
    full_score = pooled(predicted_full, everything, nested)
    no_behaviour = pooled_macro_score(no_behaviour_predictions(design, nested, 1), positions, regions, nested)
    dropped = []
    for fold in per_fold:
        fold_rows = rows_by_session[fold["held_out"]]
        rest = np.flatnonzero(session_index != fold["held_out"])
        fold["added"] = pooled(predicted_full, fold_rows, nested) - pooled(predicted_reduced, fold_rows, nested)
        dropped.append(pooled(predicted_full, rest, nested) - pooled(predicted_reduced, rest, nested))
    return {"added": full_score - reduced_score, "reduced": reduced_score, "full": full_score,
            "no_behaviour": no_behaviour, "behaviour_over_no_behaviour": reduced_score - no_behaviour,
            "per_fold": per_fold, "min_leave_one_fold_out": finite_min_or_nan(dropped),
            "ridges": [fold["l2_reg"] for fold in per_fold],
            "n_events": int(positions.shape[0]), "n_units": int(neural.shape[1])}


def finite_min_or_nan(values: list) -> float:
    """
    Description
    -----------
    The smallest finite value of a list, NaN when there is none.

    Parameters
    ----------
    values (list)
        The values.

    Returns
    -------
    minimum (float)
        The smallest finite value, or NaN.
    """

    finite = [float(value) for value in values if np.isfinite(value)]
    return min(finite) if finite else float("nan")


def ridge_probe(assembly: dict, members: dict, settings: dict, population_settings: dict) -> dict:
    """
    Description
    -----------
    The one-day ridge probe: every population of the day decoded at the shipped ridge
    (``decoder.l2_reg``), at every ridge of the grid, and with the ridge tuned per fold. The fixed
    ridge is the policy; the grid curve is its descriptor and the tuned result its robustness arm.

    A population without members is recorded as empty rather than decoded.

    Parameters
    ----------
    assembly (dict)
        Output of :func:`assemble_day`.
    members (dict)
        Output of :func:`population_members`.
    settings (dict)
        The whole neural-modeling settings dict; ``nested_vocal_decoding``, ``vocalizations`` and
        ``cohort.single_session_blocks`` are read.
    population_settings (dict)
        The population settings; ``decoder.l2_reg`` and ``decoder.ridge_grid`` are read.

    Returns
    -------
    probe (dict)
        ``population -> {"n_units", "l2_reg", "fixed": {l2_reg: population_scores(...)},
        "tuned": tuned_population_scores(...)}`` with ``l2_reg`` the shipped ridge (always among the
        ``fixed`` keys), or ``{"n_units": 0}`` for an empty population.
    """

    nested = nested_settings(settings)
    shipped = float(population_settings["decoder"]["l2_reg"])
    grid = sorted({float(value) for value in population_settings["decoder"]["ridge_grid"]} | {shipped})
    blocks = int(settings["cohort"]["single_session_blocks"])
    probe: dict = {}
    reduced = None
    for name, unit_rows in members.items():
        if np.asarray(unit_rows).size == 0:
            probe[name] = {"n_units": 0}
            continue
        design = population_design(assembly, unit_rows, nested["sigma_floor"])
        # The reduced model is the control alone, the same for every population of the day.
        if reduced is None:
            reduced = reduced_predictions(design, nested, 1)
        probe[name] = {"n_units": int(np.asarray(unit_rows).size), "l2_reg": shipped,
                       "fixed": {l2_reg: population_scores(design, nested, l2_reg, reduced) for l2_reg in grid},
                       "tuned": tuned_population_scores(design, nested, grid, blocks)}
    return probe


def probe_rows(rec_date: str, probe: dict) -> list:
    """
    Description
    -----------
    One flat row per population and ridge policy of a probe, for its table.

    Parameters
    ----------
    rec_date (str)
        The recording day.
    probe (dict)
        Output of :func:`ridge_probe`.

    Returns
    -------
    rows (list)
        Dicts with the day, the population, its size, the policy (a ridge value, or ``"tuned"`` with the
        per-fold ridges), whether that row is the shipped ridge, and the added, reduced, full and
        no-behaviour scores with the leave-one-fold-out minimum and the fold count.
    """

    rows = []
    for name, entry in probe.items():
        if entry["n_units"] == 0:
            rows.append({"rec_date": rec_date, "population": name, "n_units": 0, "policy": "none", "ridges": "",
                         "shipped": False, "added": float("nan"), "reduced": float("nan"), "full": float("nan"),
                         "no_behaviour": float("nan"), "min_leave_one_fold_out": float("nan"), "n_folds": 0,
                         "n_events": 0})
            continue
        for l2_reg, scores in entry["fixed"].items():
            rows.append({"rec_date": rec_date, "population": name, "n_units": entry["n_units"],
                         "policy": f"{l2_reg:g}", "ridges": "", "shipped": l2_reg == entry["l2_reg"],
                         "added": scores["added"], "reduced": scores["reduced"],
                         "full": scores["full"], "no_behaviour": scores["no_behaviour"],
                         "min_leave_one_fold_out": scores["min_leave_one_fold_out"],
                         "n_folds": len(scores["per_fold"]), "n_events": scores["n_events"]})
        tuned = entry["tuned"]
        rows.append({"rec_date": rec_date, "population": name, "n_units": entry["n_units"], "policy": "tuned",
                     "ridges": "|".join(f"{value:g}" for value in tuned["ridges"]), "shipped": False,
                     "added": tuned["added"],
                     "reduced": tuned["reduced"], "full": tuned["full"], "no_behaviour": tuned["no_behaviour"],
                     "min_leave_one_fold_out": tuned["min_leave_one_fold_out"], "n_folds": len(tuned["per_fold"]),
                     "n_events": tuned["n_events"]})
    return rows


def full_predictions(design: dict, neural: np.ndarray, nested: dict, l2_reg: float) -> np.ndarray:
    """
    Description
    -----------
    The full model's held-out predictions over the day's leave-one-session-out folds, at one ridge on the
    member columns.

    Parameters
    ----------
    design (dict)
        Output of :func:`population_design`; its ``behaviour``, ``positions``, ``region_labels``,
        ``session_index`` and ``feature_names`` are read.
    neural (np.ndarray)
        ``(n_events, n_units)`` standardised member columns (:func:`standardized_counts`).
    nested (dict)
        The ``nested_vocal_decoding`` block with the torus period merged in (``nested_settings``).
    l2_reg (float)
        The ridge on the member columns (:func:`ridged_neural_columns`).

    Returns
    -------
    predicted (np.ndarray)
        ``(n_events, 2)`` held-out torus predictions.
    """

    scaled = ridged_neural_columns(neural, l2_reg, nested["l2_reg"])
    positions, regions = design["positions"], design["region_labels"]
    session_index = np.asarray(design["session_index"])
    sessions = sorted({int(s) for s in session_index})
    if len(sessions) < 2:
        msg = f"full_predictions needs at least two sessions for leave-one-session-out; got {len(sessions)}."
        raise ValueError(msg)
    weights = inverse_region_frequency_weights(regions)
    n_features = len(design["feature_names"])
    predicted = np.full_like(positions, np.nan)
    for held_out in sessions:
        test = np.flatnonzero(session_index == held_out)
        train = np.flatnonzero(session_index != held_out)
        predicted[test] = _fit_predict(design["behaviour"], scaled, positions, weights, train, test, 1, n_features,
                                       nested)
    return predicted


def added_over_reduced(design: dict, neural: np.ndarray, nested: dict, l2_reg: float, reduced_score: float) -> float:
    """
    Description
    -----------
    The added pooled macro score of the full model over a reduced score computed once: the one number a
    null draw or a matched draw needs.

    Parameters
    ----------
    design (dict)
        Output of :func:`population_design`.
    neural (np.ndarray)
        ``(n_events, n_units)`` standardised member columns.
    nested (dict)
        The ``nested_vocal_decoding`` block with the torus period merged in.
    l2_reg (float)
        The ridge on the member columns.
    reduced_score (float)
        The reduced model's pooled macro score on the same rows.

    Returns
    -------
    added (float)
        Full minus reduced, in nats per USV.
    """

    predicted = full_predictions(design, neural, nested, l2_reg)
    return pooled_macro_score(predicted, design["positions"], design["region_labels"], nested) - reduced_score


def spikes_per_usv(counts: np.ndarray) -> float:
    """
    Description
    -----------
    The population's spike budget per USV: the mean over events of the summed window counts of its members,
    the denominator that turns nats per USV into nats per spike.

    Parameters
    ----------
    counts (np.ndarray)
        ``(n_units, n_events)`` window counts.

    Returns
    -------
    budget (float)
        Mean spikes per USV over the members; NaN with no events.
    """

    counts = np.asarray(counts, dtype=np.float64)
    return float(counts.sum(axis=0).mean()) if counts.size else float("nan")


def nats_per_spike(added: float, budget: float) -> float:
    """
    Description
    -----------
    Added nats per USV divided by the spike budget per USV; NaN when the budget is zero or undefined.

    Parameters
    ----------
    added (float)
        Added score in nats per USV.
    budget (float)
        Output of :func:`spikes_per_usv`.

    Returns
    -------
    value (float)
        Nats per spike.
    """

    return float(added / budget) if np.isfinite(budget) and budget > 0.0 else float("nan")


def session_lags(rng: np.random.Generator, durations: list, guard_seconds: float, n_units: int,
                 common_lag: bool) -> np.ndarray:
    """
    Description
    -----------
    One draw of circular-shift lags, uniform over the project's shift range of each session.

    Parameters
    ----------
    rng (np.random.Generator)
        Seeded generator.
    durations (list)
        Session durations in seconds, in slot order.
    guard_seconds (float)
        Excluded band at both ends of the wrap (``inference.shuffle_guard_seconds``).
    n_units (int)
        Members shifted.
    common_lag (bool)
        True gives every member the same lag within a session (the population's internal correlations
        are kept and only its alignment to the USVs is broken); False gives each member its own lag (the
        noise-correlation diagnostic).

    Returns
    -------
    lags (np.ndarray)
        ``(n_units, n_sessions)`` lags in seconds.
    """

    lags = np.empty((int(n_units), len(durations)), dtype=np.float64)
    for slot, duration in enumerate(durations):
        low, high = shift_range_seconds(float(duration), guard_seconds)
        lags[:, slot] = rng.uniform(low, high) if common_lag else rng.uniform(low, high, size=int(n_units))
    return lags


def shift_null_draws(assembly: dict, spike_times: list, sets: dict, nested: dict, l2_reg: float,
                     reduced_score: float, n_draws: int, guard_seconds: float, seed: int, common_lag: bool) -> dict:
    """
    Description
    -----------
    The within-session circular-shift null of the added score for several populations of one day, under
    the same draws: per draw every member's train is shifted (one lag per session for all members, or one
    per member), the window counts are recounted on the kept USVs, every population's columns are
    re-standardised and its full model refitted, while the control's prediction and the USV positions stay
    as they are.

    Sharing the draws across populations is what makes a difference between two of them (the unique
    contribution of a category) a statistic with a null of its own.

    Parameters
    ----------
    assembly (dict)
        Output of :func:`assemble_day`.
    spike_times (list)
        Output of :func:`day_spike_times` for every member of the assembly, in ``unit_uids`` order.
    sets (dict)
        ``name -> unit_rows`` (indices into ``assembly["unit_uids"]``), the populations to score per draw.
    nested (dict)
        The ``nested_vocal_decoding`` block with the torus period merged in.
    l2_reg (float)
        The ridge on the member columns.
    reduced_score (float)
        The reduced model's pooled macro score on the kept USVs.
    n_draws (int)
        Draws.
    guard_seconds (float)
        Excluded band at both ends of the wrap (``inference.shuffle_guard_seconds``).
    seed (int)
        Seed of the draws; draw ``b`` of stream ``common_lag`` uses ``default_rng([seed, int(common_lag), b])``.
    common_lag (bool)
        See :func:`session_lags`.

    Returns
    -------
    nulls (dict)
        ``name -> (n_draws,)`` added scores under the null, in the order of ``sets``.
    """

    events = assembly["events"]
    kept = np.asarray(assembly["control"]["kept"], dtype=np.int64)
    window = assembly["window"]
    session_index = np.asarray(events["session_index"])[kept]
    durations = [events["per_session"][session_id]["duration_seconds"] for session_id in events["session_ids"]]
    designs = {name: population_design(assembly, rows, nested["sigma_floor"]) for name, rows in sets.items()}
    nulls = {name: np.empty(int(n_draws), dtype=np.float64) for name in sets}
    for draw in range(int(n_draws)):
        rng = np.random.default_rng([int(seed), int(common_lag), draw])
        lags = session_lags(rng, durations, guard_seconds, len(spike_times), common_lag)
        counts = window_counts(spike_times, events, window["pre_offset_seconds"], window["width_seconds"],
                               rows=kept, lags=lags)
        for name, rows in sets.items():
            neural = standardized_counts(counts[np.asarray(rows, dtype=np.int64)], session_index, nested["sigma_floor"])
            nulls[name][draw] = added_over_reduced(designs[name], neural, nested, l2_reg, reduced_score)
    return nulls


def null_summary(observed: float, null: np.ndarray) -> dict:
    """
    Description
    -----------
    An observed statistic read against its null draws.

    Parameters
    ----------
    observed (float)
        The observed statistic.
    null (np.ndarray)
        Its null draws; non-finite draws are dropped.

    Returns
    -------
    summary (dict)
        ``null_mean``, ``null_sd``, ``z``, ``p`` (the empirical one-sided p, ``(exceedances + 1) / (draws +
        1)``), ``at_floor`` and ``n_draws`` (finite draws).
    """

    values = np.asarray(null, dtype=np.float64)
    values = values[np.isfinite(values)]
    p, at_floor = empirical_pvalue(values, observed)
    mean = float(values.mean()) if values.size else float("nan")
    sd = float(values.std(ddof=1)) if values.size > 1 else float("nan")
    z = float((observed - mean) / sd) if np.isfinite(sd) and sd > 0.0 and np.isfinite(observed) else float("nan")
    return {"null_mean": mean, "null_sd": sd, "z": z, "p": float(p), "at_floor": bool(at_floor),
            "n_draws": int(values.size)}


def ablation_sets(members: dict, population_settings: dict) -> dict:
    """
    Description
    -----------
    The populations a day is decoded as: every category and content subset of ``members`` (each alone), the
    union of the non-carrier categories, every member of a listed category (``All``), and ``All`` without
    each category in turn, which with ``All`` gives the category's unique contribution.

    Parameters
    ----------
    members (dict)
        Output of :func:`population_members`.
    population_settings (dict)
        The population settings; ``populations.categories`` and ``populations.non_carrier_categories`` are
        read.

    Returns
    -------
    sets (dict)
        ``name -> unit_rows`` (sorted indices into the assembly's ``unit_uids``), in the order: the entries
        of ``members``, the non-carrier union, ``All``, then ``All without <category>`` per category.
    """

    populations = population_settings["populations"]
    categories = list(populations["categories"])
    non_carriers = list(populations["non_carrier_categories"])
    unknown = [name for name in non_carriers if name not in categories]
    if unknown:
        msg = f"non_carrier_categories {unknown} are not among the categories {categories}."
        raise ValueError(msg)
    sets = {name: np.asarray(rows, dtype=np.int64) for name, rows in members.items()}
    union = np.unique(np.concatenate([sets[name] for name in non_carriers] + [np.empty(0, dtype=np.int64)]))
    sets[non_carrier_name(non_carriers)] = union
    everyone = np.unique(np.concatenate([sets[name] for name in categories] + [np.empty(0, dtype=np.int64)]))
    sets["All"] = everyone
    for name in categories:
        sets[f"All without {name}"] = np.setdiff1d(everyone, sets[name])
    return sets


def non_carrier_name(non_carriers: list) -> str:
    """
    Description
    -----------
    The name of the non-carrier union, derived from the categories it joins.

    Parameters
    ----------
    non_carriers (list)
        ``populations.non_carrier_categories``.

    Returns
    -------
    name (str)
        The categories joined by ``" + "``.
    """

    return " + ".join(non_carriers)


def decode_populations(assembly: dict, spike_times: list, members: dict, settings: dict, population_settings: dict,
                       message_output: Callable = print) -> dict:
    """
    Description
    -----------
    One day's population content decoding at the shipped ridge: every ablation set's added score with its
    spike budget, the common-lag shift null of each and the independent-lag diagnostic, each category's
    unique contribution with its null, and the matched-size and rate-matched curves.

    Parameters
    ----------
    assembly (dict)
        Output of :func:`assemble_day` (possibly after :func:`drop_sessions`).
    spike_times (list)
        Output of :func:`day_spike_times` for every member of the assembly.
    members (dict)
        Output of :func:`population_members`.
    settings (dict)
        The whole neural-modeling settings dict; ``nested_vocal_decoding``, ``vocalizations`` and
        ``inference.shuffle_guard_seconds`` are read.
    population_settings (dict)
        The population settings; ``populations``, ``decoder`` and ``matched`` are read.
    message_output (Callable)
        Where progress lines go.

    Returns
    -------
    decode (dict)
        ``l2_reg``, ``reduced``, ``no_behaviour``, ``behaviour_over_no_behaviour``, ``n_events``,
        ``sets`` (``name -> {"unit_rows", "n_units", "scores" (population_scores output),
        "spikes_per_usv", "nats_per_spike", "common_lag" (null_summary + "null"), "independent_lag"
        (null_summary + "null")}``), ``unique`` (``category -> {"added", "nats_per_spike", "n_units",
        ...null_summary, "null"}``) and ``matched`` (:func:`matched_curves` output).
    """

    nested = nested_settings(settings)
    decoder = population_settings["decoder"]
    l2_reg = float(decoder["l2_reg"])
    guard = float(settings["inference"]["shuffle_guard_seconds"])
    sets = ablation_sets(members, population_settings)
    if sets["All"].size == 0:
        msg = "no member of the day belongs to a listed category; nothing to decode."
        raise ValueError(msg)
    reference = population_design(assembly, sets["All"], nested["sigma_floor"])
    reduced_predicted = reduced_predictions(reference, nested, 1)
    reduced_score = pooled_macro_score(reduced_predicted, reference["positions"], reference["region_labels"], nested)
    no_behaviour = pooled_macro_score(no_behaviour_predictions(reference, nested, 1), reference["positions"],
                                      reference["region_labels"], nested)

    decoded: dict = {}
    for name, rows in sets.items():
        if rows.size == 0:
            decoded[name] = {"unit_rows": rows, "n_units": 0}
            continue
        design = population_design(assembly, rows, nested["sigma_floor"])
        scores = population_scores(design, nested, l2_reg, reduced_predicted)
        budget = spikes_per_usv(design["counts"])
        decoded[name] = {"unit_rows": rows, "n_units": int(rows.size), "scores": scores, "spikes_per_usv": budget,
                         "nats_per_spike": nats_per_spike(scores["added"], budget)}
        message_output(f"  {name} ({rows.size} units): added {scores['added']:+.4f} nats/USV, "
                       f"{decoded[name]['nats_per_spike']:+.5f} nats/spike ({budget:.2f} spikes/USV)")

    occupied = {name: rows for name, rows in sets.items() if rows.size}
    n_draws = int(decoder["null_draws"])
    for key, common_lag in (("common_lag", True), ("independent_lag", False)):
        nulls = shift_null_draws(assembly, spike_times, occupied, nested, l2_reg, reduced_score, n_draws, guard,
                                 int(decoder["seed"]), common_lag)
        for name, null in nulls.items():
            summary = null_summary(decoded[name]["scores"]["added"], null)
            summary["null"] = null
            decoded[name][key] = summary
            message_output(f"  {name} {key}: null {summary['null_mean']:+.4f} +/- {summary['null_sd']:.4f}, "
                           f"z {summary['z']:+.1f}, p {summary['p']:.4g}")

    unique: dict = {}
    for category in population_settings["populations"]["categories"]:
        without = f"All without {category}"
        if sets[category].size == 0 or sets[without].size == 0:
            unique[category] = {"n_units": int(sets[category].size), "added": float("nan"),
                                "nats_per_spike": float("nan")}
            continue
        added = decoded["All"]["scores"]["added"] - decoded[without]["scores"]["added"]
        null = decoded["All"]["common_lag"]["null"] - decoded[without]["common_lag"]["null"]
        summary = null_summary(added, null)
        summary.update({"n_units": int(sets[category].size), "added": added,
                        "nats_per_spike": nats_per_spike(added, decoded[category]["spikes_per_usv"]), "null": null})
        unique[category] = summary
        message_output(f"  unique {category}: {added:+.4f} nats/USV, z {summary['z']:+.1f}, p {summary['p']:.4g}")

    matched = matched_curves(assembly, members, population_settings, nested, l2_reg, reduced_score,
                             np.random.default_rng(int(population_settings["matched"]["seed"])))
    return {"l2_reg": l2_reg, "reduced": reduced_score, "no_behaviour": no_behaviour,
            "behaviour_over_no_behaviour": reduced_score - no_behaviour,
            "n_events": int(reference["positions"].shape[0]), "sets": decoded, "unique": unique, "matched": matched}


def matched_sizes(members: dict, focal: list, min_size: int, size_ratio: float) -> list:
    """
    Description
    -----------
    The population sizes of the matched curves: from ``min_size`` up by the ratio to the smallest
    non-empty focal category of the day, which is included.

    Parameters
    ----------
    members (dict)
        Output of :func:`population_members`.
    focal (list)
        The focal categories (``populations.content_branch_categories``).
    min_size (int)
        Smallest size (``matched.min_size``, at least 1).
    size_ratio (float)
        Growth factor between sizes (``matched.size_ratio``, above 1).

    Returns
    -------
    sizes (list)
        Increasing integers; empty when every focal category is empty or smaller than ``min_size``.
    """

    if min_size < 1 or size_ratio <= 1.0:
        msg = f"matched sizes need min_size >= 1 and size_ratio > 1; got {min_size} and {size_ratio}."
        raise ValueError(msg)
    counts = [int(np.asarray(members[name]).size) for name in focal if np.asarray(members[name]).size]
    if not counts:
        return []
    largest = min(counts)
    sizes: list = []
    size = int(min_size)
    while size < largest:
        sizes.append(size)
        size = max(size + 1, int(np.ceil(size * size_ratio)))
    if largest >= min_size:
        sizes.append(int(largest))
    return sizes


def rate_bins(mean_counts: np.ndarray, n_quantiles: int) -> np.ndarray:
    """
    Description
    -----------
    Each member's rate bin: its mean window count placed among ``n_quantiles`` quantile bins of all the
    day's members.

    Parameters
    ----------
    mean_counts (np.ndarray)
        ``(n_members,)`` mean window count per member over the kept USVs.
    n_quantiles (int)
        Number of bins (``matched.rate_quantiles``, at least 1).

    Returns
    -------
    bins (np.ndarray)
        ``(n_members,)`` bin index in ``0 .. n_quantiles - 1``.
    """

    if n_quantiles < 1:
        msg = f"rate_quantiles must be at least 1; got {n_quantiles}."
        raise ValueError(msg)
    values = np.asarray(mean_counts, dtype=np.float64)
    edges = np.quantile(values, np.linspace(0.0, 1.0, int(n_quantiles) + 1)[1:-1]) if values.size else np.empty(0)
    return np.searchsorted(edges, values, side="right").astype(np.int64)


def rate_matched_draw(rng: np.random.Generator, candidates: np.ndarray, candidate_bins: np.ndarray,
                      reference_bins: np.ndarray, size: int) -> tuple[np.ndarray, int]:
    """
    Description
    -----------
    Draw ``size`` distinct members of a category so that their rate bins follow the reference bins'
    distribution: each pick draws a target bin from the reference and takes an unused candidate in it, or
    in the nearest bin that still has one.

    Parameters
    ----------
    rng (np.random.Generator)
        Seeded generator.
    candidates (np.ndarray)
        Member rows of the category.
    candidate_bins (np.ndarray)
        Their rate bins (:func:`rate_bins`).
    reference_bins (np.ndarray)
        The rate bins of the reference members, drawn from with replacement.
    size (int)
        Members to draw; at most ``candidates.size``.

    Returns
    -------
    drawn (np.ndarray)
        The drawn member rows.
    n_fallback (int)
        Picks that found their target bin exhausted and took the nearest bin instead.
    """

    candidates = np.asarray(candidates, dtype=np.int64)
    if size > candidates.size:
        msg = f"cannot draw {size} distinct members from {candidates.size}."
        raise ValueError(msg)
    unused = np.ones(candidates.size, dtype=bool)
    drawn: list = []
    n_fallback = 0
    targets = rng.choice(np.asarray(reference_bins), size=int(size), replace=True)
    for target in targets:
        available = np.flatnonzero(unused)
        distance = np.abs(candidate_bins[available] - target)
        nearest = available[distance == distance.min()]
        n_fallback += int(distance.min() > 0)
        pick = int(rng.choice(nearest))
        unused[pick] = False
        drawn.append(int(candidates[pick]))
    return np.asarray(drawn, dtype=np.int64), n_fallback


def matched_curves(assembly: dict, members: dict, population_settings: dict, nested: dict, l2_reg: float,
                   reduced_score: float, rng: np.random.Generator) -> dict:
    """
    Description
    -----------
    Added score against population size, category by category, from random subsets of each category at
    every size of :func:`matched_sizes`: plain draws, and rate-matched draws whose members follow the rate
    profile of the focal categories' members, each read in nats per USV and nats per spike.

    Parameters
    ----------
    assembly (dict)
        Output of :func:`assemble_day`.
    members (dict)
        Output of :func:`population_members`.
    population_settings (dict)
        The population settings; ``populations.categories``, ``populations.content_branch_categories`` and
        ``matched`` (``min_size``, ``size_ratio``, ``draws``, ``rate_quantiles``) are read.
    nested (dict)
        The ``nested_vocal_decoding`` block with the torus period merged in.
    l2_reg (float)
        The ridge on the member columns.
    reduced_score (float)
        The reduced model's pooled macro score on the kept USVs.
    rng (np.random.Generator)
        Draws the subsets.

    Returns
    -------
    curves (dict)
        ``sizes``, ``rate_quantiles``, ``reference_bins`` (the focal members' bins), ``n_draws``, and
        ``curves`` (``category -> size -> variant ("plain" | "rate_matched") -> {"added", "nats_per_spike",
        "spikes_per_usv" (arrays over draws), "fallback_share"}``), categories smaller than a size skipped.
    """

    populations = population_settings["populations"]
    matched = population_settings["matched"]
    focal = list(populations["content_branch_categories"])
    sizes = matched_sizes(members, focal, int(matched["min_size"]), float(matched["size_ratio"]))
    n_draws = int(matched["draws"])
    kept = np.asarray(assembly["control"]["kept"], dtype=np.int64)
    counts = np.asarray(assembly["counts"], dtype=np.float64)[:, kept]
    bins = rate_bins(counts.mean(axis=1), int(matched["rate_quantiles"]))
    reference_rows = np.unique(np.concatenate([np.asarray(members[name], dtype=np.int64) for name in focal]
                                              + [np.empty(0, dtype=np.int64)]))
    reference_bins = bins[reference_rows]
    curves: dict = {}
    for category in populations["categories"]:
        rows = np.asarray(members[category], dtype=np.int64)
        curves[category] = {}
        for size in sizes:
            if size > rows.size:
                continue
            per_variant: dict = {}
            for variant in ("plain", "rate_matched"):
                added = np.empty(n_draws, dtype=np.float64)
                budget = np.empty(n_draws, dtype=np.float64)
                fallbacks = 0
                for draw in range(n_draws):
                    if variant == "plain":
                        subset = np.sort(rng.choice(rows, size=size, replace=False))
                    else:
                        subset, n_fallback = rate_matched_draw(rng, rows, bins[rows], reference_bins, size)
                        fallbacks += n_fallback
                    design = population_design(assembly, subset, nested["sigma_floor"])
                    added[draw] = added_over_reduced(design, design["neural"], nested, l2_reg, reduced_score)
                    budget[draw] = spikes_per_usv(design["counts"])
                per_variant[variant] = {"added": added, "spikes_per_usv": budget,
                                        "nats_per_spike": np.array([nats_per_spike(a, b) for a, b in zip(added, budget, strict=True)]),
                                        "fallback_share": (fallbacks / (n_draws * size)
                                                           if variant == "rate_matched" and n_draws * size else 0.0)}
            curves[category][int(size)] = per_variant
    return {"sizes": [int(size) for size in sizes], "rate_quantiles": int(matched["rate_quantiles"]),
            "reference_bins": reference_bins, "n_draws": n_draws, "curves": curves}


def decode_rows(rec_date: str, decode: dict) -> list:
    """
    Description
    -----------
    One flat row per ablation set of a day's decoding, plus one per category's unique contribution.

    Parameters
    ----------
    rec_date (str)
        The recording day (with any session-drop tag).
    decode (dict)
        Output of :func:`decode_populations`.

    Returns
    -------
    rows (list)
        Dicts with the day, the set, its kind (``alone`` or ``unique``), size, added score, spike budget,
        nats per spike, the reduced / full / no-behaviour scores and leave-one-fold-out minimum (alone
        only), and both nulls' mean, sd, z and p (the unique rows carry the common-lag null only).
    """

    rows = []
    for name, entry in decode["sets"].items():
        row = {"rec_date": rec_date, "population": name, "kind": "alone", "n_units": entry["n_units"],
               "n_events": decode["n_events"], "l2_reg": decode["l2_reg"]}
        if entry["n_units"] == 0:
            row.update({"added": float("nan"), "spikes_per_usv": float("nan"), "nats_per_spike": float("nan"),
                        "reduced": decode["reduced"], "full": float("nan"), "no_behaviour": decode["no_behaviour"],
                        "min_leave_one_fold_out": float("nan")})
            for key in ("common_lag", "independent_lag"):
                row.update({f"{key}_null_mean": float("nan"), f"{key}_null_sd": float("nan"), f"{key}_z": float("nan"),
                            f"{key}_p": float("nan"), f"{key}_n_draws": 0})
            rows.append(row)
            continue
        scores = entry["scores"]
        row.update({"added": scores["added"], "spikes_per_usv": entry["spikes_per_usv"],
                    "nats_per_spike": entry["nats_per_spike"], "reduced": scores["reduced"], "full": scores["full"],
                    "no_behaviour": scores["no_behaviour"], "min_leave_one_fold_out": scores["min_leave_one_fold_out"]})
        for key in ("common_lag", "independent_lag"):
            summary = entry[key]
            row.update({f"{key}_null_mean": summary["null_mean"], f"{key}_null_sd": summary["null_sd"],
                        f"{key}_z": summary["z"], f"{key}_p": summary["p"], f"{key}_n_draws": summary["n_draws"]})
        rows.append(row)
    for category, entry in decode["unique"].items():
        row = {"rec_date": rec_date, "population": category, "kind": "unique", "n_units": entry["n_units"],
               "n_events": decode["n_events"], "l2_reg": decode["l2_reg"], "added": entry["added"],
               "spikes_per_usv": float("nan"), "nats_per_spike": entry["nats_per_spike"],
               "reduced": decode["reduced"], "full": float("nan"), "no_behaviour": decode["no_behaviour"],
               "min_leave_one_fold_out": float("nan")}
        has_null = "null_mean" in entry
        row.update({"common_lag_null_mean": entry["null_mean"] if has_null else float("nan"),
                    "common_lag_null_sd": entry["null_sd"] if has_null else float("nan"),
                    "common_lag_z": entry["z"] if has_null else float("nan"),
                    "common_lag_p": entry["p"] if has_null else float("nan"),
                    "common_lag_n_draws": entry["n_draws"] if has_null else 0,
                    "independent_lag_null_mean": float("nan"), "independent_lag_null_sd": float("nan"),
                    "independent_lag_z": float("nan"), "independent_lag_p": float("nan"), "independent_lag_n_draws": 0})
        rows.append(row)
    return rows


def matched_rows(rec_date: str, matched: dict) -> list:
    """
    Description
    -----------
    One flat row per category, size and draw variant of the matched curves, summarising the draws.

    Parameters
    ----------
    rec_date (str)
        The recording day (with any session-drop tag).
    matched (dict)
        Output of :func:`matched_curves`.

    Returns
    -------
    rows (list)
        Dicts with the day, category, size, variant, draw count, the median and quartiles of the added
        score and of nats per spike, the mean spike budget, and the rate-matched fallback share.
    """

    rows = []
    for category, by_size in matched["curves"].items():
        for size, by_variant in by_size.items():
            for variant, entry in by_variant.items():
                added, per_spike = entry["added"], entry["nats_per_spike"]
                rows.append({"rec_date": rec_date, "population": category, "n_units": int(size), "variant": variant,
                             "n_draws": int(added.size),
                             "added_median": float(np.nanmedian(added)) if added.size else float("nan"),
                             "added_q25": float(np.nanquantile(added, 0.25)) if added.size else float("nan"),
                             "added_q75": float(np.nanquantile(added, 0.75)) if added.size else float("nan"),
                             "nats_per_spike_median": (float(np.nanmedian(per_spike)) if per_spike.size
                                                       else float("nan")),
                             "nats_per_spike_q25": (float(np.nanquantile(per_spike, 0.25)) if per_spike.size
                                                    else float("nan")),
                             "nats_per_spike_q75": (float(np.nanquantile(per_spike, 0.75)) if per_spike.size
                                                    else float("nan")),
                             "spikes_per_usv_mean": (float(np.nanmean(entry["spikes_per_usv"]))
                                                     if entry["spikes_per_usv"].size else float("nan")),
                             "fallback_share": float(entry["fallback_share"])})
    return rows


def drop_sessions(assembly: dict, session_ids: list) -> dict:
    """
    Description
    -----------
    A day assembly without some of its sessions: their USVs, counts, control outputs and bookkeeping are
    removed and the remaining sessions re-slotted in order, so a population can be scored with and
    without a session whose repertoire the ``repertoire`` stage flagged.

    Parameters
    ----------
    assembly (dict)
        Output of :func:`assemble_day`.
    session_ids (list)
        Vocal sessions of the day to leave out; every one must be among the day's.

    Returns
    -------
    reduced (dict)
        A new assembly dict of the same shape over the remaining sessions; ``day["vocal_sessions"]``,
        ``events``, ``counts``, ``spikes_per_session`` and ``control`` are filtered, the member list is
        unchanged.
    """

    events = assembly["events"]
    dropped = [str(session_id) for session_id in session_ids]
    unknown = [session_id for session_id in dropped if session_id not in events["session_ids"]]
    if unknown:
        msg = f"sessions {unknown} are not among the day's vocal sessions {events['session_ids']}."
        raise ValueError(msg)
    if not dropped:
        return assembly
    remaining = [session_id for session_id in events["session_ids"] if session_id not in dropped]
    if len(remaining) < 2:
        msg = f"dropping {dropped} leaves {len(remaining)} session(s); a day needs two for leave-one-session-out."
        raise ValueError(msg)
    old_slots = {session_id: slot for slot, session_id in enumerate(events["session_ids"])}
    keep_slots = np.array([old_slots[session_id] for session_id in remaining], dtype=np.int64)
    session_index = np.asarray(events["session_index"])
    keep_event = np.isin(session_index, keep_slots)
    new_slot = {old_slots[session_id]: slot for slot, session_id in enumerate(remaining)}
    new_index_of_old = np.cumsum(keep_event) - 1
    kept = np.asarray(assembly["control"]["kept"], dtype=np.int64)
    kept_mask = keep_event[kept]

    new_events = dict(events)
    for key in ("positions", "category_labels", "region_labels", "vocalization_start", "vocalization_stop"):
        new_events[key] = np.asarray(events[key])[keep_event]
    new_events["session_index"] = np.array([new_slot[int(slot)] for slot in session_index[keep_event]], dtype=np.int64)
    new_events["session_ids"] = remaining
    new_events["per_session"] = {session_id: dict(events["per_session"][session_id], slot=slot)
                                 for slot, session_id in enumerate(remaining)}
    control = dict(assembly["control"])
    control["kept"] = new_index_of_old[kept[kept_mask]]
    control["per_session"] = {session_id: entry for session_id, entry in assembly["control"]["per_session"].items()
                              if session_id in remaining}
    control["manifold"] = dict(assembly["control"]["manifold"],
                               predicted_positions=np.asarray(assembly["control"]["manifold"]["predicted_positions"])[kept_mask])
    control["multinomial"] = dict(assembly["control"]["multinomial"],
                                  log_evidence=np.asarray(assembly["control"]["multinomial"]["log_evidence"])[kept_mask])
    day = dict(assembly["day"], vocal_sessions=remaining)
    return dict(assembly, day=day, events=new_events, counts=np.asarray(assembly["counts"])[:, keep_event],
                spikes_per_session=np.asarray(assembly["spikes_per_session"])[:, keep_slots], control=control)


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
                          categories: list, rng: np.random.Generator) -> dict:
    """
    Description
    -----------
    How similar each session's repertoire is to the pool of the day's other sessions, in the decoder's
    own terms, with the two sampling yardsticks that say what a value means.

    Per session: the Jensen-Shannon divergence between its torus occupancy density and the pool's
    (``js_occupancy``), between its acoustic-category frequencies and the pool's (``js_category``), its
    category counts, the share of its USVs the pool's occupancy mask would exclude (``masked_fraction``),
    its USV count and its partner condition. The ``split_half`` yardstick is the divergence between two
    random halves of the session itself (undefined below two USVs), repeated
    ``repertoire.yardstick_draws`` times -- sampling noise alone, at half the session's count, so it
    over-states the noise of the comparison. The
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
        """The divergence between the occupancy densities of two row sets."""
        return jensen_shannon_divergence(
            occupancy_density(positions[rows_a], grid_positions, bandwidth, period),
            occupancy_density(positions[rows_b], grid_positions, bandwidth, period))

    def category_divergence(rows_a: np.ndarray, rows_b: np.ndarray) -> float:
        """The divergence between the category frequencies of two row sets; NaN when the summaries
        carry no category at all, or one side has no labelled USV."""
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
        # Each random half must hold at least one USV to carry a density.
        if rows.size >= 2:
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
