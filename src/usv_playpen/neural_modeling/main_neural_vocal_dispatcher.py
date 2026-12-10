"""
@author: bartulem
The vocal analyses for one unit, in one job: vocal occurrence, vocalization identity, nested vocal
decoding, then vocal gating. Identity and the nested decoding run on both content targets, the USV's
torus position and its acoustic category, each written as its own section (``<analysis>_<target>``), and
the nested decoding also on the onset axis (``nested_vocal_decoding_onset``);
``vocalizations.vocal_target`` names the one whose identity p-value decides vocal gating.

Each analysis is a single held-out computation per unit whose cost sits in its null, and they run in
order: occurrence and identity score the same USV-grain event set, the nested decoding scores that set
again with behavior as the prior, and gating runs only on a unit whose occurrence or identity p-value
shows tuning. Running them in one job also keeps their read-modify-write section writes from
overlapping; the kinematic-encoding combine step for the same unit must not run at the same time.

Each section stores observed statistics, p-values and full nulls, and no cohort-level verdicts. Every null draw is
seeded by its global index, so draws split across spawned worker processes match a serial run.
Workers are spawned rather than forked because the parent has already run JAX.

Exports :func:`run_vocal` and one ``run_*`` function per analysis, plus the command-line entry point.
"""

from __future__ import annotations

import argparse
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime

import numpy as np

from .behavior_control_model import (
    apply_behavior_control,
    category_control_evidence,
    design_sessions,
    load_control_model,
    onset_control_log_odds,
)
from .deviance_metrics import area_under_roc
from .main_neural_encoding_dispatcher import build_unit_record, load_settings
from .neural_artifacts import read_unit_artifact, write_unit_section
from .neural_category_decoding import (
    category_behavior_tilts,
    category_codes,
    category_context,
    category_gain,
    category_nested_gain,
    decoding_spike_sufficiency,
)
from .neural_design_assembly import (
    assemble_unit_sessions,
    assemble_unit_vocal_events,
    load_unit_spike_frames,
    source_session,
    worker_process_context,
)
from .neural_nested_decoding import (
    NESTED_ONSET_SECTION,
    VOCAL_TARGETS,
    behavior_priors,
    nested_design,
    nested_scores,
    nested_settings,
    no_behavior_predictions,
    onset_nested_design,
    pooled_macro_score,
    posterior_nested_gain,
    reduced_model_features,
    reduced_predictions,
    target_section,
    vocal_target,
)
from .neural_significance import within_session_permutation
from .neural_vocal_decoding import (
    check_identity_null,
    decode_gain,
    decoding_context,
    flagged_descriptors,
    left_tail_anti_alignment,
)
from .neural_vocal_gating import check_settings as check_gating_settings
from .neural_vocal_gating import (
    feature_gating_statistic,
    gating_feature_at_floor,
    gating_null,
    gating_unit_pvalue,
    gating_universe,
    gating_verdict,
    settings_bonferroni_bar,
    should_run_gating,
    vocal_frame_correlations,
)
from .neural_vocal_occurrence import (
    nested_onset_statistic,
    occurrence_context,
    onset_behavior_tilts,
    vocal_occurrence_jitter_null,
    vocal_occurrence_statistic,
)
from .shift_null_inference import escalated_empirical_pvalue

VOCAL_STEPS = ("vocal_occurrence", "vocalization_identity", "nested_vocal_decoding",
               "vocal_gating")

# The steps that run once per target (``VOCAL_TARGETS``), each target written as ``<step>_<target>``.
TARGET_STEPS = ("vocalization_identity", "nested_vocal_decoding")


def step_sections(step: str) -> list:
    """
    Description
    -----------
    The result-file sections one vocal step writes: one per content target for the per-target steps,
    plus the onset section for the nested decoding, else the step's own name. Every writer of a step's
    "not run" payloads and every resume check reads this list, so a step is current only when all of
    its sections are.

    Parameters
    ----------
    step (str)
        One of ``VOCAL_STEPS``.

    Returns
    -------
    sections (list)
        Section names.
    """

    if step not in VOCAL_STEPS:
        msg = f"unknown vocal step {step!r}; choose from {list(VOCAL_STEPS)}"
        raise ValueError(msg)
    if step not in TARGET_STEPS:
        return [step]
    sections = [target_section(step, target) for target in VOCAL_TARGETS]
    if step == "nested_vocal_decoding":
        sections.append(NESTED_ONSET_SECTION)
    return sections


# State handed to each worker once, by the pool initializer, rather than pickled with every task.
_WORKER: dict = {}


def initialize_worker(state: dict) -> None:
    """
    Description
    -----------
    Install a null's inputs in a freshly spawned worker.

    Parameters
    ----------
    state (dict)
        Everything the worker's chunk function reads.

    Returns
    -------
    None
    """

    _WORKER.clear()
    _WORKER.update(state)


def spawn_pool(n_workers: int, state: dict) -> ProcessPoolExecutor:
    """
    Description
    -----------
    A pool of spawned workers, each initialized with ``state``.

    Spawned, not forked: the parent has already run JAX, and forking a process with live threads can
    deadlock the child.

    Parameters
    ----------
    n_workers (int)
        Worker processes.
    state (dict)
        Inputs installed in every worker; must pickle.

    Returns
    -------
    pool (ProcessPoolExecutor)
        The pool, to be used as a context manager.
    """

    return ProcessPoolExecutor(max_workers=n_workers, mp_context=worker_process_context(),
                               initializer=initialize_worker, initargs=(state,))


def parallel_draw_more(pool: ProcessPoolExecutor, chunk_function, n_workers: int):
    """
    Description
    -----------
    A ``draw_more(n)`` that splits draws across a pool and keeps counting.

    Draws are handed out as contiguous index ranges and reassembled in order; a chunk function seeds
    each draw by its global index, so the values match a serial run however the range is split. The
    counter persists across invocations, so a further request (an escalation step, when the ladder is not
    empty) continues where the last one stopped.

    Parameters
    ----------
    pool (ProcessPoolExecutor)
        An initialized pool.
    chunk_function (Callable)
        ``chunk_function(start, n_draws) -> np.ndarray`` of null values.
    n_workers (int)
        Worker count, used only to size chunks.

    Returns
    -------
    draw_more (Callable)
        ``draw_more(n_draws)`` returning the next ``n_draws`` null values.
    """

    drawn = {"count": 0}

    def draw_more(n_draws: int) -> np.ndarray:
        total, start = int(n_draws), drawn["count"]
        if total <= 0:
            return np.empty(0, dtype=np.float64)
        size = max(1, -(-total // (4 * n_workers)))
        starts = list(range(start, start + total, size))
        sizes = [min(size, start + total - first) for first in starts]
        values = np.concatenate(list(pool.map(chunk_function, starts, sizes)))
        drawn["count"] += total
        return values

    return draw_more


def spike_floor_payload(counts: np.ndarray, settings: dict) -> dict | None:
    """
    Description
    -----------
    The "not run" payload of a content decoding (identity or nested, either target) whose scored events
    hold fewer spikes than ``cohort.min_decoding_spikes``, or None when the unit fires enough.

    Below the floor the permutation null still protects the p-value, but the gain is unstable (its
    standard deviation roughly doubles), so the unit is given no statistic rather than a noisy one; the
    spike total and the floor are stored, so the cohort table counts it under its own reason.

    Parameters
    ----------
    counts (np.ndarray)
        Spike count per scored event.
    settings (dict)
        Full neural-modeling settings.

    Returns
    -------
    payload (dict | None)
        ``{"ran": False, "reason": "too_few_spikes", "n_spikes", "threshold"}``, or None.
    """

    sufficiency = decoding_spike_sufficiency(counts, settings)
    if sufficiency["sufficient"]:
        return None
    return {"ran": False, "reason": "too_few_spikes", "n_spikes": sufficiency["n_spikes"],
            "threshold": sufficiency["threshold"]}


def write_not_run(output_directory: str, unit: dict, section: str, payload: dict, settings: dict,
                  message_output=print) -> dict:
    """
    Description
    -----------
    Write a section as not run, report why, and hand the payload back to the step.

    Parameters
    ----------
    output_directory (str)
        Where the unit's result file lives.
    unit (dict)
        The unit record.
    section (str)
        The section name.
    payload (dict)
        The ``{"ran": False, "reason": ...}`` payload.
    settings (dict)
        Full neural-modeling settings.
    message_output (Callable)
        Where progress is reported.

    Returns
    -------
    payload (dict)
        The section as written.
    """

    write_unit_section(output_directory, unit, section, payload, settings)
    message_output(f"  {section} not run: {payload['reason']}"
                   + (f" ({payload['n_spikes']} spikes, floor {payload['threshold']})"
                      if "n_spikes" in payload else ""))
    return payload


def usv_event_keys(events: dict) -> dict:
    """
    Description
    -----------
    The per-USV keys every USV-grain array of the vocal sections is indexed by: the session slot, the
    onset and offset in seconds, the acoustic category and the torus position, in event order. Stored once
    per unit (in the occurrence section), so ``per_event_gain`` and the nested sections' ``kept`` masks
    can be joined to individual USVs without re-assembling the events.

    Parameters
    ----------
    events (dict)
        Output of ``assemble_unit_vocal_events``.

    Returns
    -------
    keys (dict)
        ``session_index``, ``onset_seconds``, ``offset_seconds``, ``category``, ``positions``, ``counts``.
    """

    return {"session_index": np.asarray(events["session_index"]),
            "onset_seconds": np.asarray(events["vocalization_start"], dtype=np.float64),
            "offset_seconds": np.asarray(events["vocalization_stop"], dtype=np.float64),
            "category": np.asarray(events["category_labels"], dtype=np.float64),
            "positions": np.asarray(events["positions"], dtype=np.float64),
            "counts": np.asarray(events["counts"], dtype=np.float64)}


def section_p_and_draws(section: dict, draw_key: str) -> tuple:
    """
    Description
    -----------
    A vocal section's p-value and draw count, as vocal gating reads them: NaN and None for a section
    written as not run (e.g. too few spikes), which gating treats as untuned.

    Parameters
    ----------
    section (dict)
        The section's payload.
    draw_key (str)
        The key holding its draw count (``n_shuffles`` or ``n_permutations``).

    Returns
    -------
    p_and_draws (tuple)
        ``(p, n_draws)``.
    """

    if "ran" in section and not bool(section["ran"]):
        return float("nan"), None
    return float(section["p"]), int(section[draw_key])


def null_z(observed: float, null: np.ndarray) -> float:
    """
    Description
    -----------
    How many null standard deviations the observed value sits above the null mean; NaN for a flat null.

    Parameters
    ----------
    observed (float)
        The observed statistic.
    null (np.ndarray)
        Its null distribution.

    Returns
    -------
    z (float)
        The standardized distance.
    """

    values = np.asarray(null, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size < 2 or not np.isfinite(observed):
        return float("nan")
    spread = float(np.std(values))
    return float((observed - float(np.mean(values))) / spread) if spread > 0 else float("nan")


def vocalization_identity_null_chunk(start: int, n_draws: int) -> np.ndarray:
    """
    Description
    -----------
    Vocalization-identity null draws ``[start, start + n_draws)``: the exact within-session permutation
    of the target, seeded ``seed + draw`` exactly as ``permutation_null`` seeds it. The worker state's
    ``target`` selects the torus decoder or the categorical one.

    Parameters
    ----------
    start (int)
        Global index of the first draw.
    n_draws (int)
        How many draws.

    Returns
    -------
    null (np.ndarray)
        Decode gains under permuted targets.
    """

    state = _WORKER
    values = np.empty(int(n_draws), dtype=np.float64)
    for draw in range(int(n_draws)):
        permutation = within_session_permutation(state["session_index"],
                                                 np.random.default_rng(state["seed"] + start + draw))
        if state["target"] == "multinomial":
            values[draw] = category_gain(state["counts"], state["labels"], state["folds"], state["decoding"],
                                         permutation)["gain"]
        else:
            values[draw] = decode_gain(state["counts"], state["folds"], state["decoding"], permutation)["gain"]
    return values


def vocal_occurrence_null_chunk(start: int, n_draws: int) -> np.ndarray:
    """
    Description
    -----------
    Vocal-occurrence null draws ``[start, start + n_draws)``; see
    ``neural_vocal_occurrence.vocal_occurrence_jitter_null``.

    Parameters
    ----------
    start (int)
        Global index of the first draw.
    n_draws (int)
        How many draws.

    Returns
    -------
    null (np.ndarray)
        Occurrence gains under block-jittered spike trains.
    """

    state = _WORKER
    return vocal_occurrence_jitter_null(state["occurrence_windows"], state["spike_seconds"], state["durations"],
                                        start, n_draws, state["seed"], state["jitter_block_seconds"],
                                        state["folds"], state["axis"], state["crossfit_blocks"])


def posterior_nested_null_chunk(start: int, n_draws: int) -> np.ndarray:
    """
    Description
    -----------
    One worker's share of the nested statistic's null: the exact within-session permutation, with the
    behavior prior traveling with its position.

    A draw re-pairs positions, and the priors built on them, against the counts within each session,
    seeded ``seed + start + draw`` as in the identity chunk; only the neuron's pairing moves.

    Parameters
    ----------
    start (int)
        Global index of this chunk's first draw.
    n_draws (int)
        Draws to produce.

    Returns
    -------
    values (np.ndarray)
        Added scores under permuted pairings.
    """

    state = _WORKER
    values = np.empty(int(n_draws), dtype=np.float64)
    for draw in range(int(n_draws)):
        permutation = within_session_permutation(state["session_index"],
                                                 np.random.default_rng(state["seed"] + start + draw))
        values[draw] = posterior_nested_gain(state["counts"], state["folds"], state["decoding"],
                                             state["priors"], state["kappas"], permutation)["added"]
    return values


def category_nested_null_chunk(start: int, n_draws: int) -> np.ndarray:
    """
    Description
    -----------
    One worker's share of the categorical nested statistic's null: the exact within-session
    permutation of the counts, seeded ``seed + start + draw`` as in the identity chunk. Each event keeps
    its category and its behavior tilt, so only the neuron's pairing with the USVs moves.

    Parameters
    ----------
    start (int)
        Global index of this chunk's first draw.
    n_draws (int)
        Draws to produce.

    Returns
    -------
    values (np.ndarray)
        Added scores under permuted pairings.
    """

    state = _WORKER
    values = np.empty(int(n_draws), dtype=np.float64)
    for draw in range(int(n_draws)):
        permutation = within_session_permutation(state["session_index"],
                                                 np.random.default_rng(state["seed"] + start + draw))
        values[draw] = category_nested_gain(state["counts"], state["labels"], state["folds"],
                                            state["decoding"], state["tilts"], state["kappas"],
                                            permutation)["added"]
    return values


def onset_nested_null_chunk(start: int, n_draws: int) -> np.ndarray:
    """
    Description
    -----------
    One worker's share of the nested onset statistic's null: the occurrence jitter null -- each
    session's spike train replaced by a block-jitter surrogate, both classes recounted, the decoder refit
    -- with every fold's behavior prior held in place, so only the neuron's alignment to the windows
    moves.

    Parameters
    ----------
    start (int)
        Global index of this chunk's first draw.
    n_draws (int)
        Draws to produce.

    Returns
    -------
    values (np.ndarray)
        Added scores under block-jittered spike trains.
    """

    state = _WORKER
    return vocal_occurrence_jitter_null(state["occurrence_windows"], state["spike_seconds"], state["durations"],
                                        start, n_draws, state["seed"], state["jitter_block_seconds"],
                                        state["folds"], state["axis"], state["crossfit_blocks"],
                                        state["log_priors"])


def onset_nested_payload(result: dict, design: dict, session_ids: list, null: np.ndarray, p_value: float,
                         at_floor: bool, behavior_control: dict) -> dict:
    """
    Description
    -----------
    The nested section for the onset axis: the statistic with its null and p-value, the behavior
    prior's concentrations, and the control's provenance. Metrics and p-values only, no verdict.

    Parameters
    ----------
    result (dict)
        From ``nested_onset_statistic`` on the observed pass.
    design (dict)
        From ``onset_nested_design``; its ``labels`` and ``per_session`` are summarized.
    session_ids (list)
        Session id per slot, to name each fold's held-out session.
    null (np.ndarray)
        The shift null of ``added``.
    p_value, at_floor (float, bool)
        From the empirical test.
    behavior_control (dict)
        The control's ``features``, ``held_out_sessions`` and ``settings_sha256``.

    Returns
    -------
    payload (dict)
        The section as written.
    """

    per_fold = [{**{key: value for key, value in fold.items() if key != "session"},
                 "held_out_session": session_ids[int(fold["session"])]}
                for fold in result["per_fold"]]
    labels = np.asarray(design["labels"], dtype=np.float64)
    return {"target": "onset", "added": result["added"], "added_uncalibrated": result["added_uncalibrated"],
            "behavior_over_no_behavior": result["behavior_over_no_behavior"],
            "full_over_no_behavior": result["full_over_no_behavior"],
            "auroc": result["auroc"], "log_rate_ratio": result["log_rate_ratio"],
            "response_sign": result["response_sign"],
            "n_folds_positive": result["n_folds_positive"],
            "min_leave_one_fold_out": result["min_leave_one_fold_out"],
            "n_windows": result["n_windows"], "n_vocal_windows": int((labels > 0.5).sum()),
            "n_quiet_windows": int((labels < 0.5).sum()),
            "n_dropped_short_history": int(sum(entry["n_dropped_short_history"]
                                               for entry in design["per_session"].values())),
            "alphas": result["alphas"], "kappas": result["kappas"], "per_fold": per_fold,
            # per window, aligned to `windows`: the neuron's added log-score, its held-out probability,
            # and what the behavior prior alone scored
            "per_window_added": result["per_window_gain"],
            "per_window_probability": result["per_window_probability"],
            "per_window_behavior_over": result["per_window_behavior_over"],
            "null": null, "p": p_value, "at_floor": at_floor, "z": null_z(result["added"], null),
            "n_shuffles": int(np.isfinite(null).sum()), "null_kind": "block_jitter",
            "behavior_control": {"features": list(behavior_control["features"]),
                                  "held_out_sessions": list(behavior_control["held_out_sessions"]),
                                  "settings_sha256": behavior_control["settings_sha256"]}}


def category_nested_payload(result: dict, session_ids: list, null: np.ndarray, p_value: float,
                            at_floor: bool, behavior_control: dict, categories: list,
                            n_unlabeled: int) -> dict:
    """
    Description
    -----------
    The nested section for the categorical target: the statistic with its null and p-value, and the
    control's provenance. Metrics and p-values only, no verdict. There is no point-regression
    descriptor, which exists for the torus only.

    Parameters
    ----------
    result (dict)
        From ``category_nested_gain`` on the observed pass, with detail.
    session_ids (list)
        Session id per slot, to name each fold's held-out session.
    null (np.ndarray)
        The permutation null of ``added``.
    p_value, at_floor (float, bool)
        From the empirical test.
    behavior_control (dict)
        The control's ``features``, ``held_out_sessions`` and ``settings_sha256``.
    categories (list)
        The raw category label of each code.
    n_unlabeled (int)
        Events dropped for having no category label.

    Returns
    -------
    payload (dict)
        The section as written.
    """

    per_fold = [{"held_out_session": session_ids[int(fold["held_out"])], "n_events": fold["n_events"],
                 "added": fold["added"], "alpha": fold["alpha"], "ridge": fold["ridge"],
                 "kappa": fold["kappa"], "rates": fold["rates"],
                 "train_class_counts": fold["train_class_counts"]}
                for fold in result["per_fold"]]
    detail = {key: result[key] for key in ("per_event_gain", "posterior_entropy", "mean_posterior_entropy",
                                           "log_posterior", "predicted_category", "n_prior_underflow",
                                           "per_event_behavior_over")
              if key in result}
    return {"target": "multinomial", "added": result["added"],
            "added_uncalibrated": result["added_uncalibrated"],
            "nats_per_spike": result["nats_per_spike"],
            "behavior_over_no_behavior": result["behavior_over_no_behavior"],
            "full_over_no_behavior": result["full_over_no_behavior"],
            "n_events": int(sum(fold["n_events"] for fold in per_fold)),
            "n_masked": result["n_masked"], "n_unlabeled": int(n_unlabeled),
            "n_folds_positive": result["n_folds_positive"],
            "min_leave_one_fold_out": result["min_leave_one_fold_out"],
            "per_fold": per_fold, "alphas": result["alphas"], "ridges": result["ridges"],
            "kappas": result["kappas"], "categories": list(categories), **detail,
            "null": null, "p": p_value, "at_floor": at_floor, "z": null_z(result["added"], null),
            "n_permutations": int(np.isfinite(null).sum()),
            "behavior_control": {"features": list(behavior_control["features"]),
                                  "held_out_sessions": list(behavior_control["held_out_sessions"]),
                                  "settings_sha256": behavior_control["settings_sha256"]}}


def posterior_nested_payload(posterior: dict, regression: dict, no_behavior: float, session_ids: list,
                             null: np.ndarray, p_value: float, at_floor: bool,
                             behavior_control: dict) -> dict:
    """
    Description
    -----------
    The nested section: the posterior statistic with its null and p-value, the point-regression form
    as a descriptor, and the control's provenance. Metrics and p-values only, no verdict.

    Parameters
    ----------
    posterior (dict)
        From ``posterior_nested_gain`` on the observed pass, with detail.
    regression (dict)
        From ``nested_scores``: the point-regression form, observed only.
    no_behavior (float)
        The regression ladder's first rung, pooled macro score of the no-behavior model.
    session_ids (list)
        Session id per slot, to name each fold's held-out session.
    null (np.ndarray)
        The permutation null of ``added``.
    p_value, at_floor (float, bool)
        From the empirical test.
    behavior_control (dict)
        From ``apply_behavior_control``: the control's features, held-out sessions and settings hash.

    Returns
    -------
    payload (dict)
        The section as written.
    """

    per_fold = [{"held_out_session": session_ids[int(fold["held_out"])], "n_events": fold["n_events"],
                 "added": fold["added"], "alpha": fold["alpha"], "ridge": fold["ridge"],
                 "kappa": fold["kappa"], "n_masked": fold["n_masked"],
                 "coefficients": fold["coefficients"]}
                for fold in posterior["per_fold"]]
    detail = {key: posterior[key] for key in ("per_event_gain", "decode_error", "posterior_entropy",
                                               "mean_decode_error", "mean_posterior_entropy",
                                               "overdispersion_index", "decoded_positions",
                                               "per_event_behavior_over") if key in posterior}
    return {"target": "manifold", "added": posterior["added"],
            "added_uncalibrated": posterior["added_uncalibrated"],
            "nats_per_spike": posterior["nats_per_spike"],
            "behavior_over_no_behavior": posterior["behavior_over_no_behavior"],
            "full_over_no_behavior": posterior["full_over_no_behavior"],
            "n_events": int(sum(fold["n_events"] for fold in per_fold)),
            "n_masked": posterior["n_masked"], "n_folds_positive": posterior["n_folds_positive"],
            "min_leave_one_fold_out": posterior["min_leave_one_fold_out"],
            "per_fold": per_fold, "alphas": posterior["alphas"], "ridges": posterior["ridges"],
            "kappas": posterior["kappas"], **detail,
            "null": null, "p": p_value, "at_floor": at_floor, "z": null_z(posterior["added"], null),
            "n_permutations": int(np.isfinite(null).sum()),
            # the point-regression form: a fine-position descriptor, observed only, with no null
            "point_regression": {"added": regression["added"], "reduced": regression["reduced"],
                                 "full": regression["full"], "no_behavior": no_behavior,
                                 "behavior_over_no_behavior": regression["reduced"] - no_behavior,
                                 "n_events": regression["n_events"],
                                 "n_regions_scored": regression["n_regions_scored"],
                                 "min_leave_one_fold_out": regression["min_leave_one_fold_out"],
                                 "per_fold": [{"held_out_session": session_ids[int(fold["held_out"])],
                                               "n_events": fold["n_events"], "added": fold["added"]}
                                              for fold in regression["per_fold"]]},
            "behavior_control": {"features": list(behavior_control["features"]),
                                  "held_out_sessions": list(behavior_control["held_out_sessions"]),
                                  "settings_sha256": behavior_control["settings_sha256"]}}


def vocal_gating_feature_job(feature_index: int) -> tuple:
    """
    Description
    -----------
    One feature's gating statistic and its null, in a worker.

    Each feature's draws use seeds ``seed + feature_index * n_draws + draw``, so no two features share
    a shift.

    Parameters
    ----------
    feature_index (int)
        Column of the feature in the universe.

    Returns
    -------
    result (tuple)
        ``(feature_index, observed, null)``, as returned by ``feature_gating_statistic`` and
        ``gating_null``.
    """

    state = _WORKER
    universe, settings = state["universe"], state["settings"]
    observed = feature_gating_statistic(universe["features"][:, feature_index],
                                        universe["features_quiet"][:, feature_index], universe["vocal"],
                                        universe["spikes"], universe["spikes_quiet"],
                                        universe["session_index"], universe["session_quiet"], settings,
                                        universe["fit_rows"], universe["recording_index"],
                                        universe["recording_quiet"])
    null = gating_null(universe, feature_index, settings, state["guard_seconds"], state["n_draws"],
                       seed=state["seed"])
    return feature_index, observed, null


def vocal_gating_more_draws_job(request: tuple) -> tuple:
    """
    Description
    -----------
    Worker task for the gating escalation: more null draws for one feature, continuing its seed stream.

    Parameters
    ----------
    request (tuple)
        ``(feature_index, start, n_draws)``: the feature, the index of its first new draw, how many.

    Returns
    -------
    result (tuple)
        ``(feature_index, null)``, ``null`` as :func:`gating_null` returns it.
    """

    feature_index, start, n_draws = request
    state = _WORKER
    return feature_index, gating_null(state["universe"], feature_index, state["settings"], state["guard_seconds"],
                                      int(n_draws), seed=state["seed"], start=int(start))


def session_spike_seconds(events: dict, data_root: str, unit: dict) -> dict:
    """
    Description
    -----------
    Each vocal session's spike times in seconds, sorted, keyed by the events' session slot. A block
    carries its whole session's train, which the circular shift wraps over.

    Parameters
    ----------
    events (dict)
        Output of ``assemble_unit_vocal_events``.
    data_root (str)
        The ``Data`` root.
    unit (dict)
        The unit record.

    Returns
    -------
    spike_seconds (dict)
        ``{slot: sorted spike times}``.
    """

    return {slot: np.sort(load_unit_spike_frames(data_root, source_session(session_id), unit["unit_id"])[0])
            for slot, session_id in enumerate(events["session_ids"])}


def session_durations(events: dict) -> dict:
    """
    Description
    -----------
    Each vocal session's duration in seconds, keyed by the events' session slot: the wrap-around length
    of a circular shift.

    Parameters
    ----------
    events (dict)
        Output of ``assemble_unit_vocal_events``.

    Returns
    -------
    durations (dict)
        ``{slot: seconds}``.
    """

    return {slot: events["per_session"][session_id]["duration_seconds"]
            for slot, session_id in enumerate(events["session_ids"])}


def vocalization_identity_payload(identity: dict, null: np.ndarray, p_value: float, at_floor: bool,
                                  events: dict) -> dict:
    """
    Description
    -----------
    The vocalization-identity section as written: the decoder's own result plus its null and the numbers
    derived from it.

    Parameters
    ----------
    identity (dict)
        ``decode_gain(..., with_detail=True)``, updated with the flagged descriptors.
    null (np.ndarray)
        The permutation null.
    p_value (float)
        Empirical p.
    at_floor (bool)
        Whether ``p_value`` sits at its resolution floor.
    events (dict)
        Output of ``assemble_unit_vocal_events``.

    Returns
    -------
    payload (dict)
        The section.
    """

    # Draw counts and the mid-p use the finite draws only, as the p-value does.
    finite_draws = int(np.isfinite(null).sum())
    exceed = int(np.sum(null >= identity["gain"]))
    # The scored events: every USV for the torus, the labeled ones for the categories.
    n_scored = int(events["counts"].size) - (int(identity["n_unlabeled"]) if "n_unlabeled" in identity else 0)
    return {**identity, "null": null, "p": p_value, "at_floor": at_floor, "n_permutations": finite_draws,
            "exceed_count": exceed, "mid_p": (0.5 + exceed) / (1.0 + finite_draws),
            "z": null_z(identity["gain"], null), "n_events": n_scored,
            "per_session_counts": {session_id: int(events["counts"][events["session_index"] == slot].sum())
                                   for slot, session_id in enumerate(events["session_ids"])}}


def vocal_gating_payload(feature_names: list, observed: dict, nulls: dict, verdicts: dict, unit_p: dict,
                   reasons: dict, n_draws: int, spreads: dict | None = None, universe_bookkeeping=None,
                   n_vocal_spikes: int | None = None, bonferroni_bar: float | None = None) -> dict:
    """
    Description
    -----------
    The gating section as written: statistics, nulls and p-values, and no verdicts.

    The per-feature label, the borderline flag and the unit's best label are dropped; the verdicts
    are read only for their p-values and sigma margin. Untested features carry their reason. The unit
    carries both gating families' p-values: over the vocal main effect (``p_unit``) and over the feature's
    quiet main effect as well (``p_unit_pose``), each with its feature and floor flag.

    Parameters
    ----------
    feature_names (list)
        Every feature considered.
    observed (dict)
        ``{feature: feature_gating_statistic}`` for the features tested.
    nulls (dict)
        ``{feature: gating_null}`` for the features tested.
    verdicts (dict)
        ``{feature: gating_verdict}`` for the features tested.
    unit_p (dict)
        ``gating_unit_pvalue``.
    reasons (dict)
        ``{feature: reason}`` for the features NOT tested.
    n_draws (int)
        Shuffles per feature.
    spreads (dict | None)
        ``{feature: interquartile range during vocal frames}`` for every feature considered.
    universe_bookkeeping (dict | None)
        The universe's per-session counts (vocal and quiet frames, spikes, USVs, exclusions).
    n_vocal_spikes (int | None)
        Spikes in the unit's vocal frames.
    bonferroni_bar (float | None)
        The within-unit Bonferroni bar for the features tested.

    Returns
    -------
    payload (dict)
        The section.
    """

    per_feature = {}
    for name in feature_names:
        if name in reasons:
            per_feature[name] = {"tested": False, "reason": reasons[name],
                                 "vocal_iqr": None if spreads is None else spreads[name]}
            continue
        statistic, null, verdict = observed[name], nulls[name], verdicts[name]
        per_feature[name] = {"tested": True,
                             "feature_main": statistic["feature_main"],
                             "vocal_main": statistic["vocal_main"],
                             "interaction": statistic["interaction"],
                             # the additive model and the baseline, so either can be put on the
                             # encoding's D2 scale
                             "additive": statistic["additive"],
                             "baseline": statistic["baseline"],
                             "quiet_baseline": statistic["quiet_baseline"],
                             "interaction_minus_vocal": statistic["interaction_minus_vocal"],
                             "interaction_minus_main": statistic["interaction_minus_main"],
                             "gating_sign": statistic["gating_sign"],
                             "interaction_coefficient": statistic["interaction_coefficient"],
                             # each term's leave-one-session-out added deviance per held-out session
                             "per_fold": statistic["per_fold"],
                             "vocal_iqr": None if spreads is None else spreads[name],
                             "null_interaction": null["interaction"], "null_vocal_main": null["vocal_main"],
                             "null_feature_main": null["feature_main"], "null_difference": null["difference"],
                             "null_difference_main": null["difference_main"],
                             "p_interaction": verdict["p_interaction"],
                             "p_interaction_gt_vocal": verdict["p_interaction_gt_vocal"],
                             "p_feature_main_quiet": verdict["p_feature_main_quiet"],
                             "p_interaction_gt_main": verdict["p_interaction_gt_main"],
                             "sigma_margin": verdict["sigma_margin"],
                             # this feature's own draw count (above n_draws when it was escalated)
                             "n_draws": verdict["n_draws"]}
    return {"ran": True, "reason": None, "n_draws": int(n_draws), "per_feature": per_feature,
            "p_unit": unit_p["p_unit"], "p_unit_feature": unit_p["feature"],
            "p_unit_at_floor": unit_p["at_floor"],
            "p_unit_pose": unit_p["p_unit_pose"], "p_unit_pose_feature": unit_p["pose_feature"],
            "p_unit_pose_at_floor": unit_p["pose_at_floor"],
            "n_features_tested": len(observed), "bonferroni_bar": bonferroni_bar,
            "n_vocal_spikes": n_vocal_spikes, "per_session": universe_bookkeeping}


def run_vocal_occurrence(unit: dict, events: dict, settings: dict, data_root: str, output_directory: str,
                         n_workers: int, message_output=print) -> dict:
    """
    Description
    -----------
    Vocal occurrence for one unit: does its count distinguish the window around a USV's onset from
    silence, in a way that transfers across sessions? Written as its own section.

    The statistic is the held-out, class-balanced gain of a two-class Bayesian decoder (peri-onset
    window against quiet tile, equal prior), tested against block-jitter surrogates of the spike train
    (spikes circularly shifted within consecutive ``null_jitter_block_seconds`` blocks) that recount both
    classes and refit.

    Parameters
    ----------
    unit (dict)
        The unit record.
    events (dict)
        Output of ``assemble_unit_vocal_events``.
    settings (dict)
        Full neural-modeling settings.
    data_root (str)
        The ``Data`` root.
    output_directory (str)
        Where the unit's result file lives.
    n_workers (int)
        Worker processes for the null.
    message_output (Callable)
        Where progress is reported.

    Returns
    -------
    payload (dict)
        The section as written.
    """

    step_started = time.perf_counter()
    axis = settings["vocal_decoding"]["vocal_occurrence"]
    windows = events["occurrence_windows"]
    crossfit_blocks = int(settings["kinematic_encoding"]["calibration"]["n_blocks"])
    folds = occurrence_context(windows["labels"], windows["session_index"], windows["edges"],
                               int(settings["cohort"]["single_session_blocks"]))
    # Folds hold out a session (or block); every level belongs to a recording session.
    occurrence = vocal_occurrence_statistic(windows["counts"], windows["labels"], windows["recording_index"],
                                            windows["edges"], folds, axis, crossfit_blocks)
    state = {"occurrence_windows": windows, "spike_seconds": session_spike_seconds(events, data_root, unit),
             "durations": session_durations(events), "seed": int(settings["inference"]["shuffle_seed"]),
             "jitter_block_seconds": float(axis["null_jitter_block_seconds"]), "folds": folds, "axis": axis,
             "crossfit_blocks": crossfit_blocks}
    with spawn_pool(n_workers, state) as pool:
        draw_more = parallel_draw_more(pool, vocal_occurrence_null_chunk, n_workers)
        null = draw_more(settings["inference"]["n_shuffles"])
        p_value, at_floor, null = escalated_empirical_pvalue(occurrence["gain"], draw_more,
                                                             settings["inference"]["escalation_ladder"],
                                                             null, message_output)
    # Sensitivity beside the discrimination: whether a unit fires weakly on most USVs or strongly on
    # a few, which the averaged statistic and AUROC cannot tell apart.
    vocal_rows = windows["labels"] > 0.5
    occurrence.update({"null": null, "p": p_value, "at_floor": at_floor, "n_shuffles": int(np.isfinite(null).sum()),
                       "null_kind": "block_jitter", "null_jitter_block_seconds": float(axis["null_jitter_block_seconds"]),
                       "z": null_z(occurrence["gain"], null),
                       "fraction_vocal_windows_with_spike":
                           float(np.mean(windows["counts"][vocal_rows] > 0)),
                       "fraction_quiet_windows_with_spike":
                           float(np.mean(windows["counts"][~vocal_rows] > 0)),
                       "median_spikes_per_vocal_window":
                           float(np.median(windows["counts"][vocal_rows])),
                       # The windows the per-window arrays align to, and the assembly's bookkeeping (per
                       # session: duration, window, USVs and tiles kept, USVs dropped by each filter).
                       "windows": {"counts": windows["counts"], "labels": windows["labels"],
                                   "session_index": windows["session_index"],
                                   "recording_index": windows["recording_index"], "edges": windows["edges"],
                                   "width": windows["width"]},
                       "session_ids": list(events["session_ids"]),
                       "assembly": events["per_session"],
                       # One row per USV event, in the order every USV-grain array of the identity and
                       # nested sections is indexed by: session slot, onset and offset, category, position.
                       "usv_events": usv_event_keys(events)})
    message_output(f"  VOCAL OCCURRENCE  gain {occurrence['gain']:+.6f} "
                   f"| AUROC {occurrence['auroc']:.3f} | z {occurrence['z']:+.1f} | p {p_value:.4e}"
                   f"{' (at floor)' if at_floor else ''} | {null.size:,} draws")
    occurrence["seconds"] = time.perf_counter() - step_started
    write_unit_section(output_directory, unit, "vocal_occurrence", occurrence, settings)
    message_output(f"    wrote [vocal_occurrence] for {unit['unit_uid']}")
    return occurrence


def run_vocalization_identity(unit: dict, events: dict, settings: dict, target: str, output_directory: str,
                              n_workers: int, message_output=print) -> dict:
    """
    Description
    -----------
    Vocalization identity for one unit on one target: does its count carry information about which USV
    it is? Written as its own section, ``vocalization_identity_<target>``.

    ``target`` picks what is decoded: ``"manifold"``, the USV's position on the torus (the Poisson
    tuning-surface decoder), or ``"multinomial"``, its acoustic category (one Poisson rate per
    category). :func:`run_vocal` runs both. Either way the statistic is the
    held-out prior-corrected decode gain in nats per event, tested against the exact within-session
    permutation of the target, and the categorical arm uses
    ``discrimination_null.n_permutations_category_grain`` draws.

    Parameters
    ----------
    unit (dict)
        The unit record.
    events (dict)
        Output of ``assemble_unit_vocal_events``.
    settings (dict)
        Full neural-modeling settings.
    target (str)
        ``"manifold"`` or ``"multinomial"``.
    output_directory (str)
        Where the unit's result file lives.
    n_workers (int)
        Worker processes for the null.
    message_output (Callable)
        Where progress is reported.

    Returns
    -------
    payload (dict)
        The section as written.
    """

    step_started = time.perf_counter()
    decoding = settings["vocal_decoding"]
    check_identity_null(decoding)
    section = target_section("vocalization_identity", target)
    period = settings["vocalizations"]["torus_period"]
    single_session_blocks = int(settings["cohort"]["single_session_blocks"])
    if target == "multinomial":
        # Events without a category label are dropped here and counted, as the torus decoder drops
        # events in masked cells.
        codes, kept, values = category_codes(events["category_labels"])
        counts = np.asarray(events["counts"], dtype=np.float64)[kept]
        insufficient = spike_floor_payload(counts, settings)
        if insufficient is not None:
            return write_not_run(output_directory, unit, section, insufficient, settings, message_output)
        session_index = np.asarray(events["session_index"])[kept]
        folds = category_context(codes, session_index, np.asarray(events["vocalization_start"])[kept],
                                 single_session_blocks, np.asarray(events["recording_index"])[kept])
        identity = category_gain(counts, codes, folds, decoding, with_detail=True)
        identity.update({"categories": values.tolist(), "n_unlabeled": int((~kept).sum())})
        n_draws = decoding["discrimination_null"]["n_permutations_category_grain"]
        state = {"target": target, "counts": counts, "labels": codes, "folds": folds, "decoding": decoding,
                 "session_index": session_index, "seed": int(settings["inference"]["shuffle_seed"])}
    else:
        counts, session_index = events["counts"], events["session_index"]
        insufficient = spike_floor_payload(counts, settings)
        if insufficient is not None:
            return write_not_run(output_directory, unit, section, insufficient, settings, message_output)
        folds = decoding_context(events["positions"], session_index, decoding, period, events["vocalization_start"],
                                 single_session_blocks, events["recording_index"])
        identity = decode_gain(counts, folds, decoding, with_detail=True)
        n_draws = decoding["discrimination_null"]["n_permutations"]
        state = {"target": target, "counts": counts, "folds": folds, "decoding": decoding,
                 "session_index": session_index, "seed": int(settings["inference"]["shuffle_seed"])}
    with spawn_pool(n_workers, state) as pool:
        draw_more = parallel_draw_more(pool, vocalization_identity_null_chunk, n_workers)
        null = draw_more(n_draws)
        p_value, at_floor, null = escalated_empirical_pvalue(identity["gain"], draw_more,
                                                             settings["inference"]["escalation_ladder"],
                                                             null, message_output)
    if target == "multinomial":
        if decoding["discrimination_null"]["record_left_tail_anti_alignment"]:
            identity.update(left_tail_anti_alignment(null, identity["gain"]))
    else:
        identity.update(flagged_descriptors(counts, events["positions"], session_index, decoding, period,
                                            identity["gain"], null, events["vocalization_start"],
                                            single_session_blocks, events["recording_index"]))
    identity["target"] = target
    identity = vocalization_identity_payload(identity, null, p_value, at_floor, events)
    message_output(f"  VOCALIZATION IDENTITY ({target})  gain {identity['gain']:+.5f} | z {identity['z']:+.1f} "
                   f"| p {p_value:.4e}{' (at floor)' if at_floor else ''} | {null.size:,} draws")
    identity["seconds"] = time.perf_counter() - step_started
    write_unit_section(output_directory, unit, section, identity, settings)
    message_output(f"    wrote [{section}] for {unit['unit_uid']}")
    return identity


def run_nested_vocal_decoding(unit: dict, events: dict, settings: dict, data_root: str, output_directory: str,
                              n_workers: int, message_output=print) -> dict:
    """
    Description
    -----------
    Nested vocal decoding for one unit, on both content targets and on the onset axis: does the neuron
    add vocalization-identity (or onset) information beyond the behavior control fitted for that target?

    The unit's kinematics are assembled once, z-scored per session as the controls were fitted (the
    unit's own kinematic model pools its sessions; a control's inputs must be on the scale it was
    fitted on, and that scale is within-session because the nested tests are: see
    ``behavior_control_model``), and each target's design is built from them on its own control's
    features (the torus,
    categorical and onset controls were selected separately and use different features). The kinematic
    data are released before any null starts. Each target is then written as its own section,
    ``nested_vocal_decoding_<target>``, by :func:`run_manifold_nested_decoding`,
    :func:`run_category_nested_decoding` and :func:`run_onset_nested_decoding`.

    Parameters
    ----------
    unit (dict)
        The unit record.
    events (dict)
        Output of ``assemble_unit_vocal_events`` -- the same USVs the vocalization-identity decoding
        scores.
    settings (dict)
        Full neural-modeling settings.
    data_root (str)
        The ``Data`` root.
    output_directory (str)
        Where the unit's result file lives.
    n_workers (int)
        Worker processes for the nulls.
    message_output (Callable)
        Where progress is reported.

    Returns
    -------
    payloads (dict)
        ``{target: the section as written}``.
    """

    nested = nested_settings(settings)
    encoding = settings["kinematic_encoding"]
    per_session = assemble_unit_sessions(unit, data_root, settings["kinematic_features"],
                                         encoding["history_pre_seconds"], encoding["clean_post_seconds"],
                                         settings["vocalizations"]["clean_against"],
                                         settings["vocalizations"], standardize="per_session")
    fps = per_session[unit["courtship_sessions"][0]]["fps"]
    history_lags = int(np.floor(encoding["history_pre_seconds"] * fps))
    designs = {target: nested_design(events, per_session, reduced_model_features(settings, target), history_lags,
                                     nested["sigma_floor"])
               for target in VOCAL_TARGETS}
    onset_design = onset_nested_design(events, per_session, reduced_model_features(settings, "onset"), history_lags,
                                       settings["vocalizations"]["spike_window"]["pre_offset_seconds"])
    del per_session
    return {"manifold": run_manifold_nested_decoding(unit, events, designs["manifold"], settings, output_directory,
                                                     n_workers, message_output),
            "multinomial": run_category_nested_decoding(unit, events, designs["multinomial"], settings,
                                                        output_directory, n_workers, message_output),
            "onset": run_onset_nested_decoding(unit, events, onset_design, settings, data_root, output_directory,
                                               n_workers, message_output)}


def run_manifold_nested_decoding(unit: dict, events: dict, design: dict, settings: dict, output_directory: str,
                                 n_workers: int, message_output=print) -> dict:
    """
    Description
    -----------
    The torus arm of the nested decoding, from a design whose behavior block still holds the control's
    features at full lag.

    The torus control (fitted once at cohort scale, held out by day) gives each USV a predicted
    position, which conditions the occupancy prior (``posterior_nested_gain``); the point-regression
    form is stored as a descriptor. The null is the exact within-session permutation with the behavior
    prior traveling with its USV. The behavior control's own held-out improvement over no behavior on
    the same USVs is stored beside the result, since beating the control only matters where it
    predicts. Written as ``nested_vocal_decoding_manifold``.

    Parameters
    ----------
    unit (dict)
        The unit record.
    events (dict)
        Output of ``assemble_unit_vocal_events``.
    design (dict)
        From ``nested_design`` on the torus control's features.
    settings (dict)
        Full neural-modeling settings.
    output_directory (str)
        Where the unit's result file lives.
    n_workers (int)
        Worker processes for the null.
    message_output (Callable)
        Where progress is reported.

    Returns
    -------
    payload (dict)
        The section as written.
    """

    step_started = time.perf_counter()
    nested = nested_settings(settings)
    section = target_section("nested_vocal_decoding", "manifold")
    # The behavior control is fitted at cohort scale and enters as its prediction, each USV predicted by
    # the fold that held its session out. `n_lags` changes with the block, which is why the swap returns both.
    control = load_control_model(settings, "manifold")
    design, n_lags = apply_behavior_control(design, control, design_sessions(events, design), settings)

    # The point-regression form: a fine-position descriptor, observed only, with no null.
    reduced_predicted = reduced_predictions(design, nested, n_lags)
    regression = nested_scores(design, nested, n_lags, reduced_predicted=reduced_predicted)
    no_behavior = pooled_macro_score(no_behavior_predictions(design, nested, n_lags), design["positions"],
                                      design["region_labels"], nested)

    # The statistic: identity's decoder with behavior as the prior, on the kept events (those with a
    # full kinematic history).
    decoding = settings["vocal_decoding"]
    counts = np.asarray(events["counts"], dtype=np.float64)[design["kept"]]
    insufficient = spike_floor_payload(counts, settings)
    if insufficient is not None:
        return write_not_run(output_directory, unit, section, insufficient, settings, message_output)
    folds = decoding_context(design["positions"], design["session_index"], decoding,
                             settings["vocalizations"]["torus_period"],
                             np.asarray(events["vocalization_start"])[design["kept"]],
                             int(settings["cohort"]["single_session_blocks"]), design["recording_index"])
    kappas, priors = behavior_priors(folds, design["behavior_control"]["predicted_positions"],
                                      design["positions"], nested)
    posterior = posterior_nested_gain(counts, folds, decoding, priors, kappas, with_detail=True)
    message_output(f"  NESTED DECODING (manifold)  added {posterior['added']:+.5f} nats/event over "
                   f"{counts.size} events | behavior over no behavior {posterior['behavior_over_no_behavior']:+.5f} "
                   f"| point regression {regression['added']:+.5f}")

    state = {"counts": counts, "folds": folds, "decoding": decoding, "priors": priors, "kappas": kappas,
             "session_index": design["session_index"], "seed": int(settings["inference"]["shuffle_seed"])}
    with spawn_pool(n_workers, state) as pool:
        draw_more = parallel_draw_more(pool, posterior_nested_null_chunk, n_workers)
        null = draw_more(nested["discrimination_null"]["n_permutations"])
        p_value, at_floor, null = escalated_empirical_pvalue(posterior["added"], draw_more,
                                                             settings["inference"]["escalation_ladder"],
                                                             null, message_output)
    payload = posterior_nested_payload(posterior, regression, no_behavior, events["session_ids"], null,
                                       p_value, at_floor, design["behavior_control"])
    # Which USV events were scored (a full kinematic history), the control's prediction for each, and the
    # design's per-session drop counts, so every per-event array joins to the occurrence section's
    # `usv_events` and the control can be audited on this unit without a refit.
    payload.update({"kept": np.asarray(design["kept"]),
                    "control_predicted_positions": np.asarray(design["behavior_control"]["predicted_positions"]),
                    "design_per_session": design["per_session"]})
    message_output(f"    null z {payload['z']:+.1f} | p {p_value:.4e}{' (at floor)' if at_floor else ''} "
                   f"| {null.size:,} draws")
    payload["seconds"] = time.perf_counter() - step_started
    write_unit_section(output_directory, unit, section, payload, settings)
    message_output(f"    wrote [{section}] for {unit['unit_uid']}")
    return payload


def run_category_nested_decoding(unit: dict, events: dict, design: dict, settings: dict,
                                 output_directory: str, n_workers: int, message_output=print) -> dict:
    """
    Description
    -----------
    The categorical arm of the nested decoding, from a design whose behavior block still holds the
    control's features at full lag.

    The categorical control (fitted once at cohort scale, held out by day) gives each USV base-rate-free
    category probabilities. These tilt each fold's category prior with a concentration tuned on the
    training sessions (``category_behavior_tilts``), and the statistic is the categorical identity
    decoder under that prior (``category_nested_gain``). Events without a category label are dropped
    and counted. Written as ``nested_vocal_decoding_multinomial``.

    Parameters
    ----------
    unit (dict)
        The unit record.
    events (dict)
        Output of ``assemble_unit_vocal_events``.
    design (dict)
        From ``nested_design``: the kept events (``kept``), their sessions, and the behavior block.
    settings (dict)
        Full neural-modeling settings.
    output_directory (str)
        Where the unit's result file lives.
    n_workers (int)
        Worker processes for the null.
    message_output (Callable)
        Where progress is reported.

    Returns
    -------
    payload (dict)
        The section as written.
    """

    step_started = time.perf_counter()
    nested = nested_settings(settings)
    decoding = settings["vocal_decoding"]
    section = target_section("nested_vocal_decoding", "multinomial")
    control = load_control_model(settings, "multinomial")
    sessions = design_sessions(events, design)
    evidence = category_control_evidence(control, sessions, design["behavior"], settings)

    codes, labeled, values = category_codes(np.asarray(events["category_labels"])[design["kept"]])
    classes = [float(c) for c in np.asarray(control["classes"])]
    absent = [float(v) for v in values if float(v) not in classes]
    if absent:
        msg = (f"categories {absent} occur in {unit['unit_uid']}'s events but not in the behavior "
               f"control, which was fitted on {classes}.")
        raise ValueError(msg)
    columns = [classes.index(float(v)) for v in values]
    log_evidence = np.log(np.maximum(evidence[labeled][:, columns], 1e-300))
    counts = np.asarray(events["counts"], dtype=np.float64)[design["kept"]][labeled]
    insufficient = spike_floor_payload(counts, settings)
    if insufficient is not None:
        return write_not_run(output_directory, unit, section, insufficient, settings, message_output)
    session_index = np.asarray(design["session_index"])[labeled]
    times = np.asarray(events["vocalization_start"])[design["kept"]][labeled]
    folds = category_context(codes, session_index, times,
                             int(settings["cohort"]["single_session_blocks"]),
                             np.asarray(design["recording_index"])[labeled])
    kappas, tilts = category_behavior_tilts(folds, codes, log_evidence,
                                             nested["behavior_prior"]["kappa_grid"])
    result = category_nested_gain(counts, codes, folds, decoding, tilts, kappas, with_detail=True)
    message_output(f"  NESTED DECODING (multinomial)  added {result['added']:+.5f} nats/event over "
                   f"{counts.size} events | behavior over no behavior "
                   f"{result['behavior_over_no_behavior']:+.5f} | kappas {result['kappas']}")

    state = {"counts": counts, "labels": codes, "folds": folds, "decoding": decoding, "tilts": tilts,
             "kappas": kappas, "session_index": session_index,
             "seed": int(settings["inference"]["shuffle_seed"])}
    with spawn_pool(n_workers, state) as pool:
        draw_more = parallel_draw_more(pool, category_nested_null_chunk, n_workers)
        null = draw_more(nested["discrimination_null"]["n_permutations"])
        p_value, at_floor, null = escalated_empirical_pvalue(result["added"], draw_more,
                                                             settings["inference"]["escalation_ladder"],
                                                             null, message_output)
    behavior_control = {"features": control["features"], "held_out_sessions": sorted(set(sessions.tolist())),
                         "settings_sha256": control["settings_sha256"]}
    payload = category_nested_payload(result, events["session_ids"], null, p_value, at_floor,
                                      behavior_control, values.tolist(), int((~labeled).sum()))
    # The scored subset (kept with a full history, then labeled), the control's log evidence for each
    # scored USV over the unit's categories, and the design's per-session drop counts.
    payload.update({"kept": np.asarray(design["kept"]), "labeled": np.asarray(labeled),
                    "control_log_evidence": log_evidence, "design_per_session": design["per_session"]})
    message_output(f"    null z {payload['z']:+.1f} | p {p_value:.4e}{' (at floor)' if at_floor else ''} "
                   f"| {null.size:,} draws")
    payload["seconds"] = time.perf_counter() - step_started
    write_unit_section(output_directory, unit, section, payload, settings)
    message_output(f"    wrote [{section}] for {unit['unit_uid']}")
    return payload


def run_onset_nested_decoding(unit: dict, events: dict, design: dict, settings: dict, data_root: str,
                              output_directory: str, n_workers: int, message_output=print) -> dict:
    """
    Description
    -----------
    The nested decoding on the onset axis for one unit: does the neuron add information about whether
    a USV is being initiated beyond the cohort behavior control? Written as section
    ``nested_vocal_decoding_onset``.

    The occurrence decoder's fixed equal prior is replaced, window by window, by the onset control's
    base-rate-free log-odds at a concentration tuned per fold on the training sessions alone
    (``onset_behavior_tilts``); the statistic is the class-balanced held-out gain of the posterior over
    that prior (``nested_onset_statistic``), and the null is the occurrence shift null with the priors
    held in place.

    Parameters
    ----------
    unit (dict)
        The unit record.
    events (dict)
        Output of ``assemble_unit_vocal_events``.
    design (dict)
        Output of ``onset_nested_design`` on the control's features.
    settings (dict)
        Full neural-modeling settings.
    data_root (str)
        The ``Data`` root.
    output_directory (str)
        Where the unit's result file lives.
    n_workers (int)
        Worker processes for the null.
    message_output (Callable)
        Where progress is reported.

    Returns
    -------
    payload (dict)
        The section as written.
    """

    step_started = time.perf_counter()
    nested = nested_settings(settings)
    axis = settings["vocal_decoding"]["vocal_occurrence"]
    control = load_control_model(settings, "onset")
    sessions = design_sessions(events, design)
    log_odds = onset_control_log_odds(control, sessions, design["behavior"], settings)
    windows = {"counts": design["counts"], "labels": design["labels"], "session_index": design["session_index"],
               "recording_index": design["recording_index"], "edges": design["edges"],
               "width": events["occurrence_windows"]["width"]}
    crossfit_blocks = int(settings["kinematic_encoding"]["calibration"]["n_blocks"])
    folds = occurrence_context(windows["labels"], windows["session_index"], windows["edges"],
                               int(settings["cohort"]["single_session_blocks"]))
    kappas, log_priors = onset_behavior_tilts(folds, windows["labels"], log_odds,
                                               nested["behavior_prior"]["kappa_grid"])
    result = nested_onset_statistic(windows["counts"], windows["labels"], windows["recording_index"],
                                    windows["edges"], folds, axis, crossfit_blocks, log_priors, kappas)
    message_output(f"  NESTED DECODING (onset)  added {result['added']:+.6f} nats/window over "
                   f"{windows['counts'].size} windows | behavior over no behavior "
                   f"{result['behavior_over_no_behavior']:+.6f} | kappas {result['kappas']}")
    state = {"occurrence_windows": windows, "spike_seconds": session_spike_seconds(events, data_root, unit),
             "durations": session_durations(events), "seed": int(settings["inference"]["shuffle_seed"]),
             "jitter_block_seconds": float(axis["null_jitter_block_seconds"]), "folds": folds, "axis": axis,
             "crossfit_blocks": crossfit_blocks, "log_priors": log_priors}
    with spawn_pool(n_workers, state) as pool:
        draw_more = parallel_draw_more(pool, onset_nested_null_chunk, n_workers)
        null = draw_more(settings["inference"]["n_shuffles"])
        p_value, at_floor, null = escalated_empirical_pvalue(result["added"], draw_more,
                                                             settings["inference"]["escalation_ladder"],
                                                             null, message_output)
    behavior_control = {"features": control["features"], "held_out_sessions": sorted(set(sessions.tolist())),
                         "settings_sha256": control["settings_sha256"]}
    payload = onset_nested_payload(result, design, events["session_ids"], null, p_value, at_floor,
                                   behavior_control)
    # The control's base-rate-free log-odds per window and how well they alone separate the unit's windows,
    # the windows' identity, and the design's per-session drop counts.
    payload.update({"null_jitter_block_seconds": float(axis["null_jitter_block_seconds"]),
                    "control_log_odds": np.asarray(log_odds),
                    "control_auroc_on_windows": area_under_roc(np.asarray(log_odds), windows["labels"]),
                    "kept": np.asarray(design["kept"]),
                    "windows": {"labels": windows["labels"], "session_index": windows["session_index"],
                                "recording_index": windows["recording_index"],
                                "edges": windows["edges"], "counts": windows["counts"]},
                    "design_per_session": design["per_session"]})
    message_output(f"    null z {payload['z']:+.1f} | p {p_value:.4e}{' (at floor)' if at_floor else ''} "
                   f"| {null.size:,} draws")
    payload["seconds"] = time.perf_counter() - step_started
    write_unit_section(output_directory, unit, NESTED_ONSET_SECTION, payload, settings)
    message_output(f"    wrote [{NESTED_ONSET_SECTION}] for {unit['unit_uid']}")
    return payload


def run_vocal_gating(unit: dict, settings: dict, data_root: str, output_directory: str, n_workers: int,
               vocal_occurrence_p: float, vocalization_identity_p: float, message_output=print) -> dict:
    """
    Description
    -----------
    Vocal gating for one unit: every feature's feature x vocalization interaction, with its
    null, written without the per-feature decisions.

    Whether to run is decided first, from the vocal-occurrence and vocalization-identity p-values when
    ``vocal_gating.require_vocal_tuning`` restricts the test to vocally tuned units (the shipped default
    gates every unit, since the classification applies gating to pose-tuned units as well). With both
    identifiability gates off (the shipped default) an untuned unit is then skipped without assembling
    its kinematics; with either gate on, the universe is built first so identifiability is checked
    before tuning. The Bonferroni family for the printed labels and the two unit-level p-values is the
    features actually tested.

    Parameters
    ----------
    unit (dict)
        The unit record.
    settings (dict)
        Full neural-modeling settings.
    data_root (str)
        The ``Data`` root.
    output_directory (str)
        Where the unit's result file lives.
    n_workers (int)
        Worker processes, one feature each.
    vocal_occurrence_p (float)
        The unit's vocal-occurrence p-value.
    vocalization_identity_p (float)
        The unit's vocalization-identity p-value.
    message_output (Callable)
        Where progress is reported.

    Returns
    -------
    payload (dict)
        The section as written.
    """

    step_started = time.perf_counter()
    gating = settings["vocal_gating"]
    check_gating_settings(gating)
    alpha = gating["vocal_tuning_alpha"]
    occurrence_tuned = bool(vocal_occurrence_p < alpha)
    identity_tuned = bool(vocalization_identity_p < alpha)
    gates_off = gating["min_vocal_spikes"] is None and gating["min_feature_iqr_vocal"] is None
    if gates_off:
        run, reason = should_run_gating(occurrence_tuned, identity_tuned, 0, 0.0, gating)
        if not run:
            payload = {"ran": False, "reason": reason}
            payload["seconds"] = time.perf_counter() - step_started
            write_unit_section(output_directory, unit, "vocal_gating", payload, settings)
            message_output(f"  VOCAL GATING  not run: {reason}")
            return payload

    encoding = settings["kinematic_encoding"]
    per_session = assemble_unit_sessions(unit, data_root, settings["kinematic_features"],
                                         encoding["history_pre_seconds"], encoding["clean_post_seconds"],
                                         settings["vocalizations"]["clean_against"],
                                         settings["vocalizations"])
    seed = int(settings["inference"]["shuffle_seed"])
    universe = gating_universe(unit, data_root, per_session, gating, settings["vocalizations"],
                               seed=seed)
    del per_session
    names = list(universe["feature_names"])
    # Every term is scored leave-one-session-out, the feature's quiet main effect on quiet frames only, so
    # a unit needs two sessions (or blocks) in the universe and two that carry quiet frames. A dense block
    # unit can have none of the latter; it is written as not testable rather than raising mid-null.
    n_universe_sessions = int(np.unique(universe["session_index"]).size)
    n_quiet_sessions = int(np.unique(universe["session_quiet"]).size)
    if n_universe_sessions < 2 or n_quiet_sessions < 2:
        payload = {"ran": False, "reason": ("fewer_than_two_sessions" if n_universe_sessions < 2
                                            else "fewer_than_two_quiet_sessions"),
                   "n_sessions": n_universe_sessions, "n_quiet_sessions": n_quiet_sessions,
                   "per_session": universe["per_session"]}
        payload["seconds"] = time.perf_counter() - step_started
        write_unit_section(output_directory, unit, "vocal_gating", payload, settings)
        message_output(f"  VOCAL GATING  not run: {payload['reason']} ({n_universe_sessions} sessions, "
                       f"{n_quiet_sessions} with quiet frames)")
        return payload
    n_vocal_spikes = int(np.sum(universe["spikes"][universe["vocal"] > 0]))
    reasons, tested, spreads = {}, [], {}
    for index, name in enumerate(names):
        values = universe["features"][universe["vocal"] > 0, index]
        spread = float(np.subtract(*np.percentile(values, [75, 25]))) if values.size else 0.0
        spreads[name] = spread
        run, reason = should_run_gating(occurrence_tuned, identity_tuned, n_vocal_spikes, spread, gating)
        if run:
            tested.append(index)
        else:
            reasons[name] = reason
    if not tested:
        unit_reason = "not_testable" if "not_testable" in reasons.values() else "no_vocal_tuning"
        payload = {"ran": False, "reason": unit_reason,
                   "per_feature": {name: {"tested": False, "reason": reasons[name], "vocal_iqr": spreads[name]}
                                   for name in names},
                   "n_vocal_spikes": n_vocal_spikes, "per_session": universe["per_session"]}
        payload["seconds"] = time.perf_counter() - step_started
        write_unit_section(output_directory, unit, "vocal_gating", payload, settings)
        message_output(f"  VOCAL GATING  not run: {unit_reason}")
        return payload

    # Whether the shuffle count can reach the Bonferroni bar for this many features is settled before
    # the nulls are drawn, not after hours of them.
    bonferroni_bar = settings_bonferroni_bar(gating, len(tested))
    n_draws = int(gating["gating_screen_n_shuffles"])
    state = {"universe": universe, "settings": gating, "seed": seed, "n_draws": n_draws,
             "guard_seconds": settings["inference"]["shuffle_guard_seconds"]}
    message_output(f"  VOCAL GATING  {len(tested)} features x {n_draws:,} shuffles")
    observed, nulls, verdicts = {}, {}, {}
    with spawn_pool(n_workers, state) as pool:
        for index, statistic, null in pool.map(vocal_gating_feature_job, tested):
            name = names[index]
            observed[name], nulls[name] = statistic, null
            verdicts[name] = gating_verdict(statistic, null["interaction"], null["difference"],
                                            null["feature_main"], null["difference_main"], gating, len(tested))
        # Escalation: a feature beaten by every draw sits at its floor, which only more draws can lower. Each
        # rung tops those features up to the rung's total, continuing their own seed streams, and recomputes
        # their verdicts; a feature that lifts off the floor is left where it is.
        for target in gating["escalation_ladder"]:
            floored = [name for name in verdicts if gating_feature_at_floor(verdicts[name], gating)]
            if not floored:
                break
            requests = [(names.index(name), nulls[name]["interaction"].size,
                         int(target) - nulls[name]["interaction"].size)
                        for name in floored if int(target) > nulls[name]["interaction"].size]
            if not requests:
                continue
            message_output(f"    escalating {len(requests)} feature(s) at the floor to {int(target):,} draws")
            for index, extra in pool.map(vocal_gating_more_draws_job, requests):
                name = names[index]
                nulls[name] = {key: np.concatenate([nulls[name][key], extra[key]]) for key in nulls[name]}
                verdicts[name] = gating_verdict(observed[name], nulls[name]["interaction"],
                                                nulls[name]["difference"], nulls[name]["feature_main"],
                                                nulls[name]["difference_main"], gating, len(tested))
    unit_p = gating_unit_pvalue(verdicts, gating)
    for name in sorted(verdicts, key=lambda feature: -verdicts[feature]["sigma_margin"]):
        verdict = verdicts[name]
        message_output(f"    {name:<24} int {observed[name]['interaction']:+9.1f} "
                       f"vocal {observed[name]['vocal_main']:+9.1f} p_int {verdict['p_interaction']:.1e} "
                       f"p_d>b {verdict['p_interaction_gt_vocal']:.1e} p_d>a {verdict['p_interaction_gt_main']:.1e} "
                       f"sigma {verdict['sigma_margin']:+6.1f} "
                       f"| {verdict['label']} (uncorrected, not persisted)")
    payload = vocal_gating_payload(names, observed, nulls, verdicts, unit_p, reasons, n_draws, spreads,
                                   universe["per_session"], n_vocal_spikes, bonferroni_bar)
    # Every feature's correlation with every other during vocal frames, ordered as `feature_names`, so the
    # collinearity among whichever features pass the cohort correction can be read without the universe.
    payload.update({"feature_names": names,
                    "vocal_frame_correlation": vocal_frame_correlations(universe["features"], universe["vocal"])})
    payload["seconds"] = time.perf_counter() - step_started
    write_unit_section(output_directory, unit, "vocal_gating", payload, settings)
    message_output(f"    unit p {unit_p['p_unit']:.4e} from {unit_p['feature']}, over pose "
                   f"{unit_p['p_unit_pose']:.4e} from {unit_p['pose_feature']} | wrote [vocal_gating]")
    return payload


def check_tuning_threshold_is_reachable(alpha: float, null_sizes: dict) -> None:
    """
    Description
    -----------
    Refuse a vocal-gating threshold that the p-values it reads can never clear.

    An empirical p-value cannot fall below ``1 / (n_draws + 1)``. If that floor is not below
    ``vocal_gating.vocal_tuning_alpha``, every unit would be skipped as ``no_vocal_tuning``. The fewest
    draws that can clear ``alpha`` is ``floor(1 / alpha)``: 100 at the shipped 0.01.

    Parameters
    ----------
    alpha (float)
        ``vocal_gating.vocal_tuning_alpha``.
    null_sizes (dict)
        ``{section: draws its p-value was computed from}``.

    Returns
    -------
    None
    """

    for section, n_draws in null_sizes.items():
        floor = 1.0 / (float(n_draws) + 1.0)
        if floor >= alpha:
            msg = (f"{section} used {n_draws} draws, so its p-value cannot fall below {floor:.3g}, which never "
                   f"clears vocal_gating.vocal_tuning_alpha = {alpha}: vocal gating would be skipped for every "
                   f"unit. Use at least {int(np.floor(1.0 / alpha))} draws, or raise the threshold.")
            raise ValueError(msg)


def run_vocal(unit: dict, settings: dict, data_root: str, output_directory: str, n_workers: int,
              steps: tuple = VOCAL_STEPS, message_output=print) -> None:
    """
    Description
    -----------
    Run the requested vocal analyses for one unit, in order.

    The USV-grain event set is assembled once and shared by occurrence, identity and the nested
    decoding. Identity runs on both content targets (:data:`VOCAL_TARGETS`) and the nested decoding on
    those and on the onset axis, each written as its own section (:func:`step_sections`). Vocal gating uses the occurrence p-value and the identity
    p-value of ``vocalizations.vocal_target``, computed in this job or read from the unit's
    result file, and refuses to run if one is missing or was computed from too few draws to clear the
    activation threshold.

    A unit with fewer vocal sessions (or blocks) than ``cohort.min_vocal_sessions`` cannot be
    tested on the vocal side: every analysis here holds out a vocal session, and with one there is
    nothing left to train on. Each requested section (every section :func:`step_sections` lists for the
    step) is then written as ``{"ran": False, "reason":
    "not_vocal_testable", "n_vocal_sessions": ...}`` and nothing is fitted, so the unit is recorded
    rather than missing.

    Parameters
    ----------
    unit (dict)
        The unit record.
    settings (dict)
        Full neural-modeling settings.
    data_root (str)
        The ``Data`` root.
    output_directory (str)
        Where the unit's result file lives.
    n_workers (int)
        Worker processes for the nulls.
    steps (tuple)
        Any of ``VOCAL_STEPS``; run in that order regardless of how they are listed.
    message_output (Callable)
        Where progress is reported.

    Returns
    -------
    None
    """

    unknown = sorted(set(steps) - set(VOCAL_STEPS))
    if unknown:
        msg = f"unknown vocal step(s) {unknown}; choose from {list(VOCAL_STEPS)}"
        raise ValueError(msg)
    # An unknown target is refused before anything is fitted.
    target = vocal_target(settings)
    identity_section = target_section("vocalization_identity", target)
    n_vocal_sessions = len(unit["vocal_sessions"])
    if n_vocal_sessions < int(settings["cohort"]["min_vocal_sessions"]):
        message_output(f"  NOT VOCAL-TESTABLE: {n_vocal_sessions} vocal session(s), "
                       f"{settings['cohort']['min_vocal_sessions']} required; sections written as not run")
        for step in [s for s in VOCAL_STEPS if s in steps]:
            for section in step_sections(step):
                write_unit_section(output_directory, unit, section,
                                   {"ran": False, "reason": "not_vocal_testable",
                                    "n_vocal_sessions": n_vocal_sessions}, settings)
        return
    results: dict = {}
    events = None
    if any(step in steps for step in VOCAL_STEPS[:3]):
        window = settings["vocalizations"]["spike_window"]
        events = assemble_unit_vocal_events(unit, data_root, settings, window["pre_offset_seconds"],
                                            window["width_seconds"])
        message_output(f"  {events['counts'].size} events over {len(events['session_ids'])} sessions")
    if "vocal_occurrence" in steps:
        occurrence = run_vocal_occurrence(unit, events, settings, data_root, output_directory, n_workers,
                                          message_output)
        results["vocal_occurrence"] = (occurrence["p"], occurrence["n_shuffles"])
    if "vocalization_identity" in steps:
        for each_target in VOCAL_TARGETS:
            identity = run_vocalization_identity(unit, events, settings, each_target, output_directory, n_workers,
                                                 message_output)
            results[target_section("vocalization_identity", each_target)] = section_p_and_draws(
                identity, "n_permutations")
    if "nested_vocal_decoding" in steps:
        run_nested_vocal_decoding(unit, events, settings, data_root, output_directory, n_workers, message_output)
    if "vocal_gating" in steps:
        stored = read_unit_artifact(output_directory, unit["unit_uid"])
        for section, draw_key, step in (("vocal_occurrence", "n_shuffles", "vocal_occurrence"),
                                        (identity_section, "n_permutations", "vocalization_identity")):
            if section in results:
                continue
            if section not in stored:
                msg = (f"vocal gating needs {section}'s p-value, and {unit['unit_uid']} has no {section} "
                       f"section in {output_directory}; run {step} first")
                raise ValueError(msg)
            results[section] = section_p_and_draws(stored[section], draw_key)
        # A section written as not run (too few spikes) has no draws to check, and its NaN p is untuned.
        check_tuning_threshold_is_reachable(settings["vocal_gating"]["vocal_tuning_alpha"],
                                            {section: results[section][1]
                                             for section in ("vocal_occurrence", identity_section)
                                             if results[section][1] is not None})
        run_vocal_gating(unit, settings, data_root, output_directory, n_workers, results["vocal_occurrence"][0],
                         results[identity_section][0], message_output)


def dispatch(args: argparse.Namespace) -> int:
    """
    Description
    -----------
    Run one unit's vocal analyses, reporting the full traceback on failure so a pre-empted or I/O-starved
    cluster node leaves something diagnosable behind.

    Parameters
    ----------
    args (argparse.Namespace)
        Parsed command-line arguments.

    Returns
    -------
    status (int)
        Process exit status.
    """

    settings = load_settings(args.settings_path)
    unit = build_unit_record(args.unit_id, args.mouse_id, args.rec_date, args.sessions, args.data_root,
                             settings)
    started = datetime.now()
    try:
        run_vocal(unit, settings, args.data_root, args.output_directory, args.n_workers,
                  tuple(args.only) if args.only else VOCAL_STEPS)
    except Exception:
        traceback.print_exc()
        return 1
    # bare print rather than an injected `message_output`: this is the task's own exit line.
    print(f"finished in {(datetime.now() - started).total_seconds() / 60:.1f} min")
    return 0


def main() -> int:
    """Parse arguments and dispatch."""
    parser = argparse.ArgumentParser(description="Vocal occurrence, vocalization identity, nested vocal decoding and "
                                                 "vocal gating for one unit, in one job.")
    parser.add_argument("--unit-id", dest="unit_id", required=True)
    parser.add_argument("--mouse-id", dest="mouse_id", required=True)
    parser.add_argument("--rec-date", dest="rec_date", type=int, required=True)
    parser.add_argument("--sessions", nargs="+", required=True)
    parser.add_argument("--data-root", dest="data_root", required=True)
    parser.add_argument("--output-directory", dest="output_directory", required=True)
    parser.add_argument("--settings-path", dest="settings_path", default=None)
    parser.add_argument("--n-workers", dest="n_workers", type=int, required=True)
    parser.add_argument("--only", nargs="+", choices=VOCAL_STEPS, default=None)
    return dispatch(parser.parse_args())


if __name__ == "__main__":
    sys.exit(main())
