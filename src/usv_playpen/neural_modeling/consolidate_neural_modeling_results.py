"""
@author: bartulem
Cohort consolidation: the false-discovery correction across units, the transformation intersection and
the unit categories.

Every per-unit result file holds metrics and p-values and no cohort-level verdicts, because a correction across units
cannot be made from one unit. This module makes those decisions once, over the whole cohort:

- it reads the run's own cohort manifest when the results directory holds one, and refuses sections
  written under other settings than its own (``--allow-stale-sections`` excludes them instead);
- it re-reads every unit's brain area from the unit catalog (``paths.catalog_path``, or ``--catalog-path``),
  since the manifest stores the area as a label at planning time and the catalog can be corrected after a
  run was planned; the manifest's label is kept beside it (``brain_area_manifest``) and the re-keyed units
  are reported;
- it collects one p-value per test per unit (quiet encoding, transfer with its slope, vocal occurrence,
  vocalization identity, nested decoding, nested onset decoding, and vocal gating in two families: the
  interaction beating the vocal main effect, and beating the feature's quiet main effect as well),
  treating a test that did not run as missing, never as failed, and a unit without a kinematic model as
  failing quiet (p 1.0) and untested on transfer;
- it applies the Benjamini-Hochberg (or Benjamini-Yekutieli) procedure at ``inference.fdr_q`` to each
  test over the units where it ran, within each brain area unless ``cohort.pool_areas`` pools them, and a
  decoding test passes only with a positive effect as well;
- it names a unit a Transformer OR when the quiet encoding and a nested test both pass after that
  correction: content (quiet and nested) or onset (quiet and nested onset). Requiring every component to
  pass is an intersection-union test, so no combined p-value is formed and nothing is corrected twice;
- it assigns each unit one of five categories by priority (Transformer OR, Transformer AND, Buffer
  USV, Buffer POSE, None): a Transformer AND is a gated unit whose interaction beats the main effect of
  the input it is otherwise tuned to (the vocal main effect for a vocally tuned unit, the quiet main
  effect as well for a pose-tuned one), and a gating pass alone names no category. It gives Transformer
  OR, Transformer AND and Buffer USV their subclasses, and records everything else as modifiers, among
  them the transformation branches a unit meets whatever its category, the gating passes, and the
  transfer's state (transferring, reversed, not detected, untested), which is a reported property of a
  unit and never a criterion;
- it reports, per area, the floor requirement of each test, how many units each test could not use, each
  transformation branch's units tested and met, the transfer states among the quiet-encoding and the
  Transformer OR units, the share of quiet-encoding units each nested test removes, and the correlation of
  the z-scores of the quiet, transfer, occurrence, identity and nested tests;
- it writes one table row per unit with every p-value, z, effect, pass and reason, and the descriptors
  the cohort figures read (identity, draw counts, floor flags, model, AUROCs, kappas, spike counts).

Identity and the nested decoding are stored per target (``<analysis>_<target>``). The target named by
``vocalizations.vocal_target`` supplies the corrected identity and nested p-values; both
targets' p-values, effect sizes and behavior gains are carried in the table as uncorrected
descriptors (``p_identity_<target>`` and the like), so the claims can be re-read on the other target
by re-running only this step.

Units recorded in one session (tested on blocks of it) are excluded from every correction unless
``inference.include_single_session_units`` admits them; they are listed either way.

Whole recording days can be left out before any correction (``--exclude-recording-days``): their units
appear neither in the table nor in any count, and the report names them. This and ``--catalog-path`` are
command-line arguments and not settings keys because the settings hash identifies the per-unit run, and
the consolidation must keep reading a finished run's manifest; which days a consolidation left out, and
which catalog gave the brain areas, are recorded beside its provenance in the report file.

Exports :func:`unit_row`, :func:`fdr_reject`, :func:`transfer_state`, :func:`classify_unit`,
:func:`correlation_matrix`, :func:`split_excluded_days`, :func:`consolidate` and the command-line entry
:func:`main`.
"""

from __future__ import annotations

import argparse
import pathlib
import pickle
import sys

import numpy as np
import polars as pls

from ..modeling.modeling_metadata import compute_settings_sha256
from ..os_utils import atomic_output_path
from .main_neural_cohort_dispatcher import MANIFEST_NAME, load_manifest
from .main_neural_encoding_dispatcher import load_settings
from .neural_artifacts import build_provenance, read_unit_artifact
from .neural_cohort import build_cohort_manifest, rekey_brain_areas, rekey_summary_line
from .neural_nested_decoding import (
    NESTED_ONSET_SECTION,
    VOCAL_TARGETS,
    target_section,
    vocal_target,
)
from .neural_significance import benjamini_hochberg
from .shift_null_inference import bh_floor_requirement

#: The tests corrected across units, in report order, with the section and key each p-value is read from.
#: Gating contributes two families: ``gating`` (the interaction beats its null and the vocal main effect) and
#: ``gating_pose`` (it also beats the feature's quiet main effect), each a Bonferroni-adjusted unit p-value.
TESTS = ("quiet", "transfer", "occurrence", "identity", "nested", "nested_onset", "gating", "gating_pose")

#: The two transformation branches, each the intersection of the quiet encoding with one nested test.
#: The transfer is not a component (it is reported as a property), and neither are the marginal decodings
#: (identity, occurrence), which are recorded as a note on each unit.
TRANSFORMATION_BRANCHES = {"content": ("quiet", "nested"), "onset": ("quiet", "nested_onset")}

#: The transfer's states, read from its corrected pass and its calibration slope.
TRANSFER_STATES = ("transferring", "reversed", "not_detected", "untested")

#: The marginal decoding each transformation branch is noted with.
BRANCH_MARGINAL = {"content": "identity", "onset": "occurrence"}

#: The decoding tests whose pass also needs a positive effect (gain or added information): a one-sided p
#: can floor for a gain at or below zero when the null is centered further below zero, which is not
#: information carried.
SIGNED_TESTS = ("occurrence", "identity", "nested", "nested_onset")

#: The vocal tests, in subclass order: onset, onset beyond behavior, content, content beyond behavior.
VOCAL_TESTS = ("occurrence", "nested_onset", "identity", "nested")

#: The five primary categories, in priority order.
CATEGORIES = ("Transformer OR", "Transformer AND", "Buffer USV", "Buffer POSE", "None")

#: The false-discovery procedures implemented.
FDR_METHODS = ("bh", "by")


def null_z(observed: float, null) -> float:
    """
    Description
    -----------
    The observed statistic's distance from the mean of its null, in null standard deviations.

    Parameters
    ----------
    observed (float)
        The observed statistic.
    null (np.ndarray | None)
        Its null draws; ``None`` or an empty or constant null gives NaN.

    Returns
    -------
    z (float)
        The z-score, or NaN when it is undefined.
    """

    if null is None:
        return float("nan")
    values = np.asarray(null, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size < 2 or not np.isfinite(observed) or float(np.std(values)) == 0.0:
        return float("nan")
    return float((observed - np.mean(values)) / np.std(values))


def _section(container: dict, key: str):
    """
    Description
    -----------
    A section (or entry) of a unit's file, or None when the file does not hold it.

    A missing section is a legitimate state here -- a test that never ran for the unit -- so absence is
    returned explicitly rather than raised.

    Parameters
    ----------
    container (dict)
        A unit's file, or one of its sections.
    key (str)
        The section or entry name.

    Returns
    -------
    value (Any)
        The stored value, or None when absent.
    """

    return container[key] if key in container else None


def _ran(section) -> bool:
    """
    Description
    -----------
    Whether a stored section holds a result, as opposed to being absent or written as not run.

    Parameters
    ----------
    section (dict | None)
        One section of a unit's file.

    Returns
    -------
    ran (bool)
        False for an absent section or one carrying ``ran: False``.
    """

    return isinstance(section, dict) and not ("ran" in section and section["ran"] is False)


def _number(section: dict, key: str) -> float:
    """
    Description
    -----------
    A stored scalar as a float, NaN where it is missing or not finite.

    Parameters
    ----------
    section (dict)
        One section of a unit's file.
    key (str)
        The scalar's key.

    Returns
    -------
    value (float)
        The scalar, or NaN.
    """

    if key not in section or section[key] is None:
        return float("nan")
    value = float(section[key])
    return value if np.isfinite(value) else float("nan")


def _finite_count(values) -> int:
    """
    Description
    -----------
    How many finite values an array-like holds (0 for None), e.g. the draws behind a stored null.

    Parameters
    ----------
    values (array-like | None)
        The values.

    Returns
    -------
    count (int)
        The number of finite values.
    """

    return 0 if values is None else int(np.isfinite(np.asarray(values, dtype=np.float64)).sum())


def _mean_or_nan(values) -> float:
    """
    Description
    -----------
    The mean of the finite values of an array-like, NaN when there are none (e.g. a section's per-fold
    kappas).

    Parameters
    ----------
    values (array-like | None)
        The values.

    Returns
    -------
    mean (float)
        Their finite mean, or NaN.
    """

    if values is None:
        return float("nan")
    array = np.asarray(values, dtype=np.float64)
    finite = array[np.isfinite(array)]
    return float(finite.mean()) if finite.size else float("nan")


def unit_descriptors(record: dict, artifact: dict, target: str) -> dict:
    """
    Description
    -----------
    The per-unit descriptors the cohort figures read beside the p-values, flattened into table columns: the
    unit's identity (mouse, date, probe, cluster group), each test's draw count and floor flag, the
    encoding model (selected features, representative session, convergence, peak lag of its filter,
    spike counts), the occurrence and onset AUROCs (the unit's and the onset control's own), identity's
    event counts, mid-p and anti-alignment, the nested kappas, and the gating breadth. None of these
    enters a correction.

    Parameters
    ----------
    record (dict)
        The unit's cohort-manifest record.
    artifact (dict)
        The unit's result file (empty when the unit was never run).
    target (str)
        The tested target (``vocalizations.vocal_target``).

    Returns
    -------
    descriptors (dict)
        Flat column values; NaN or None where a section is missing.
    """

    unit_id = str(record["unit_id"]) if "unit_id" in record else str(record["unit_uid"])
    row = {"mouse_id": record["mouse_id"] if "mouse_id" in record else None,
           "rec_date": int(record["rec_date"]) if "rec_date" in record else None,
           "unit_id": unit_id, "probe": unit_id.split("_")[0],
           "cluster_group": record["cluster_group"] if "cluster_group" in record else None}

    encoding = _section(artifact, "kinematic_encoding")
    ran = _ran(encoding)
    selected = list(encoding["selected"]) if ran and "selected" in encoding else []
    descriptors = encoding["filter_descriptors"] if ran and "filter_descriptors" in encoding else []
    counts = encoding["spike_counts_per_session"] if ran and "spike_counts_per_session" in encoding else {}
    row.update({
        "no_model": bool(_section(encoding, "no_model")) if ran else None,
        "best_screened_only": bool(_section(encoding, "best_screened_only")) if ran else None,
        "n_selected": len(selected), "selected_features": "+".join(str(name) for name in selected),
        "representative_session": (str(encoding["representative_session"])
                                   if ran and "representative_session" in encoding else None),
        "final_fit_converged": (bool(encoding["final_fit_converged"])
                                if ran and "final_fit_converged" in encoding else None),
        "filter_peak_lag_seconds": (float(descriptors[0]["peak_lag_seconds"]) if descriptors
                                    else float("nan")),
        "quiet_at_floor": bool(_section(encoding, "quiet_at_floor")) if ran else None,
        "transfer_at_floor": bool(_section(encoding, "transfer_at_floor")) if ran else None,
        "n_draws_quiet": _finite_count(_section(encoding, "quiet_null")) if ran else 0,
        "n_draws_transfer": _finite_count(_section(encoding, "transfer_null")) if ran else 0,
        "transfer_n_frames": _number(encoding, "transfer_n_frames") if ran else float("nan"),
        "n_spikes_total": int(sum(int(entry["spikes"]) for entry in counts.values())),
        "n_quiet_spikes_total": int(sum(int(entry["quiet_spikes"]) for entry in counts.values()))})

    for test, name in (("occurrence", "vocal_occurrence"),
                       ("identity", target_section("vocalization_identity", target)),
                       ("nested", target_section("nested_vocal_decoding", target)),
                       ("nested_onset", NESTED_ONSET_SECTION)):
        section = _section(artifact, name)
        ran_test = _ran(section)
        draw_key = "n_shuffles" if test in ("occurrence", "nested_onset") else "n_permutations"
        row[f"n_draws_{test}"] = int(section[draw_key]) if ran_test and draw_key in section else 0
        row[f"at_floor_{test}"] = bool(_section(section, "at_floor")) if ran_test else None

    occurrence = _section(artifact, "vocal_occurrence")
    identity = _section(artifact, target_section("vocalization_identity", target))
    nested = _section(artifact, target_section("nested_vocal_decoding", target))
    onset = _section(artifact, NESTED_ONSET_SECTION)
    gating = _section(artifact, "vocal_gating")
    row.update({
        "occurrence_auroc": _number(occurrence, "auroc") if _ran(occurrence) else float("nan"),
        "occurrence_n_windows": _number(occurrence, "n_windows") if _ran(occurrence) else float("nan"),
        "identity_n_events": _number(identity, "n_events") if _ran(identity) else float("nan"),
        "identity_n_masked": _number(identity, "n_masked") if _ran(identity) else float("nan"),
        "identity_mid_p": _number(identity, "mid_p") if _ran(identity) else float("nan"),
        "identity_anti_aligned": (bool(identity["anti_aligned"]) if _ran(identity) and "anti_aligned" in identity
                                  else None),
        "nested_kappa_mean": _mean_or_nan(_section(nested, "kappas")) if _ran(nested) else float("nan"),
        "nested_n_events": _number(nested, "n_events") if _ran(nested) else float("nan"),
        "nested_onset_auroc": _number(onset, "auroc") if _ran(onset) else float("nan"),
        "nested_onset_control_auroc": (_number(onset, "control_auroc_on_windows") if _ran(onset)
                                       else float("nan")),
        "nested_onset_kappa_mean": _mean_or_nan(_section(onset, "kappas")) if _ran(onset) else float("nan"),
        "nested_onset_behavior_gain": (_number(onset, "behavior_over_no_behavior") if _ran(onset)
                                        else float("nan")),
        "gating_n_features_tested": _number(gating, "n_features_tested") if _ran(gating) else float("nan"),
        "gating_n_vocal_spikes": _number(gating, "n_vocal_spikes") if _ran(gating) else float("nan")})
    return row


def unit_row(record: dict, artifact: dict, target: str) -> dict:
    """
    Description
    -----------
    One unit's inputs to the correction: its p-values, z-scores, effect sizes and the reason any test is
    missing.

    A test is missing when its section is absent, was written as not run, or holds no finite p-value (a
    kinematic encoding with no scoreable fold, or a transfer with no model). Missing is never failed:
    the unit then drops out of that test's correction and of anything that needs it.

    Identity and nested are read from ``target``'s sections. Both targets' p-values, effect sizes and
    behavior gains are also copied as descriptors, suffixed by target, and are never corrected.

    Parameters
    ----------
    record (dict)
        The unit's cohort-manifest record (``unit_uid``, ``brain_area``, ``block_split`` and the rest),
        re-keyed by :func:`neural_cohort.rekey_brain_areas` when the areas come from the catalog.
    artifact (dict)
        The unit's result file, as :func:`neural_artifacts.read_unit_artifact` returns it; empty when the
        unit was never run.
    target (str)
        The target whose identity and nested sections are tested (``vocalizations.vocal_target``).

    Returns
    -------
    row (dict)
        Flat per-unit inputs: ``p_<test>``, ``z_<test>`` and ``reason_<test>`` for every test in
        :data:`TESTS`, plus the transfer slope, the occurrence response sign, the tested target, the
        gating feature, the effect sizes and the per-target descriptors; ``brain_area_manifest`` is the
        label the manifest carries (the area itself when the record was not re-keyed).
    """

    row = {"unit_uid": record["unit_uid"], "brain_area": record["brain_area"],
           "brain_area_manifest": (record["brain_area_manifest"] if "brain_area_manifest" in record
                                   else record["brain_area"]),
           "single_session": record["block_split"] is not None,
           "n_courtship_sessions": int(record["n_courtship_sessions"]),
           "n_vocal_sessions": int(record["n_vocal_sessions"]), "has_results": bool(artifact)}
    for test in TESTS:
        row[f"p_{test}"], row[f"z_{test}"], row[f"reason_{test}"] = float("nan"), float("nan"), None

    encoding = _section(artifact, "kinematic_encoding")
    if _ran(encoding):
        # A unit without a model is tested and fails quiet (p 1.0) and is untested on transfer (NaN),
        # whatever descriptive p-values its section carries (a best-screened-only unit stores the
        # maximum over every screened feature under its own keys, never under the tested ones).
        no_model = bool(_section(encoding, "no_model"))
        for test, prefix in (("quiet", "quiet"), ("transfer", "transfer")):
            p_value = _number(encoding, f"{prefix}_p")
            if no_model:
                p_value = 1.0 if test == "quiet" else float("nan")
            row[f"p_{test}"] = p_value
            row[f"z_{test}"] = null_z(_number(encoding, f"{prefix}_score"), _section(encoding, f"{prefix}_null"))
            if not np.isfinite(p_value):
                stated = _section(encoding, f"{prefix}_reason")
                row[f"reason_{test}"] = (stated if stated is not None
                                         else "no_scoreable_fold" if _section(encoding, "no_scoreable_fold")
                                         else "no_model" if no_model else "no_p_value")
        row["quiet_score"] = _number(encoding, "quiet_score")
        row["transfer_score"] = _number(encoding, "transfer_score")
        row["transfer_slope"] = _number(encoding, "transfer_slope")
    else:
        row["reason_quiet"] = row["reason_transfer"] = "not_run"
        row["quiet_score"] = row["transfer_score"] = row["transfer_slope"] = float("nan")

    for test, name, effect in (("occurrence", "vocal_occurrence", "gain"),
                               ("identity", target_section("vocalization_identity", target), "gain"),
                               ("nested", target_section("nested_vocal_decoding", target), "added"),
                               ("nested_onset", NESTED_ONSET_SECTION, "added")):
        section = _section(artifact, name)
        if _ran(section):
            row[f"p_{test}"] = _number(section, "p")
            row[f"z_{test}"] = _number(section, "z")
            row[f"{test}_effect"] = _number(section, effect)
            if not np.isfinite(row[f"p_{test}"]):
                row[f"reason_{test}"] = "no_p_value"
        else:
            row[f"{test}_effect"] = float("nan")
            row[f"reason_{test}"] = (section["reason"] if isinstance(section, dict) and "reason" in section
                                     else "not_run")
    occurrence = _section(artifact, "vocal_occurrence")
    row["response_sign"] = occurrence["response_sign"] if _ran(occurrence) and "response_sign" in occurrence else None
    # What behavior alone buys this unit's USVs over no behavior. A unit is never dropped for it, since it
    # is a property of the behavior model, not of the neuron; it is carried as a modifier so a nested
    # pass on a day where behavior predicts nothing is visible as such.
    nested = _section(artifact, target_section("nested_vocal_decoding", target))
    row["behavior_gain"] = (_number(nested, "behavior_over_no_behavior") if _ran(nested)
                             else float("nan"))
    row["identity_target"] = target
    # Both targets, uncorrected, so the other target can be read without re-running any unit.
    for each_target in VOCAL_TARGETS:
        identity = _section(artifact, target_section("vocalization_identity", each_target))
        nested = _section(artifact, target_section("nested_vocal_decoding", each_target))
        row[f"p_identity_{each_target}"] = _number(identity, "p") if _ran(identity) else float("nan")
        row[f"identity_effect_{each_target}"] = _number(identity, "gain") if _ran(identity) else float("nan")
        row[f"p_nested_{each_target}"] = _number(nested, "p") if _ran(nested) else float("nan")
        row[f"nested_effect_{each_target}"] = _number(nested, "added") if _ran(nested) else float("nan")
        row[f"behavior_gain_{each_target}"] = (_number(nested, "behavior_over_no_behavior") if _ran(nested)
                                                else float("nan"))

    gating = _section(artifact, "vocal_gating")
    if _ran(gating):
        row["p_gating"] = _number(gating, "p_unit")
        row["gating_feature"] = gating["p_unit_feature"] if "p_unit_feature" in gating else None
        row["gating_at_floor"] = bool(gating["p_unit_at_floor"]) if "p_unit_at_floor" in gating else False
        # The unit's gating z: the winning feature's interaction margin over its null, in null SDs.
        feature = row["gating_feature"]
        per_feature = gating["per_feature"] if "per_feature" in gating else {}
        row["z_gating"] = (_number(per_feature[feature], "sigma_margin")
                           if feature is not None and feature in per_feature else float("nan"))
        if not np.isfinite(row["p_gating"]):
            row["reason_gating"] = "no_p_value"
        # The second family: the interaction also beats the feature's quiet main effect. A section written
        # before the family existed has no such p-value, and reads as that test not having run.
        row["p_gating_pose"] = _number(gating, "p_unit_pose")
        row["gating_pose_feature"] = gating["p_unit_pose_feature"] if "p_unit_pose_feature" in gating else None
        row["gating_pose_at_floor"] = (bool(gating["p_unit_pose_at_floor"]) if "p_unit_pose_at_floor" in gating
                                       else False)
        pose_feature = row["gating_pose_feature"]
        row["z_gating_pose"] = (_number(per_feature[pose_feature], "sigma_margin")
                                if pose_feature is not None and pose_feature in per_feature else float("nan"))
        if not np.isfinite(row["p_gating_pose"]):
            row["reason_gating_pose"] = "no_p_value"
    else:
        row["gating_feature"] = row["gating_pose_feature"] = None
        row["gating_at_floor"] = row["gating_pose_at_floor"] = False
        row["reason_gating"] = row["reason_gating_pose"] = (gating["reason"] if isinstance(gating, dict)
                                                            and "reason" in gating else "not_run")
    row.update(unit_descriptors(record, artifact, target))
    return row


def fdr_reject(p_values: np.ndarray, q: float, method: str) -> np.ndarray:
    """
    Description
    -----------
    The false-discovery rejections of one test across units.

    ``"bh"`` is the Benjamini-Hochberg step-up procedure; ``"by"`` is Benjamini-Yekutieli, the same
    procedure at ``q / sum_{i<=m} 1/i``, valid under any dependence between the units' p-values. NaN
    p-values are carried through as non-rejections and never counted in ``m``.

    Parameters
    ----------
    p_values (np.ndarray)
        One p-value per unit, NaN where the test did not run.
    q (float)
        Target false-discovery rate.
    method (str)
        One of :data:`FDR_METHODS`.

    Returns
    -------
    rejected (np.ndarray)
        Boolean mask, True where the null is rejected.
    """

    if method not in FDR_METHODS:
        msg = f"inference.fdr_method must be one of {list(FDR_METHODS)}; got {method!r}."
        raise ValueError(msg)
    values = np.asarray(p_values, dtype=np.float64)
    m = int(np.isfinite(values).sum())
    level = q if method == "bh" else q / float(np.sum(1.0 / np.arange(1, max(m, 1) + 1)))
    return benjamini_hochberg(values, level)[0]


def transfer_state(passed, slope: float) -> str:
    """
    Description
    -----------
    The transfer read as a property of the unit: ``transferring`` when the transfer test passes with a
    positive calibration slope, ``reversed`` when it passes with a negative one (the frozen quiet filter
    orders the vocal bins the opposite way), ``not_detected`` when it was tested and did not pass, and
    ``untested`` when it could not run.

    The state is reported beside the category and never decides it. The transfer scores a filter frozen
    from the quiet fit, so its sensitivity follows the strength of the quiet encoding (a weak filter is a
    weak predictor whatever happens to the relationship during vocalization), and a pass does not
    condition on vocal state (a filter on a feature that itself predicts vocalizing can transfer through
    the vocal drive it predicts). Neither direction qualifies it as a criterion.

    Parameters
    ----------
    passed (bool | None)
        The transfer's corrected pass state: True, False, or None when it did not run.
    slope (float)
        The transfer's pooled calibration slope.

    Returns
    -------
    state (str)
        One of :data:`TRANSFER_STATES`.
    """

    if passed is None:
        return "untested"
    if passed is False:
        return "not_detected"
    return "reversed" if bool(np.isfinite(slope) and slope < 0) else "transferring"


def classify_unit(passes: dict, slope: float) -> tuple[str, dict]:
    """
    Description
    -----------
    One unit's primary category, its subclasses and its modifiers.

    ``passes`` maps each test to True (rejected after correction), False (tested, not rejected) or None
    (not tested). A missing test is neither a pass nor a failure, so a rule that needs a test to pass, or
    to fail, is not met by a missing one. A vocal test is any of occurrence, nested onset, identity and
    nested. The rules, first match wins:

    1. Transformer OR -- quiet passes and a nested test passes: nested makes the content branch, nested
       onset the onset branch, and a unit can meet both. Subclasses: the branches met (``content``,
       ``onset``). Each component is corrected across units on its own; requiring every component to pass
       is an intersection-union test, so no combined p-value exists and none is corrected. A gating pass
       on such a unit is a modifier (``gated``, ``gated_pose``), not a category: both tunings are present
       on their own, so the interaction is a modulation of a unit that already combines the two inputs.
    2. Transformer AND -- a gating family passes and the interaction beats the main effect of the input the
       unit is otherwise tuned to. Two routes, each a subclass: ``vocal`` when quiet does not pass, a vocal
       test passes and ``gating`` passes (the interaction beats the vocal main effect, so the vocal response
       exists only under the pose condition); ``pose`` when quiet passes, no nested test passes and
       ``gating_pose`` passes (the interaction also beats the feature's quiet main effect, so the pose
       tuning alone does not account for the unit). A gating pass alone, with neither tuning, names no
       category.
    3. Buffer USV -- quiet does not pass and a vocal test passes. Subclasses, one per aspect that passes:
       ``onset`` or ``onset_beyond_behavior``, ``content`` or ``content_beyond_behavior`` (the nested test
       replaces its marginal one when both pass).
    4. Buffer POSE -- quiet passes. No nested test passes here, so a marginal vocal pass (occurrence,
       identity), when there is one, is a vocal signal accounted for by behavior; it is carried in
       ``vocal_tests_passed``. A gating pass whose interaction does not beat the quiet main effect is
       carried in ``gated``.
    5. None.

    The names are circuit elements. A transformer combines the two inputs, pose and vocalization: AND
    when the unit's response is the conjunction of the two (the interaction exceeds the main effect of
    the input the unit is otherwise tuned to), OR when the two drive the unit independently (both tunings
    present on their own). A buffer is tuned to one input and is named by it: USV, the recorded animal's
    vocalizations, or POSE, the tracked pose of both animals and its dynamics, the kinematic features.
    In the mixed-selectivity vocabulary these are nonlinear mixed, linear mixed and pure selectivity; a
    Transformer OR may carry an interaction as a modifier.

    The transfer is not part of any rule: its state (:func:`transfer_state`) is a modifier of every unit,
    and the report counts the states among the quiet-encoding and the Transformer OR units. Which marginal
    decoding (identity for content, occurrence for onset) also passed is a note on a unit meeting a
    branch, not a subclass.

    Parameters
    ----------
    passes (dict)
        ``{test: True | False | None}`` for every test in :data:`TESTS`.
    slope (float)
        The transfer's pooled calibration slope.

    Returns
    -------
    category (str)
        One of :data:`CATEGORIES`.
    modifiers (dict)
        ``subclasses`` (``+``-joined, ``""`` when the category has none), ``transformation_branches``
        (the branches the unit meets whatever its category, ``+``-joined, ``""`` for none),
        ``marginal_decoding`` (for a unit meeting a branch, the branches whose marginal decoding also
        passed, ``+``-joined or ``none``; None otherwise), ``transfer_state`` (one of
        :data:`TRANSFER_STATES`), ``vocal_tests_passed``, ``nested``, ``nested_onset``, ``gated`` and
        ``gated_pose``.
    """

    quiet = passes["quiet"] is True
    vocal_pass = [test for test in VOCAL_TESTS if passes[test] is True]
    branches = [branch for branch, components in TRANSFORMATION_BRANCHES.items()
                if all(passes[test] is True for test in components)]
    subclasses: list = []
    if branches:
        category, subclasses = "Transformer OR", branches
    elif not quiet and vocal_pass and passes["gating"] is True:
        category, subclasses = "Transformer AND", ["vocal"]
    elif quiet and passes["gating_pose"] is True:
        # no nested pass here, or the unit would be a Transformer OR above
        category, subclasses = "Transformer AND", ["pose"]
    elif not quiet and vocal_pass:
        category = "Buffer USV"
        for marginal, nested in (("occurrence", "nested_onset"), ("identity", "nested")):
            aspect = "onset" if marginal == "occurrence" else "content"
            if passes[nested] is True:
                subclasses.append(f"{aspect}_beyond_behavior")
            elif passes[marginal] is True:
                subclasses.append(aspect)
    elif quiet:
        category = "Buffer POSE"
    else:
        category = "None"
    marginal = ("+".join(branch for branch in branches if passes[BRANCH_MARGINAL[branch]] is True) or "none"
                if branches else None)
    modifiers = {"subclasses": "+".join(subclasses), "transformation_branches": "+".join(branches),
                 "marginal_decoding": marginal, "transfer_state": transfer_state(passes["transfer"], slope),
                 "vocal_tests_passed": "+".join(vocal_pass) if vocal_pass else "none",
                 "nested": passes["nested"], "nested_onset": passes["nested_onset"],
                 "gated": passes["gating"], "gated_pose": passes["gating_pose"]}
    return category, modifiers


def _passes(p_values: np.ndarray, rejected: np.ndarray) -> list:
    """
    Description
    -----------
    Per-unit pass state of one test: True, False, or None where it did not run.

    Parameters
    ----------
    p_values (np.ndarray)
        The test's p-values, NaN where it did not run.
    rejected (np.ndarray)
        The correction's rejections.

    Returns
    -------
    states (list)
        One of True, False or None per unit.
    """

    return [None if not np.isfinite(p) else bool(r) for p, r in zip(p_values, rejected, strict=True)]


def _draw_counts(artifacts: dict, target: str) -> dict:
    """
    Description
    -----------
    The most common number of null draws behind each test, for its floor requirement.

    Parameters
    ----------
    artifacts (dict)
        ``{unit_uid: result file}``.
    target (str)
        The target whose identity and nested sections are tested.

    Returns
    -------
    draws (dict)
        ``{test: draws}``, absent for a test no unit ran.
    """

    found: dict = {test: [] for test in TESTS}
    for artifact in artifacts.values():
        encoding = _section(artifact, "kinematic_encoding")
        if _ran(encoding):
            for test in ("quiet", "transfer"):
                null = _section(encoding, f"{test}_null")
                if null is not None and np.size(null):
                    found[test].append(int(np.size(null)))
        for test, name, key in (("occurrence", "vocal_occurrence", "n_shuffles"),
                                ("identity", target_section("vocalization_identity", target), "n_permutations"),
                                ("nested", target_section("nested_vocal_decoding", target), "n_permutations"),
                                ("nested_onset", NESTED_ONSET_SECTION, "n_shuffles"),
                                ("gating", "vocal_gating", "n_draws"),
                                ("gating_pose", "vocal_gating", "n_draws")):
            section = _section(artifact, name)
            if _ran(section) and key in section:
                found[test].append(int(section[key]))
    return {test: int(np.bincount(values).argmax()) for test, values in found.items() if values}


def correlation_matrix(values: np.ndarray) -> np.ndarray:
    """
    Description
    -----------
    Pearson correlation between the columns of ``values``, NaN wherever a column has no spread.

    The cross-test correlation of z-scores is how the conjunction's stringency is reported, so a test whose
    z-scores do not vary across the group gives an undefined correlation rather than a division by zero.

    Parameters
    ----------
    values (np.ndarray)
        ``(n_units, n_tests)`` z-scores, all finite.

    Returns
    -------
    correlation (np.ndarray)
        ``(n_tests, n_tests)`` correlation matrix.
    """

    centered = values - values.mean(axis=0)
    spread = np.sqrt(np.sum(centered ** 2, axis=0))
    correlation = np.full((values.shape[1], values.shape[1]), np.nan)
    varying = spread > 0
    if varying.any():
        normalized = centered[:, varying] / spread[varying]
        correlation[np.ix_(varying, varying)] = normalized.T @ normalized
    return correlation


def _subclass_counts(subclasses: pls.Series) -> dict:
    """
    Description
    -----------
    How many units of one category carry each subclass. A unit holding several subclasses counts once
    under each, so the counts can sum to more than the category's size.

    Parameters
    ----------
    subclasses (pls.Series)
        The category's ``subclasses`` column (``+``-joined names, ``""`` for none).

    Returns
    -------
    counts (dict)
        ``{subclass: units}``, empty when the category has no subclasses.
    """

    counts: dict = {}
    for joined in subclasses.fill_null("").to_list():
        for name in (joined.split("+") if joined else []):
            counts[name] = counts[name] + 1 if name in counts else 1
    return counts


def _transfer_counts(states: pls.Series) -> dict:
    """
    Description
    -----------
    How many units of a set are in each transfer state, every state listed even at zero.

    Parameters
    ----------
    states (pls.Series)
        The set's ``transfer_state`` column.

    Returns
    -------
    counts (dict)
        ``{state: units}`` for every state in :data:`TRANSFER_STATES`.
    """

    values = states.fill_null("untested").to_list()
    return {state: int(sum(value == state for value in values)) for state in TRANSFER_STATES}


def _area_report(frame: pls.DataFrame, q: float, draws: dict) -> dict:
    """
    Description
    -----------
    The cohort report of one correction group (one area, or the pooled cohort).

    Parameters
    ----------
    frame (pls.DataFrame)
        The group's per-unit table after correction.
    q (float)
        Target false-discovery rate.
    draws (dict)
        The most common number of draws per test.

    Returns
    -------
    report (dict)
        Per test: units tested, units rejected, units excluded by reason and the floor requirement (for
        the two gating families, read off the Bonferroni-adjusted floor their units reach, ``floor_p``).
        ``transformation``: per branch, the units on which both components ran and the units meeting both
        (``n_transformation``), the units meeting any branch whatever their category
        (``n_meeting_any_branch``), the number of Transformer OR units (``n_units``, those meeting a
        branch), and their transfer states. ``removed_by_requirement``: the share of
        quiet-encoding units each nested test removes, over
        the units on which it was tested (a missing test is neither a pass nor a fail), and
        ``transfer_among_quiet_encoding``, the transfer states of the same units. The correlation matrix of
        the z-scores of the quiet, transfer, occurrence, identity and both nested tests; the category and
        subclass counts; and how many transformation units sit where the behavior control buys nothing
        over no behavior, which are kept and counted.
    """

    report: dict = {"n_units": frame.height, "tests": {}}
    for test in TESTS:
        tested = frame.filter(pls.col(f"p_{test}").is_not_nan())
        entry = {"n_tested": tested.height, "n_rejected": int(frame[f"pass_{test}"].fill_null(False).sum())}
        reasons = frame.filter(pls.col(f"p_{test}").is_nan())[f"reason_{test}"].fill_null("unknown")
        entry["excluded"] = dict(zip(*np.unique(reasons.to_numpy().astype(str), return_counts=True),
                                     strict=True)) if reasons.len() else {}
        entry["excluded"] = {str(k): int(v) for k, v in entry["excluded"].items()}
        if test in draws and tested.height:
            entry["n_draws"] = draws[test]
            entry["floor_requirement"] = bh_floor_requirement(tested.height, q, draws[test])
        if test.startswith("gating"):
            # A unit's gating p is Bonferroni-adjusted over its features, so it floors at
            # F / (N + 1) rather than 1 / (N + 1); the requirement is read off the floor reached.
            floored = frame.filter(pls.col(f"{test}_at_floor"))[f"p_{test}"].drop_nans()
            entry["floor_p"] = float(floored.min()) if floored.len() else None
            entry["floor_requirement"] = (tested.height * entry["floor_p"] / q
                                          if entry["floor_p"] is not None else None)
        report["tests"][test] = entry

    transformation = frame.filter(pls.col("category") == "Transformer OR")
    branches = {}
    for branch, components in TRANSFORMATION_BRANCHES.items():
        # A branch is tested on the units where both components ran, and met where both pass.
        tested = frame.filter(pls.all_horizontal([pls.col(f"pass_{test}").is_not_null() for test in components]))
        met = tested.filter(pls.all_horizontal([pls.col(f"pass_{test}").fill_null(False) for test in components]))
        branches[branch] = {"n_tested": tested.height, "n_transformation": met.height}
    meeting = frame.filter(pls.col("transformation_branches").fill_null("") != "")
    report["transformation"] = {"branches": branches, "n_meeting_any_branch": meeting.height,
                                "n_units": transformation.height,
                                "transfer": _transfer_counts(transformation["transfer_state"])}

    encoded = frame.filter(pls.col("pass_quiet").fill_null(False))
    if encoded.height:
        # Each requirement's share is taken over the quiet-encoding units on which it was tested: a unit
        # whose test could not run was not removed by it, and is reported in n_tested instead.
        removed = {"n_quiet_encoding": encoded.height}
        for requirement in ("nested", "nested_onset"):
            tested = encoded.filter(pls.col(f"pass_{requirement}").is_not_null())
            kept = tested[f"pass_{requirement}"]
            removed[requirement] = {"n_tested": tested.height,
                                    "share_removed": float(1.0 - kept.mean()) if tested.height else None}
        report["removed_by_requirement"] = removed
        report["transfer_among_quiet_encoding"] = _transfer_counts(encoded["transfer_state"])
    columns = [f"z_{test}" for test in ("quiet", "transfer", "occurrence", "identity", "nested",
                                        "nested_onset")]
    z = frame.select(columns).to_numpy().astype(np.float64)
    complete = np.isfinite(z).all(axis=1)
    report["z_correlation"] = {"tests": [c[2:] for c in columns], "n_units": int(complete.sum()),
                               "pearson": (correlation_matrix(z[complete]).tolist() if complete.sum() > 2 else None)}
    report["categories"] = {name: int((frame["category"] == name).sum()) for name in CATEGORIES}
    report["subclasses"] = {name: _subclass_counts(frame.filter(pls.col("category") == name)["subclasses"])
                            for name in CATEGORIES}
    # The column is Null-typed when no unit in the group has a nested result (a partial run, an area
    # without vocal tests); the cast keeps the comparison legal, and an unknown value is not "uninformative".
    informative = transformation["behavior_informative"].cast(pls.Boolean).fill_null(True)
    report["transformation_where_behavior_uninformative"] = int((~informative).sum())
    return report


def split_excluded_days(cohort: list, excluded_recording_days: tuple | list) -> tuple[list, dict]:
    """
    Description
    -----------
    Separate the cohort records of the excluded recording days from the rest.

    Parameters
    ----------
    cohort (list)
        The cohort manifest (:func:`neural_cohort.build_cohort_manifest`); each record carries ``rec_date``.
    excluded_recording_days (Iterable)
        Recording days to leave out, as ``YYYYMMDD`` strings or integers.

    Returns
    -------
    kept (list)
        The records of every other day, in their original order.
    left_out (dict)
        ``{day: [unit_uid, ...]}`` for every requested day, an empty list when the cohort holds no unit of it.
    """

    days = [str(day) for day in excluded_recording_days]
    left_out = {day: [record["unit_uid"] for record in cohort if str(record["rec_date"]) == day]
                for day in days}
    kept = [record for record in cohort if str(record["rec_date"]) not in days]
    return kept, left_out


def consolidate(cohort: list, artifacts: dict, settings: dict,
                excluded_recording_days: tuple | list = ()) -> tuple[pls.DataFrame, dict]:
    """
    Description
    -----------
    Correct every test across units, form the transformation intersection, and classify each unit.

    Units are grouped by brain area unless ``cohort.pool_areas`` pools them, and each group is corrected on
    its own, so one area's count never depends on how many units of another were run. Single-session
    units enter the correction only when ``inference.include_single_session_units`` admits them; when
    excluded they are still listed, with every pass state and category left empty. Units of an excluded
    recording day are left out before any correction and are not listed at all: they count nowhere, so
    the table and the report describe the cohort without those days.

    Parameters
    ----------
    cohort (list)
        The cohort manifest (:func:`neural_cohort.build_cohort_manifest`).
    artifacts (dict)
        ``{unit_uid: result file}``; a unit without one is listed as having no results.
    settings (dict)
        Full neural-modeling settings; reads ``inference.fdr_q``, ``inference.fdr_method``,
        ``inference.include_single_session_units``, ``cohort.pool_areas`` and
        ``vocalizations.vocal_target``.
    excluded_recording_days (Iterable)
        Recording days (``YYYYMMDD``) whose units are left out before any correction.

    Returns
    -------
    table (pls.DataFrame)
        One row per unit: inputs, the per-test pass states, the category and the modifiers.
    report (dict)
        ``{correction group: report}`` (see :func:`_area_report`), plus ``excluded_single_session`` and
        ``excluded_recording_days`` (``{day: [unit_uid, ...]}``).
    """

    cohort, left_out_days = split_excluded_days(cohort, excluded_recording_days)
    significance = settings["inference"]
    q, method = float(significance["fdr_q"]), significance["fdr_method"]
    include_single = bool(significance["include_single_session_units"])
    target = vocal_target(settings)
    rows = [unit_row(record, artifacts[record["unit_uid"]] if record["unit_uid"] in artifacts else {}, target)
            for record in cohort]
    for row in rows:
        row["corrected"] = include_single or not row["single_session"]
        row["group"] = "pooled" if settings["cohort"]["pool_areas"] else row["brain_area"]

    draws = _draw_counts(artifacts, target)
    out, report = [], {}
    for group in sorted({row["group"] for row in rows}):
        members = [row for row in rows if row["group"] == group and row["corrected"]]
        if not members:
            continue
        for test in TESTS:
            p_values = np.array([row[f"p_{test}"] for row in members], dtype=np.float64)
            for row, corrected_state in zip(members, _passes(p_values, fdr_reject(p_values, q, method)),
                                            strict=True):
                # A rejected decoding with a non-positive effect is a fail, not a pass: a gain at or below
                # zero can floor a one-sided p when its null is centered further below zero, and that is
                # not information carried.
                signed_fail = (corrected_state is True and test in SIGNED_TESTS
                               and not row[f"{test}_effect"] > 0)
                row[f"pass_{test}"] = False if signed_fail else corrected_state
        for row in members:
            category, modifiers = classify_unit({test: row[f"pass_{test}"] for test in TESTS},
                                                row["transfer_slope"])
            row.update({"category": category, **modifiers,
                        "behavior_informative": (None if not np.isfinite(row["behavior_gain"])
                                                  else bool(row["behavior_gain"] > 0))})
        out.extend(members)
        frame = pls.DataFrame(members, infer_schema_length=None)
        report[group] = _area_report(frame, q, draws)

    excluded = [row for row in rows if not row["corrected"]]
    for row in excluded:
        row.update({f"pass_{test}": None for test in TESTS})
        row.update({"category": None, "subclasses": None, "transformation_branches": None,
                    "marginal_decoding": None, "transfer_state": None, "vocal_tests_passed": None,
                    "nested": None, "nested_onset": None, "gated": None, "gated_pose": None,
                    "behavior_informative": None})
    report["excluded_single_session"] = [row["unit_uid"] for row in excluded]
    report["excluded_recording_days"] = left_out_days
    table = pls.DataFrame(out + excluded, infer_schema_length=None)
    return table, report


def stale_sections(artifacts: dict, settings: dict) -> dict:
    """
    Description
    -----------
    Every section of every unit file written under settings other than the consolidation's own, read from
    the per-section provenance. A resumed run keeps a section only when its hash matches, so a mismatch
    here means the files were written under one settings file and are being consolidated under another
    (or a run was resumed under changed settings into a directory still holding older sections).

    Parameters
    ----------
    artifacts (dict)
        ``{unit_uid: result file}``.
    settings (dict)
        The consolidation's settings.

    Returns
    -------
    stale (dict)
        ``{unit_uid: [section, ...]}`` for every unit holding at least one stale section.
    """

    current = compute_settings_sha256(settings)
    stale = {}
    for uid, artifact in artifacts.items():
        if not artifact or "section_provenance" not in artifact:
            continue
        provenance = artifact["section_provenance"]
        sections = [name for name in artifact if name not in ("identity", "provenance", "section_provenance")
                    and (name not in provenance or provenance[name]["settings_sha256"] != current)]
        if sections:
            stale[uid] = sections
    return stale


def main() -> int:
    """
    Description
    -----------
    Command-line entry: read the run's cohort manifest from ``--results-directory`` (or build it from the
    settings when the directory holds none), re-key every unit's brain area from the unit catalog
    (``paths.catalog_path`` unless ``--catalog-path`` names another file), leave out the units of
    ``--exclude-recording-days`` without reading their files, read every other unit's result file, refuse
    sections written under other settings than these (unless ``--allow-stale-sections`` excludes them),
    consolidate, and write ``neural_cohort_table.csv`` and ``neural_cohort_report.pkl`` (the report, the
    provenance of this step, the excluded recording days, the brain-area re-key and the distinct settings
    hashes found in the unit files) into ``--output-directory``.

    Parameters
    ----------
    None

    Returns
    -------
    status (int)
        Process exit status.
    """

    parser = argparse.ArgumentParser(description="Cohort-level correction and unit classification.")
    parser.add_argument("--results-directory", dest="results_directory", required=True)
    parser.add_argument("--output-directory", dest="output_directory", required=True)
    parser.add_argument("--settings-path", dest="settings_path", default=None)
    parser.add_argument("--allow-stale-sections", dest="allow_stale_sections", action="store_true",
                        help="consolidate even when some sections were written under other settings; those "
                             "sections are then excluded with the reason 'stale_settings'")
    parser.add_argument("--exclude-recording-days", dest="excluded_recording_days", nargs="*", default=(),
                        metavar="YYYYMMDD",
                        help="recording days whose units are left out before any correction and listed "
                             "nowhere but in the report")
    parser.add_argument("--catalog-path", dest="catalog_path", default=None,
                        help="the unit catalog whose brain_area column re-keys the manifest's labels before the "
                             "units are grouped (default: paths.catalog_path of the settings)")
    args = parser.parse_args()

    settings = load_settings(args.settings_path)
    # The run's own manifest, when the results directory holds one, so the unit list is the one the run
    # planned and not a rebuild from a catalog or USV summaries that may have changed since.
    manifest_path = pathlib.Path(args.results_directory) / MANIFEST_NAME
    cohort = (load_manifest(str(manifest_path), settings)["units"] if manifest_path.exists()
              else build_cohort_manifest(settings))
    # The brain area is a label the manifest took from the catalog at planning time; the catalog current now
    # is the source of it, so the records are re-keyed before anything is grouped by area.
    catalog_path = args.catalog_path if args.catalog_path else settings["paths"]["catalog_path"]
    cohort, brain_areas = rekey_brain_areas(cohort, catalog_path)
    print(rekey_summary_line(brain_areas))
    kept, left_out_days = split_excluded_days(cohort, args.excluded_recording_days)
    for day, uids in left_out_days.items():
        print(f"recording day {day} left out: {len(uids)} units")
    artifacts = {record["unit_uid"]: read_unit_artifact(args.results_directory, record["unit_uid"])
                 for record in kept}
    stale = stale_sections(artifacts, settings)
    if stale:
        n_sections = sum(len(sections) for sections in stale.values())
        example = next(iter(stale.items()))
        print(f"[!] {n_sections} sections in {len(stale)} unit files were written under other settings than "
              f"this consolidation's (e.g. {example[0]}: {example[1]})")
        if not args.allow_stale_sections:
            print("    re-run those units under these settings, or pass --allow-stale-sections to exclude them")
            return 1
        for uid, sections in stale.items():
            for section in sections:
                artifacts[uid][section] = {"ran": False, "reason": "stale_settings"}
    table, report = consolidate(cohort, artifacts, settings, args.excluded_recording_days)
    hashes = sorted({artifact["provenance"]["settings_sha256"] for artifact in artifacts.values()
                     if artifact and "provenance" in artifact})
    output = pathlib.Path(args.output_directory)
    output.mkdir(parents=True, exist_ok=True)
    table.drop([c for c in table.columns if table[c].dtype == pls.Object]).write_csv(output / "neural_cohort_table.csv")
    with atomic_output_path(output / "neural_cohort_report.pkl") as temporary, \
            pathlib.Path(temporary).open("wb") as handle:
        pickle.dump({"report": report, "provenance": build_provenance(settings), "brain_areas": brain_areas,
                     "excluded_recording_days": [str(day) for day in args.excluded_recording_days],
                     "unit_settings_sha256": hashes}, handle)
    for group, entry in report.items():
        if group not in ("excluded_single_session", "excluded_recording_days"):
            print(f"{group}: {entry['n_units']} units | categories {entry['categories']}")
    if len(hashes) > 1:
        print(f"[!] the unit files were written under {len(hashes)} different settings")
    return 0


if __name__ == "__main__":
    sys.exit(main())
