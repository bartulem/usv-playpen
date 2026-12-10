"""
@author: bartulem
Run the cohort-scale behavior control: select its features once, then fit it once per recording day.

Both stages run once per cohort, not once per unit. The per-unit nested decoding reads what this
writes and refuses to run on an artifact that disagrees with its settings.

``fit`` fits the control for one target (``--target``, default ``vocalizations.vocal_target``):
the torus regression for ``"manifold"``, the behavioral modeling's multinomial logistic regression
for ``"multinomial"`` and its two-class form for ``"onset"``, on the features frozen at
``nested_vocal_decoding.reduced_model_features[target]``, and writes it to
``behavior_control_model_path[target]`` with the days it left out (``--exclude-days``). Every unit runs
the nested decoding on all three, so all three controls must be fitted, one run each.

``select`` runs this package's own forward selection for the torus control. The shipped feature sets
come from the behavioral modeling's selections instead (``paths.behavior_selection_result_path``
points at them), so ``select`` takes an explicit ``--output`` and never writes onto that path. After a
selection the settings' ``reduced_model_features`` must be updated by hand, so the behavior the
neuron is measured against never changes as a side effect of a re-run.

Usage:
    python -m usv_playpen.neural_modeling.main_behavior_control_dispatcher --stage fit --target manifold
    python -m usv_playpen.neural_modeling.main_behavior_control_dispatcher --stage fit --target multinomial
    python -m usv_playpen.neural_modeling.main_behavior_control_dispatcher --stage fit --target onset
    python -m usv_playpen.neural_modeling.main_behavior_control_dispatcher --stage select --output <file>
"""

from __future__ import annotations

import argparse
import json
import pathlib
import pickle
import time

import numpy as np

from .behavior_control_model import (
    assemble_cohort,
    assemble_onset_cohort,
    behavior_history_lags,
    fit_category_control_models,
    fit_control_models,
    fit_onset_control_models,
    select_control_features,
    write_control_model,
)
from .neural_nested_decoding import reduced_model_features, vocal_target


def load_settings(path: str | None) -> dict:
    """
    Description
    -----------
    The run's settings, from the given file or the shipped one.

    Parameters
    ----------
    path (str | None)
        Settings file, or None for the packaged default.

    Returns
    -------
    settings (dict)
        The whole neural-modeling settings dict.
    """

    resolved = (pathlib.Path(path) if path is not None
                else pathlib.Path(__file__).resolve().parent.parent
                / "_parameter_settings" / "neural_modeling_settings.json")
    with resolved.open() as handle:
        return json.load(handle)


def session_directories(settings: dict, excluded_days: list) -> list:
    """
    Description
    -----------
    Every session named by the run's session lists, minus any excluded recording days.

    Parameters
    ----------
    settings (dict)
        The whole neural-modeling settings dict.
    excluded_days (list)
        Eight-character day keys to drop.

    Returns
    -------
    directories (list)
        Full session directory paths.
    """

    directories = []
    for list_file in settings["paths"]["session_list_files"]:
        for line in pathlib.Path(list_file).read_text().splitlines():
            entry = line.strip()
            if entry and pathlib.Path(entry).name[:8] not in excluded_days:
                directories.append(entry)
    return directories


def holdout_description(artifact: dict) -> str:
    """
    Description
    -----------
    One phrase naming how a fitted control's folds were trained, from its stored training weights.

    Parameters
    ----------
    artifact (dict)
        A fitted control.

    Returns
    -------
    description (str)
        For example ``"same-day rows x10, other days x1"``.
    """

    weights = artifact["training_weights"]
    return f"same-day rows x{weights['same_day']:g}, other days x{weights['other_days']:g}"


def negative_sessions_line(artifact: dict, score: str) -> str:
    """
    Description
    -----------
    How many held-out sessions the control predicted worse than its no-behavior reference, with the median
    per-session gain.

    Parameters
    ----------
    artifact (dict)
        A fitted control with ``per_session`` scores.
    score (str)
        ``"log_score_gain"`` for the logistic controls, ``"behavior_gain"`` for the torus control (its
        ``behavior`` minus ``no_behavior``).

    Returns
    -------
    line (str)
        The report line.
    """

    gains = []
    for scores in artifact["per_session"].values():
        gain = (scores["behavior"] - scores["no_behavior"] if score == "behavior_gain" else scores[score])
        if np.isfinite(gain):
            gains.append(float(gain))
    negative = sum(gain < 0.0 for gain in gains)
    return (f"  per session: {negative} of {len(gains)} below no behavior, median gain "
            f"{np.median(gains) if gains else float('nan'):+.5f}")


def convergence_line(artifact: dict) -> str:
    """
    Description
    -----------
    How many of a logistic control's distinct fits converged.

    Parameters
    ----------
    artifact (dict)
        A fitted multinomial or onset control, whose fold records carry ``converged``.

    Returns
    -------
    line (str)
        The report line.
    """

    fits = {id(record): record["converged"] for record in artifact["coefficients"].values()}
    return f"  fits: {sum(fits.values())} of {len(fits)} converged"


def main(message_output=print) -> None:
    """
    Description
    -----------
    Assemble the cohort once, then run the requested stage.

    Parameters
    ----------
    message_output (Callable)
        Where run progress goes; the module convention, so a caller can capture it.

    Returns
    -------
    None
    """

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("select", "fit"), required=True)
    parser.add_argument("--settings", default=None, help="settings file; default is the shipped one")
    parser.add_argument("--output", default=None, help="destination; default comes from settings")
    parser.add_argument("--design-cache", default=None,
                        help="where the assembled design is written for the workers to memory-map")
    parser.add_argument("--n-workers", type=int, default=6)
    parser.add_argument("--exclude-days", nargs="*", default=[],
                        help="recording days to leave out entirely, as eight-character keys")
    parser.add_argument("--target", choices=("manifold", "multinomial", "onset"), default=None,
                        help="which target's control to select or fit; default is "
                             "vocalizations.vocal_target")
    arguments = parser.parse_args()

    settings = load_settings(arguments.settings)
    # Every unit runs the nested decoding on all three targets, so all three controls are fitted, one run
    # each; the settings
    # are not edited, so the artifact's settings hash matches the shipped file.
    target = arguments.target if arguments.target is not None else vocal_target(settings)
    if arguments.stage == "select" and target != "manifold":
        msg = "the select stage runs the torus control's selection; set vocal_target to 'manifold'."
        raise ValueError(msg)
    if arguments.stage == "select" and arguments.output is None:
        msg = ("the select stage needs --output: paths.behavior_selection_result_path names the "
               "behavioral modeling's selection, which must not be overwritten.")
        raise ValueError(msg)
    # Resolve the feature set before the (slow) assembly, so a missing or drifted selection artifact
    # fails early. The select stage tolerates a missing file, since it is about to write one, and uses
    # the frozen list as its independent reference.
    features = (reduced_model_features(settings, target) if arguments.stage == "fit"
                else reduced_model_features(settings, target, require_selection_file=False))

    directories = session_directories(settings, list(arguments.exclude_days))
    # History length of the behavior design, in tracking frames: the per-unit side's
    # floor(history_pre_seconds * fps), 600 = 4 s at 150 fps. Recorded in the artifact, which the per-unit
    # nested decoding checks against the unit's own design.
    n_lags = behavior_history_lags(settings, directories)
    message_output(f"{len(directories)} sessions listed"
          f"{f', excluding {list(arguments.exclude_days)}' if arguments.exclude_days else ''}",
          flush=True)

    started = time.time()
    if target == "onset":
        # The onset control is trained on the occurrence decoder's own two classes: clean USV onsets
        # against quiet tiles, assembled per session as the per-unit side assembles them.
        cohort = assemble_onset_cohort(directories, settings, n_lags, arguments.n_workers)
        for session_id, reason in cohort["skipped"].items():
            message_output(f"  skipped {session_id}: {reason}", flush=True)
        message_output(f"{len(cohort['session_ids'])} sessions, {int((cohort['labels'] == 1).sum()):,} USV onsets "
                       f"and {int((cohort['labels'] == 0).sum()):,} quiet tiles, "
                       f"{len(cohort['feature_names'])} features ({time.time() - started:.0f} s)", flush=True)
    else:
        cohort = assemble_cohort(directories, settings, n_lags, arguments.n_workers)
        for session_id, reason in cohort["skipped"].items():
            message_output(f"  skipped {session_id}: {reason}", flush=True)
        message_output(f"{len(cohort['session_ids'])} sessions, {cohort['positions'].shape[0]:,} USVs, "
              f"{len(cohort['feature_names'])} features ({time.time() - started:.0f} s)", flush=True)

    if arguments.stage == "select":
        cache = pathlib.Path(arguments.design_cache if arguments.design_cache is not None
                             else "behavior_control_design.npy")
        np.save(cache, cohort["design"])
        # The frozen list is scored alongside as an independent reference; the gap between the two
        # bounds the selection's optimism.
        selection = select_control_features(cohort, settings, n_lags, arguments.n_workers,
                                            str(cache), external_reference=features)
        destination = pathlib.Path(arguments.output)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("wb") as handle:
            pickle.dump(selection, handle)
        message_output(f"\nSELECTED {selection['selected_features']}", flush=True)
        for step in selection["per_step"]:
            message_output(f"    {step['feature']:<24} paired gain {step['paired_gain']:+.5f} "
                  f"+- {step['standard_error']:.5f}", flush=True)
        if selection["rejected"] is not None:
            message_output(f"    rejected {selection['rejected']['feature']} at "
                  f"{selection['rejected']['paired_gain']:+.5f} "
                  f"+- {selection['rejected']['standard_error']:.5f}", flush=True)
        message_output(f"  pooled {selection['pooled_score']:+.5f}, no behavior "
              f"{selection['no_behavior_score']:+.5f}", flush=True)
        if selection["external_reference"] is not None:
            message_output(f"  independent reference {selection['external_reference']['features']} pooled "
                  f"{selection['external_reference']['pooled']:+.5f} -- the gap to the selected model "
                  f"BOUNDS the selection's optimism", flush=True)
        message_output(f"  -> {destination}", flush=True)
        message_output("  UPDATE nested_vocal_decoding.reduced_model_features to this list "
              "before fitting; the change must be deliberate.", flush=True)
        return

    destination = (arguments.output if arguments.output is not None
                   else settings["paths"]["behavior_control_model_path"][target])
    if target == "onset":
        artifact = fit_onset_control_models(cohort, features, settings, n_lags)
        # The days left out of this fit, so the artifact says which days it can serve.
        artifact["excluded_days"] = sorted(str(day) for day in arguments.exclude_days)
        write_control_model(artifact, destination)
        message_output(f"\nFITTED {target} {artifact['features']} over {len(artifact['coefficients'])} "
                       f"held-out sessions ({holdout_description(artifact)})", flush=True)
        message_output(f"  AUROC {artifact['held_out_auc']:.4f} (chance 0.5)   class-balanced log-score gain "
                       f"over the equal prior {artifact['held_out_log_score_gain']:+.5f}", flush=True)
        for day, scores in sorted(artifact["per_day"].items()):
            message_output(f"    {day}  onsets={scores['n_vocalizations']:>6,} tiles={scores['n_tiles']:>6,}  "
                           f"AUROC {scores['auc']:.4f}  {scores['log_score_gain']:+.5f}", flush=True)
        message_output(negative_sessions_line(artifact, "log_score_gain"), flush=True)
        message_output(convergence_line(artifact), flush=True)
        message_output(f"  -> {destination}", flush=True)
        return
    if target == "multinomial":
        artifact = fit_category_control_models(cohort, features, settings, n_lags)
        # The days left out of this fit, so the artifact says which days it can serve.
        artifact["excluded_days"] = sorted(str(day) for day in arguments.exclude_days)
        write_control_model(artifact, destination)
        message_output(f"\nFITTED {target} {artifact['features']} over {len(artifact['coefficients'])} "
                       f"held-out sessions ({holdout_description(artifact)})", flush=True)
        message_output(f"  macro AUROC {artifact['held_out_auc']:.4f} (chance 0.5)   log-score gain over "
                       f"training frequencies {artifact['held_out_log_score_gain']:+.5f}", flush=True)
        for day, scores in sorted(artifact["per_day"].items()):
            message_output(f"    {day}  n={scores['n_vocalizations']:>6,}  AUROC {scores['auc']:.4f}  "
                           f"{scores['log_score_gain']:+.5f}", flush=True)
        message_output(negative_sessions_line(artifact, "log_score_gain"), flush=True)
        message_output(convergence_line(artifact), flush=True)
        message_output(f"  -> {destination}", flush=True)
        return

    artifact = fit_control_models(cohort, features, settings, n_lags)
    # The days left out of this fit, so the artifact says which days it can serve.
    artifact["excluded_days"] = sorted(str(day) for day in arguments.exclude_days)
    write_control_model(artifact, destination)
    message_output(f"\nFITTED {artifact['features']} over {len(artifact['coefficients'])} held-out sessions "
                   f"({holdout_description(artifact)})", flush=True)
    message_output(f"  behavior {artifact['held_out_score']:+.5f}   no behavior "
          f"{artifact['no_behavior_score']:+.5f}   difference "
          f"{artifact['held_out_score'] - artifact['no_behavior_score']:+.5f}", flush=True)
    for day, scores in sorted(artifact["per_day"].items()):
        message_output(f"    {day}  n={scores['n_vocalizations']:>6,}  "
              f"{scores['behavior'] - scores['no_behavior']:+.5f}", flush=True)
    message_output(negative_sessions_line(artifact, "behavior_gain"), flush=True)
    message_output(f"  -> {destination}", flush=True)


if __name__ == "__main__":
    main()
