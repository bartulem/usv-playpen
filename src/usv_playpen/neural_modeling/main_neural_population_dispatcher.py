"""
@author: bartulem
Driver of the population content decoding, one recording day at a time, over a finished cohort run.

Stages (``python -m usv_playpen.neural_modeling.main_neural_population_dispatcher <stage> ...``):

- ``repertoire`` -- the repertoire similarity across each day's sessions
  (:func:`neural_population_decoding.repertoire_similarity`), the measurement every population decoder
  is read against. Writes one pickle per day (the day, its USVs, the similarity and the provenance) and
  the between-day divergences into the ``output.repertoire_directory``, the cohort-wide table
  ``output.similarity_table`` and the figures ``output.similarity_figure`` and
  ``output.between_days_figure``.
- ``assemble`` -- the day assembly every population decoder reads
  (:func:`neural_population_decoding.assemble_day`): the day's USVs, its members, every member's spike
  count per USV and both behavior controls' held-out-day outputs per USV. Written once per day into
  ``output.assembly_directory`` and reused by later stages while the neural-modeling settings hash
  matches. ``assembly.check_units_per_day`` members with result files (``--check-units-per-day``
  overrides it) are compared row by row with what those files store
  (:func:`neural_population_decoding.check_assembly_against_unit`); a mismatch fails the stage. Writes
  ``output.assembly_summary``.
- ``probe`` -- the one-day ridge probe (:func:`neural_population_decoding.ridge_probe`) on a stored
  assembly (``--rec-date``): every population of the day (``--cohort-table`` names the consolidation
  table that gives each member its category) decoded at the shipped ridge ``decoder.l2_reg``, at every
  ridge of ``decoder.ridge_grid`` and with the ridge tuned per fold. Writes ``output.ridge_probe_table``
  for the day.
- ``decode`` -- one day's population content decoding at the shipped ridge
  (:func:`neural_population_decoding.decode_populations`) on a stored assembly (``--rec-date``,
  ``--cohort-table``): every population alone with its common-lag circular-shift null and the
  independent-lag diagnostic, each category's unique contribution with its null, and the matched-size
  and rate-matched curves. ``--drop-sessions`` leaves vocal sessions of the day out first, so a session
  the ``repertoire`` stage flagged is scored with and without. Writes ``output.decode_file``,
  ``output.decode_table`` and ``output.matched_table`` for the day.

Every directory and file name the stages write is read from the population settings' ``output`` block.

The run's cohort manifest is read from ``--results-directory`` and checked against the neural-modeling
settings (``--settings-path``), exactly as the consolidation does, so a day's sessions and USVs are the
finished run's. The analysis's own knobs live in a second settings file,
``_parameter_settings/neural_population_settings.json`` (``--population-settings-path``), because the
per-unit run's settings hash identifies that run and a block added to its file would make every finished
run's manifest unreadable; both hashes are recorded in every artifact this driver writes.
``--exclude-recording-days`` leaves whole recording days out, as the consolidation does, and the days left
out are recorded beside the provenance. Every unit's brain area is re-read from the unit catalog
(``paths.catalog_path``, or ``--catalog-path``) before a day's members are chosen, as the consolidation
does, since the manifest stores the area as a label at planning time; the re-key is recorded beside the
provenance, and a stored assembly whose members, or their areas, no longer match the catalog is built
again.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import pickle
import sys
import time
from collections.abc import Callable

import numpy as np
import polars as pls

from ..modeling.modeling_metadata import compute_settings_sha256
from ..os_utils import atomic_output_path, configure_path
from ..visualizations.neural_modeling_plots import (
    repertoire_between_days_figure,
    repertoire_similarity_figure,
)
from .consolidate_neural_modeling_results import split_excluded_days
from .main_neural_cohort_dispatcher import MANIFEST_NAME, load_manifest
from .main_neural_encoding_dispatcher import load_settings
from .neural_artifacts import build_provenance, read_unit_artifact
from .neural_cohort import rekey_brain_areas, rekey_summary_line
from .neural_population_decoding import (
    assemble_day,
    assemble_day_vocalizations,
    between_day_divergence,
    check_assembly_against_unit,
    day_spike_times,
    day_vocal_sessions,
    decode_populations,
    decode_rows,
    drop_sessions,
    matched_rows,
    population_members,
    population_units,
    probe_rows,
    repertoire_similarity,
    ridge_probe,
    session_conditions,
    similarity_rows,
)


def load_population_settings(settings_path: str | None = None) -> dict:
    """
    Description
    -----------
    Read the population-decoding settings, defaulting to the shipped file next to the package.

    Parameters
    ----------
    settings_path (str | None)
        Explicit path, or None to use the shipped settings.

    Returns
    -------
    population_settings (dict)
        The parsed settings.
    """

    path = (pathlib.Path(settings_path) if settings_path
            else pathlib.Path(__file__).parent.parent / "_parameter_settings"
            / "neural_population_settings.json")
    with pathlib.Path(path).open() as settings_file:
        return json.load(settings_file)


def population_provenance(settings: dict, population_settings: dict,
                          excluded_recording_days: tuple | list) -> dict:
    """
    Description
    -----------
    The provenance block every population artifact carries: the per-unit run's settings hash, the
    population settings' hash, the code, and the recording days left out.

    Parameters
    ----------
    settings (dict)
        The whole neural-modeling settings dict.
    population_settings (dict)
        The population settings dict.
    excluded_recording_days (iterable)
        The recording days left out.

    Returns
    -------
    provenance (dict)
        :func:`neural_artifacts.build_provenance` plus ``population_settings_sha256`` and
        ``excluded_recording_days``.
    """

    provenance = build_provenance(settings)
    provenance["population_settings_sha256"] = compute_settings_sha256(population_settings)
    provenance["excluded_recording_days"] = [str(day) for day in excluded_recording_days]
    return provenance


def run_repertoire(results_directory: str, output_directory: str, settings: dict, population_settings: dict,
                   data_root: str, excluded_recording_days: tuple | list = (), catalog_path: str | None = None,
                   message_output: Callable = print) -> pathlib.Path:
    """
    Description
    -----------
    The repertoire similarity for every recording day of a finished run: assemble each day's USVs,
    measure each session against the pool of the day's others, compare the days with one another, and
    write the artifacts, the table and the figures.

    A day with fewer than two vocal sessions has no held-out fold and is recorded as skipped. The
    acoustic categories counted are the union over every assembled day, so the between-day divergence of
    category frequencies compares like with like.

    Parameters
    ----------
    results_directory (str)
        The run's output directory, holding ``cohort_manifest.json``.
    output_directory (str)
        Where the population artifacts go.
    settings (dict)
        The whole neural-modeling settings dict the run was planned under.
    population_settings (dict)
        The population settings dict.
    data_root (str)
        The ``Data`` root.
    excluded_recording_days (iterable)
        Recording days left out, ``YYYYMMDD``.
    catalog_path (str | None)
        The unit catalog whose brain areas re-key the manifest's labels
        (:func:`neural_cohort.rekey_brain_areas`); None takes ``paths.catalog_path`` of the settings.
    message_output (callable)
        Where progress lines go.

    Returns
    -------
    table_path (pathlib.Path)
        The written similarity table (``output.similarity_table``).
    """

    manifest = load_manifest(str(pathlib.Path(results_directory) / MANIFEST_NAME), settings)
    units, brain_areas = rekey_brain_areas(manifest["units"],
                                           catalog_path if catalog_path else settings["paths"]["catalog_path"])
    message_output(rekey_summary_line(brain_areas))
    kept, left_out = split_excluded_days(units, excluded_recording_days)
    for day, uids in left_out.items():
        message_output(f"recording day {day} left out: {len(uids)} units")
    provenance = population_provenance(settings, population_settings, excluded_recording_days)
    provenance["brain_areas"] = brain_areas
    pre_offset = settings["vocalizations"]["spike_window"]["pre_offset_seconds"]
    rng = np.random.default_rng(population_settings["repertoire"]["seed"])

    days = sorted({str(record["rec_date"]) for record in kept})
    assembled: dict = {}
    skipped: dict = {}
    for rec_date in days:
        day = day_vocal_sessions(kept, rec_date)
        if len(day["vocal_sessions"]) < 2:
            skipped[rec_date] = {"reason": "fewer_than_two_vocal_sessions", "day": day}
            message_output(f"{rec_date}: {len(day['vocal_sessions'])} vocal session(s), skipped")
            continue
        assembled[rec_date] = (day, assemble_day_vocalizations(day, data_root, settings, pre_offset))
    session_ids = sorted({session_id for day, _events in assembled.values() for session_id in day["vocal_sessions"]})
    conditions = session_conditions(session_ids, settings["paths"]["session_list_files"])
    labels = np.concatenate([events["category_labels"] for _day, events in assembled.values()]
                            if assembled else [np.empty(0)])
    categories = sorted(set(labels[np.isfinite(labels)].tolist()))

    output = population_settings["output"]
    repertoire_directory = pathlib.Path(output_directory) / output["repertoire_directory"]
    repertoire_directory.mkdir(parents=True, exist_ok=True)
    rows: list = []
    similarities: dict = {}
    for rec_date, (day, events) in assembled.items():
        similarity = repertoire_similarity(events, settings, population_settings, conditions, categories, rng)
        similarities[rec_date] = similarity
        rows.extend(similarity_rows(rec_date, similarity))
        with atomic_output_path(repertoire_directory / f"{rec_date}.pkl") as temporary, \
                pathlib.Path(temporary).open("wb") as handle:
            pickle.dump({"day": day, "events": events, "similarity": similarity, "provenance": provenance},
                        handle, protocol=pickle.HIGHEST_PROTOCOL)
        readings = " | ".join(
            f"{session_id[-6:]} {entry['condition'].replace('ephys_courtship_', '').replace('_sessions_list', '')} "
            f"n {entry['n_usvs']} js {entry['js_occupancy']:.4f} "
            f"(yardstick {entry['pool_subsample']['js_occupancy']['median']:.4f}) "
            f"masked {100 * entry['masked_fraction']:.1f}%"
            for session_id, entry in similarity["per_session"].items())
        message_output(f"{rec_date} ({day['mouse_id']}, {len(day['vocal_sessions'])} sessions, "
                       f"{events['positions'].shape[0]} USVs): {readings}")

    between = between_day_divergence({rec_date: similarity["day_density"] for rec_date, similarity in similarities.items()},
                                     {rec_date: similarity["day_category_frequencies"]
                                      for rec_date, similarity in similarities.items()})
    with atomic_output_path(repertoire_directory / output["between_days_file"]) as temporary, \
            pathlib.Path(temporary).open("wb") as handle:
        pickle.dump({"between": between, "skipped": skipped, "categories": categories, "provenance": provenance},
                    handle, protocol=pickle.HIGHEST_PROTOCOL)
    if between["days"]:
        message_output(f"between days: median js occupancy {between['off_diagonal_median']['js_occupancy']:.4f}, "
                       f"median js category {between['off_diagonal_median']['js_category']:.4f}")

    table_path = pathlib.Path(output_directory) / output["similarity_table"]
    # An empty frame has no schema to write a header from, so a run that measured no day leaves an empty file.
    (pls.DataFrame(rows) if rows else pls.DataFrame()).write_csv(table_path)
    if similarities:
        repertoire_similarity_figure({rec_date: similarities[rec_date] for rec_date in similarities},
                                     {rec_date: assembled[rec_date][0] for rec_date in similarities}, between,
                                     pathlib.Path(output_directory) / output["similarity_figure"],
                                     population_settings["figures"])
        repertoire_between_days_figure(between, pathlib.Path(output_directory) / output["between_days_figure"],
                                       population_settings["figures"])
    message_output(f"wrote {table_path} ({len(rows)} sessions over {len(similarities)} days; "
                   f"{len(skipped)} day(s) skipped)")
    return table_path


def assembly_path(output_directory: str, rec_date: str, assembly_directory: str) -> pathlib.Path:
    """
    Description
    -----------
    Where a day's assembly lives.

    Parameters
    ----------
    output_directory (str)
        The population output directory.
    rec_date (str)
        The recording day.
    assembly_directory (str)
        The assemblies' folder under the output directory (``output.assembly_directory``).

    Returns
    -------
    path (pathlib.Path)
        ``<output_directory>/<assembly_directory>/<rec_date>.pkl``.
    """

    return pathlib.Path(output_directory) / assembly_directory / f"{rec_date}.pkl"


def load_day_assembly(output_directory: str, rec_date: str, settings: dict, assembly_directory: str,
                      unit_selection: dict) -> dict | None:
    """
    Description
    -----------
    A day's stored assembly, when it exists and was built under these neural-modeling settings and this
    unit selection.

    The assembly depends on the per-unit run's settings (its events, window, features and controls) and
    on which of the day's units were admitted as members, so the settings hash and the stored
    ``unit_selection`` together are the cache key. An assembly stored before the selection existed
    carries none and is treated as stale.

    Parameters
    ----------
    output_directory (str)
        The population output directory.
    rec_date (str)
        The recording day.
    settings (dict)
        The whole neural-modeling settings dict.
    assembly_directory (str)
        The assemblies' folder under the output directory (``output.assembly_directory``).
    unit_selection (dict)
        The population settings' ``unit_selection`` block.

    Returns
    -------
    assembly (dict | None)
        The stored assembly, or None when there is none or it is stale.
    """

    path = assembly_path(output_directory, rec_date, assembly_directory)
    if not path.exists():
        return None
    with path.open("rb") as handle:
        stored = pickle.load(handle)
    if stored["provenance"]["settings_sha256"] != compute_settings_sha256(settings):
        return None
    wanted = {key: unit_selection[key] for key in ("brain_areas", "area_mode", "quality", "somatic")}
    if "unit_selection" not in stored or stored["unit_selection"] != wanted:
        return None
    return stored


def run_assemble(results_directory: str, output_directory: str, settings: dict, population_settings: dict,
                 data_root: str, excluded_recording_days: tuple | list = (), check_units_per_day: int | None = None,
                 catalog_path: str | None = None, message_output: Callable = print) -> pathlib.Path:
    """
    Description
    -----------
    Assemble every recording day of a finished run (or reuse a stored assembly built under the same
    settings, the same unit selection and the same members), compare a few members with their own result
    files, and write the summary table.

    The members are chosen on the brain areas of the catalog current now (:func:`neural_cohort.rekey_brain_areas`),
    so a stored assembly whose members, or their areas, differ from what the catalog gives is built again.

    Parameters
    ----------
    results_directory (str)
        The run's output directory, holding ``cohort_manifest.json`` and the unit result files.
    output_directory (str)
        Where the population artifacts go.
    settings (dict)
        The whole neural-modeling settings dict the run was planned under.
    population_settings (dict)
        The population settings dict.
    data_root (str)
        The ``Data`` root.
    excluded_recording_days (iterable)
        Recording days left out, ``YYYYMMDD``.
    check_units_per_day (int | None)
        How many members per day are compared with their result files (the first ones in cohort order
        whose files exist); 0 skips the check, None takes ``assembly.check_units_per_day``.
    catalog_path (str | None)
        The unit catalog whose brain areas re-key the manifest's labels; None takes ``paths.catalog_path``
        of the settings.
    message_output (Callable)
        Where progress lines go.

    Returns
    -------
    summary_path (pathlib.Path)
        The written assembly summary (``output.assembly_summary``).

    Raises
    ------
    RuntimeError
        If any checked member disagrees with its result file.
    """

    manifest = load_manifest(str(pathlib.Path(results_directory) / MANIFEST_NAME), settings)
    units, brain_areas = rekey_brain_areas(manifest["units"],
                                           catalog_path if catalog_path else settings["paths"]["catalog_path"])
    message_output(rekey_summary_line(brain_areas))
    kept, left_out = split_excluded_days(units, excluded_recording_days)
    for day, uids in left_out.items():
        message_output(f"recording day {day} left out: {len(uids)} units")
    provenance = population_provenance(settings, population_settings, excluded_recording_days)
    provenance["brain_areas"] = brain_areas
    output = population_settings["output"]
    checks = population_settings["assembly"]
    n_checked_units = checks["check_units_per_day"] if check_units_per_day is None else check_units_per_day
    rows: list = []
    failures: list = []
    for rec_date in sorted({str(record["rec_date"]) for record in kept}):
        started = time.perf_counter()
        stored = load_day_assembly(output_directory, rec_date, settings, output["assembly_directory"],
                                   population_settings["unit_selection"])
        day = day_vocal_sessions(kept, rec_date)
        if stored is not None:
            # The catalog can move a unit between areas after an assembly was stored: the members, with
            # their identity fields, must be the ones the re-keyed records select now.
            members = population_units(kept, day, population_settings["unit_selection"])["members"]
            expected = [{key: record[key] for key in ("unit_uid", "unit_id", "brain_area", "cluster_group", "somatic")}
                        for record in members]
            if stored["units"] != expected:
                message_output(f"{rec_date}: the stored assembly's members or their brain areas differ from the "
                               f"catalog's, assembled again")
                stored = None
        if stored is None:
            if len(day["vocal_sessions"]) < 2:
                message_output(f"{rec_date}: {len(day['vocal_sessions'])} vocal session(s), skipped")
                rows.append({"rec_date": rec_date, "mouse_id": day["mouse_id"], "status": "skipped",
                             "n_sessions": len(day["vocal_sessions"])})
                continue
            assembly = assemble_day(kept, rec_date, data_root, settings, population_settings["unit_selection"])
            assembly["provenance"] = provenance
            path = assembly_path(output_directory, rec_date, output["assembly_directory"])
            path.parent.mkdir(parents=True, exist_ok=True)
            with atomic_output_path(path) as temporary, pathlib.Path(temporary).open("wb") as handle:
                pickle.dump(assembly, handle, protocol=pickle.HIGHEST_PROTOCOL)
            status = "assembled"
        else:
            assembly = stored
            status = "cached"

        reports: list = []
        for unit_uid in assembly["unit_uids"]:
            if len(reports) >= n_checked_units:
                break
            artifact = read_unit_artifact(results_directory, unit_uid)
            if not artifact:
                continue
            report = check_assembly_against_unit(assembly, artifact, checks["control_position_tolerance"],
                                                 checks["control_evidence_tolerance"],
                                                 settings["vocalizations"]["torus_period"])
            reports.append(report)
            if not report["passed"]:
                failures.append((rec_date, report))
        dropped = assembly["dropped"]
        row = {"rec_date": rec_date, "mouse_id": assembly["day"]["mouse_id"], "status": status,
               "n_sessions": len(assembly["events"]["session_ids"]),
               "n_events": int(assembly["events"]["positions"].shape[0]),
               "n_kept": int(np.asarray(assembly["control"]["kept"]).size),
               "n_units_on_day": assembly["day"]["n_units"], "n_members": len(assembly["unit_uids"]),
               "n_dropped_brain_area": sum(1 for reason in dropped.values() if reason == "brain_area"),
               "n_dropped_quality": sum(1 for reason in dropped.values() if reason == "quality"),
               "n_dropped_somatic": sum(1 for reason in dropped.values() if reason == "somatic"),
               "n_dropped_block": sum(1 for reason in dropped.values() if reason == "block_unit"),
               "n_dropped_missing_sessions": sum(1 for reason in dropped.values() if reason == "missing_sessions"),
               "n_lags": assembly["control"]["n_lags"],
               "checked_units": len(reports),
               "checks_passed": int(sum(1 for report in reports if report["passed"])),
               "max_abs_diff_control_manifold": max([report["control_manifold"]["max_abs_diff"]
                                                     for report in reports if "control_manifold" in report
                                                     and report["control_manifold"]["checked"]] or [float("nan")]),
               "max_abs_diff_control_multinomial": max([report["control_multinomial"]["max_abs_diff"]
                                                        for report in reports if "control_multinomial" in report
                                                        and report["control_multinomial"]["checked"]] or [float("nan")]),
               "seconds": time.perf_counter() - started}
        rows.append(row)
        message_output(f"{rec_date} ({row['mouse_id']}): {status}, {row['n_sessions']} sessions, {row['n_events']} USVs "
                       f"({row['n_kept']} with a full history), {row['n_members']} members of {row['n_units_on_day']} units "
                       f"(dropped: {row['n_dropped_brain_area']} brain area, {row['n_dropped_quality']} quality, "
                       f"{row['n_dropped_somatic']} somatic, {row['n_dropped_block']} block, "
                       f"{row['n_dropped_missing_sessions']} missing sessions), "
                       f"checks {row['checks_passed']}/{row['checked_units']}, {row['seconds']:.0f} s")
    summary_path = pathlib.Path(output_directory) / output["assembly_summary"]
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    (pls.DataFrame(rows) if rows else pls.DataFrame()).write_csv(summary_path)
    message_output(f"wrote {summary_path}")
    if failures:
        detail = "; ".join(f"{rec_date} {report['unit_uid']}: "
                           + ", ".join(name for name, check in report.items()
                                       if isinstance(check, dict) and check["checked"] and not check["passed"])
                           for rec_date, report in failures)
        msg = f"{len(failures)} checked unit(s) disagree with their result files: {detail}"
        raise RuntimeError(msg)
    return summary_path


def run_probe(output_directory: str, settings: dict, population_settings: dict, cohort_table: str, rec_date: str,
              message_output: Callable = print) -> pathlib.Path:
    """
    Description
    -----------
    The one-day ridge probe on a stored assembly: every population of the day at the shipped ridge, at
    every ridge of the grid and with the ridge tuned per fold on the torus, and at the shipped ridge and
    every ridge of the grid on the categories, written as one table.

    Parameters
    ----------
    output_directory (str)
        The population output directory, holding the day's assembly.
    settings (dict)
        The whole neural-modeling settings dict the run was planned under.
    population_settings (dict)
        The population settings dict.
    cohort_table (str)
        The consolidation's ``neural_cohort_table.csv``, which gives each member its category.
    rec_date (str)
        The recording day.
    message_output (Callable)
        Where progress lines go.

    Returns
    -------
    table_path (pathlib.Path)
        The written probe table (``output.ridge_probe_table`` for the day).
    """

    output = population_settings["output"]
    assembly = load_day_assembly(output_directory, rec_date, settings, output["assembly_directory"],
                                 population_settings["unit_selection"])
    if assembly is None:
        msg = (f"no assembly of {rec_date} under these settings and this unit selection in {output_directory}; "
               f"run the assemble stage first.")
        raise FileNotFoundError(msg)
    table = pls.read_csv(configure_path(cohort_table), infer_schema_length=10000)
    members = population_members(table, assembly, population_settings)
    message_output(f"{rec_date}: " + ", ".join(f"{name} {np.asarray(rows).size}" for name, rows in members.items()))
    started = time.perf_counter()
    probe = ridge_probe(assembly, members, settings, population_settings)
    for name, entry in probe.items():
        if entry["n_units"] == 0:
            message_output(f"  {name}: no members")
            continue
        curve = " ".join(f"{l2_reg:g}:{scores['added']:+.4f}" + ("*" if l2_reg == entry["l2_reg"] else "")
                         for l2_reg, scores in entry["fixed"].items())
        tuned = entry["tuned"]
        message_output(f"  {name} ({entry['n_units']} units): torus added by ridge {curve} (* shipped) | tuned "
                       f"{tuned['added']:+.4f} (ridges {tuned['ridges']}) | control over none "
                       f"{tuned['behavior_over_no_behavior']:+.4f}")
        categories = " ".join(f"{l2_reg:g}:{scores['added']:+.4f}" + ("*" if l2_reg == entry["l2_reg"] else "")
                              for l2_reg, scores in entry["multinomial"].items())
        first = next(iter(entry["multinomial"].values()))
        message_output(f"    categories added by ridge {categories} | control over none "
                       f"{first['behavior_over_no_behavior']:+.4f}")
    rows = probe_rows(rec_date, probe)
    table_path = pathlib.Path(output_directory) / output["ridge_probe_table"].format(rec_date=rec_date)
    pls.DataFrame(rows).write_csv(table_path)
    message_output(f"wrote {table_path} ({len(rows)} rows, {time.perf_counter() - started:.0f} s)")
    return table_path


def run_decode(output_directory: str, settings: dict, population_settings: dict, cohort_table: str, rec_date: str,
               data_root: str, excluded_recording_days: tuple | list = (), dropped_sessions: tuple | list = (),
               message_output: Callable = print) -> pathlib.Path:
    """
    Description
    -----------
    One day's population content decoding on its stored assembly at the shipped ridge, on both targets:
    every population alone with its common-lag shift null and the independent-lag diagnostic, each
    category's unique contribution, the matched-size and rate-matched curves, and what a figure of the day
    reads (the USVs, the members, every model's held-out predictions and fitted maps); written as one
    pickle and two tables.

    With ``dropped_sessions`` the day is decoded without those sessions, so a session the ``repertoire``
    stage flagged can be scored with and without; the outputs then carry a ``_without_<sessions>`` tag.

    Parameters
    ----------
    output_directory (str)
        The population output directory, holding the day's assembly.
    settings (dict)
        The whole neural-modeling settings dict the run was planned under.
    population_settings (dict)
        The population settings dict.
    cohort_table (str)
        The consolidation's ``neural_cohort_table.csv``, which gives each member its category.
    rec_date (str)
        The recording day.
    data_root (str)
        The ``Data`` root, where the members' spike trains are read for the null.
    excluded_recording_days (tuple | list)
        The recording days left out of the run, recorded in the provenance.
    dropped_sessions (tuple | list)
        Vocal sessions of the day to leave out before decoding.
    message_output (Callable)
        Where progress lines go.

    Returns
    -------
    file_path (pathlib.Path)
        The written pickle (``output.decode_file`` for the day).
    """

    output = population_settings["output"]
    assembly = load_day_assembly(output_directory, rec_date, settings, output["assembly_directory"],
                                 population_settings["unit_selection"])
    if assembly is None:
        msg = (f"no assembly of {rec_date} under these settings and this unit selection in {output_directory}; "
               f"run the assemble stage first.")
        raise FileNotFoundError(msg)
    dropped = [str(session_id) for session_id in dropped_sessions]
    tag = rec_date if not dropped else f"{rec_date}_without_{'_'.join(dropped)}"
    assembly = drop_sessions(assembly, dropped)
    table = pls.read_csv(configure_path(cohort_table), infer_schema_length=10000)
    members = population_members(table, assembly, population_settings)
    message_output(f"{tag}: {len(assembly['events']['session_ids'])} sessions, "
                   f"{np.asarray(assembly['control']['kept']).size} USVs with a full history; "
                   + ", ".join(f"{name} {np.asarray(rows).size}" for name, rows in members.items()))
    started = time.perf_counter()
    spike_times = day_spike_times(assembly["units"], assembly["events"]["session_ids"], data_root)
    message_output(f"  spike trains of {len(spike_times)} members read ({time.perf_counter() - started:.0f} s)")
    decode = decode_populations(assembly, spike_times, members, settings, population_settings, message_output)
    decode["rec_date"] = rec_date
    decode["dropped_sessions"] = dropped
    decode["unit_uids"] = list(assembly["unit_uids"])
    decode["assembly_provenance"] = assembly["provenance"]
    decode["provenance"] = population_provenance(settings, population_settings, excluded_recording_days)
    file_path = pathlib.Path(output_directory) / output["decode_file"].format(rec_date=tag)
    with atomic_output_path(file_path) as temporary, pathlib.Path(temporary).open("wb") as handle:
        pickle.dump(decode, handle, protocol=pickle.HIGHEST_PROTOCOL)
    rows = decode_rows(tag, decode)
    pls.DataFrame(rows).write_csv(pathlib.Path(output_directory) / output["decode_table"].format(rec_date=tag))
    curve_rows = matched_rows(tag, decode["matched"])
    matched_path = pathlib.Path(output_directory) / output["matched_table"].format(rec_date=tag)
    (pls.DataFrame(curve_rows) if curve_rows else pls.DataFrame()).write_csv(matched_path)
    message_output(f"wrote {file_path} ({len(rows)} decode rows, {len(curve_rows)} matched rows, "
                   f"{time.perf_counter() - started:.0f} s)")
    return file_path


def main() -> int:
    """
    Description
    -----------
    Command-line entry: run one stage of the population content decoding over a finished cohort run.

    Parameters
    ----------
    None

    Returns
    -------
    status (int)
        Process exit status.
    """

    stages = ("repertoire", "assemble", "probe", "decode")
    parser = argparse.ArgumentParser(description="Population content decoding by unit category, per recording day.")
    parser.add_argument("stage", choices=stages)
    parser.add_argument("--results-directory", dest="results_directory", default=None,
                        help="repertoire, assemble: the cohort run's output directory, holding its manifest "
                             "and result files")
    parser.add_argument("--output-directory", dest="output_directory", required=True)
    parser.add_argument("--settings-path", dest="settings_path", default=None,
                        help="the neural-modeling settings the run was planned under (default: the shipped file)")
    parser.add_argument("--population-settings-path", dest="population_settings_path", default=None,
                        help="the population-decoding settings (default: the shipped file)")
    parser.add_argument("--data-root", dest="data_root", default=None,
                        help="the Data root (default: paths.data_root of the settings)")
    parser.add_argument("--exclude-recording-days", dest="excluded_recording_days", nargs="*", default=(),
                        metavar="YYYYMMDD",
                        help="repertoire, assemble: recording days left out; decode: the same days, recorded "
                             "in the provenance")
    parser.add_argument("--check-units-per-day", dest="check_units_per_day", type=int, default=None,
                        help="assemble: members per day compared with their own result files (0 skips; default "
                             "assembly.check_units_per_day of the population settings)")
    parser.add_argument("--rec-date", dest="rec_date", default=None, metavar="YYYYMMDD",
                        help="probe, decode: the recording day whose stored assembly is used")
    parser.add_argument("--cohort-table", dest="cohort_table", default=None,
                        help="probe, decode: the consolidation's neural_cohort_table.csv giving each member its "
                             "category")
    parser.add_argument("--drop-sessions", dest="dropped_sessions", nargs="*", default=(), metavar="SESSION_ID",
                        help="decode: vocal sessions of the day left out before decoding")
    parser.add_argument("--catalog-path", dest="catalog_path", default=None,
                        help="repertoire, assemble: the unit catalog whose brain_area column re-keys the manifest's "
                             "labels before the members are chosen (default: paths.catalog_path of the settings)")
    args = parser.parse_args()

    settings = load_settings(args.settings_path)
    population_settings = load_population_settings(args.population_settings_path)
    data_root = configure_path(args.data_root if args.data_root else settings["paths"]["data_root"])
    if args.stage in ("repertoire", "assemble") and args.results_directory is None:
        parser.error(f"{args.stage} needs --results-directory")
    if args.stage == "repertoire":
        run_repertoire(args.results_directory, args.output_directory, settings, population_settings, data_root,
                       args.excluded_recording_days, args.catalog_path)
    elif args.stage == "assemble":
        run_assemble(args.results_directory, args.output_directory, settings, population_settings, data_root,
                     args.excluded_recording_days, args.check_units_per_day, args.catalog_path)
    elif args.stage == "probe":
        if args.rec_date is None or args.cohort_table is None:
            parser.error("probe needs --rec-date and --cohort-table")
        run_probe(args.output_directory, settings, population_settings, args.cohort_table, args.rec_date)
    elif args.stage == "decode":
        if args.rec_date is None or args.cohort_table is None:
            parser.error("decode needs --rec-date and --cohort-table")
        run_decode(args.output_directory, settings, population_settings, args.cohort_table, args.rec_date, data_root,
                   args.excluded_recording_days, args.dropped_sessions)
    return 0


if __name__ == "__main__":
    sys.exit(main())
