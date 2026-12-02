"""
@author: bartulem
Driver of the population content decoding, one recording day at a time, over a finished cohort run.

Stages (``python -m usv_playpen.neural_modeling.main_neural_population_dispatcher <stage> ...``):

- ``repertoire`` -- the repertoire similarity across each day's sessions
  (:func:`neural_population_decoding.repertoire_similarity`), the measurement every population decoder
  is read against. Writes ``repertoire/<rec_date>.pkl`` per day (the day, its USVs, the similarity and
  the provenance), ``repertoire/between_days.pkl`` (the between-day divergences), the cohort-wide table
  ``repertoire_similarity.csv`` and the figures ``repertoire_similarity.png`` and
  ``repertoire_between_days.png``.

The run's cohort manifest is read from ``--results-directory`` and checked against the neural-modeling
settings (``--settings-path``), exactly as the consolidation does, so a day's sessions and USVs are the
finished run's. The analysis's own knobs live in a second settings file,
``_parameter_settings/neural_population_settings.json`` (``--population-settings-path``), because the
per-unit run's settings hash identifies that run and a block added to its file would make every finished
run's manifest unreadable; both hashes are recorded in every artifact this driver writes.
``--exclude-recording-days`` leaves whole recording days out, as the consolidation does, and the days left
out are recorded beside the provenance.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import pickle
import sys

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
from .neural_artifacts import build_provenance
from .neural_population_decoding import (
    assemble_day_vocalizations,
    between_day_divergence,
    day_vocal_sessions,
    repertoire_similarity,
    session_conditions,
    similarity_rows,
)

#: The stages this driver runs.
STAGES = ("repertoire",)
#: Where a run's repertoire artifacts go, under the output directory.
REPERTOIRE_DIRECTORY = "repertoire"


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


def population_provenance(settings: dict, population_settings: dict, excluded_recording_days) -> dict:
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
                   data_root: str, excluded_recording_days=(), message_output=print) -> pathlib.Path:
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
    message_output (callable)
        Where progress lines go.

    Returns
    -------
    table_path (pathlib.Path)
        The written ``repertoire_similarity.csv``.
    """

    manifest = load_manifest(str(pathlib.Path(results_directory) / MANIFEST_NAME), settings)
    kept, left_out = split_excluded_days(manifest["units"], excluded_recording_days)
    for day, uids in left_out.items():
        message_output(f"recording day {day} left out: {len(uids)} units")
    provenance = population_provenance(settings, population_settings, excluded_recording_days)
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

    repertoire_directory = pathlib.Path(output_directory) / REPERTOIRE_DIRECTORY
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
    with atomic_output_path(repertoire_directory / "between_days.pkl") as temporary, \
            pathlib.Path(temporary).open("wb") as handle:
        pickle.dump({"between": between, "skipped": skipped, "categories": categories, "provenance": provenance},
                    handle, protocol=pickle.HIGHEST_PROTOCOL)
    if between["days"]:
        message_output(f"between days: median js occupancy {between['off_diagonal_median']['js_occupancy']:.4f}, "
                       f"median js category {between['off_diagonal_median']['js_category']:.4f}")

    table_path = pathlib.Path(output_directory) / "repertoire_similarity.csv"
    # An empty frame has no schema to write a header from, so a run that measured no day leaves an empty file.
    (pls.DataFrame(rows) if rows else pls.DataFrame()).write_csv(table_path)
    if similarities:
        repertoire_similarity_figure({rec_date: similarities[rec_date] for rec_date in similarities},
                                     {rec_date: assembled[rec_date][0] for rec_date in similarities}, between,
                                     pathlib.Path(output_directory) / "repertoire_similarity.png")
        repertoire_between_days_figure(between, pathlib.Path(output_directory) / "repertoire_between_days.png")
    message_output(f"wrote {table_path} ({len(rows)} sessions over {len(similarities)} days; "
                   f"{len(skipped)} day(s) skipped)")
    return table_path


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

    parser = argparse.ArgumentParser(description="Population content decoding by unit category, per recording day.")
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--results-directory", dest="results_directory", required=True,
                        help="the cohort run's output directory, holding its manifest and result files")
    parser.add_argument("--output-directory", dest="output_directory", required=True)
    parser.add_argument("--settings-path", dest="settings_path", default=None,
                        help="the neural-modeling settings the run was planned under (default: the shipped file)")
    parser.add_argument("--population-settings-path", dest="population_settings_path", default=None,
                        help="the population-decoding settings (default: the shipped file)")
    parser.add_argument("--data-root", dest="data_root", default=None,
                        help="the Data root (default: paths.data_root of the settings)")
    parser.add_argument("--exclude-recording-days", dest="excluded_recording_days", nargs="*", default=(),
                        metavar="YYYYMMDD",
                        help="recording days left out, recorded beside the provenance")
    args = parser.parse_args()

    settings = load_settings(args.settings_path)
    population_settings = load_population_settings(args.population_settings_path)
    data_root = configure_path(args.data_root if args.data_root else settings["paths"]["data_root"])
    if args.stage == "repertoire":
        run_repertoire(args.results_directory, args.output_directory, settings, population_settings, data_root,
                       args.excluded_recording_days)
    return 0


if __name__ == "__main__":
    sys.exit(main())
