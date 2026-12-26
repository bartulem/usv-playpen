"""
@author: bartulem
Unit tests for ``usv_playpen.neural_modeling.neural_population_decoding`` and its per-day driver
``main_neural_population_dispatcher``.

Coverage: the day as a population sees it (the union of its units' vocal sessions, block units set aside,
one animal per day); the day-level USV assembly on synthetic session trees, which must select exactly
the USVs the per-unit vocal-event assembler selects over the same sessions; the occupancy density, the
Jensen-Shannon divergence (zero for identical, log 2 for disjoint, symmetric, normalization-free, refusing
mismatched or negative input), the category counts and the decoder's masked fraction; the partner
condition read off the session lists; the repertoire similarity on planted sessions (a session drawn from
another repertoire diverges far above its pool-subsample yardstick while sessions sharing one do not, the
category divergence of disjoint repertoires reaches log 2, the masked fraction follows); the between-day
matrices; the table rows; and the ``repertoire`` stage end to end (manifest check, day skipped for one
vocal session, excluded day, artifacts, table and figures written under ``tmp_path``, and the command line).

The day assembly: population membership (every vocal session of the day, no block units); the per-session
kinematics, standardized session by session; every member's spike counts, equal to the per-unit assembler's;
the behavior-history block shared with the nested design; both controls' outputs on the kept USVs (the
controls stood in by stubs); the whole assembly; the comparison with a unit's result file, passing on an
artifact built from the assembly and failing on a perturbed count; and the ``assemble`` stage end to end,
including the cache reuse under the same settings and the failure on a disagreeing unit. The brain areas
come from the catalog current at the stage: a catalog that moves a member rebuilds the stored assembly and
is recorded in the provenance, and the member join refuses an assembly whose areas are not the table's.

The decoder, on a synthetic day whose assembly is built in memory: the populations read off a consolidation
table (whole categories and content-branch subsets, missing rows and categories refused); the population
design (four control columns, one z-scored column per member within each session, an empty population);
the fixed-ridge scores (a population of units tuned to torus position adds over the control, a population
of untuned units adds nothing of the kind); the per-fold ridge tuning (ridges from the grid, the inner curve
per fold, the two-session day's block rotation); the probe and its rows; and the ``probe`` stage end to end
on a stored assembly, with its refusals and its command line.
The categorical twin: the ridge multinomial fit (its gradient against finite differences, its refusals, equal
classes from intercepts alone under balanced weights, a planted column read), the class-balanced log-score,
balanced accuracy and confusion counts (unlabeled USVs skipped), and the category scores on the synthetic
day (tuned members decode the quadrant above the control, untuned ones do not, an informative control raises
the reduced model, unlabeled USVs leave the categorical fit while the torus keeps them). The save roster:
the event table and the member table a day's file carries, with each member's alone scores on both targets.
The decode stage carries both targets through the nulls, the unique contributions, the matched curves and
the tables.
"""

from __future__ import annotations

import copy
import json
import pickle
import sys

import matplotlib as mpl

mpl.use("Agg")

import numpy as np
import polars as pls
import pytest

from tests.neural_modeling.test_neural_design_assembly import (
    _behavior_frame,
    _load_settings,
    _write_behavior,
    _write_session,
)
from usv_playpen.modeling.manifold_metric import inverse_region_frequency_weights
from usv_playpen.modeling.modeling_metadata import compute_settings_sha256
from usv_playpen.neural_modeling import (
    main_neural_population_dispatcher as driver,
)
from usv_playpen.neural_modeling import neural_population_decoding as population
from usv_playpen.neural_modeling.main_neural_cohort_dispatcher import (
    MANIFEST_NAME,
)
from usv_playpen.neural_modeling.neural_design_assembly import (
    assemble_unit_sessions,
    assemble_unit_vocal_events,
)
from usv_playpen.neural_modeling.neural_nested_decoding import (
    behavior_history_design,
    nested_design,
    nested_settings,
    pooled_macro_score,
    reduced_predictions,
)
from usv_playpen.neural_modeling.neural_population_decoding import (
    ablation_sets,
    added_category_over_reduced,
    assemble_day,
    assemble_day_kinematics,
    assemble_day_vocalizations,
    balanced_accuracy,
    between_day_divergence,
    category_frequencies,
    category_predictions,
    category_scores,
    check_assembly_against_unit,
    class_codes,
    confusion_counts,
    day_baselines,
    day_control_outputs,
    day_spike_counts,
    day_vocal_sessions,
    decode_populations,
    decode_rows,
    drop_sessions,
    event_log_score,
    event_table,
    fit_multinomial,
    full_predictions,
    jensen_shannon_divergence,
    macro_log_score,
    masked_fraction,
    matched_curves,
    matched_rows,
    matched_sizes,
    member_table,
    multinomial_log_probabilities,
    multinomial_objective,
    null_summary,
    occupancy_density,
    population_design,
    population_members,
    population_scores,
    population_units,
    probe_rows,
    rate_bins,
    rate_matched_draw,
    repertoire_similarity,
    ridge_probe,
    session_conditions,
    session_lags,
    shift_null_draws,
    similarity_rows,
    tuned_population_scores,
    window_counts,
    wrapped_window_counts,
)
from usv_playpen.neural_modeling.neural_vocal_decoding import torus_grid
from usv_playpen.neural_modeling.neural_vocal_occurrence import counts_in_windows

POPULATION = {
    "output": {"repertoire_directory": "repertoire", "assembly_directory": "assembly",
               "similarity_table": "repertoire_similarity.csv", "similarity_figure": "repertoire_similarity.png",
               "between_days_figure": "repertoire_between_days.png", "between_days_file": "between_days.pkl",
               "assembly_summary": "assembly_summary.csv", "ridge_probe_table": "ridge_probe_{rec_date}.csv",
               "decode_file": "population_decode_{rec_date}.pkl", "decode_table": "population_decode_{rec_date}.csv",
               "matched_table": "matched_curves_{rec_date}.csv"},
    "repertoire": {"yardstick_draws": 6, "seed": 0},
    "assembly": {"check_units_per_day": 1, "control_position_tolerance": 1e-9, "control_evidence_tolerance": 1e-4},
    "figures": {"map_inches": 1.3, "strip_inches": 2.4, "text_size": 5, "yardstick_color": "#B8B8B8",
                "between_day_color": "#8B1A1A", "hollow_face_color": "#FFFFFF"},
    "unit_selection": {"brain_areas": ["PAG"], "area_mode": "include", "quality": ["good"], "somatic": "somatic"},
    "populations": {"categories": ["Transformer AND", "Transformer OR", "Buffer USV", "Buffer POSE", "None"],
                    "content_branch_categories": ["Transformer AND", "Transformer OR", "Buffer USV"],
                    "content_branch_columns": {"Transformer AND": "transformation_branches",
                                               "Transformer OR": "transformation_branches",
                                               "Buffer USV": "subclasses"},
                    "content_branch_token": "content", "non_carrier_categories": ["Buffer POSE", "None"]},
    "decoder": {"l2_reg": 1.0, "ridge_grid": [0.01, 1.0, 100.0], "null_draws": 8, "seed": 0,
                "multinomial_max_iter": 500, "multinomial_gradient_tolerance": 1e-6},
    "matched": {"min_size": 2, "size_ratio": 2.0, "draws": 3, "rate_quantiles": 3, "seed": 0},
}
SYNTHETIC_DURATION = 100.0
GRID_N = 12
BANDWIDTH = 0.05
PERIOD = 1.0


def _record(unit_uid: str, rec_date: int, mouse_id: str, sessions: list, block_split=None) -> dict:
    """
    Description
    -----------
    A cohort record with the fields the day assembly reads.

    Parameters
    ----------
    unit_uid (str)
        The unit's uid.
    rec_date (int)
        Recording day.
    mouse_id (str)
        Recorded animal.
    sessions (list)
        Both session sets and the recorded sessions.
    block_split (dict | None)
        ``None`` for a unit recorded in several sessions.

    Returns
    -------
    record (dict)
        The record.
    """

    return {"unit_uid": unit_uid, "unit_id": unit_uid.split("_", 2)[2], "mouse_id": mouse_id, "rec_date": rec_date,
            "brain_area": "PAG", "block_split": block_split, "courtship_sessions": list(sessions),
            "vocal_sessions": list(sessions), "recorded_sessions": list(sessions),
            "n_courtship_sessions": len(sessions), "n_vocal_sessions": len(sessions), "vocal_testable": True,
            "cluster_group": "good", "somatic": True}


def _write_catalog(tmp_path, records: list, moved: dict | None = None) -> str:
    """
    Description
    -----------
    Write a unit catalog listing the records' units (uids ``<mouse>_<date>_<unit>``), each with its record's
    brain area unless ``moved`` names another for it.

    Parameters
    ----------
    tmp_path (pathlib.Path)
        Where ``unit_catalog.csv`` is written.
    records (list)
        Cohort records.
    moved (dict | None)
        ``{unit_uid: brain_area}`` for the units whose catalog area differs from the record's.

    Returns
    -------
    catalog_path (str)
        Path to the written CSV.
    """

    parts = [record["unit_uid"].split("_", 2) for record in records]
    path = tmp_path / "unit_catalog.csv"
    pls.DataFrame({"mouse_id": [mouse for mouse, _date, _unit in parts],
                   "rec_date": [int(date) for _mouse, date, _unit in parts],
                   "unit_id": [unit for _mouse, _date, unit in parts],
                   "brain_area": [moved[record["unit_uid"]] if moved and record["unit_uid"] in moved
                                  else record["brain_area"] for record in records]}).write_csv(path)
    return str(path)


def _cluster(rng, n: int, center: tuple, spread: float) -> np.ndarray:
    """
    Description
    -----------
    Positions scattered around one point of the torus, wrapped into the period.

    Parameters
    ----------
    rng (numpy.random.Generator)
        Draws the scatter.
    n (int)
        Number of positions.
    center (tuple)
        The cluster's center.
    spread (float)
        Standard deviation of the scatter per dimension.

    Returns
    -------
    positions (np.ndarray)
        ``(n, 2)`` positions in ``[0, 1)``.
    """

    return np.mod(np.asarray(center, dtype=np.float64) + spread * rng.standard_normal((n, 2)), PERIOD)


def _settings() -> dict:
    """
    Description
    -----------
    A fresh copy of the shipped neural-modeling settings with a small grid, so the synthetic tests run fast.

    Parameters
    ----------
    None

    Returns
    -------
    settings (dict)
        The settings.
    """

    settings = copy.deepcopy(_load_settings())
    settings["vocal_decoding"]["tuning_surface"]["grid_n"] = GRID_N
    settings["vocal_decoding"]["tuning_surface"]["kde_bandwidth"] = BANDWIDTH
    # the synthetic days are small, so a region clears the macro score's minimum at a few USVs
    settings["nested_vocal_decoding"]["min_region_events"] = 5
    return settings


class TestDayVocalSessions:
    """The day as a population sees it."""

    def test_the_vocal_sessions_are_the_union_over_the_day_units_and_block_units_are_set_aside(self):
        """A unit absent from one session must not remove that session from the day; a block unit's one
        session counts for nothing since it is not a fold."""
        cohort = [_record("m1_20250101_imec0_cl0001_ch001_good", 20250101, "m1", ["20250101_100000", "20250101_110000"]),
                  _record("m1_20250101_imec0_cl0002_ch002_good", 20250101, "m1", ["20250101_110000", "20250101_120000"]),
                  _record("m1_20250101_imec0_cl0003_ch003_good", 20250101, "m1", ["20250101_130000#block0"],
                          block_split={"n_blocks": 5}),
                  _record("m2_20250202_imec0_cl0001_ch001_good", 20250202, "m2", ["20250202_100000"])]
        day = day_vocal_sessions(cohort, 20250101)
        assert day["rec_date"] == "20250101"
        assert day["mouse_id"] == "m1"
        assert day["vocal_sessions"] == ["20250101_100000", "20250101_110000", "20250101_120000"]
        assert day["recorded_sessions"] == ["20250101_100000", "20250101_110000", "20250101_120000",
                                            "20250101_130000#block0"]
        assert day["n_units"] == 3
        assert day["n_block_units"] == 1
        assert day_vocal_sessions(cohort, "20250202")["vocal_sessions"] == ["20250202_100000"]

    def test_an_unknown_day_and_a_day_of_two_animals_are_refused(self):
        """A day is one animal; anything else is a cohort error, not something to pool over."""
        cohort = [_record("m1_20250101_imec0_cl0001_ch001_good", 20250101, "m1", ["20250101_100000"]),
                  _record("m2_20250101_imec0_cl0002_ch002_good", 20250101, "m2", ["20250101_100000"])]
        with pytest.raises(ValueError, match="no cohort unit"):
            day_vocal_sessions(cohort, 20250303)
        with pytest.raises(ValueError, match="several animals"):
            day_vocal_sessions(cohort, 20250101)


class TestAssembleDayVocalizations:
    """The day-level USV assembly against the per-unit assembler on the same synthetic sessions."""

    UNIT = "imec0_cl0001_ch001_good"
    SESSIONS = ("20250101_100000", "20250101_110000")

    def _write_day(self, root) -> None:
        """
        Description
        -----------
        Two sessions of one day: male USVs with positions, one male USV with a missing position, one
        following a female USV within the clean window, and female USVs.

        Parameters
        ----------
        root (pathlib.Path)
            Where the session trees go.

        Returns
        -------
        None
        """

        usvs_a = [(1.0, 1.1, "male", 0.1, 0.2), (2.0, 2.1, "male", 0.3, 0.4), (3.0, 3.1, "female", 0.5, 0.5),
                  (3.12, 3.2, "male", 0.6, 0.6), (4.0, 4.1, "male", float("nan"), 0.7), (5.0, 5.1, "male", 0.8, 0.9)]
        usvs_b = [(1.5, 1.6, "male", 0.2, 0.2), (2.5, 2.6, "male", 0.4, 0.4), (3.5, 3.6, "male", 0.6, 0.8)]
        for session_id, usvs in zip(self.SESSIONS, (usvs_a, usvs_b), strict=True):
            _write_session(root, session_id, self.UNIT, n_frames=1500, frame_rate=150.0, usvs=usvs,
                           spike_seconds=np.array([0.5, 1.02, 2.05, 5.03]))

    def test_the_day_selects_exactly_the_usvs_the_unit_assembler_selects(self, tmp_path):
        """Positions, labels, onsets and the per-session drop counts must match the per-unit assembler
        over the same sessions, so a unit's stored identity events are rows of the day's."""
        self._write_day(tmp_path)
        settings = _settings()
        day = {"rec_date": "20250101", "mouse_id": "male", "vocal_sessions": list(self.SESSIONS)}
        events = assemble_day_vocalizations(day, str(tmp_path), settings, 0.05)
        unit = _record(f"male_20250101_{self.UNIT}", 20250101, "male", list(self.SESSIONS))
        unit_events = assemble_unit_vocal_events(unit, str(tmp_path), settings, 0.05, 0.1)
        np.testing.assert_array_equal(events["positions"], unit_events["positions"])
        np.testing.assert_array_equal(events["vocalization_start"], unit_events["vocalization_start"])
        np.testing.assert_array_equal(events["vocalization_stop"], unit_events["vocalization_stop"])
        np.testing.assert_array_equal(events["session_index"], unit_events["session_index"])
        np.testing.assert_array_equal(events["category_labels"], unit_events["category_labels"])
        assert events["session_ids"] == list(self.SESSIONS)
        # session A: 5 male USVs, one unclean (after the female's), one without a position -> 3 events
        first = events["per_session"][self.SESSIONS[0]]
        assert first["n_focal_vocalizations"] == 5
        assert first["n_events"] == 3
        assert first["n_dropped_unclean"] == 1
        assert first["n_dropped_missing_position"] == 1
        assert first["duration_seconds"] == pytest.approx(10.0)
        second = events["per_session"][self.SESSIONS[1]]
        assert second["n_events"] == 3
        assert events["positions"].shape == (6, 2)

    def test_blocks_are_refused(self, tmp_path):
        """A population is assembled over whole sessions."""
        day = {"rec_date": "20250101", "mouse_id": "male", "vocal_sessions": ["20250101_100000#block0"]}
        with pytest.raises(ValueError, match="not blocks"):
            assemble_day_vocalizations(day, str(tmp_path), _settings(), 0.05)


class TestDivergences:
    """The density, the divergence, the category counts and the masked fraction."""

    def test_the_density_sums_to_one_and_needs_a_position(self):
        """A normalized occupancy is a distribution over the cells."""
        grid_positions, _area = torus_grid(GRID_N, PERIOD)
        rng = np.random.default_rng(0)
        density = occupancy_density(_cluster(rng, 50, (0.3, 0.3), 0.05), grid_positions, BANDWIDTH, PERIOD)
        assert density.shape == (GRID_N * GRID_N,)
        assert density.sum() == pytest.approx(1.0)
        assert np.all(density >= 0.0)
        with pytest.raises(ValueError, match="at least one position"):
            occupancy_density(np.empty((0, 2)), grid_positions, BANDWIDTH, PERIOD)

    def test_the_jensen_shannon_divergence_is_zero_log_two_symmetric_and_normalization_free(self):
        """The bounds and the symmetry are what let a value be read against the yardsticks."""
        p = np.array([0.5, 0.5, 0.0])
        q = np.array([0.0, 0.0, 1.0])
        assert jensen_shannon_divergence(p, p) == pytest.approx(0.0)
        assert jensen_shannon_divergence(p, q) == pytest.approx(np.log(2.0))
        r = np.array([0.2, 0.3, 0.5])
        assert jensen_shannon_divergence(p, r) == pytest.approx(jensen_shannon_divergence(r, p))
        assert jensen_shannon_divergence(10.0 * p, 3.0 * r) == pytest.approx(jensen_shannon_divergence(p, r))
        assert 0.0 < jensen_shannon_divergence(p, r) < np.log(2.0)
        with pytest.raises(ValueError, match="share one support"):
            jensen_shannon_divergence(p, np.array([1.0, 1.0]))
        with pytest.raises(ValueError, match="non-negative"):
            jensen_shannon_divergence(p, np.array([1.0, -1.0, 1.0]))
        with pytest.raises(ValueError, match="positive weight"):
            jensen_shannon_divergence(p, np.zeros(3))

    def test_category_counts_drop_missing_labels_and_refuse_unknown_ones(self):
        """A label with no category is left out; a category outside the common list is a bookkeeping
        error, never silently dropped."""
        counts, frequencies = category_frequencies(np.array([1.0, 2.0, 2.0, np.nan, 4.0]), [1, 2, 3, 4])
        np.testing.assert_array_equal(counts, [1, 2, 0, 1])
        np.testing.assert_allclose(frequencies, [0.25, 0.5, 0.0, 0.25])
        counts, frequencies = category_frequencies(np.array([np.nan, np.nan]), [1, 2])
        np.testing.assert_array_equal(counts, [0, 0])
        assert np.all(np.isnan(frequencies))
        with pytest.raises(ValueError, match="not among the categories"):
            category_frequencies(np.array([1.0, 5.0]), [1, 2])

    def test_the_masked_fraction_excludes_what_the_training_occupancy_does_not_cover(self):
        """A held-out USV far from every training USV sits in a masked cell; one inside the training
        cloud does not; no USVs give NaN."""
        grid_positions, _area = torus_grid(GRID_N, PERIOD)
        rng = np.random.default_rng(1)
        train = _cluster(rng, 200, (0.3, 0.3), 0.04)
        far = np.array([[0.8, 0.8]])
        near = np.array([[0.3, 0.3]])
        assert masked_fraction(far, train, grid_positions, GRID_N, BANDWIDTH, 0.5, PERIOD) == 1.0
        assert masked_fraction(near, train, grid_positions, GRID_N, BANDWIDTH, 0.5, PERIOD) == 0.0
        assert masked_fraction(np.vstack([far, near]), train, grid_positions, GRID_N, BANDWIDTH, 0.5,
                               PERIOD) == pytest.approx(0.5)
        assert np.isnan(masked_fraction(np.empty((0, 2)), train, grid_positions, GRID_N, BANDWIDTH, 0.5, PERIOD))


class TestSessionConditions:
    """The partner condition read off the session lists."""

    def test_the_label_is_the_list_stem_and_ambiguity_is_refused(self, tmp_path):
        """Each session must come from exactly one list; the list's stem names its condition."""
        intact = tmp_path / "ephys_courtship_intact_partners_sessions_list.txt"
        mute = tmp_path / "ephys_courtship_mute_female_sessions_list.txt"
        intact.write_text("/data/20250101_100000\n/data/20250101_110000\n")
        mute.write_text("/data/20250101_120000\n\n")
        conditions = session_conditions(["20250101_100000", "20250101_120000"], [str(intact), str(mute)])
        assert conditions == {"20250101_100000": "ephys_courtship_intact_partners_sessions_list",
                              "20250101_120000": "ephys_courtship_mute_female_sessions_list"}
        with pytest.raises(ValueError, match="none of the session lists"):
            session_conditions(["20250101_130000"], [str(intact), str(mute)])
        mute.write_text("/data/20250101_120000\n/data/20250101_100000\n")
        with pytest.raises(ValueError, match="several session lists"):
            session_conditions(["20250101_100000"], [str(intact), str(mute)])


def _planted_events(rng, n_shared: int = 120, n_other: int = 120) -> dict:
    """
    Description
    -----------
    Three sessions: two drawn from one repertoire (a cluster labeled category 1), the third from another
    (a far cluster labeled category 2).

    Parameters
    ----------
    rng (numpy.random.Generator)
        Draws the positions.
    n_shared (int)
        USVs in each of the two sessions sharing a repertoire.
    n_other (int)
        USVs in the session with the other repertoire.

    Returns
    -------
    events (dict)
        Shaped like ``assemble_day_vocalizations`` output.
    """

    shared_a = _cluster(rng, n_shared, (0.3, 0.3), 0.05)
    shared_b = _cluster(rng, n_shared, (0.3, 0.3), 0.05)
    other = _cluster(rng, n_other, (0.8, 0.8), 0.05)
    return {"positions": np.vstack([shared_a, shared_b, other]),
            "category_labels": np.concatenate([np.ones(2 * n_shared), 2.0 * np.ones(n_other)]),
            "region_labels": np.concatenate([np.ones(2 * n_shared), 2.0 * np.ones(n_other)]),
            "vocalization_start": np.arange(2 * n_shared + n_other, dtype=np.float64),
            "vocalization_stop": np.arange(2 * n_shared + n_other, dtype=np.float64) + 0.1,
            "session_index": np.concatenate([np.zeros(n_shared, dtype=np.int64), np.ones(n_shared, dtype=np.int64),
                                             np.full(n_other, 2, dtype=np.int64)]),
            "session_ids": ["20250101_100000", "20250101_110000", "20250101_120000"],
            "per_session": {}}


CONDITIONS = {"20250101_100000": "ephys_courtship_intact_partners_sessions_list",
              "20250101_110000": "ephys_courtship_intact_partners_sessions_list",
              "20250101_120000": "ephys_courtship_mute_female_sessions_list"}


class TestRepertoireSimilarity:
    """The per-session readings and their yardsticks on planted sessions."""

    def test_a_session_from_another_repertoire_diverges_far_above_its_yardstick(self):
        """The two sessions sharing a repertoire sit at their sampling yardstick; the third sits far above
        it on occupancy, at log 2 on categories (disjoint), and loses USVs to the pool's mask."""
        rng = np.random.default_rng(2)
        events = _planted_events(rng)
        similarity = repertoire_similarity(events, _settings(), POPULATION, CONDITIONS, [1.0, 2.0], rng)
        shared_a, shared_b, other = (similarity["per_session"][session_id] for session_id in events["session_ids"])
        assert other["js_occupancy"] > 5.0 * other["pool_subsample"]["js_occupancy"]["median"]
        assert other["js_occupancy"] > 2.5 * max(shared_a["js_occupancy"], shared_b["js_occupancy"])
        # the shared sessions are compared with a pool half of which is the other repertoire, so they sit
        # above zero (about 0.22 nats for a half-and-half mixture of disjoint densities, against log 2)
        for entry in (shared_a, shared_b):
            assert entry["js_occupancy"] < other["js_occupancy"] / 2.5
            assert np.isfinite(entry["split_half"]["js_occupancy"]["median"])
            assert entry["split_half"]["js_occupancy"]["q25"] <= entry["split_half"]["js_occupancy"]["median"]
            assert entry["split_half"]["js_occupancy"]["median"] <= entry["split_half"]["js_occupancy"]["q75"]
        assert other["js_category"] == pytest.approx(np.log(2.0))
        assert shared_a["js_category"] > 0.0
        assert other["category_counts"] == [0, 120]
        assert shared_a["category_counts"] == [120, 0]
        assert other["masked_fraction"] > shared_a["masked_fraction"]
        assert other["condition"] == CONDITIONS["20250101_120000"]
        assert other["n_usvs"] == 120
        assert other["n_pool_usvs"] == 240
        assert similarity["yardstick_draws"] == POPULATION["repertoire"]["yardstick_draws"]
        assert similarity["grid_n"] == GRID_N
        assert similarity["day_density"].sum() == pytest.approx(1.0)
        np.testing.assert_array_equal(similarity["day_category_counts"], [240, 120])
        assert set(similarity["session_densities"]) == set(events["session_ids"])

    def test_the_readings_are_deterministic_under_the_seed(self):
        """The yardsticks are random draws; the same seed must give the same table."""
        events = _planted_events(np.random.default_rng(3))
        first = repertoire_similarity(events, _settings(), POPULATION, CONDITIONS, [1.0, 2.0], np.random.default_rng(7))
        second = repertoire_similarity(events, _settings(), POPULATION, CONDITIONS, [1.0, 2.0], np.random.default_rng(7))
        for session_id in events["session_ids"]:
            assert first["per_session"][session_id] == second["per_session"][session_id]

    def test_too_few_usvs_leave_a_yardstick_undefined_rather_than_wrong(self):
        """Below the split-half floor the within-session yardstick is NaN; a session as large as its pool
        has no pool subsample to compare with."""
        rng = np.random.default_rng(4)
        events = _planted_events(rng, n_shared=1, n_other=1)
        similarity = repertoire_similarity(events, _settings(), POPULATION, CONDITIONS, [1.0, 2.0], rng)
        first = similarity["per_session"]["20250101_100000"]
        assert np.isnan(first["split_half"]["js_occupancy"]["median"])
        assert np.isfinite(first["pool_subsample"]["js_occupancy"]["median"])
        two = _planted_events(rng, n_shared=10, n_other=0)
        two["session_ids"] = two["session_ids"][:2]
        similarity = repertoire_similarity(two, _settings(), POPULATION, CONDITIONS, [1.0, 2.0], rng)
        assert np.isnan(similarity["per_session"]["20250101_100000"]["pool_subsample"]["js_occupancy"]["median"])

    def test_one_session_or_an_empty_session_is_refused(self):
        """There is no pool to compare one session with, and a vocal session always holds USVs."""
        rng = np.random.default_rng(5)
        one = _planted_events(rng, n_shared=0, n_other=20)
        one["session_ids"] = one["session_ids"][2:]
        one["session_index"] = np.zeros(20, dtype=np.int64)
        with pytest.raises(ValueError, match="got 1 session"):
            repertoire_similarity(one, _settings(), POPULATION, CONDITIONS, [1.0, 2.0], rng)
        empty = _planted_events(rng, n_shared=20, n_other=0)
        with pytest.raises(ValueError, match="contribute no USV"):
            repertoire_similarity(empty, _settings(), POPULATION, CONDITIONS, [1.0, 2.0], rng)


class TestBetweenDayDivergence:
    """The between-day matrices."""

    def test_the_matrices_are_symmetric_with_a_zero_diagonal(self):
        """Days sharing a repertoire sit near zero against each other and far from a different one; a day
        without labeled USVs gets NaN on categories only."""
        grid_positions, _area = torus_grid(GRID_N, PERIOD)
        rng = np.random.default_rng(6)
        densities = {"20250101": occupancy_density(_cluster(rng, 150, (0.3, 0.3), 0.05), grid_positions, BANDWIDTH, PERIOD),
                     "20250202": occupancy_density(_cluster(rng, 150, (0.3, 0.3), 0.05), grid_positions, BANDWIDTH, PERIOD),
                     "20250303": occupancy_density(_cluster(rng, 150, (0.8, 0.8), 0.05), grid_positions, BANDWIDTH, PERIOD)}
        frequencies = {"20250101": np.array([0.7, 0.3]), "20250202": np.array([0.6, 0.4]),
                       "20250303": np.array([np.nan, np.nan])}
        between = between_day_divergence(densities, frequencies)
        assert between["days"] == ["20250101", "20250202", "20250303"]
        occupancy = between["js_occupancy"]
        np.testing.assert_array_equal(np.diag(occupancy), 0.0)
        np.testing.assert_allclose(occupancy, occupancy.T)
        assert occupancy[0, 2] > 5.0 * occupancy[0, 1]
        category = between["js_category"]
        assert category[0, 1] > 0.0
        assert np.isnan(category[0, 2])
        assert np.isnan(category[1, 2])
        assert between["off_diagonal_median"]["js_occupancy"] == pytest.approx(np.median(occupancy[np.triu_indices(3, 1)]))
        assert between["off_diagonal_median"]["js_category"] == pytest.approx(category[0, 1])
        with pytest.raises(ValueError, match="same days"):
            between_day_divergence(densities, {"20250101": np.array([1.0])})
        single = between_day_divergence({"20250101": densities["20250101"]}, {"20250101": frequencies["20250101"]})
        assert np.isnan(single["off_diagonal_median"]["js_occupancy"])


class TestSimilarityRows:
    """The flat table rows."""

    def test_the_rows_carry_each_reading_beside_its_yardsticks_and_the_category_counts(self):
        """One row per session, the ratio to the pool-subsample median, and one count column per category."""
        rng = np.random.default_rng(8)
        events = _planted_events(rng)
        similarity = repertoire_similarity(events, _settings(), POPULATION, CONDITIONS, [1.0, 2.0], rng)
        rows = similarity_rows("20250101", similarity)
        assert [row["session_id"] for row in rows] == events["session_ids"]
        row = rows[2]
        entry = similarity["per_session"]["20250101_120000"]
        assert row["rec_date"] == "20250101"
        assert row["condition"] == CONDITIONS["20250101_120000"]
        assert row["js_occupancy"] == entry["js_occupancy"]
        assert row["js_occupancy_pool_subsample_median"] == entry["pool_subsample"]["js_occupancy"]["median"]
        assert row["js_occupancy_over_pool_subsample"] == pytest.approx(
            entry["js_occupancy"] / entry["pool_subsample"]["js_occupancy"]["median"])
        assert row["js_category_split_half_median"] == entry["split_half"]["js_category"]["median"]
        assert row["masked_fraction"] == entry["masked_fraction"]
        assert row["n_category_1"] == 0
        assert row["n_category_2"] == 120
        assert pls.DataFrame(rows).height == 3

    def test_a_missing_yardstick_gives_a_nan_ratio(self):
        """No division by an undefined or zero yardstick."""
        similarity = {"categories": [1.0], "per_session": {
            "s": {"condition": "c", "n_usvs": 3, "n_pool_usvs": 3, "js_occupancy": 0.1, "js_category": 0.0,
                  "category_counts": [3], "masked_fraction": 0.0,
                  "split_half": {"js_occupancy": {"median": float("nan"), "q25": float("nan"), "q75": float("nan")},
                                 "js_category": {"median": float("nan"), "q25": float("nan"), "q75": float("nan")}},
                  "pool_subsample": {"js_occupancy": {"median": float("nan"), "q25": float("nan"), "q75": float("nan")},
                                     "js_category": {"median": 0.0, "q25": 0.0, "q75": 0.0}}}}}
        row = similarity_rows("d", similarity)[0]
        assert np.isnan(row["js_occupancy_over_pool_subsample"])
        assert np.isnan(row["js_category_over_pool_subsample"])


class TestRunRepertoire:
    """The ``repertoire`` stage end to end on synthetic session trees."""

    UNIT = "imec0_cl0001_ch001_good"

    def _prepare(self, tmp_path) -> tuple:
        """
        Description
        -----------
        Two recording days under ``tmp_path/data``: day 20250101 with two sessions of one animal (one per
        partner list), day 20250202 with one session; a manifest for them under ``tmp_path/run``; settings
        pointing at the two session lists.

        Parameters
        ----------
        tmp_path (pathlib.Path)
            The test's directory.

        Returns
        -------
        prepared (tuple)
            ``(data_root, results_directory, settings)``.
        """

        data_root = tmp_path / "data"
        rng = np.random.default_rng(9)
        sessions = {"20250101_100000": 40, "20250101_110000": 30, "20250202_100000": 25}
        for session_id, n_usvs in sessions.items():
            starts = 1.0 + 0.5 * np.arange(n_usvs)
            positions = _cluster(rng, n_usvs, (0.4, 0.5), 0.08)
            usvs = [(float(start), float(start) + 0.08, "male", float(x), float(y))
                    for start, (x, y) in zip(starts, positions, strict=True)]
            _write_session(data_root, session_id, self.UNIT, n_frames=int(150 * (starts[-1] + 5.0)), frame_rate=150.0,
                           usvs=usvs, spike_seconds=np.array([0.5]))
        intact = tmp_path / "ephys_courtship_intact_partners_sessions_list.txt"
        mute = tmp_path / "ephys_courtship_mute_female_sessions_list.txt"
        intact.write_text(f"{data_root / '20250101_100000'}\n{data_root / '20250202_100000'}\n")
        mute.write_text(f"{data_root / '20250101_110000'}\n")
        settings = _settings()
        settings["paths"]["session_list_files"] = [str(intact), str(mute)]
        settings["paths"]["data_root"] = str(data_root)
        results = tmp_path / "run"
        results.mkdir()
        units = [_record(f"male_20250101_{self.UNIT}", 20250101, "male", ["20250101_100000", "20250101_110000"]),
                 _record("male_20250101_imec0_cl0002_ch002_good", 20250101, "male", ["20250101_100000", "20250101_110000"]),
                 _record(f"male_20250202_{self.UNIT}", 20250202, "male", ["20250202_100000"])]
        settings["paths"]["catalog_path"] = _write_catalog(tmp_path, units)
        (results / MANIFEST_NAME).write_text(json.dumps({"settings_sha256": compute_settings_sha256(settings),
                                                          "settings_path": "settings.json", "created_utc": "now",
                                                          "n_units": len(units), "summary": {}, "units": units}))
        return data_root, results, settings

    def test_the_stage_writes_the_artifacts_the_table_and_the_figures(self, tmp_path):
        """The two-session day is measured, the one-session day is skipped and recorded, and every output
        lands under the output directory with both settings hashes in its provenance."""
        data_root, results, settings = self._prepare(tmp_path)
        output = tmp_path / "population"
        lines: list = []
        table_path = driver.run_repertoire(str(results), str(output), settings, POPULATION, str(data_root),
                                           message_output=lines.append)
        table = pls.read_csv(table_path)
        assert table.height == 2
        assert set(table["session_id"].to_list()) == {"20250101_100000", "20250101_110000"}
        assert table["condition"].to_list() == ["ephys_courtship_intact_partners_sessions_list",
                                                "ephys_courtship_mute_female_sessions_list"]
        assert table["n_usvs"].to_list() == [40, 30]
        with (output / "repertoire" / "20250101.pkl").open("rb") as handle:
            artifact = pickle.load(handle)
        assert artifact["day"]["vocal_sessions"] == ["20250101_100000", "20250101_110000"]
        assert artifact["events"]["positions"].shape == (70, 2)
        assert artifact["provenance"]["settings_sha256"] == compute_settings_sha256(settings)
        assert artifact["provenance"]["population_settings_sha256"] == compute_settings_sha256(POPULATION)
        assert artifact["provenance"]["excluded_recording_days"] == []
        assert artifact["provenance"]["brain_areas"] == {"catalog_path": settings["paths"]["catalog_path"],
                                                         "n_units": 3, "n_rekeyed": 0, "changes": []}
        assert any(line.startswith("brain areas from ") and "0 of 3 units differ" in line for line in lines)
        with (output / "repertoire" / "between_days.pkl").open("rb") as handle:
            between = pickle.load(handle)
        assert between["between"]["days"] == ["20250101"]
        assert list(between["skipped"]) == ["20250202"]
        assert between["skipped"]["20250202"]["reason"] == "fewer_than_two_vocal_sessions"
        assert not (output / "repertoire" / "20250202.pkl").exists()
        assert (output / "repertoire_similarity.png").exists()
        assert (output / "repertoire_between_days.png").exists()
        assert any("20250202: 1 vocal session(s), skipped" in line for line in lines)
        assert any(line.startswith("20250101 (male, 2 sessions, 70 USVs)") for line in lines)

    def test_an_excluded_day_is_left_out_and_recorded(self, tmp_path):
        """The exclusion works as the consolidation's: the day's units are never read."""
        data_root, results, settings = self._prepare(tmp_path)
        output = tmp_path / "population"
        driver.run_repertoire(str(results), str(output), settings, POPULATION, str(data_root),
                              excluded_recording_days=["20250101"], message_output=lambda _line: None)
        assert not (output / "repertoire" / "20250101.pkl").exists()
        with (output / "repertoire" / "between_days.pkl").open("rb") as handle:
            between = pickle.load(handle)
        assert between["provenance"]["excluded_recording_days"] == ["20250101"]
        assert between["between"]["days"] == []
        assert (output / "repertoire_similarity.csv").read_text().strip() == ""
        assert not (output / "repertoire_similarity.png").exists()

    def test_a_manifest_planned_under_other_settings_is_refused(self, tmp_path):
        """The run's sessions and USVs are read under the settings the run was planned with."""
        data_root, results, settings = self._prepare(tmp_path)
        other = copy.deepcopy(settings)
        other["vocal_decoding"]["tuning_surface"]["grid_n"] = GRID_N + 1
        with pytest.raises(ValueError, match="planned under other settings"):
            driver.run_repertoire(str(results), str(tmp_path / "out"), other, POPULATION, str(data_root),
                                  message_output=lambda _line: None)

    def test_the_command_line_runs_the_stage(self, tmp_path, monkeypatch):
        """The entry point reads both settings files and the data root from the arguments."""
        data_root, results, settings = self._prepare(tmp_path)
        settings_path = tmp_path / "settings.json"
        settings_path.write_text(json.dumps(settings))
        population_path = tmp_path / "population.json"
        population_path.write_text(json.dumps(POPULATION))
        output = tmp_path / "population"
        monkeypatch.setattr(sys, "argv", ["prog", "repertoire", "--results-directory", str(results),
                                          "--output-directory", str(output), "--settings-path", str(settings_path),
                                          "--population-settings-path", str(population_path),
                                          "--data-root", str(data_root), "--exclude-recording-days", "20250202"])
        assert driver.main() == 0
        assert pls.read_csv(output / "repertoire_similarity.csv").height == 2
        assert driver.load_population_settings()["repertoire"]["yardstick_draws"] == 50


UNIT_A = "imec0_cl0001_ch001_good"
UNIT_B = "imec0_cl0002_ch002_good"
DAY_SESSIONS = ("20250101_100000", "20250101_110000")
N_FRAMES = 300
FPS = 10.0


def _write_day_with_kinematics(root, rng) -> dict:
    """
    Description
    -----------
    Two sessions of one day with behavioral features, male USVs late enough to carry a 4 s history at
    10 fps (40 frames), and two units' spike files.

    Parameters
    ----------
    root (pathlib.Path)
        Where the session trees go.
    rng (numpy.random.Generator)
        Draws the positions and spikes.

    Returns
    -------
    spikes (dict)
        ``{(session_id, unit_id): sorted spike seconds}``.
    """

    spikes = {}
    for seed, session_id in enumerate(DAY_SESSIONS):
        starts = 5.0 + 1.0 * np.arange(12)
        positions = _cluster(rng, starts.size, (0.4, 0.5), 0.1)
        usvs = [(float(start), float(start) + 0.08, "male", float(x), float(y))
                for start, (x, y) in zip(starts, positions, strict=True)]
        # one early USV without a full history, kept by the vocal assembler and dropped by the history rule
        usvs.insert(0, (1.0, 1.08, "male", 0.2, 0.2))
        spikes_a = np.sort(rng.uniform(0.0, N_FRAMES / FPS, 150))
        _write_session(root, session_id, UNIT_A, n_frames=N_FRAMES, frame_rate=FPS, usvs=usvs, spike_seconds=spikes_a)
        spikes_b = np.sort(rng.uniform(0.0, N_FRAMES / FPS, 60))
        np.save(root / session_id / "ephys" / "imec0" / "cluster_data" / f"{UNIT_B}.npy",
                np.vstack([spikes_b, spikes_b * FPS]))
        _write_behavior(root, session_id, _behavior_frame(seed, N_FRAMES))
        spikes[(session_id, UNIT_A)] = spikes_a
        spikes[(session_id, UNIT_B)] = spikes_b
    return spikes


def _day_cohort() -> list:
    """
    Description
    -----------
    Four records of the day: two members, one unit missing a session, one block unit.

    Parameters
    ----------
    None

    Returns
    -------
    cohort (list)
        The records.
    """

    return [_record(f"male_20250101_{UNIT_A}", 20250101, "male", list(DAY_SESSIONS)),
            _record(f"male_20250101_{UNIT_B}", 20250101, "male", list(DAY_SESSIONS)),
            _record("male_20250101_imec0_cl0003_ch003_good", 20250101, "male", [DAY_SESSIONS[0]]),
            _record("male_20250101_imec0_cl0004_ch004_good", 20250101, "male", [f"{DAY_SESSIONS[0]}#block0"],
                    block_split={"n_blocks": 5})]


def _stub_controls(monkeypatch, n_lags: int, sessions: tuple = DAY_SESSIONS) -> None:
    """
    Description
    -----------
    Replace the behavior controls with deterministic stand-ins: one feature per target, a torus
    prediction read off the design, and flat category evidence.

    Parameters
    ----------
    monkeypatch (pytest.MonkeyPatch)
        The fixture.
    n_lags (int)
        History length the stubs declare.
    sessions (tuple)
        The sessions the stub artifacts carry a fold for, and the only ones the stubs accept rows from.

    Returns
    -------
    None
    """

    def fake_load(_settings, target):
        """A control artifact with one fold per session."""
        return {"target": target, "features": ["self.speed"] if target == "manifold" else ["self.speed", "other.speed"],
                "n_lags": n_lags, "settings_sha256": f"control-{target}",
                "coefficients": {session: {} for session in sessions}, "classes": np.array([1.0, 2.0, 3.0, 4.0])}

    def fake_features(_settings, target, _require_selection_file=True):
        """The stub controls' frozen features."""
        return ["self.speed"] if target == "manifold" else ["self.speed", "other.speed"]

    def fake_predictions(_artifact, row_sessions, design, _settings):
        """A torus prediction read off the design, so it is checkable; every row names a known session."""
        assert len(row_sessions) == design.shape[0]
        assert set(np.asarray(row_sessions).tolist()) <= set(sessions)
        return np.column_stack([np.mod(design[:, 0], 1.0), np.mod(design[:, -1], 1.0)])

    def fake_evidence(_artifact, row_sessions, design, _settings):
        """Flat category evidence, tilted by the design so it is checkable; every row names a known session."""
        assert len(row_sessions) == design.shape[0]
        assert set(np.asarray(row_sessions).tolist()) <= set(sessions)
        evidence = np.tile([0.1, 0.2, 0.3, 0.4], (design.shape[0], 1))
        evidence[:, 0] += 0.01 * np.mod(design[:, 0], 1.0)
        return evidence / evidence.sum(axis=1, keepdims=True)

    monkeypatch.setattr(population, "load_control_model", fake_load)
    monkeypatch.setattr(population, "reduced_model_features", fake_features)
    monkeypatch.setattr(population, "control_predictions", fake_predictions)
    monkeypatch.setattr(population, "category_control_evidence", fake_evidence)


class TestPopulationUnits:
    """Which units join a day's population."""

    def test_members_are_recorded_in_every_vocal_session_and_the_rest_are_named(self):
        """A unit missing a session and a block unit are set aside with their reasons."""
        cohort = _day_cohort()
        day = day_vocal_sessions(cohort, 20250101)
        units = population_units(cohort, day, POPULATION["unit_selection"])
        assert [record["unit_uid"] for record in units["members"]] == [f"male_20250101_{UNIT_A}", f"male_20250101_{UNIT_B}"]
        assert units["dropped"] == {"male_20250101_imec0_cl0003_ch003_good": "missing_sessions",
                                    "male_20250101_imec0_cl0004_ch004_good": "block_unit"}
        assert day["n_block_units"] == 1

    def test_the_unit_selection_sets_units_aside_by_area_quality_and_somatic_flag(self):
        """A unit outside the listed brain areas, with an unlisted curation label, or with the wrong somatic
        flag is set aside under that reason, checked before the session requirements; the three modes of
        the area filter and of the somatic filter each keep what they name; and an unknown option is
        refused."""
        cohort = _day_cohort()
        cohort[0] = {**cohort[0], "brain_area": "VTA"}
        cohort[1] = {**cohort[1], "cluster_group": "mua"}
        cohort[2] = {**cohort[2], "somatic": False}
        day = day_vocal_sessions(cohort, 20250101)
        uids = [record["unit_uid"] for record in cohort]
        selection = dict(POPULATION["unit_selection"])

        units = population_units(cohort, day, selection)
        assert units["members"] == []
        assert units["dropped"] == {uids[0]: "brain_area", uids[1]: "quality", uids[2]: "somatic",
                                    uids[3]: "block_unit"}

        everything = {"brain_areas": [], "area_mode": "all", "quality": ["good", "mua"], "somatic": "both"}
        units = population_units(cohort, day, everything)
        assert [record["unit_uid"] for record in units["members"]] == uids[:2]
        assert units["dropped"] == {uids[2]: "missing_sessions", uids[3]: "block_unit"}

        outside = {"brain_areas": ["PAG"], "area_mode": "exclude", "quality": ["good"], "somatic": "somatic"}
        assert [record["unit_uid"] for record in population_units(cohort, day, outside)["members"]] == uids[:1]

        non_somatic = {**everything, "somatic": "non_somatic"}
        dropped = population_units(cohort, day, non_somatic)["dropped"]
        assert dropped == {uids[0]: "somatic", uids[1]: "somatic", uids[2]: "missing_sessions", uids[3]: "somatic"}

        with pytest.raises(ValueError, match=r"unit_selection\.somatic"):
            population_units(cohort, day, {**selection, "somatic": "sometimes"})
        with pytest.raises(ValueError, match="area_mode"):
            population_units(cohort, day, {**selection, "area_mode": "sometimes"})


class TestAssembleDayKinematics:
    """The per-session z-scored features a day's controls read."""

    def test_each_session_is_standardized_as_the_unit_assembler_standardizes_it(self, tmp_path):
        """Role-named columns, the frame rate and count read off the files, and every array equal to what
        the per-unit assembler hands a unit of the day under its per-session standardization -- the claim
        the controls' inputs rest on."""
        _write_day_with_kinematics(tmp_path, np.random.default_rng(0))
        settings = _settings()
        day = {"rec_date": "20250101", "mouse_id": "male", "vocal_sessions": list(DAY_SESSIONS)}
        per_session = assemble_day_kinematics(day, str(tmp_path), settings["kinematic_features"])
        assert list(per_session) == list(DAY_SESSIONS)
        encoding = settings["kinematic_encoding"]
        unit_sessions = assemble_unit_sessions(_day_cohort()[0], str(tmp_path), settings["kinematic_features"],
                                               encoding["history_pre_seconds"], encoding["clean_post_seconds"],
                                               settings["vocalizations"]["clean_against"],
                                               settings["vocalizations"], standardize="per_session")
        for session_id, entry in per_session.items():
            assert entry["fps"] == pytest.approx(FPS)
            assert entry["n_frames"] == N_FRAMES
            assert "self.speed" in entry["feature_names"]
            assert "other.speed" in entry["feature_names"]
            assert entry["feature_names"] == list(unit_sessions[session_id]["feature_names"])
            np.testing.assert_array_equal(entry["feature_time_series"], unit_sessions[session_id]["feature_time_series"])
            assert entry["fps"] == unit_sessions[session_id]["fps"]
            assert entry["n_frames"] == unit_sessions[session_id]["n_frames"]
        with pytest.raises(FileNotFoundError, match="no behavioral features"):
            assemble_day_kinematics({**day, "vocal_sessions": ["20250101_120000"]}, str(tmp_path),
                                    settings["kinematic_features"])


class TestDaySpikeCounts:
    """Every member's counts around every USV."""

    def test_counts_equal_the_window_lookup_per_unit_and_session(self, tmp_path):
        """The matrix row of a unit equals the per-unit assembler's counts, and the spike totals per
        session are the files' sizes."""
        rng = np.random.default_rng(1)
        spikes = _write_day_with_kinematics(tmp_path, rng)
        settings = _settings()
        cohort = _day_cohort()
        day = day_vocal_sessions(cohort, 20250101)
        events = assemble_day_vocalizations(day, str(tmp_path), settings, 0.05)
        members = population_units(cohort, day, POPULATION["unit_selection"])["members"]
        counts, totals = day_spike_counts(members, events, str(tmp_path), 0.05, 0.1)
        assert counts.shape == (2, events["positions"].shape[0])
        assert totals.tolist() == [[150, 150], [60, 60]]
        for row, record in enumerate(members):
            unit_events = assemble_unit_vocal_events(record, str(tmp_path), settings, 0.05, 0.1)
            np.testing.assert_array_equal(counts[row], unit_events["counts"])
            for slot, session_id in enumerate(DAY_SESSIONS):
                usvs = np.flatnonzero(events["session_index"] == slot)
                expected = counts_in_windows(spikes[(session_id, record["unit_id"])],
                                             events["vocalization_start"][usvs] - 0.05, 0.1)
                np.testing.assert_array_equal(counts[row, usvs], expected)


class TestBehaviorHistoryDesign:
    """The behavior block shared by the nested design and the day assembly."""

    def test_the_nested_design_behavior_block_is_the_shared_history(self):
        """Same rows kept, same columns, same bookkeeping; the nested design only adds the neural column."""
        n_per_session, n_sessions, n_lags = 6, 2, 5
        events = {"vocalization_start": np.concatenate([np.arange(n_per_session) * 1.0 + 1.0 for _ in range(n_sessions)]),
                  "session_index": np.repeat(np.arange(n_sessions), n_per_session),
                  "recording_index": np.repeat(np.arange(n_sessions), n_per_session),
                  "counts": np.tile(np.arange(n_per_session, dtype=float), n_sessions),
                  "positions": np.tile(np.linspace(0.0, 0.9, n_per_session)[:, None], (n_sessions, 2)),
                  "region_labels": np.tile(np.arange(n_per_session, dtype=float), n_sessions),
                  "session_ids": ["s0", "s1"]}
        names = ["a", "b"]
        per_session = {}
        for sid in events["session_ids"]:
            series = np.zeros((80, 2))
            for column in range(2):
                series[:, column] = column * 1000 + np.arange(80)
            per_session[sid] = {"feature_time_series": series, "feature_names": names, "fps": 10.0, "n_frames": 80}
        history = behavior_history_design(events, per_session, names, n_lags)
        design = nested_design(events, per_session, names, n_lags, 0.05)
        np.testing.assert_array_equal(history["behavior"], design["behavior"])
        np.testing.assert_array_equal(history["kept"], design["kept"])
        assert history["behavior"].shape[1] == 2 * n_lags
        for sid in events["session_ids"]:
            for key in ("n_events_vocal_decoding", "n_events_with_full_history", "n_dropped_short_history"):
                assert history["per_session"][sid][key] == design["per_session"][sid][key]
        # the first USV of each session (onset at 1.0 s = frame 10, history anchor frame 9 > n_lags - 1) is kept;
        # a shorter history would be dropped
        short = dict(events)
        short["vocalization_start"] = events["vocalization_start"] - 0.8
        assert behavior_history_design(short, per_session, names, n_lags)["per_session"]["s0"]["n_dropped_short_history"] == 1
        with pytest.raises(ValueError, match="at least one behavioral feature"):
            behavior_history_design(events, per_session, [], n_lags)


class TestDayControlOutputs:
    """Both controls applied to a day's kept USVs."""

    def test_the_outputs_cover_the_kept_usvs_on_each_control_features(self, tmp_path, monkeypatch):
        """The history length comes from the camera rate; one early USV per session is dropped; the torus
        prediction and the category evidence are returned per kept USV."""
        _write_day_with_kinematics(tmp_path, np.random.default_rng(2))
        settings = _settings()
        day = {"rec_date": "20250101", "mouse_id": "male", "vocal_sessions": list(DAY_SESSIONS)}
        events = assemble_day_vocalizations(day, str(tmp_path), settings, 0.05)
        per_session = assemble_day_kinematics(day, str(tmp_path), settings["kinematic_features"])
        n_lags = int(np.floor(settings["kinematic_encoding"]["history_pre_seconds"] * FPS))
        _stub_controls(monkeypatch, n_lags)
        control = day_control_outputs(events, per_session, settings)
        assert control["n_lags"] == n_lags == 40
        assert control["kept"].size == events["positions"].shape[0] - 2
        for session_id in DAY_SESSIONS:
            assert control["per_session"][session_id]["n_dropped_short_history"] == 1
        assert control["manifold"]["predicted_positions"].shape == (control["kept"].size, 2)
        assert control["manifold"]["features"] == ["self.speed"]
        assert control["manifold"]["settings_sha256"] == "control-manifold"
        assert control["multinomial"]["log_evidence"].shape == (control["kept"].size, 4)
        assert control["multinomial"]["classes"] == [1.0, 2.0, 3.0, 4.0]
        assert control["multinomial"]["features"] == ["self.speed", "other.speed"]
        np.testing.assert_allclose(np.exp(control["multinomial"]["log_evidence"]).sum(axis=1), 1.0)
        # a camera-rate disagreement between sessions is refused
        per_session[DAY_SESSIONS[1]] = {**per_session[DAY_SESSIONS[1]], "fps": 12.0}
        with pytest.raises(ValueError, match="history lengths"):
            day_control_outputs(events, per_session, settings)


def _artifact_from_assembly(assembly: dict, row: int) -> dict:
    """
    Description
    -----------
    A unit result file holding exactly what the assembly says about one member, in the stored layout.

    Parameters
    ----------
    assembly (dict)
        Output of ``assemble_day``.
    row (int)
        The member's row.

    Returns
    -------
    artifact (dict)
        ``identity``, ``vocal_occurrence`` with ``usv_events``, and the two nested sections.
    """

    events = assembly["events"]
    control = assembly["control"]
    labeled = np.isfinite(events["category_labels"][control["kept"]])
    categories = sorted(set(events["category_labels"][control["kept"]][labeled].tolist()))
    columns = [control["multinomial"]["classes"].index(value) for value in categories]
    return {"identity": {"unit_uid": assembly["unit_uids"][row], "vocal_sessions": list(events["session_ids"])},
            "vocal_occurrence": {"usv_events": {"session_index": events["session_index"].copy(),
                                                "onset_seconds": events["vocalization_start"].copy(),
                                                "offset_seconds": events["vocalization_stop"].copy(),
                                                "category": events["category_labels"].copy(),
                                                "positions": events["positions"].copy(),
                                                "counts": assembly["counts"][row].copy()}},
            "nested_vocal_decoding_manifold": {"kept": control["kept"].copy(),
                                               "control_predicted_positions": control["manifold"]["predicted_positions"].copy()},
            "nested_vocal_decoding_multinomial": {"kept": control["kept"].copy(), "labeled": labeled,
                                                  "categories": categories,
                                                  "control_log_evidence": control["multinomial"]["log_evidence"][labeled][:, columns]
                                                  .astype(np.float32)}}


class TestAssembleDayAndCheck:
    """The whole day assembly and its comparison with a unit's result file."""

    def test_the_assembly_reproduces_a_unit_file_and_catches_a_perturbed_count(self, tmp_path, monkeypatch):
        """An artifact built from the assembly passes every check; a changed count, a changed prediction
        and a non-member each fail where they should."""
        _write_day_with_kinematics(tmp_path, np.random.default_rng(3))
        settings = _settings()
        _stub_controls(monkeypatch, 40)
        assembly = assemble_day(_day_cohort(), 20250101, str(tmp_path), settings, POPULATION["unit_selection"])
        assert assembly["unit_uids"] == [f"male_20250101_{UNIT_A}", f"male_20250101_{UNIT_B}"]
        assert assembly["units"][0]["unit_id"] == UNIT_A
        assert assembly["counts"].shape == (2, assembly["events"]["positions"].shape[0])
        assert assembly["spikes_per_session"].shape == (2, 2)
        assert assembly["window"] == {"pre_offset_seconds": 0.05, "width_seconds": 0.1}
        assert set(assembly["dropped"].values()) == {"missing_sessions", "block_unit"}
        # the synthetic summaries carry no category column, so no USV is labeled
        assert np.all(np.isnan(assembly["events"]["category_labels"]))

        artifact = _artifact_from_assembly(assembly, 1)
        report = check_assembly_against_unit(assembly, artifact, 1e-9, 1e-4, 1.0)
        assert report["passed"]
        assert report["member"]
        assert report["n_checked"] == 5
        assert report["control_manifold"]["max_abs_diff"] == 0.0

        perturbed = _artifact_from_assembly(assembly, 1)
        perturbed["vocal_occurrence"]["usv_events"]["counts"][0] += 1.0
        report = check_assembly_against_unit(assembly, perturbed, 1e-9, 1e-4, 1.0)
        assert not report["passed"]
        assert not report["counts"]["passed"]
        assert report["usv_events"]["passed"]
        assert report["counts"]["max_abs_diff"] == 1.0

        shifted = _artifact_from_assembly(assembly, 0)
        shifted["nested_vocal_decoding_manifold"]["control_predicted_positions"][0, 0] += 1e-6
        report = check_assembly_against_unit(assembly, shifted, 1e-9, 1e-4, 1.0)
        assert not report["control_manifold"]["passed"]
        assert report["control_manifold"]["max_abs_diff"] == pytest.approx(1e-6)
        # a prediction carried across the wrap seam is compared by distance, not by raw coordinate
        across = _artifact_from_assembly(assembly, 0)
        positions = across["nested_vocal_decoding_manifold"]["control_predicted_positions"]
        positions[0, 0] = np.mod(positions[0, 0] + 1.0 - 5e-10, 1.0)
        report = check_assembly_against_unit(assembly, across, 1e-9, 1e-4, 1.0)
        assert report["control_manifold"]["passed"]

        stranger = _artifact_from_assembly(assembly, 0)
        stranger["identity"]["unit_uid"] = "someone_else"
        report = check_assembly_against_unit(assembly, stranger, 1e-9, 1e-4, 1.0)
        assert not report["member"]
        assert not report["passed"]

        # sections that did not run allow no check and do not fail it
        unrun = _artifact_from_assembly(assembly, 0)
        unrun["vocal_occurrence"] = {"ran": False, "reason": "not_vocal_testable"}
        unrun["nested_vocal_decoding_manifold"] = {"ran": False, "reason": "too_few_spikes"}
        unrun["nested_vocal_decoding_multinomial"] = {"ran": False, "reason": "too_few_spikes"}
        report = check_assembly_against_unit(assembly, unrun, 1e-9, 1e-4, 1.0)
        assert report["passed"]
        assert report["n_checked"] == 0


class TestRunAssemble:
    """The ``assemble`` stage end to end."""

    def _prepare(self, tmp_path, monkeypatch) -> tuple:
        """
        Description
        -----------
        A day with kinematics under ``tmp_path/data``, a manifest under ``tmp_path/run``, stubbed controls,
        and one member's result file written from a first assembly.

        Parameters
        ----------
        tmp_path (pathlib.Path)
            The test's directory.
        monkeypatch (pytest.MonkeyPatch)
            The fixture.

        Returns
        -------
        prepared (tuple)
            ``(data_root, results_directory, settings, cohort)``.
        """

        data_root = tmp_path / "data"
        _write_day_with_kinematics(data_root, np.random.default_rng(4))
        settings = _settings()
        settings["paths"]["data_root"] = str(data_root)
        _stub_controls(monkeypatch, 40)
        cohort = _day_cohort()
        settings["paths"]["catalog_path"] = _write_catalog(tmp_path, cohort)
        results = tmp_path / "run"
        results.mkdir()
        (results / MANIFEST_NAME).write_text(json.dumps({"settings_sha256": compute_settings_sha256(settings),
                                                          "settings_path": "settings.json", "created_utc": "now",
                                                          "n_units": len(cohort), "summary": {}, "units": cohort}))
        assembly = assemble_day(cohort, 20250101, str(data_root), settings, POPULATION["unit_selection"])
        with (results / f"{assembly['unit_uids'][0]}.pkl").open("wb") as handle:
            pickle.dump(_artifact_from_assembly(assembly, 0), handle)
        return data_root, results, settings, cohort

    def test_the_stage_assembles_checks_caches_and_summarizes(self, tmp_path, monkeypatch):
        """First run assembles and checks the one member with a file; the second run reuses the stored
        assembly; the summary carries both."""
        data_root, results, settings, _cohort = self._prepare(tmp_path, monkeypatch)
        output = tmp_path / "population"
        lines: list = []
        summary_path = driver.run_assemble(str(results), str(output), settings, POPULATION, str(data_root),
                                           check_units_per_day=2, message_output=lines.append)
        summary = pls.read_csv(summary_path)
        assert summary.height == 1
        first = summary.row(0, named=True)
        assert first["status"] == "assembled"
        assert first["n_members"] == 2
        assert first["n_dropped_block"] == 1
        assert first["n_dropped_missing_sessions"] == 1
        assert first["n_lags"] == 40
        assert first["checked_units"] == 1
        assert first["checks_passed"] == 1
        assert first["n_kept"] == first["n_events"] - 2
        assert (output / "assembly" / "20250101.pkl").exists()
        with (output / "assembly" / "20250101.pkl").open("rb") as handle:
            stored = pickle.load(handle)
        assert stored["provenance"]["settings_sha256"] == compute_settings_sha256(settings)
        assert stored["provenance"]["population_settings_sha256"] == compute_settings_sha256(POPULATION)
        assert stored["provenance"]["brain_areas"]["n_rekeyed"] == 0
        assert stored["provenance"]["brain_areas"]["catalog_path"] == settings["paths"]["catalog_path"]

        again: list = []
        driver.run_assemble(str(results), str(output), settings, POPULATION, str(data_root),
                            check_units_per_day=0, message_output=again.append)
        second = pls.read_csv(summary_path).row(0, named=True)
        assert second["status"] == "cached"
        assert second["checked_units"] == 0
        selection = POPULATION["unit_selection"]
        assert driver.load_day_assembly(str(output), "20250101", settings, "assembly", selection) is not None
        other = copy.deepcopy(settings)
        other["vocal_decoding"]["tuning_surface"]["grid_n"] = GRID_N + 1
        assert driver.load_day_assembly(str(output), "20250101", other, "assembly", selection) is None

    def test_an_assembly_built_under_another_unit_selection_is_stale_and_rebuilt(self, tmp_path, monkeypatch):
        """A stored assembly is reused only under the unit selection it was built with: under another one it
        is not loaded (so probe and decode refuse it), the assemble stage builds it again with the new
        members and counts what the selection set aside, and an assembly stored without a selection is
        stale too."""
        data_root, results, settings, _cohort = self._prepare(tmp_path, monkeypatch)
        output = tmp_path / "population"
        driver.run_assemble(str(results), str(output), settings, POPULATION, str(data_root),
                            check_units_per_day=0, message_output=lambda _line: None)
        with (output / "assembly" / "20250101.pkl").open("rb") as handle:
            assert pickle.load(handle)["unit_selection"] == POPULATION["unit_selection"]

        elsewhere = copy.deepcopy(POPULATION)
        elsewhere["unit_selection"]["brain_areas"] = ["VTA"]
        assert driver.load_day_assembly(str(output), "20250101", settings, "assembly",
                                        elsewhere["unit_selection"]) is None
        with pytest.raises(FileNotFoundError, match="this unit selection"):
            driver.run_decode(str(output), settings, elsewhere, "unused.csv", "20250101", str(data_root))

        summary_path = driver.run_assemble(str(results), str(output), settings, elsewhere, str(data_root),
                                           check_units_per_day=0, message_output=lambda _line: None)
        rebuilt = pls.read_csv(summary_path).row(0, named=True)
        assert rebuilt["status"] == "assembled"
        assert rebuilt["n_members"] == 0
        assert rebuilt["n_dropped_brain_area"] == 4
        assert rebuilt["n_dropped_block"] == 0
        assert rebuilt["n_dropped_missing_sessions"] == 0

        with (output / "assembly" / "20250101.pkl").open("rb") as handle:
            stored = pickle.load(handle)
        del stored["unit_selection"]
        with (output / "assembly" / "20250101.pkl").open("wb") as handle:
            pickle.dump(stored, handle)
        assert driver.load_day_assembly(str(output), "20250101", settings, "assembly",
                                        elsewhere["unit_selection"]) is None

    def test_a_catalog_moving_a_member_rebuilds_the_assembly_and_the_table_join_refuses_the_old_one(
            self, tmp_path, monkeypatch):
        """The members follow the catalog current at the stage, not the manifest's label: a catalog that
        places one member outside the selected areas makes the stored assembly stale (it is built again
        without that member and the re-key is recorded), the same catalog again reuses it, and the member
        join of the probe and decode stages refuses an assembly whose members' areas are not the table's."""
        data_root, results, settings, cohort = self._prepare(tmp_path, monkeypatch)
        output = tmp_path / "population"
        driver.run_assemble(str(results), str(output), settings, POPULATION, str(data_root),
                            check_units_per_day=0, message_output=lambda _line: None)
        moved_uid = f"male_20250101_{UNIT_B}"
        (tmp_path / "moved").mkdir()
        moved = _write_catalog(tmp_path / "moved", cohort, moved={moved_uid: "MRN"})
        lines: list = []
        summary_path = driver.run_assemble(str(results), str(output), settings, POPULATION, str(data_root),
                                           check_units_per_day=0, catalog_path=moved, message_output=lines.append)
        rebuilt = pls.read_csv(summary_path).row(0, named=True)
        assert rebuilt["status"] == "assembled"
        assert rebuilt["n_members"] == 1
        assert rebuilt["n_dropped_brain_area"] == 1
        assert any("differ from the catalog's, assembled again" in line for line in lines)
        assert any(f"1 of {len(cohort)} units differ from the manifest's label (PAG -> MRN 1)" in line for line in lines)
        with (output / "assembly" / "20250101.pkl").open("rb") as handle:
            stored = pickle.load(handle)
        assert stored["unit_uids"] == [f"male_20250101_{UNIT_A}"]
        assert stored["dropped"][moved_uid] == "brain_area"
        assert stored["provenance"]["brain_areas"]["changes"] == [{"from": "PAG", "to": "MRN", "n": 1}]

        again: list = []
        driver.run_assemble(str(results), str(output), settings, POPULATION, str(data_root),
                            check_units_per_day=0, catalog_path=moved, message_output=again.append)
        assert pls.read_csv(summary_path).row(0, named=True)["status"] == "cached"

        # the stored assembly says PAG for its member; a table that says MRN came from a newer catalog
        table = pls.DataFrame({"unit_uid": stored["unit_uids"], "brain_area": ["MRN"], "category": ["None"],
                               "transformation_branches": [""], "subclasses": [""]})
        with pytest.raises(ValueError, match=r"another brain area in the consolidation table.*assemble stage again"):
            population_members(table, stored, POPULATION)

    def test_a_disagreeing_unit_fails_the_stage_after_the_summary_is_written(self, tmp_path, monkeypatch):
        """The check is the acceptance test of the assembly: a stored file that disagrees stops the stage."""
        data_root, results, settings, _cohort = self._prepare(tmp_path, monkeypatch)
        unit_path = results / f"male_20250101_{UNIT_A}.pkl"
        with unit_path.open("rb") as handle:
            artifact = pickle.load(handle)
        artifact["vocal_occurrence"]["usv_events"]["counts"][3] += 2.0
        with unit_path.open("wb") as handle:
            pickle.dump(artifact, handle)
        output = tmp_path / "population"
        with pytest.raises(RuntimeError, match=r"disagree with their result files.*counts"):
            driver.run_assemble(str(results), str(output), settings, POPULATION, str(data_root),
                                check_units_per_day=1, message_output=lambda _line: None)
        assert (output / "assembly_summary.csv").exists()

    def test_the_command_line_runs_the_assemble_stage(self, tmp_path, monkeypatch):
        """The stage and its check count come from the arguments."""
        data_root, results, settings, _cohort = self._prepare(tmp_path, monkeypatch)
        settings_path = tmp_path / "settings.json"
        settings_path.write_text(json.dumps(settings))
        output = tmp_path / "population"
        monkeypatch.setattr(sys, "argv", ["prog", "assemble", "--results-directory", str(results),
                                          "--output-directory", str(output), "--settings-path", str(settings_path),
                                          "--data-root", str(data_root), "--check-units-per-day", "0",
                                          "--catalog-path", settings["paths"]["catalog_path"]])
        assert driver.main() == 0
        assert pls.read_csv(output / "assembly_summary.csv").row(0, named=True)["checked_units"] == 0
        monkeypatch.setattr(sys, "argv", ["prog", "assemble", "--output-directory", str(output),
                                          "--settings-path", str(settings_path)])
        with pytest.raises(SystemExit):
            driver.main()

    def test_an_excluded_day_is_announced_and_a_day_of_one_vocal_session_is_skipped(self, tmp_path, monkeypatch):
        """A day left out is reported with its unit count and gets no row; a day with a single vocal
        session cannot be folded by session, so it is skipped with a row that says so and no assembly."""
        data_root, results, settings, cohort = self._prepare(tmp_path, monkeypatch)
        extra = [_record("male_20250102_imec0_cl0009_ch009_good", 20250102, "male", ["20250102_100000"]),
                 _record("male_20250103_imec0_cl0009_ch009_good", 20250103, "male", list(DAY_SESSIONS))]
        manifest = json.loads((results / MANIFEST_NAME).read_text())
        manifest["units"] = [*cohort, *extra]
        (results / MANIFEST_NAME).write_text(json.dumps(manifest))
        # the added units must be in the catalog the stage re-keys the areas from (same path, so the
        # settings hash the manifest was planned under is unchanged)
        _write_catalog(tmp_path, manifest["units"])
        output = tmp_path / "population"
        lines: list = []
        summary_path = driver.run_assemble(str(results), str(output), settings, POPULATION, str(data_root),
                                           excluded_recording_days=["20250103"], check_units_per_day=0,
                                           message_output=lines.append)
        summary = pls.read_csv(summary_path)
        assert summary["rec_date"].to_list() == [20250101, 20250102]
        assert summary["status"].to_list() == ["assembled", "skipped"]
        assert summary.row(1, named=True)["n_sessions"] == 1
        assert summary.row(1, named=True)["n_members"] is None
        assert "recording day 20250103 left out: 1 units" in lines
        assert any(line.startswith("20250102: 1 vocal session(s), skipped") for line in lines)
        assert not (output / "assembly" / "20250102.pkl").exists()
        assert not (output / "assembly" / "20250103.pkl").exists()


def _synthetic_assembly(rng: np.random.Generator, n_sessions: int = 3, n_per_session: int = 150, n_tuned: int = 6,
                        n_null: int = 6) -> dict:
    """
    Description
    -----------
    A day assembly built in memory: USVs uniform on the torus, labeled by quadrant; a control that predicts
    the true position with wrapped noise; ``n_tuned`` members whose counts peak at a position of their own,
    and ``n_null`` members whose counts ignore position.

    Parameters
    ----------
    rng (numpy.random.Generator)
        Draws everything.
    n_sessions (int)
        Sessions of the day.
    n_per_session (int)
        USVs per session.
    n_tuned (int)
        Members tuned to torus position.
    n_null (int)
        Members not tuned to it.

    Returns
    -------
    assembly (dict)
        Shaped like ``assemble_day`` output; tuned members come first in ``unit_uids``.
    """

    n_events = n_sessions * n_per_session
    positions = rng.random((n_events, 2))
    categories = 1.0 + 2.0 * (positions[:, 0] >= 0.5) + (positions[:, 1] >= 0.5)
    session_index = np.repeat(np.arange(n_sessions), n_per_session)
    starts = np.concatenate([5.0 + 0.5 * np.arange(n_per_session) for _ in range(n_sessions)])
    centers = rng.random((n_tuned, 2))
    difference = np.abs(positions[:, None, :] - centers[None, :, :])
    distance = np.sqrt((np.minimum(difference, 1.0 - difference) ** 2).sum(axis=2))
    tuned_rates = 0.5 + 6.0 * np.exp(-distance ** 2 / (2.0 * 0.12 ** 2))
    counts = np.vstack([rng.poisson(tuned_rates.T), rng.poisson(2.0, size=(n_null, n_events))]).astype(np.float64)
    predicted = np.mod(positions + 0.15 * rng.standard_normal((n_events, 2)), 1.0)
    unit_uids = [f"male_20250101_imec0_cl{index:04d}_ch001_good" for index in range(n_tuned + n_null)]
    session_ids = [f"20250101_{100000 + 10000 * s}" for s in range(n_sessions)]
    per_session = {session_id: {"slot": slot, "duration_seconds": SYNTHETIC_DURATION, "frame_rate": 150.0,
                                "n_focal_vocalizations": n_per_session, "n_events": n_per_session,
                                "n_dropped_unclean": 0, "n_dropped_missing_position": 0}
                   for slot, session_id in enumerate(session_ids)}
    return {"day": {"rec_date": "20250101", "mouse_id": "male", "vocal_sessions": session_ids,
                    "n_units": n_tuned + n_null, "n_block_units": 0},
            "events": {"positions": positions, "category_labels": categories, "region_labels": categories,
                       "vocalization_start": starts, "vocalization_stop": starts + 0.08, "session_index": session_index,
                       "session_ids": session_ids, "per_session": per_session},
            "unit_uids": unit_uids,
            "units": [{"unit_uid": uid, "unit_id": uid.split("_", 2)[2], "brain_area": "PAG", "cluster_group": "good", "somatic": True}
                      for uid in unit_uids],
            "unit_selection": dict(POPULATION["unit_selection"]),
            "dropped": {}, "counts": counts, "spikes_per_session": np.full((n_tuned + n_null, n_sessions), 300),
            "window": {"pre_offset_seconds": 0.05, "width_seconds": 0.1},
            "control": {"n_lags": 40, "kept": np.arange(n_events), "per_session": {},
                        "manifold": {"predicted_positions": predicted, "features": ["head-head"], "settings_sha256": "c"},
                        "multinomial": {"log_evidence": np.full((n_events, 4), np.log(0.25)), "classes": [1.0, 2.0, 3.0, 4.0],
                                        "features": ["head-head"], "settings_sha256": "c"}}}


def _synthetic_spike_times(assembly: dict, rng: np.random.Generator, background_rate: float = 20.0) -> list:
    """
    Description
    -----------
    Spike trains whose window counts reproduce the synthetic assembly's counts exactly: each window holds
    its count of spikes, and background spikes at ``background_rate`` fill the rest of the session outside
    every window. The default background matches the untuned members' in-window rate (two spikes per
    100 ms window), so a shifted window of an untuned member sees the same count distribution as the
    recorded one.

    Parameters
    ----------
    assembly (dict)
        Output of ``_synthetic_assembly``.
    rng (numpy.random.Generator)
        Draws the spike times.
    background_rate (float)
        Background spikes per second outside the windows.

    Returns
    -------
    spike_times (list)
        ``spike_times[row][slot]``, sorted arrays, as ``day_spike_times`` returns them.
    """

    events, window = assembly["events"], assembly["window"]
    starts = np.asarray(events["vocalization_start"], dtype=np.float64)
    session_index = np.asarray(events["session_index"])
    pre, width = window["pre_offset_seconds"], window["width_seconds"]
    spike_times = []
    for row in range(len(assembly["unit_uids"])):
        per_session = []
        for slot, session_id in enumerate(events["session_ids"]):
            duration = events["per_session"][session_id]["duration_seconds"]
            usvs = np.flatnonzero(session_index == slot)
            left = starts[usvs] - pre
            inside = np.concatenate([left[i] + width * rng.random(int(assembly["counts"][row, usvs[i]]))
                                     for i in range(usvs.size)] + [np.empty(0)])
            background = rng.uniform(0.0, duration, size=rng.poisson(background_rate * duration))
            nearest = np.clip(np.searchsorted(left, background, side="right") - 1, 0, None)
            in_window = (background >= left[nearest]) & (background < left[nearest] + width)
            per_session.append(np.sort(np.concatenate([inside, background[~in_window]])))
        spike_times.append(per_session)
    return spike_times


def _synthetic_table(assembly: dict, n_tuned: int = 6) -> pls.DataFrame:
    """
    Description
    -----------
    A consolidation table for the synthetic assembly: the tuned members are Transformer OR (four on the
    content branch, two onset-only), the untuned ones None, plus one Buffer USV row with a content subclass.

    Parameters
    ----------
    assembly (dict)
        Output of ``_synthetic_assembly``.
    n_tuned (int)
        Tuned members, listed first.

    Returns
    -------
    table (pls.DataFrame)
        ``unit_uid``, ``brain_area`` (the assembly's), ``category``, ``transformation_branches``, ``subclasses``.
    """

    uids = assembly["unit_uids"]
    areas = {unit["unit_uid"]: unit["brain_area"] for unit in assembly["units"]}
    rows = []
    for index, uid in enumerate(uids):
        if index < n_tuned:
            rows.append({"unit_uid": uid, "brain_area": areas[uid], "category": "Transformer OR",
                         "transformation_branches": "content" if index < 4 else "onset", "subclasses": "content"})
        elif index == len(uids) - 1:
            rows.append({"unit_uid": uid, "brain_area": areas[uid], "category": "Buffer USV",
                         "transformation_branches": "", "subclasses": "onset+content_beyond_behavior"})
        else:
            rows.append({"unit_uid": uid, "brain_area": areas[uid], "category": "None",
                         "transformation_branches": "", "subclasses": ""})
    rows.append({"unit_uid": "male_20250101_imec0_cl0999_ch001_good", "brain_area": "PAG", "category": "Buffer POSE",
                 "transformation_branches": "", "subclasses": ""})
    return pls.DataFrame(rows)


class TestPopulationMembers:
    """The populations read off the consolidation table."""

    def test_whole_categories_and_content_branches(self):
        """Each listed category appears, empty or not; the content subsets follow the configured column."""
        assembly = _synthetic_assembly(np.random.default_rng(0))
        members = population_members(_synthetic_table(assembly), assembly, POPULATION)
        assert set(members) == {"Transformer AND", "Transformer AND (content)", "Transformer OR", "Transformer OR (content)",
                                "Buffer USV", "Buffer USV (content)", "Buffer POSE", "None"}
        assert members["Transformer OR"].tolist() == [0, 1, 2, 3, 4, 5]
        assert members["Transformer OR (content)"].tolist() == [0, 1, 2, 3]
        assert members["None"].tolist() == [6, 7, 8, 9, 10]
        assert members["Buffer USV"].tolist() == [11]
        assert members["Buffer USV (content)"].tolist() == [11]
        assert members["Transformer AND"].size == 0
        assert members["Buffer POSE"].size == 0

    def test_a_member_without_a_row_or_a_category_is_refused(self):
        """Every member is a corrected unit of the run, so a gap is a bookkeeping error."""
        assembly = _synthetic_assembly(np.random.default_rng(0))
        table = _synthetic_table(assembly)
        with pytest.raises(ValueError, match="no row in the consolidation table"):
            population_members(table.filter(pls.col("unit_uid") != assembly["unit_uids"][0]), assembly, POPULATION)
        blank = table.with_columns(pls.when(pls.col("unit_uid") == assembly["unit_uids"][0]).then(None)
                                   .otherwise(pls.col("category")).alias("category"))
        with pytest.raises(ValueError, match="carry no category"):
            population_members(blank, assembly, POPULATION)

    def test_a_member_whose_area_in_the_table_is_not_the_assembly_is_refused(self):
        """Both areas come from the catalog; a difference means the assembly predates a catalog correction."""
        assembly = _synthetic_assembly(np.random.default_rng(0))
        table = _synthetic_table(assembly)
        moved = table.with_columns(pls.when(pls.col("unit_uid") == assembly["unit_uids"][2]).then(pls.lit("MRN"))
                                   .otherwise(pls.col("brain_area")).alias("brain_area"))
        with pytest.raises(ValueError, match=r"another brain area.*cl0002_ch001_good \(PAG -> MRN\).*assemble stage again"):
            population_members(moved, assembly, POPULATION)

    def test_a_misspelled_category_is_refused(self):
        """A listed category the consolidation never assigns, or a content-branch category that is not
        listed, would give a population empty on every day, so both are refused."""
        assembly = _synthetic_assembly(np.random.default_rng(0))
        table = _synthetic_table(assembly)
        misspelled = copy.deepcopy(POPULATION)
        misspelled["populations"]["categories"][0] = "Transformer and"
        with pytest.raises(ValueError, match="not consolidation categories"):
            population_members(table, assembly, misspelled)
        unlisted = copy.deepcopy(POPULATION)
        unlisted["populations"]["categories"].remove("Buffer USV")
        with pytest.raises(ValueError, match="content_branch_categories"):
            population_members(table, assembly, unlisted)


class TestPopulationDesign:
    """The population's nested design."""

    def test_columns_are_the_embedded_control_and_one_zscored_count_per_member(self):
        """Four control columns, one column per member standardized within each session, kept rows only."""
        assembly = _synthetic_assembly(np.random.default_rng(1))
        design = population_design(assembly, np.array([0, 1, 7]), 0.05)
        n = assembly["events"]["positions"].shape[0]
        assert design["behavior"].shape == (n, 4)
        assert design["neural"].shape == (n, 3)
        assert design["feature_names"] == ["control.cos1", "control.sin1", "control.cos2", "control.sin2"]
        np.testing.assert_allclose(design["behavior"][:, 0] ** 2 + design["behavior"][:, 1] ** 2, 1.0)
        for session in np.unique(design["session_index"]):
            rows = design["session_index"] == session
            np.testing.assert_allclose(design["neural"][rows].mean(axis=0), 0.0, atol=1e-12)
            np.testing.assert_allclose(design["neural"][rows].std(axis=0), 1.0, atol=1e-12)
        np.testing.assert_array_equal(design["positions"], assembly["events"]["positions"])
        np.testing.assert_array_equal(design["region_labels"], assembly["events"]["category_labels"])
        assert design["unit_rows"].tolist() == [0, 1, 7]
        assert design["log_evidence"].shape == (n, 4)
        assert design["classes"] == [1.0, 2.0, 3.0, 4.0]
        np.testing.assert_array_equal(design["class_codes"], assembly["events"]["category_labels"].astype(int) - 1)
        assert design["session_ids"] == assembly["events"]["session_ids"]
        empty = population_design(assembly, np.array([], dtype=np.int64), 0.05)
        assert empty["neural"].shape == (n, 0)
        # a member silent in a session gets a constant column there, through the floor
        assembly["counts"][7, assembly["events"]["session_index"] == 0] = 0.0
        floored = population_design(assembly, np.array([7]), 0.05)
        assert np.all(floored["neural"][design["session_index"] == 0] == 0.0)


class TestPopulationScores:
    """The decoder at a fixed ridge and with the ridge tuned."""

    def test_tuned_units_add_over_the_control_and_untuned_units_do_not(self):
        """Position-tuned members raise the pooled macro score above the control's; untuned members do not
        come near it; the control itself beats no behavior."""
        assembly = _synthetic_assembly(np.random.default_rng(2))
        nested = nested_settings(_settings())
        tuned_design = population_design(assembly, np.arange(6), nested["sigma_floor"])
        null_design = population_design(assembly, np.arange(6, 12), nested["sigma_floor"])
        tuned = population_scores(tuned_design, nested, 1.0)
        null = population_scores(null_design, nested, 1.0)
        assert tuned["added"] > 0.05
        assert null["added"] < tuned["added"] / 4.0
        assert abs(null["added"]) < 0.05
        assert tuned["behavior_over_no_behavior"] > 0.0
        assert tuned["n_units"] == 6
        assert tuned["l2_reg"] == 1.0
        assert len(tuned["per_fold"]) == 3
        assert tuned["min_leave_one_fold_out"] > 0.0
        assert tuned["reduced"] == pytest.approx(null["reduced"])
        assert tuned["predicted"].shape == (450, 2)
        assert len(tuned["coefficients"]) == 3
        assert tuned["coefficients"][0]["coefficients"].shape == (10, 4)
        assert tuned["coefficients"][0]["intercept"].shape == (4,)
        assert [fold["held_out_session"] for fold in tuned["per_fold"]] == assembly["events"]["session_ids"]
        assert tuned["kappa"] > null["kappa"]
        # the ridge acts on the member columns only, so the behavior baseline is one per day
        heavy = population_scores(tuned_design, nested, 100.0)
        assert heavy["reduced"] == pytest.approx(tuned["reduced"])
        assert heavy["behavior_over_no_behavior"] == pytest.approx(tuned["behavior_over_no_behavior"])
        assert heavy["added"] < tuned["added"]
        with pytest.raises(ValueError, match="ridges must be positive"):
            population_scores(tuned_design, nested, 0.0)

    def test_the_ridge_is_tuned_per_fold_on_the_inner_rotation(self):
        """Every fold picks a grid value from an inner curve over its training sessions; the tuned score of
        the tuned population stays positive; a two-session day tunes on the single training session's blocks."""
        assembly = _synthetic_assembly(np.random.default_rng(3))
        nested = nested_settings(_settings())
        grid = [0.01, 1.0, 100.0]
        design = population_design(assembly, np.arange(6), nested["sigma_floor"])
        tuned = tuned_population_scores(design, nested, grid, 5)
        assert tuned["added"] > 0.05
        assert len(tuned["per_fold"]) == 3
        for fold in tuned["per_fold"]:
            assert fold["l2_reg"] in grid
            assert fold["tuned"]
            assert set(fold["inner_curve"]) == set(grid)
            assert all(np.isfinite(value) for value in fold["inner_curve"].values())
            assert fold["l2_reg"] == max(l2 for l2, value in fold["inner_curve"].items()
                                         if value == max(fold["inner_curve"].values()))
        assert tuned["ridges"] == [fold["l2_reg"] for fold in tuned["per_fold"]]
        assert tuned["n_units"] == 6
        two = _synthetic_assembly(np.random.default_rng(4), n_sessions=2)
        two_design = population_design(two, np.arange(6), nested["sigma_floor"])
        two_tuned = tuned_population_scores(two_design, nested, grid, 5)
        assert len(two_tuned["per_fold"]) == 2
        assert all(fold["tuned"] for fold in two_tuned["per_fold"])
        with pytest.raises(ValueError, match="ridge grid is empty"):
            tuned_population_scores(design, nested, [], 5)

    def test_a_day_of_one_session_cannot_be_folded_by_session(self):
        """Leave-one-session-out needs a second session, so each decoder refuses a one-session design."""
        one = _synthetic_assembly(np.random.default_rng(5), n_sessions=1)
        nested = nested_settings(_settings())
        design = population_design(one, np.arange(6), nested["sigma_floor"])
        with pytest.raises(ValueError, match="at least two sessions"):
            tuned_population_scores(design, nested, [0.01, 1.0], 5)
        with pytest.raises(ValueError, match="at least two sessions"):
            full_predictions(design, design["neural"], nested, 1.0)
        with pytest.raises(ValueError, match="at least two sessions"):
            category_predictions(design, design["neural"], nested, POPULATION["decoder"], 1.0)


class TestMultinomial:
    """The ridge multinomial fit behind the categorical twin."""

    def test_the_gradient_matches_finite_differences_and_bad_input_is_refused(self):
        """The analytic gradient agrees with central differences; the fit checks its shapes and signs."""
        rng = np.random.default_rng(21)
        matrix = np.hstack([np.ones((40, 1)), rng.standard_normal((40, 3))])
        codes = rng.integers(0, 4, 40)
        weights = rng.uniform(0.5, 1.5, 40)
        penalties = np.array([0.01, 1.0, 1.0, 0.5])
        flat = 0.3 * rng.standard_normal(16)
        value, gradient = multinomial_objective(flat, matrix, codes, weights, penalties, 4)
        numeric = np.empty_like(flat)
        for index in range(flat.size):
            step = np.zeros_like(flat)
            step[index] = 1e-6
            numeric[index] = (multinomial_objective(flat + step, matrix, codes, weights, penalties, 4)[0]
                              - multinomial_objective(flat - step, matrix, codes, weights, penalties, 4)[0]) / 2e-6
        np.testing.assert_allclose(gradient, numeric, atol=1e-6)
        assert value > 0.0
        start = np.zeros((4, 4))
        fit = fit_multinomial(matrix, codes, weights, penalties, 4, start, 500, 1e-8)
        assert fit["converged"]
        assert np.abs(multinomial_objective(fit["coefficients"].ravel(), matrix, codes, weights, penalties, 4)[1]).max() < 1e-7
        probabilities = np.exp(multinomial_log_probabilities(matrix, fit["coefficients"]))
        np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)
        with pytest.raises(ValueError, match=r"one class in 0\.\.3"):
            fit_multinomial(matrix, codes - 1, weights, penalties, 4, start, 500, 1e-8)
        with pytest.raises(ValueError, match="one positive value per row"):
            fit_multinomial(matrix, codes, -weights, penalties, 4, start, 500, 1e-8)
        with pytest.raises(ValueError, match="one non-negative value per column"):
            fit_multinomial(matrix, codes, weights, penalties[:3], 4, start, 500, 1e-8)
        with pytest.raises(ValueError, match="the start must be"):
            fit_multinomial(matrix, codes, weights, penalties, 4, np.zeros((3, 4)), 500, 1e-8)
        with pytest.raises(ValueError, match="rows"):
            fit_multinomial(matrix[:0], codes[:0], weights[:0], penalties, 4, start, 500, 1e-8)

    def test_intercepts_alone_under_balanced_weights_give_equal_classes_and_a_planted_column_is_read(self):
        """With inverse-frequency weights the intercept-only fit predicts every class alike; a column that
        separates one class gets a coefficient favoring that class; the class codes follow the control's
        class order and leave unknown labels at -1."""
        rng = np.random.default_rng(22)
        codes = np.repeat(np.arange(4), [10, 20, 30, 40])
        weights = inverse_region_frequency_weights(codes.astype(np.float64) + 1.0)
        matrix = np.ones((100, 1))
        fit = fit_multinomial(matrix, codes, weights, np.array([0.01]), 4, np.zeros((1, 4)), 500, 1e-8)
        probabilities = np.exp(multinomial_log_probabilities(matrix, fit["coefficients"]))
        np.testing.assert_allclose(probabilities, 0.25, atol=1e-4)
        column = (codes == 2).astype(np.float64) + 0.1 * rng.standard_normal(100)
        planted = fit_multinomial(np.hstack([matrix, column[:, None]]), codes, weights, np.array([0.01, 0.1]), 4,
                                  np.zeros((2, 4)), 500, 1e-8)
        assert planted["coefficients"][1].argmax() == 2
        assert class_codes(np.array([3.0, 1.0, np.nan, 7.0, 2.0]), [1.0, 2.0, 3.0, 4.0]).tolist() == [2, 0, -1, -1, 1]

    def test_the_class_balanced_scores_read_the_true_class_and_skip_what_is_unlabeled(self):
        """Macro log-score averages classes with equal weight above the minimum, the event-weighted one does
        not; balanced accuracy and the confusion counts follow the most probable class; -1 rows are skipped."""
        log_probabilities = np.log(np.array([[0.7, 0.1, 0.1, 0.1], [0.1, 0.7, 0.1, 0.1], [0.1, 0.1, 0.7, 0.1],
                                             [0.1, 0.1, 0.7, 0.1], [0.25, 0.25, 0.25, 0.25], [0.7, 0.1, 0.1, 0.1]]))
        codes = np.array([0, 1, 2, 3, 3, -1])
        expected = np.mean([np.log(0.7), np.log(0.7), np.log(0.7), np.mean([np.log(0.1), np.log(0.25)])])
        assert macro_log_score(log_probabilities, codes, 1) == pytest.approx(expected)
        assert macro_log_score(log_probabilities, codes, 2) == pytest.approx(np.mean([np.log(0.1), np.log(0.25)]))
        assert np.isnan(macro_log_score(log_probabilities, codes, 3))
        assert event_log_score(log_probabilities, codes) == pytest.approx(
            np.mean([np.log(0.7)] * 3 + [np.log(0.1), np.log(0.25)]))
        assert balanced_accuracy(log_probabilities, codes) == pytest.approx(0.75)
        counts = confusion_counts(log_probabilities, codes, 4)
        assert counts.sum() == 5
        assert counts[2, 2] == 1
        assert counts[3, 2] == 1
        assert counts[3, 0] == 1
        assert np.isnan(balanced_accuracy(log_probabilities, np.full(6, -1)))


class TestCategoryScores:
    """The categorical twin on the synthetic day."""

    def test_tuned_units_decode_the_category_and_untuned_units_do_not(self):
        """Members tuned to torus position raise the class-balanced log-score of the quadrant above the
        control's, with a balanced accuracy above chance; untuned members add nothing of the kind; the
        reduced fit is one per day; a heavier ridge lowers the added score; the per-fold records carry the
        session and the fit's convergence."""
        assembly = _synthetic_assembly(np.random.default_rng(23))
        settings = _settings()
        nested = nested_settings(settings)
        decoder = POPULATION["decoder"]
        tuned_design = population_design(assembly, np.arange(6), nested["sigma_floor"])
        null_design = population_design(assembly, np.arange(6, 12), nested["sigma_floor"])
        baselines = day_baselines(tuned_design, nested, decoder)
        tuned = category_scores(tuned_design, nested, decoder, 1.0, baselines["multinomial"]["reduced"],
                                baselines["multinomial"]["no_behavior"])
        null = category_scores(null_design, nested, decoder, 1.0, baselines["multinomial"]["reduced"],
                               baselines["multinomial"]["no_behavior"])
        assert tuned["added"] > 0.1
        assert tuned["balanced_accuracy"]["full"] > 0.4
        assert abs(null["added"]) < 0.05
        assert abs(null["balanced_accuracy"]["full"] - 0.25) < 0.1
        assert tuned["reduced"] == pytest.approx(null["reduced"])
        # the synthetic control's evidence is flat, so it adds nothing over the intercepts
        assert abs(tuned["behavior_over_no_behavior"]) < 0.02
        # intercepts alone under weights balanced over the whole day: near, not exactly, equal classes per fold
        assert tuned["no_behavior"] == pytest.approx(-np.log(4.0), abs=0.02)
        assert tuned["confusion"]["full"].sum() == 450
        assert np.trace(tuned["confusion"]["full"]) > np.trace(null["confusion"]["full"])
        assert tuned["n_events"] == 450
        assert tuned["classes_scored"] == [0, 1, 2, 3]
        assert tuned["log_probabilities"].shape == (450, 4)
        assert len(tuned["per_fold"]) == 3
        assert [fold["held_out_session"] for fold in tuned["per_fold"]] == assembly["events"]["session_ids"]
        assert all(fold["converged"] for fold in tuned["per_fold"])
        assert tuned["min_leave_one_fold_out"] > 0.0
        heavy = category_scores(tuned_design, nested, decoder, 1000.0, baselines["multinomial"]["reduced"],
                                baselines["multinomial"]["no_behavior"])
        assert heavy["added"] < tuned["added"]
        assert heavy["reduced"] == pytest.approx(tuned["reduced"])
        assert added_category_over_reduced(tuned_design, tuned_design["neural"], nested, decoder, 1.0,
                                           baselines["multinomial"]["reduced"]) == pytest.approx(tuned["added"])
        with pytest.raises(ValueError, match="ridges must be positive"):
            category_scores(tuned_design, nested, decoder, 0.0)

    def test_an_informative_control_raises_the_reduced_model_and_unlabeled_usvs_are_left_out(self):
        """Log evidence that points at the true class makes the control beat the intercepts; USVs without a
        class neither train nor score the categorical model while the torus side keeps them."""
        rng = np.random.default_rng(24)
        assembly = _synthetic_assembly(rng)
        codes = (assembly["events"]["category_labels"] - 1).astype(int)
        evidence = 1.5 * np.eye(4)[codes] + 0.5 * rng.standard_normal((450, 4))
        assembly["control"]["multinomial"]["log_evidence"] = evidence - np.log(np.exp(evidence).sum(axis=1))[:, None]
        assembly["events"]["category_labels"] = assembly["events"]["category_labels"].copy()
        assembly["events"]["category_labels"][:20] = np.nan
        settings = _settings()
        nested = nested_settings(settings)
        decoder = POPULATION["decoder"]
        design = population_design(assembly, np.arange(6), nested["sigma_floor"])
        assert (design["class_codes"] == -1).sum() == 20
        baselines = day_baselines(design, nested, decoder)
        assert baselines["multinomial"]["behavior_over_no_behavior"] > 0.2
        assert baselines["multinomial"]["reduced"]["balanced_accuracy"] > 0.5
        assert np.isnan(baselines["multinomial"]["reduced"]["log_probabilities"][:20]).all()
        scores = category_scores(design, nested, decoder, 1.0, baselines["multinomial"]["reduced"],
                                 baselines["multinomial"]["no_behavior"])
        assert scores["n_events"] == 430
        assert scores["confusion"]["full"].sum() == 430
        assert scores["added"] > 0.0
        torus = population_scores(design, nested, 1.0, baselines["manifold"]["reduced_predicted"])
        assert torus["predicted"].shape == (450, 2)
        assert np.isfinite(torus["predicted"]).all()
        assert np.isfinite(baselines["manifold"]["reduced_kappa"])
        assert baselines["manifold"]["reduced_kappa"] > 0.0


class TestSaveRoster:
    """What a day's file keeps for the figures."""

    def test_the_event_table_and_the_member_table_mirror_the_assembly(self):
        """Every kept USV with its session, position, category code and both controls' outputs; every member
        with its category, rate per session, floored sessions and what it decodes alone on both targets."""
        assembly = _synthetic_assembly(np.random.default_rng(25))
        assembly["counts"][7, assembly["events"]["session_index"] == 1] = 0.0
        settings = _settings()
        nested = nested_settings(settings)
        decoder = POPULATION["decoder"]
        events = event_table(assembly)
        assert events["kept"].shape == (450,)
        assert events["session_id"].tolist()[:2] == [assembly["events"]["session_ids"][0]] * 2
        assert events["classes"] == [1.0, 2.0, 3.0, 4.0]
        np.testing.assert_array_equal(events["class_codes"], assembly["events"]["category_labels"].astype(int) - 1)
        assert events["control_predicted_positions"].shape == (450, 2)
        assert events["control_log_evidence"].shape == (450, 4)
        assert events["window"] == assembly["window"]
        assert events["n_lags"] == 40
        members = population_members(_synthetic_table(assembly), assembly, POPULATION)
        baselines = day_baselines(population_design(assembly, np.arange(12), nested["sigma_floor"]), nested, decoder)
        records = member_table(assembly, members, nested, decoder, baselines)
        assert [record["unit_uid"] for record in records] == assembly["unit_uids"]
        assert [record["category"] for record in records] == ["Transformer OR"] * 6 + ["None"] * 5 + ["Buffer USV"]
        assert [record["content_branch"] for record in records] == [True] * 4 + [False] * 7 + [True]
        assert records[7]["floored_sessions"] == [assembly["events"]["session_ids"][1]]
        assert records[0]["floored_sessions"] == []
        assert len(records[0]["mean_count_per_session"]) == 3
        assert records[0]["spikes_per_usv"] == pytest.approx(assembly["counts"][0].mean())
        assert records[0]["spikes_per_session"] == [300, 300, 300]
        alone = records[0]["alone"]
        assert set(alone) == {"manifold", "multinomial"}
        assert alone["manifold"]["l2_reg"] > alone["manifold"]["nested_l2_reg"] - 0.05
        assert np.isfinite(alone["multinomial"]["l2_reg"])
        tuned_alone = np.mean([record["alone"]["manifold"]["l2_reg"] for record in records[:6]])
        null_alone = np.mean([record["alone"]["manifold"]["l2_reg"] for record in records[6:]])
        assert tuned_alone > null_alone


class TestRidgeProbe:
    """The one-day probe and its rows."""

    def test_the_probe_covers_every_population_at_every_ridge_and_tuned(self):
        """Empty populations are recorded, not decoded; the rows carry one line per policy."""
        assembly = _synthetic_assembly(np.random.default_rng(5))
        members = population_members(_synthetic_table(assembly), assembly, POPULATION)
        probe = ridge_probe(assembly, members, _settings(), POPULATION)
        assert probe["Transformer AND"] == {"n_units": 0}
        entry = probe["Transformer OR (content)"]
        assert entry["n_units"] == 4
        baselines = {name: value["tuned"]["behavior_over_no_behavior"] for name, value in probe.items()
                     if value["n_units"]}
        assert max(baselines.values()) == pytest.approx(min(baselines.values()))
        assert set(entry["fixed"]) == {0.01, 1.0, 100.0}
        assert set(entry["multinomial"]) == {0.01, 1.0, 100.0}
        assert entry["l2_reg"] == 1.0
        assert entry["tuned"]["n_units"] == 4
        assert entry["multinomial"][1.0]["n_units"] == 4
        assert entry["multinomial"][1.0]["added"] > entry["multinomial"][100.0]["added"]
        rows = probe_rows("20250101", probe)
        frame = pls.DataFrame(rows)
        assert frame.filter(pls.col("population") == "Transformer AND")["policy"].to_list() == ["none", "none"]
        or_rows = frame.filter((pls.col("population") == "Transformer OR") & (pls.col("target") == "manifold"))
        assert or_rows["policy"].to_list() == ["0.01", "1", "100", "tuned"]
        assert or_rows["shipped"].to_list() == [False, True, False, False]
        assert or_rows.filter(pls.col("policy") == "tuned")["ridges"].to_list()[0].count("|") == 2
        category_rows = frame.filter((pls.col("population") == "Transformer OR") & (pls.col("target") == "multinomial"))
        assert category_rows["policy"].to_list() == ["0.01", "1", "100"]
        assert category_rows["shipped"].to_list() == [False, True, False]
        assert np.isfinite(category_rows["balanced_accuracy"].to_numpy()).all()
        assert np.isnan(or_rows["balanced_accuracy"].to_numpy()).all()
        assert set(frame.columns) >= {"rec_date", "population", "n_units", "target", "policy", "shipped", "added",
                                      "reduced", "full", "no_behavior", "min_leave_one_fold_out", "balanced_accuracy",
                                      "n_folds", "n_events"}

    def test_a_shipped_ridge_outside_the_grid_is_decoded_too(self):
        """The policy value is always among the fixed ridges, and its row alone is flagged."""
        population = copy.deepcopy(POPULATION)
        population["decoder"] = dict(POPULATION["decoder"], l2_reg=0.5, ridge_grid=[0.01, 100.0])
        assembly = _synthetic_assembly(np.random.default_rng(5))
        members = population_members(_synthetic_table(assembly), assembly, population)
        probe = ridge_probe(assembly, {"Transformer OR": members["Transformer OR"]}, _settings(), population)
        entry = probe["Transformer OR"]
        assert list(entry["fixed"]) == [0.01, 0.5, 100.0]
        assert entry["fixed"][0.5]["l2_reg"] == 0.5
        frame = pls.DataFrame(probe_rows("20250101", probe))
        assert frame.filter(pls.col("shipped"))["policy"].to_list() == ["0.5", "0.5"]
        assert frame.filter(pls.col("shipped"))["target"].to_list() == ["manifold", "multinomial"]


class TestRunProbe:
    """The ``probe`` stage on a stored assembly."""

    def _store(self, tmp_path, settings) -> tuple:
        """
        Description
        -----------
        A synthetic assembly pickled where the stage looks for it, and its consolidation table as CSV.

        Parameters
        ----------
        tmp_path (pathlib.Path)
            The test's directory.
        settings (dict)
            The neural-modeling settings the assembly records.

        Returns
        -------
        stored (tuple)
            ``(output_directory, table_path)``.
        """

        assembly = _synthetic_assembly(np.random.default_rng(6))
        assembly["provenance"] = {"settings_sha256": compute_settings_sha256(settings)}
        output = tmp_path / "population"
        (output / "assembly").mkdir(parents=True)
        with (output / "assembly" / "20250101.pkl").open("wb") as handle:
            pickle.dump(assembly, handle)
        table_path = tmp_path / "neural_cohort_table.csv"
        _synthetic_table(assembly).write_csv(table_path)
        return output, table_path

    def test_the_stage_writes_the_probe_table(self, tmp_path):
        """One table per day, every population and policy, read back as CSV."""
        settings = _settings()
        output, table_path = self._store(tmp_path, settings)
        lines: list = []
        path = driver.run_probe(str(output), settings, POPULATION, str(table_path), "20250101", message_output=lines.append)
        assert path == output / "ridge_probe_20250101.csv"
        frame = pls.read_csv(path)
        assert frame.filter(pls.col("population") == "Transformer OR (content)").height == 7
        assert frame.filter((pls.col("population") == "Transformer OR") & (pls.col("policy") == "tuned"))["added"][0] > 0.05
        assert any(line.startswith("  Transformer OR (6 units): torus added by ridge") for line in lines)
        assert any(line.startswith("    categories added by ridge") for line in lines)
        with pytest.raises(FileNotFoundError, match="run the assemble stage first"):
            driver.run_probe(str(output), settings, POPULATION, str(table_path), "20250202", message_output=lambda _l: None)

    def test_the_command_line_needs_the_day_and_the_table(self, tmp_path, monkeypatch):
        """The stage runs from the arguments and refuses to start without them."""
        settings = _settings()
        output, table_path = self._store(tmp_path, settings)
        settings_path = tmp_path / "settings.json"
        settings_path.write_text(json.dumps(settings))
        population_path = tmp_path / "population.json"
        population_path.write_text(json.dumps(POPULATION))
        base = ["prog", "probe", "--output-directory", str(output),
                "--settings-path", str(settings_path), "--population-settings-path", str(population_path)]
        monkeypatch.setattr(sys, "argv", [*base, "--rec-date", "20250101", "--cohort-table", str(table_path)])
        assert driver.main() == 0
        assert (output / "ridge_probe_20250101.csv").exists()
        monkeypatch.setattr(sys, "argv", [*base, "--rec-date", "20250101"])
        with pytest.raises(SystemExit):
            driver.main()


class TestWindowCounts:
    """Counting on the session's circle, with and without a lag."""

    def test_wrapped_counts_equal_the_brute_force_count_on_the_circle(self):
        """Any left edge, negative or past the end, counts the spikes within the window on the circle."""
        rng = np.random.default_rng(11)
        duration, width = 100.0, 0.7
        spikes = np.sort(rng.uniform(0.0, duration, 500))
        left = rng.uniform(-30.0, 130.0, 60)
        left = np.concatenate([left, [duration - 0.3, -0.2, 0.0, duration - width]])
        counts = wrapped_window_counts(spikes, left, width, duration)
        brute = np.array([np.sum(np.mod(spikes - edge, duration) < width) for edge in left], dtype=np.float64)
        np.testing.assert_array_equal(counts, brute)
        inside = np.array([10.0, 50.5, 99.0])
        np.testing.assert_array_equal(wrapped_window_counts(spikes, inside, width, duration),
                                      counts_in_windows(spikes, inside, width))

    def test_recounting_the_trains_reproduces_the_assembly_and_a_zero_lag_changes_nothing(self):
        """The synthetic trains hold exactly the assembly's counts in every window; counting a subset of rows
        or with zero lags gives the same numbers."""
        rng = np.random.default_rng(12)
        assembly = _synthetic_assembly(rng)
        trains = _synthetic_spike_times(assembly, rng)
        events, window = assembly["events"], assembly["window"]
        counts = window_counts(trains, events, window["pre_offset_seconds"], window["width_seconds"])
        np.testing.assert_array_equal(counts, assembly["counts"])
        rows = np.arange(0, counts.shape[1], 3)
        np.testing.assert_array_equal(window_counts(trains, events, window["pre_offset_seconds"],
                                                    window["width_seconds"], rows=rows), assembly["counts"][:, rows])
        zero = np.zeros((len(trains), len(events["session_ids"])))
        np.testing.assert_array_equal(window_counts(trains, events, window["pre_offset_seconds"],
                                                    window["width_seconds"], rows=rows, lags=zero),
                                      assembly["counts"][:, rows])

    def test_a_common_lag_keeps_two_identical_members_identical_and_independent_lags_do_not(self):
        """Under one lag per session two members with the same train stay the same column; under one lag per
        member they diverge."""
        rng = np.random.default_rng(13)
        assembly = _synthetic_assembly(rng)
        trains = _synthetic_spike_times(assembly, rng)
        pair = [trains[0], [train.copy() for train in trains[0]]]
        events, window = assembly["events"], assembly["window"]
        durations = [SYNTHETIC_DURATION] * len(events["session_ids"])
        common = session_lags(np.random.default_rng(1), durations, 20.0, 2, common_lag=True)
        assert np.all(common[0] == common[1])
        assert np.all((common >= 20.0) & (common <= 80.0))
        shifted = window_counts(pair, events, window["pre_offset_seconds"], window["width_seconds"], lags=common)
        np.testing.assert_array_equal(shifted[0], shifted[1])
        assert not np.array_equal(shifted[0], assembly["counts"][0])
        independent = session_lags(np.random.default_rng(1), durations, 20.0, 2, common_lag=False)
        assert np.all(independent[0] != independent[1])
        shifted = window_counts(pair, events, window["pre_offset_seconds"], window["width_seconds"], lags=independent)
        assert not np.array_equal(shifted[0], shifted[1])
        with pytest.raises(ValueError, match="too short"):
            session_lags(np.random.default_rng(1), [30.0], 20.0, 2, common_lag=True)


class TestShiftNull:
    """The common-lag shift null and the null summary."""

    def test_tuned_members_sit_above_their_null_and_untuned_members_inside_it(self):
        """The planted population's observed added score exceeds every common-lag draw; the untuned
        population's lies inside its null; draws are reproducible per seed and the two lag schemes differ."""
        rng = np.random.default_rng(14)
        assembly = _synthetic_assembly(rng)
        trains = _synthetic_spike_times(assembly, rng)
        nested = nested_settings(_settings())
        sets = {"tuned": np.arange(6), "null": np.arange(6, 12)}
        decoder = POPULATION["decoder"]
        reference = population_design(assembly, np.arange(12), nested["sigma_floor"])
        baselines = day_baselines(reference, nested, decoder)
        assert baselines["manifold"]["reduced"] == pytest.approx(pooled_macro_score(
            reduced_predictions(reference, nested, 1), reference["positions"], reference["region_labels"], nested))
        nulls = shift_null_draws(assembly, trains, sets, nested, decoder, baselines, 20, 20.0, 0, common_lag=True)
        assert set(nulls) == {"tuned", "null"}
        assert all(set(value) == {"manifold", "multinomial"} for value in nulls.values())
        assert all(draws.shape == (20,) and np.all(np.isfinite(draws))
                   for value in nulls.values() for draws in value.values())
        observed = {name: population_scores(population_design(assembly, rows, nested["sigma_floor"]), nested, 1.0,
                                            baselines["manifold"]["reduced_predicted"])["added"]
                    for name, rows in sets.items()}
        tuned = null_summary(observed["tuned"], nulls["tuned"]["manifold"])
        assert tuned["at_floor"]
        assert tuned["p"] == pytest.approx(1.0 / 21.0)
        assert tuned["z"] > 3.0
        assert tuned["n_draws"] == 20
        untuned = null_summary(observed["null"], nulls["null"]["manifold"])
        assert abs(untuned["z"]) < 4.0
        categorical = category_scores(population_design(assembly, np.arange(6), nested["sigma_floor"]), nested, decoder,
                                      1.0, baselines["multinomial"]["reduced"], baselines["multinomial"]["no_behavior"])
        assert null_summary(categorical["added"], nulls["tuned"]["multinomial"])["at_floor"]
        again = shift_null_draws(assembly, trains, sets, nested, decoder, baselines, 20, 20.0, 0, common_lag=True)
        np.testing.assert_array_equal(again["tuned"]["manifold"], nulls["tuned"]["manifold"])
        np.testing.assert_array_equal(again["tuned"]["multinomial"], nulls["tuned"]["multinomial"])
        independent = shift_null_draws(assembly, trains, sets, nested, decoder, baselines, 20, 20.0, 0,
                                       common_lag=False)
        assert not np.array_equal(independent["tuned"]["manifold"], nulls["tuned"]["manifold"])
        empty = null_summary(0.1, np.array([np.nan]))
        assert np.isnan(empty["p"])
        assert empty["n_draws"] == 0


class TestAblationSets:
    """The populations a day is decoded as."""

    def test_the_sets_are_the_members_the_non_carrier_union_all_and_all_without_each_category(self):
        """Names and rows follow the settings; an unknown non-carrier category is refused."""
        assembly = _synthetic_assembly(np.random.default_rng(15))
        members = population_members(_synthetic_table(assembly), assembly, POPULATION)
        sets = ablation_sets(members, POPULATION)
        assert list(sets)[:len(members)] == list(members)
        assert list(sets)[len(members):] == ["Buffer POSE + None", "All", "All without Transformer AND",
                                              "All without Transformer OR", "All without Buffer USV",
                                              "All without Buffer POSE", "All without None"]
        np.testing.assert_array_equal(sets["Buffer POSE + None"], np.arange(6, 11))
        np.testing.assert_array_equal(sets["All"], np.arange(12))
        np.testing.assert_array_equal(sets["All without Transformer OR"], np.arange(6, 12))
        np.testing.assert_array_equal(sets["All without Transformer AND"], np.arange(12))
        np.testing.assert_array_equal(sets["All without None"], np.array([0, 1, 2, 3, 4, 5, 11]))
        bad = copy.deepcopy(POPULATION)
        bad["populations"]["non_carrier_categories"] = ["Nobody"]
        with pytest.raises(ValueError, match="not among the categories"):
            ablation_sets(members, bad)


class TestMatchedCurves:
    """Sizes, rate bins, rate-matched draws and the curves."""

    def test_sizes_climb_by_the_ratio_to_the_smallest_non_empty_focal_category(self):
        """The smallest focal category caps the sizes and is included; empty focal categories do not count;
        no size when every focal category is empty or below the minimum; bad knobs are refused."""
        members = {"a": np.arange(9), "b": np.arange(4), "c": np.empty(0, dtype=np.int64)}
        assert matched_sizes(members, ["a", "b", "c"], 2, 2.0) == [2, 4]
        assert matched_sizes(members, ["a"], 2, 2.0) == [2, 4, 8, 9]
        assert matched_sizes(members, ["a"], 3, 1.5) == [3, 5, 8, 9]
        assert matched_sizes(members, ["c"], 2, 2.0) == []
        assert matched_sizes({"b": np.arange(1)}, ["b"], 2, 2.0) == []
        with pytest.raises(ValueError, match="min_size"):
            matched_sizes(members, ["a"], 0, 2.0)

    def test_rate_bins_are_quantile_bins_and_rate_matched_draws_follow_the_reference(self):
        """Bins are monotone in the mean count; a draw returns distinct members of the asked size whose bins
        follow the targets, taking the nearest bin only when the target is exhausted."""
        values = np.array([0.1, 0.2, 0.3, 1.0, 2.0, 3.0, 10.0, 11.0, 12.0])
        bins = rate_bins(values, 3)
        assert bins.tolist() == [0, 0, 0, 1, 1, 1, 2, 2, 2]
        assert rate_bins(values, 1).tolist() == [0] * 9
        with pytest.raises(ValueError, match="rate_quantiles"):
            rate_bins(values, 0)
        rng = np.random.default_rng(16)
        candidates = np.arange(100, 109)
        drawn, n_fallback = rate_matched_draw(rng, candidates, bins, np.array([2, 2, 2]), 3)
        assert sorted(drawn.tolist()) == [106, 107, 108]
        assert n_fallback == 0
        drawn, n_fallback = rate_matched_draw(rng, candidates, bins, np.array([2]), 5)
        assert len(set(drawn.tolist())) == 5
        assert n_fallback == 2
        assert set(drawn.tolist()) >= {106, 107, 108}
        with pytest.raises(ValueError, match="distinct members"):
            rate_matched_draw(rng, candidates, bins, np.array([0]), 10)

    def test_the_curves_cover_every_category_large_enough_at_every_size(self):
        """With the focal category of six members the sizes run 2, 4, 6; the planted category outscores the
        untuned one at the largest common size; the rows summarize the draws."""
        rng = np.random.default_rng(17)
        assembly = _synthetic_assembly(rng)
        members = population_members(_synthetic_table(assembly), assembly, POPULATION)
        population = copy.deepcopy(POPULATION)
        population["populations"]["content_branch_categories"] = ["Transformer OR"]
        nested = nested_settings(_settings())
        decoder = POPULATION["decoder"]
        reference = population_design(assembly, np.arange(12), nested["sigma_floor"])
        baselines = day_baselines(reference, nested, decoder)
        matched = matched_curves(assembly, members, population, nested, decoder, baselines, np.random.default_rng(0))
        assert matched["sizes"] == [2, 4, 6]
        assert matched["n_draws"] == 3
        assert matched["reference_bins"].shape == (6,)
        assert sorted(matched["curves"]["Transformer OR"]) == [2, 4, 6]
        assert sorted(matched["curves"]["None"]) == [2, 4]
        assert matched["curves"]["Buffer USV"] == {}
        assert matched["curves"]["Transformer AND"] == {}
        for variant in ("plain", "rate_matched"):
            entry = matched["curves"]["Transformer OR"][4][variant]
            assert entry["members"].shape == (3, 4)
            assert all(set(draw.tolist()) <= set(range(6)) and len(set(draw.tolist())) == 4 for draw in entry["members"])
            assert np.all(entry["spikes_per_usv"] > 0.0)
            for target in ("manifold", "multinomial"):
                assert entry[target]["added"].shape == (3,)
                assert np.all(np.isfinite(entry[target]["added"]))
                np.testing.assert_allclose(entry[target]["nats_per_spike"], entry[target]["added"] / entry["spikes_per_usv"])
        assert matched["curves"]["Transformer OR"][4]["plain"]["fallback_share"] == 0.0
        assert 0.0 <= matched["curves"]["Transformer OR"][4]["rate_matched"]["fallback_share"] <= 1.0
        for target in ("manifold", "multinomial"):
            assert (np.median(matched["curves"]["Transformer OR"][4]["plain"][target]["added"])
                    > np.median(matched["curves"]["None"][4]["plain"][target]["added"]))
        rows = matched_rows("20250101", matched)
        frame = pls.DataFrame(rows)
        assert frame.height == 2 * 2 * (3 + 2)
        assert set(frame["variant"].to_list()) == {"plain", "rate_matched"}
        assert set(frame["target"].to_list()) == {"manifold", "multinomial"}
        assert set(frame.columns) >= {"rec_date", "population", "n_units", "variant", "target", "n_draws",
                                      "added_median", "added_q25", "added_q75", "nats_per_spike_median",
                                      "spikes_per_usv_mean", "fallback_share"}


class TestDropSessions:
    """A day without some of its sessions."""

    def test_the_remaining_sessions_keep_their_rows_and_design(self):
        """Dropping a session removes its USVs, counts and control rows, re-slots the rest, and leaves the
        remaining sessions' design identical to their rows of the whole day's; refusals for unknown sessions
        and for leaving fewer than two."""
        assembly = _synthetic_assembly(np.random.default_rng(18))
        assembly["control"]["kept"] = np.arange(5, 450)  # a kept set that is not every event
        assembly["control"]["manifold"]["predicted_positions"] = assembly["control"]["manifold"]["predicted_positions"][5:450]
        assembly["control"]["multinomial"]["log_evidence"] = assembly["control"]["multinomial"]["log_evidence"][5:450]
        assert drop_sessions(assembly, []) is assembly
        middle = assembly["events"]["session_ids"][1]
        reduced = drop_sessions(assembly, [middle])
        assert reduced["events"]["session_ids"] == [assembly["events"]["session_ids"][0], assembly["events"]["session_ids"][2]]
        assert reduced["day"]["vocal_sessions"] == reduced["events"]["session_ids"]
        assert set(reduced["events"]["session_index"].tolist()) == {0, 1}
        assert reduced["events"]["positions"].shape == (300, 2)
        assert reduced["counts"].shape == (12, 300)
        assert reduced["spikes_per_session"].shape == (12, 2)
        assert reduced["control"]["kept"].size == 445 - 150
        assert reduced["control"]["manifold"]["predicted_positions"].shape == (295, 2)
        assert reduced["control"]["multinomial"]["log_evidence"].shape == (295, 4)
        assert [entry["slot"] for entry in reduced["events"]["per_session"].values()] == [0, 1]
        nested = nested_settings(_settings())
        whole = population_design(assembly, np.arange(6), nested["sigma_floor"])
        part = population_design(reduced, np.arange(6), nested["sigma_floor"])
        keep = whole["session_index"] != 1
        np.testing.assert_array_equal(part["positions"], whole["positions"][keep])
        np.testing.assert_array_equal(part["behavior"], whole["behavior"][keep])
        np.testing.assert_array_equal(part["neural"], whole["neural"][keep])
        np.testing.assert_array_equal(part["event_times"], whole["event_times"][keep])
        with pytest.raises(ValueError, match="not among the day's vocal sessions"):
            drop_sessions(assembly, ["nope"])
        with pytest.raises(ValueError, match="needs two"):
            drop_sessions(assembly, assembly["events"]["session_ids"][:2])


class TestDecodePopulations:
    """One day's decoding at the shipped ridge."""

    def test_every_set_is_scored_with_both_nulls_and_the_unique_contributions_follow(self):
        """The planted category is at its null's floor, the non-carrier union is not; All minus All without a
        category is that category's unique contribution with a null from the same draws; the rows carry both."""
        rng = np.random.default_rng(19)
        assembly = _synthetic_assembly(rng)
        trains = _synthetic_spike_times(assembly, rng)
        members = population_members(_synthetic_table(assembly), assembly, POPULATION)
        lines: list = []
        decode = decode_populations(assembly, trains, members, _settings(), POPULATION, lines.append)
        assert decode["l2_reg"] == 1.0
        assert decode["manifold"]["behavior_over_no_behavior"] > 0.0
        assert decode["manifold"]["reduced_predicted"].shape == (450, 2)
        assert decode["multinomial"]["reduced"]["log_probabilities"].shape == (450, 4)
        assert decode["multinomial"]["no_behavior"]["score"] == pytest.approx(-np.log(4.0), abs=0.02)
        assert decode["n_events"] == 450
        assert decode["classes"] == [1.0, 2.0, 3.0, 4.0]
        assert decode["session_ids"] == assembly["events"]["session_ids"]
        sets = decode["sets"]
        assert sets["Transformer AND"] == {"unit_rows": sets["Transformer AND"]["unit_rows"], "n_units": 0}
        tuned = sets["Transformer OR"]
        assert tuned["n_units"] == 6
        for target in ("manifold", "multinomial"):
            assert tuned[target]["scores"]["l2_reg"] == 1.0
            assert tuned[target]["nats_per_spike"] == pytest.approx(tuned[target]["scores"]["added"]
                                                                    / tuned["spikes_per_usv"])
            assert tuned[target]["common_lag"]["at_floor"]
            assert tuned[target]["common_lag"]["null"].shape == (8,)
            assert tuned[target]["independent_lag"]["n_draws"] == 8
            assert abs(sets["Buffer POSE + None"][target]["common_lag"]["z"]) < 4.0
        assert tuned["manifold"]["scores"]["predicted"].shape == (450, 2)
        assert tuned["multinomial"]["scores"]["log_probabilities"].shape == (450, 4)
        assert len(tuned["manifold"]["scores"]["coefficients"]) == 3
        unique = decode["unique"]
        for target in ("manifold", "multinomial"):
            assert unique["Transformer OR"][target]["added"] == pytest.approx(
                sets["All"][target]["scores"]["added"] - sets["All without Transformer OR"][target]["scores"]["added"])
            np.testing.assert_allclose(unique["Transformer OR"][target]["null"],
                                       sets["All"][target]["common_lag"]["null"]
                                       - sets["All without Transformer OR"][target]["common_lag"]["null"])
            assert unique["Transformer OR"][target]["added"] > (0.05 if target == "manifold" else 0.02)
            assert np.isnan(unique["Transformer AND"][target]["added"])
        assert unique["Transformer AND"]["n_units"] == 0
        assert decode["matched"]["sizes"] == []  # the single Buffer USV member caps the focal sizes below min_size
        assert len(decode["members"]) == 12
        assert decode["events"]["kept"].shape == (450,)
        assert set(decode["timing"]) == {"observed_seconds", "null_seconds", "matched_seconds", "members_seconds"}
        rows = decode_rows("20250101", decode)
        frame = pls.DataFrame(rows)
        assert frame.filter(pls.col("kind") == "unique").height == 10
        assert frame.filter(pls.col("kind") == "alone").height == 2 * len(sets)
        or_row = frame.filter((pls.col("population") == "Transformer OR") & (pls.col("kind") == "alone")
                              & (pls.col("target") == "manifold"))
        assert or_row["common_lag_p"][0] == pytest.approx(1.0 / 9.0)
        assert or_row["independent_lag_n_draws"][0] == 8
        assert np.isnan(or_row["balanced_accuracy"][0])
        category_row = frame.filter((pls.col("population") == "Transformer OR") & (pls.col("kind") == "alone")
                                    & (pls.col("target") == "multinomial"))
        assert category_row["balanced_accuracy"][0] > 0.4
        assert np.isfinite(category_row["event_weighted_added"][0])
        assert np.isnan(frame.filter(pls.col("population") == "Transformer AND")["added"][0])
        assert any("unique Transformer OR" in line for line in lines)
        empty_members = {name: np.empty(0, dtype=np.int64) for name in members}
        with pytest.raises(ValueError, match="nothing to decode"):
            decode_populations(assembly, trains, empty_members, _settings(), POPULATION, lambda _l: None)


class TestRunDecode:
    """The ``decode`` stage on a stored assembly."""

    def _store(self, tmp_path, settings, monkeypatch) -> tuple:
        """
        Description
        -----------
        A synthetic assembly pickled where the stage looks for it, its consolidation table, and spike trains
        served in place of the files on disk.

        Parameters
        ----------
        tmp_path (pathlib.Path)
            The test's directory.
        settings (dict)
            The neural-modeling settings the assembly records.
        monkeypatch (pytest.MonkeyPatch)
            Patches the spike loader of the driver's module.

        Returns
        -------
        stored (tuple)
            ``(output_directory, table_path)``.
        """

        rng = np.random.default_rng(20)
        assembly = _synthetic_assembly(rng)
        trains = _synthetic_spike_times(assembly, rng)
        assembly["provenance"] = {"settings_sha256": compute_settings_sha256(settings)}
        output = tmp_path / "population"
        (output / "assembly").mkdir(parents=True)
        with (output / "assembly" / "20250101.pkl").open("wb") as handle:
            pickle.dump(assembly, handle)
        table_path = tmp_path / "neural_cohort_table.csv"
        _synthetic_table(assembly).write_csv(table_path)

        def fake_spike_times(units: list, session_ids: list, _data_root: str) -> list:
            """The synthetic trains of the asked members, in the asked sessions."""
            rows = [assembly["unit_uids"].index(unit["unit_uid"]) for unit in units]
            slots = [assembly["events"]["session_ids"].index(session_id) for session_id in session_ids]
            return [[trains[row][slot] for slot in slots] for row in rows]

        monkeypatch.setattr(driver, "day_spike_times", fake_spike_times)
        return output, table_path

    def test_the_stage_writes_the_pickle_and_both_tables(self, tmp_path, monkeypatch):
        """The day's pickle carries the provenance and every set; the tables read back; dropping a session
        tags the outputs and decodes the remaining two."""
        settings = _settings()
        output, table_path = self._store(tmp_path, settings, monkeypatch)
        lines: list = []
        path = driver.run_decode(str(output), settings, POPULATION, str(table_path), "20250101", str(tmp_path),
                                 ("20250909",), (), message_output=lines.append)
        assert path == output / "population_decode_20250101.pkl"
        with path.open("rb") as handle:
            decode = pickle.load(handle)
        assert decode["provenance"]["excluded_recording_days"] == ["20250909"]
        assert "population_settings_sha256" in decode["provenance"]
        assert decode["rec_date"] == "20250101"
        assert decode["dropped_sessions"] == []
        assert decode["assembly_provenance"]["settings_sha256"] == compute_settings_sha256(settings)
        assert decode["sets"]["Transformer OR"]["manifold"]["common_lag"]["at_floor"]
        assert decode["sets"]["Transformer OR"]["multinomial"]["common_lag"]["at_floor"]
        frame = pls.read_csv(output / "population_decode_20250101.csv")
        assert frame.filter(pls.col("kind") == "unique").height == 10
        assert (output / "matched_curves_20250101.csv").exists()
        assert any(line.startswith("wrote") for line in lines)
        dropped = driver.run_decode(str(output), settings, POPULATION, str(table_path), "20250101", str(tmp_path),
                                    (), ("20250101_110000",), message_output=lines.append)
        assert dropped == output / "population_decode_20250101_without_20250101_110000.pkl"
        with dropped.open("rb") as handle:
            partial = pickle.load(handle)
        assert partial["session_ids"] == ["20250101_100000", "20250101_120000"]
        assert partial["dropped_sessions"] == ["20250101_110000"]
        assert len(partial["sets"]["Transformer OR"]["manifold"]["scores"]["per_fold"]) == 2
        assert len(partial["events"]["per_session"]) == 2
        with pytest.raises(FileNotFoundError, match="run the assemble stage first"):
            driver.run_decode(str(output), settings, POPULATION, str(table_path), "20250202", str(tmp_path),
                              message_output=lambda _l: None)

    def test_the_command_line_runs_the_stage_and_needs_the_day_and_the_table(self, tmp_path, monkeypatch):
        """The stage runs from the arguments, with the session drop, and refuses to start without them."""
        settings = _settings()
        output, table_path = self._store(tmp_path, settings, monkeypatch)
        settings_path = tmp_path / "settings.json"
        settings_path.write_text(json.dumps(settings))
        population_path = tmp_path / "population.json"
        population_path.write_text(json.dumps(POPULATION))
        base = ["prog", "decode", "--output-directory", str(output),
                "--settings-path", str(settings_path), "--population-settings-path", str(population_path),
                "--data-root", str(tmp_path)]
        monkeypatch.setattr(sys, "argv", [*base, "--rec-date", "20250101", "--cohort-table", str(table_path),
                                          "--drop-sessions", "20250101_100000"])
        assert driver.main() == 0
        assert (output / "population_decode_20250101_without_20250101_100000.csv").exists()
        monkeypatch.setattr(sys, "argv", [*base, "--cohort-table", str(table_path)])
        with pytest.raises(SystemExit):
            driver.main()
