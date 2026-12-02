"""
@author: bartulem
Unit tests for ``usv_playpen.neural_modeling.neural_population_decoding`` and its per-day driver
``main_neural_population_dispatcher``.

Coverage: the day as a population sees it (the union of its units' vocal sessions, block units set aside,
one animal per day); the day-level USV assembly on synthetic session trees, which must select exactly
the USVs the per-unit vocal-event assembler selects over the same sessions; the occupancy density, the
Jensen-Shannon divergence (zero for identical, log 2 for disjoint, symmetric, normalisation-free, refusing
mismatched or negative input), the category counts and the decoder's masked fraction; the partner
condition read off the session lists; the repertoire similarity on planted sessions (a session drawn from
another repertoire diverges far above its pool-subsample yardstick while sessions sharing one do not, the
category divergence of disjoint repertoires reaches log 2, the masked fraction follows); the between-day
matrices; the table rows; and the ``repertoire`` stage end to end (manifest check, day skipped for one
vocal session, excluded day, artifacts, table and figures written under ``tmp_path``, and the command line).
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
    _load_settings,
    _write_session,
)
from usv_playpen.modeling.modeling_metadata import compute_settings_sha256
from usv_playpen.neural_modeling import (
    main_neural_population_dispatcher as driver,
)
from usv_playpen.neural_modeling.main_neural_cohort_dispatcher import (
    MANIFEST_NAME,
)
from usv_playpen.neural_modeling.neural_design_assembly import (
    assemble_unit_vocal_events,
)
from usv_playpen.neural_modeling.neural_population_decoding import (
    MIN_SPLIT_HALF_USVS,
    assemble_day_vocalizations,
    between_day_divergence,
    category_frequencies,
    day_vocal_sessions,
    jensen_shannon_divergence,
    masked_fraction,
    occupancy_density,
    repertoire_similarity,
    session_conditions,
    similarity_rows,
)
from usv_playpen.neural_modeling.neural_vocal_decoding import torus_grid

POPULATION = {"repertoire": {"yardstick_draws": 6, "seed": 0}}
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


def _cluster(rng, n: int, centre: tuple, spread: float) -> np.ndarray:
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
    centre (tuple)
        The cluster's centre.
    spread (float)
        Standard deviation of the scatter per dimension.

    Returns
    -------
    positions (np.ndarray)
        ``(n, 2)`` positions in ``[0, 1)``.
    """

    return np.mod(np.asarray(centre, dtype=np.float64) + spread * rng.standard_normal((n, 2)), PERIOD)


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
        """A normalised occupancy is a distribution over the cells."""
        grid_positions, _area = torus_grid(GRID_N, PERIOD)
        rng = np.random.default_rng(0)
        density = occupancy_density(_cluster(rng, 50, (0.3, 0.3), 0.05), grid_positions, BANDWIDTH, PERIOD)
        assert density.shape == (GRID_N * GRID_N,)
        assert density.sum() == pytest.approx(1.0)
        assert np.all(density >= 0.0)
        with pytest.raises(ValueError, match="at least one position"):
            occupancy_density(np.empty((0, 2)), grid_positions, BANDWIDTH, PERIOD)

    def test_the_jensen_shannon_divergence_is_zero_log_two_symmetric_and_normalisation_free(self):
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
    Three sessions: two drawn from one repertoire (a cluster labelled category 1), the third from another
    (a far cluster labelled category 2).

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
        events = _planted_events(rng, n_shared=MIN_SPLIT_HALF_USVS - 1, n_other=MIN_SPLIT_HALF_USVS - 1)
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
        without labelled USVs gets NaN on categories only."""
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
