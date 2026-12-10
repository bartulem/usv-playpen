"""
@author: bartulem
Coverage: the cohort-scale behavior control -- its embedding, its acceptance rule, and its guards.

Every regression test here pins a failure that actually occurred. The control was refitted per unit on
~2,000 USVs against thousands of columns and scored BELOW a constant fitted on the same USVs, so the added
score it produced was the neuron measured against nothing; the forward selection was written from prose
rather than from the fixed implementation and reproduced a known defect, selecting one feature while an
unselected set scored better; and a control silently out of step with its settings would change every
added score without changing a single reported configuration value.

The cohort-scale stages are covered by KNOWN-ANSWER tests on a tiny synthetic cohort (four recording days,
forty USVs each in two sessions, three features at two lags) in which one feature ("signal") drives the
first torus coordinate and the other two are pure noise: the session holdout must never let a session into
its own training set and must weight the other sessions as the target's training weights say (same-day
rows against other days' rows), the fitted control must recover the planted coefficient and beat the
no-behavior baseline, the
forward selection must pick the planted feature and nothing when nothing is planted, and the cohort
assembly must stack sessions in order, record each USV's day and refuse an empty or inconsistent cohort.
The categorical control is covered the same way: on a cohort whose category one feature sets, it must
predict that category on every held-out day and sit at chance when nothing is planted, and its stored
folds must reproduce the held-out scores; a control serves only the target it was fitted for.
The process pools are replaced by an in-process serial executor so every worker body runs (and is
measured) inside the test process.
"""

from __future__ import annotations

import copy
import json
import pathlib
import pickle
import re
from typing import ClassVar

import h5py
import numpy as np
import polars as pls
import pytest
from sklearn.metrics import roc_auc_score

from usv_playpen.modeling.manifold_metric import (
    inverse_region_frequency_weights,
    macro_von_mises_logscore,
)
from usv_playpen.modeling.modeling_metadata import compute_settings_sha256
from usv_playpen.neural_modeling import behavior_control_model as control_module
from usv_playpen.neural_modeling.behavior_control_model import (
    EMBEDDING_COLUMNS,
    apply_behavior_control,
    assemble_cohort,
    assemble_onset_cohort,
    balanced_log_score_gain,
    behavior_history_lags,
    category_control_evidence,
    control_estimator,
    control_predictions,
    design_sessions,
    feature_columns,
    fit_category_control_models,
    fit_control_models,
    fit_onset_control_models,
    held_out_by_session,
    load_control_model,
    macro_one_versus_rest_auc,
    manifold_control_basis,
    onset_control_log_odds,
    paired_gain,
    pooled_macro,
    replicated_rows,
    select_control_features,
    session_folds,
    session_onset_design,
    session_vocalization_design,
    torus_embedding,
    training_weights,
    upgrade_legacy_counts,
    write_control_model,
)
from usv_playpen.neural_modeling.deviance_metrics import area_under_roc
from usv_playpen.neural_modeling.neural_design_assembly import (
    onset_history_anchor_frames,
)
from usv_playpen.neural_modeling.neural_nested_decoding import (
    NestedTorusRegression,
    reduced_model_features,
)

SETTINGS_PATH = (pathlib.Path(__file__).resolve().parents[2] / "src" / "usv_playpen"
                 / "_parameter_settings" / "neural_modeling_settings.json")


@pytest.fixture
def settings() -> dict:
    """The shipped settings, read fresh so a test cannot mutate another's copy."""
    with SETTINGS_PATH.open() as handle:
        return json.load(handle)


def raw_lag(settings: dict) -> dict:
    """
    Description
    -----------
    Put the torus control on raw frame lags (``manifold_control.temporal_basis.type`` ``"none"``), the
    construction the control used before the spline basis. The synthetic cohorts of this module carry
    two-frame histories, which cannot carry the shipped 20-spline basis, so the tests that fit them use
    this; the shipped spline path is tested in ``TestSplineControl``.

    Parameters
    ----------
    settings (dict)
        A settings dict, modified in place.

    Returns
    -------
    settings (dict)
        The same dict.
    """
    settings["nested_vocal_decoding"]["manifold_control"]["temporal_basis"]["type"] = "none"
    return settings


@pytest.fixture
def artifact(settings: dict) -> dict:
    """A two-feature, 40-lag control on the shipped spline basis (20 splines per feature), one held-out day."""
    generator = np.random.default_rng(0)
    n_splines = settings["nested_vocal_decoding"]["manifold_control"]["temporal_basis"]["n_splines"]
    return {"target": "manifold", "features": ["nose-nose", "other.speed"], "n_lags": 40,
            "n_columns_per_feature": n_splines, "settings_sha256": "abc123",
            "manifold_control": copy.deepcopy(settings["nested_vocal_decoding"]["manifold_control"]),
            "training_weights": dict(zip(("same_day", "other_days"), training_weights(settings, "manifold"),
                                         strict=True)),
            "coefficients": {"20250919_120000": {"coef": generator.normal(size=(2 * n_splines, 4)),
                                                 "intercept": np.zeros(4)}}}


def day_holdout(settings: dict) -> dict:
    """
    Description
    -----------
    Put the torus control on the day construction (``control_training_weights.manifold`` same-day 0, other
    days 1): every session of a day is then predicted by one fit on the other days, which is what the
    hand-computed answers of the known-answer tests below assume. The shipped weighting (same-day rows ten
    times the other days') is tested where the weights themselves are the property under test.

    Parameters
    ----------
    settings (dict)
        A settings dict, modified in place.

    Returns
    -------
    settings (dict)
        The same dict.
    """
    settings["nested_vocal_decoding"]["control_training_weights"]["manifold"] = {"same_day": 0.0,
                                                                                  "other_days": 1.0}
    return settings


SYNTHETIC_FEATURES = ["signal", "noise_a", "noise_b"]
SYNTHETIC_DAYS = ["20250101", "20250102", "20250103", "20250104"]
SYNTHETIC_SESSIONS = [f"{day}_{clock}" for day in SYNTHETIC_DAYS for clock in ("120000", "140000")]
SYNTHETIC_N_LAGS = 2


class SerialExecutor:
    """
    Description
    -----------
    An in-process stand-in for ``concurrent.futures.ProcessPoolExecutor``.

    The cohort stages map their per-session and per-candidate work over a SPAWN-context process pool.
    Spawning re-imports the package in every child, which costs seconds per test and, worse, runs the
    worker bodies (``_assemble_one``, ``_score_candidate``) outside the measured process, so coverage
    never sees them. This executor runs ``map`` serially in the calling process, preserving the input
    order exactly as ``ProcessPoolExecutor.map`` does, and records the constructor arguments so a test
    can check that ``n_workers`` and the pool context were actually passed through.

    Parameters
    ----------
    max_workers (int)
        The worker count the caller asked for; recorded in ``SerialExecutor.requested_workers``.
    mp_context (object)
        The multiprocessing context the caller passed; recorded in ``SerialExecutor.contexts``.

    Returns
    -------
    executor (SerialExecutor)
        A context manager whose ``map`` returns a list of results in input order.
    """

    requested_workers: ClassVar[list] = []
    contexts: ClassVar[list] = []

    def __init__(self, max_workers: int, mp_context: object) -> None:
        """
        Description
        -----------
        Record the requested worker count and context on the class, so the test can read them after the
        executor has gone out of scope.

        Parameters
        ----------
        max_workers (int)
            The worker count the caller asked for.
        mp_context (object)
            The multiprocessing context the caller passed.

        Returns
        -------
        None
        """
        SerialExecutor.requested_workers.append(max_workers)
        SerialExecutor.contexts.append(mp_context)

    def __enter__(self) -> SerialExecutor:
        """
        Description
        -----------
        Enter the ``with`` block.

        Parameters
        ----------
        None

        Returns
        -------
        executor (SerialExecutor)
            This instance.
        """
        return self

    def __exit__(self, *_exc_info: object) -> bool:
        """
        Description
        -----------
        Leave the ``with`` block without suppressing any exception raised inside it.

        Parameters
        ----------
        *_exc_info (object)
            The exception type, value and traceback (all None on a clean exit); unused.

        Returns
        -------
        suppress (bool)
            Always False, so exceptions propagate exactly as they would from a real pool.
        """
        return False

    def map(self, function, iterable) -> list:
        """
        Description
        -----------
        Apply ``function`` to every item of ``iterable`` in order, in this process.

        Parameters
        ----------
        function (callable)
            The worker body.
        iterable (Iterable)
            The task arguments.

        Returns
        -------
        results (list)
            ``[function(item) for item in iterable]``.
        """
        return [function(item) for item in iterable]


@pytest.fixture
def serial_pools(monkeypatch) -> type:
    """
    Description
    -----------
    Replace the module's process pool with :class:`SerialExecutor` and its pool context with a sentinel
    string, clearing the executor's recorded arguments first so each test reads only its own pools.

    Parameters
    ----------
    monkeypatch (pytest.MonkeyPatch)
        Patches ``ProcessPoolExecutor`` and ``worker_process_context`` on the module under test.

    Returns
    -------
    executor_class (type)
        :class:`SerialExecutor`, whose ``requested_workers`` and ``contexts`` lists the test may inspect.
    """
    SerialExecutor.requested_workers = []
    SerialExecutor.contexts = []
    monkeypatch.setattr(control_module, "ProcessPoolExecutor", SerialExecutor)
    monkeypatch.setattr(control_module, "worker_process_context", lambda: "serial-context")
    return SerialExecutor


def synthetic_cohort(seed: int, planted: bool, per_day: int = 40, n_lags: int = SYNTHETIC_N_LAGS) -> dict:
    """
    Description
    -----------
    A tiny cohort, in the exact shape ``assemble_cohort`` returns, with a KNOWN behavior-to-position map.

    Each USV carries three features (``signal``, ``noise_a``, ``noise_b``) drawn uniformly on [-1, 1];
    each feature's value is repeated over ``n_lags`` lag columns (feature-major, the layout
    ``feature_columns`` indexes) with small independent jitter (sd 0.05). When ``planted`` is True the
    first torus coordinate is ``0.25 + 0.15 * signal`` plus noise of sd 0.02, so ``signal`` drives
    position and the two noise features carry nothing; when False the first coordinate is ``0.25`` plus
    the same noise and no feature carries anything. The second coordinate is ``0.5`` plus noise of sd
    0.02 in both cases. All USVs share one acoustic region, and the days are ``SYNTHETIC_DAYS`` with
    ``per_day`` USVs each, enough to clear ``min_region_events`` (20) inside every day; each day's USVs are
    split in two sessions (``SYNTHETIC_SESSIONS``), the first half at noon and the second at two.

    Parameters
    ----------
    seed (int)
        Seed of the ``numpy`` generator, so every draw is reproducible.
    planted (bool)
        Whether ``signal`` drives the first torus coordinate.
    per_day (int)
        USVs per recording day.

    Returns
    -------
    cohort (dict)
        ``design`` (float32, ``(n, 3 * n_lags)``), ``positions`` (``(n, 2)`` in [0, 1)), ``regions``,
        ``days``, ``sessions``, ``session_ids``, ``feature_names``, ``skipped`` (empty), plus ``signal``
        (the undisturbed per-USV signal value, for building expected answers).
    """
    generator = np.random.default_rng(seed)
    n_rows = len(SYNTHETIC_DAYS) * per_day
    base = generator.uniform(-1.0, 1.0, (n_rows, len(SYNTHETIC_FEATURES)))
    design = np.repeat(base, n_lags, axis=1) + generator.normal(
        0.0, 0.05, (n_rows, len(SYNTHETIC_FEATURES) * n_lags)
    )
    drive = 0.15 * base[:, 0] if planted else 0.0
    first = (0.25 + drive + generator.normal(0.0, 0.02, n_rows)) % 1.0
    second = (0.5 + generator.normal(0.0, 0.02, n_rows)) % 1.0
    return {
        "design": design.astype(np.float32),
        "positions": np.column_stack([first, second]),
        "regions": np.ones(n_rows),
        "days": np.repeat(SYNTHETIC_DAYS, per_day),
        "sessions": synthetic_sessions(per_day),
        "session_ids": list(SYNTHETIC_SESSIONS),
        "feature_names": list(SYNTHETIC_FEATURES),
        "skipped": {"20250105_120000": "3 tracked animals"},
        "signal": base[:, 0],
    }


def synthetic_sessions(per_day: int) -> np.ndarray:
    """
    Description
    -----------
    The per-row session ids of a synthetic cohort laid out day by day: the first half of each day's rows
    belong to its noon session, the rest to its two o'clock session.

    Parameters
    ----------
    per_day (int)
        Rows per recording day.

    Returns
    -------
    sessions (np.ndarray)
        ``(len(SYNTHETIC_DAYS) * per_day,)`` session ids.
    """
    half = per_day // 2
    return np.concatenate([np.r_[np.full(half, f"{day}_120000"), np.full(per_day - half, f"{day}_140000")]
                           for day in SYNTHETIC_DAYS])


def circular_error(predicted: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """
    Description
    -----------
    Wrap-aware absolute error per USV on the unit torus, taking the shorter way round on each axis and
    returning the larger of the two axis errors.

    Parameters
    ----------
    predicted (np.ndarray)
        ``(n, 2)`` predicted torus coordinates in [0, 1).
    truth (np.ndarray)
        ``(n, 2)`` true torus coordinates in [0, 1).

    Returns
    -------
    error (np.ndarray)
        ``(n,)`` per-USV error in torus units, in [0, 0.5].
    """
    difference = np.abs(predicted - truth) % 1.0
    return np.minimum(difference, 1.0 - difference).max(axis=1)


def two_region_cohort(seed: int) -> dict:
    """
    Description
    -----------
    The planted synthetic cohort with TWO acoustic regions of unequal size and unequal predictability, so
    that every place a region label is consumed (the inverse-region-frequency fit weights and the macro
    score's equal-weight average over regions) changes the answer if the labels are dropped.

    Each of the four days carries 80 USVs: the first 55 are region 1 and the last 25 region 2, so both
    regions clear ``min_region_events`` (20) inside every day while region 1 outnumbers region 2 by more
    than two to one (the fit weights are therefore not uniform). Region 2's first torus coordinate gets
    extra noise of sd 0.08 on top of the planted map, so the two regions are predicted with different
    accuracy and the macro (equal-weight) score differs from the pooled (per-USV) score.

    Parameters
    ----------
    seed (int)
        Seed of both the base cohort and the extra region-2 noise.

    Returns
    -------
    cohort (dict)
        As :func:`synthetic_cohort` with ``per_day=80``, its ``regions`` replaced by the two labels and
        its region-2 positions perturbed.
    """
    cohort = synthetic_cohort(seed=seed, planted=True, per_day=80)
    generator = np.random.default_rng(seed + 100)
    regions = np.tile(np.r_[np.ones(55), np.full(25, 2.0)], len(SYNTHETIC_DAYS))
    positions = cohort["positions"].copy()
    rare = regions == 2.0
    positions[rare, 0] = (positions[rare, 0] + generator.normal(0.0, 0.08, int(rare.sum()))) % 1.0
    cohort["regions"] = regions
    cohort["positions"] = positions
    return cohort


def macro_reference(predicted: np.ndarray, positions: np.ndarray, regions: np.ndarray | None) -> float:
    """
    Description
    -----------
    The macro von Mises log-score computed straight from ``manifold_metric`` with the shipped torus
    period (1.0) and minimum region size (20), independently of the module's ``pooled_macro`` wrapper,
    so a test can state the score a correctly wired call must produce.

    Parameters
    ----------
    predicted (np.ndarray)
        ``(n, 2)`` predicted torus positions.
    positions (np.ndarray)
        ``(n, 2)`` true torus positions.
    regions (np.ndarray | None)
        Region label per USV, or None for the single-region (pooled per-USV) score.

    Returns
    -------
    score (float)
        The macro (or, with ``regions=None``, pooled) von Mises log-score.
    """
    return float(macro_von_mises_logscore(predicted, positions, regions, metric="torus", period=1.0,
                                          min_region_events=20))



class TestTorusEmbedding:
    """The predicted POSITION has to become a predictor without a discontinuity at the wrap."""

    def test_pairs_are_unit_vectors(self) -> None:
        """Each dimension contributes a cosine/sine pair, so each pair has unit norm."""
        generator = np.random.default_rng(1)
        embedded = torus_embedding(generator.random((50, 2)))
        assert embedded.shape == (50, 4)
        assert np.allclose(embedded[:, 0] ** 2 + embedded[:, 1] ** 2, 1.0)
        assert np.allclose(embedded[:, 2] ** 2 + embedded[:, 3] ** 2, 1.0)

    def test_the_wrap_is_continuous(self) -> None:
        """0.99 and 0.01 are neighbors on a torus; a raw coordinate would make them opposites."""
        near_wrap = torus_embedding(np.array([[0.99, 0.5], [0.01, 0.5]]))
        far_apart = torus_embedding(np.array([[0.25, 0.5], [0.75, 0.5]]))
        assert np.linalg.norm(near_wrap[0] - near_wrap[1]) < np.linalg.norm(far_apart[0] - far_apart[1])

    def test_known_coordinates_map_to_known_angles(self) -> None:
        """
        Description
        -----------
        A coordinate ``c`` on the unit period is the angle ``2 * pi * c``, so (0.25, 0.0) must embed as
        ``(cos 90deg, sin 90deg, cos 0, sin 0) = (0, 1, 1, 0)`` and (0.5, 0.125) as
        ``(-1, 0, cos 45deg, sin 45deg)``. The unit-norm and wrap tests above hold for ANY angle map, so
        only exact values pin the scaling.

        Parameters
        ----------
        None

        Returns
        -------
        None
        """
        embedded = torus_embedding(np.array([[0.25, 0.0], [0.5, 0.125]]))
        half = np.sqrt(0.5)
        np.testing.assert_allclose(embedded, [[0.0, 1.0, 1.0, 0.0], [-1.0, 0.0, half, half]], atol=1e-12)


class TestPairedGain:
    """The acceptance rule's pairing, which this project has now lost TWICE."""

    def test_pairing_survives_a_between_day_spread_that_swamps_the_gain(self) -> None:
        """Days differ by ~0.25 in absolute score while a step gains ~0.013.

        Comparing the gain to the UNPAIRED standard error of the raw scores therefore rejects every
        feature after the first, and the selected model then scores worse than an unselected one --
        which is exactly how the defect was spotted. Differencing within day removes the day effect.
        """
        days = np.array([-3.42, -3.50, -3.55, -3.60, -3.67, -3.45, -3.52, -3.58, -3.63])
        candidate = days + 0.013
        unpaired = float(np.std(days, ddof=1) / np.sqrt(days.size))
        gain, error = paired_gain(candidate, days)
        assert unpaired > 0.013, "the between-day spread must swamp the gain, or the test proves nothing"
        assert gain == pytest.approx(0.013)
        assert (gain - error) > 0.0

    def test_a_genuinely_noisy_candidate_is_rejected(self) -> None:
        """Pairing must not accept everything: an inconsistent improvement still fails."""
        generator = np.random.default_rng(2)
        days = np.linspace(-3.67, -3.42, 9)
        gain, error = paired_gain(days + generator.normal(0.0, 0.05, days.size), days)
        assert (gain - error) <= 0.0

    def test_all_nan_differences_do_not_raise(self) -> None:
        """A candidate that scored NaN everywhere returns NaN rather than exploding."""
        gain, error = paired_gain(np.full(4, np.nan), np.zeros(4))
        assert np.isnan(gain)
        assert np.isnan(error)

    def test_a_single_finite_day_returns_its_difference_with_zero_error(self) -> None:
        """
        Description
        -----------
        When only one day yields a finite difference, the gain is that one difference and the standard
        error is defined as 0.0 (a sample standard deviation of one value would be NaN under ``ddof=1``).
        Here three of four days are NaN and the surviving day improves by exactly 0.2.

        Parameters
        ----------
        None

        Returns
        -------
        None
        """
        candidate = np.array([np.nan, -3.3, np.nan, np.nan])
        incumbent = np.array([-3.4, -3.5, np.nan, -3.6])
        gain, error = paired_gain(candidate, incumbent)
        assert gain == pytest.approx(0.2)
        assert error == 0.0

    def test_the_error_is_the_sample_standard_error_of_the_paired_differences(self) -> None:
        """
        Description
        -----------
        Known answers for the standard error ``std(d, ddof=1) / sqrt(n)`` of the paired differences ``d``.
        With two finite days the differences are (0.1, 0.3): mean 0.2, sample sd ``sqrt(0.02)``, standard
        error exactly 0.1 -- two days already have a defined sample sd, so the error must NOT fall back to
        the one-day 0.0. With four days the differences are (0.1, 0.2, 0.3, 0.6): mean 0.3, squared
        deviations summing to 0.14, so the standard error is ``sqrt(0.14 / 3) / 2``. Either a population
        sd (``ddof=0``), a multiplied rather than divided ``sqrt(n)``, or a moved one-day cut-off gives a
        different number.

        Parameters
        ----------
        None

        Returns
        -------
        None
        """
        gain, error = paired_gain(np.array([-3.4, -3.1]), np.array([-3.5, -3.4]))
        assert gain == pytest.approx(0.2)
        assert error == pytest.approx(0.1)
        incumbent = np.array([-3.5, -3.6, -3.4, -3.7])
        gain, error = paired_gain(incumbent + np.array([0.1, 0.2, 0.3, 0.6]), incumbent)
        assert gain == pytest.approx(0.3)
        assert error == pytest.approx(np.sqrt(0.14 / 3.0) / 2.0)


class TestFeatureColumns:
    """Column selection has to honor the ASKED order, not the design's."""

    def test_columns_follow_the_requested_order(self) -> None:
        """Asking for ``["c", "a"]`` at three lags must return c's lag columns before a's, so the control's
        weights line up with the order it was fitted in, not the design's."""
        assert feature_columns(["a", "b", "c"], ["c", "a"], 3).tolist() == [6, 7, 8, 0, 1, 2]

    def test_an_absent_feature_raises(self) -> None:
        """A feature missing from the design must raise ``KeyError`` ("not in the assembled design") rather than
        select the wrong columns."""
        with pytest.raises(KeyError, match="not in the assembled design"):
            feature_columns(["a", "b"], ["z"], 3)


class TestControlEstimator:
    """The cohort control must carry the run's OWN basis, penalties and period, not the estimator's defaults."""

    def test_the_raw_lag_penalties_and_period_reach_the_estimator(self, settings: dict) -> None:
        """
        Description
        -----------
        On the raw lags (``temporal_basis.type`` ``"none"``) the control's penalties are the
        ``manifold_control`` block's own ``lambda_smooth_fixed``, ``l2_reg_fixed`` and
        ``smoothness_derivative_order``, and the period is the run's. The shipped values coincide with the
        estimator's defaults for none of these once set off them here (3.0, 0.2, 2, 2.0), so every one must
        be seen on the estimator; the shape is ``n_features`` features of ``n_lags`` bins, and at order 2
        the raw-lag penalty keeps the reflective edges.

        Parameters
        ----------
        settings (dict)
            The shipped settings, adjusted off the estimator defaults.

        Returns
        -------
        None
        """
        settings = raw_lag(settings)
        block = settings["nested_vocal_decoding"]["manifold_control"]
        block["lambda_smooth_fixed"] = 3.0
        block["l2_reg_fixed"] = 0.2
        block["smoothness_derivative_order"] = 2
        settings["vocalizations"]["torus_period"] = 2.0
        basis, effective = manifold_control_basis(settings, 4)
        assert basis is None
        model = control_estimator(3, 4, settings, basis, effective)
        assert model.lambda_smooth == 3.0
        assert model.l2_reg == 0.2
        assert model.smoothness_derivative_order == 2
        assert model.smoothness_reflective_edges is True
        assert model.period == 2.0
        assert model.n_features == 3
        assert model.n_time_bins == 4

    def test_the_spline_basis_sets_the_shape_and_the_p_spline_penalties(self, settings: dict) -> None:
        """
        Description
        -----------
        Under the shipped ``bspline`` basis the control has ``n_splines`` coefficients per feature, the
        P-spline penalties of ``temporal_basis`` (second difference, open boundaries, its own
        ``lambda_smooth_fixed`` and ``l2_reg_fixed``), and the run's period; the block's top-level raw-lag
        penalties must not leak in.

        Parameters
        ----------
        settings (dict)
            The shipped settings, the spline penalties adjusted off their defaults.

        Returns
        -------
        None
        """
        temporal = settings["nested_vocal_decoding"]["manifold_control"]["temporal_basis"]
        temporal["lambda_smooth_fixed"] = 3e-7
        temporal["l2_reg_fixed"] = 0.02
        settings["vocalizations"]["torus_period"] = 2.0
        basis, effective = manifold_control_basis(settings, 600)
        assert basis.shape == (600, temporal["n_splines"])
        model = control_estimator(2, 600, settings, basis, effective)
        assert model.n_features == 2
        assert model.n_time_bins == temporal["n_splines"]
        assert model.lambda_smooth == 3e-7
        assert model.l2_reg == 0.02
        assert model.smoothness_derivative_order == 2
        assert model.smoothness_reflective_edges is False
        assert model.period == 2.0


class TestPooledMacro:
    """The control is scored by the nested decoding's MACRO statistic, which needs the region labels."""

    @pytest.fixture
    def settings(self, settings: dict) -> dict:
        """The shipped settings with the torus control on raw frame lags: the synthetic cohorts carry
        two-frame histories, which cannot carry the shipped 20-spline basis."""
        return raw_lag(settings)

    def test_the_score_is_the_region_macro_not_the_pooled_mean(self, settings: dict) -> None:
        """
        Description
        -----------
        On the two-region cohort, with region 2 predicted worse than region 1 and outnumbered by it, the
        macro score (equal weight per region) sits below the pooled per-USV mean. ``pooled_macro`` must
        return the macro value computed directly from ``macro_von_mises_logscore`` with the region labels,
        and the guard checks the two statistics really are apart here, so the test can tell them apart.

        Parameters
        ----------
        settings (dict)
            The shipped settings (period 1.0, ``min_region_events`` 20).

        Returns
        -------
        None
        """
        cohort = two_region_cohort(seed=3)
        predicted = held_out_by_session(cohort["design"], cohort["positions"], cohort["regions"], cohort["days"],
                                        cohort["sessions"], settings, SYNTHETIC_N_LAGS, 0.0, 1.0)
        macro = macro_reference(predicted, cohort["positions"], cohort["regions"])
        pooled = macro_reference(predicted, cohort["positions"], None)
        assert abs(macro - pooled) > 0.05, "the regions must differ, or the test proves nothing"
        assert pooled_macro(predicted, cohort["positions"], cohort["regions"], settings) == pytest.approx(
            macro, abs=1e-12)


class TestApplyBehaviorControl:
    """The swap that keeps the nesting and changes only the representation."""

    def test_the_block_becomes_four_columns_at_one_lag(self, settings: dict, artifact: dict) -> None:
        """Four coefficients are fitted on the unit; the behavior comes from the cohort."""
        generator = np.random.default_rng(3)
        design = {"behavior": generator.normal(size=(20, 80)),
                  "feature_names": ["nose-nose", "other.speed"],
                  "neural": generator.normal(size=(20, 1))}
        sessions = np.full(20, "20250919_120000")
        controlled, n_lags = apply_behavior_control(design, artifact, sessions, settings)
        assert n_lags == 1
        assert controlled["behavior"].shape == (20, 4)
        assert controlled["feature_names"] == list(EMBEDDING_COLUMNS)
        assert controlled["behavior_control"]["held_out_sessions"] == ["20250919_120000"]
        assert controlled["behavior_control"]["settings_sha256"] == "abc123"
        # a block unit's rows name their block; the block's fold is its recording session's
        blocks = np.array([f"20250919_120000#block{row % 5}" for row in range(20)])
        from_blocks, _n_lags = apply_behavior_control(design, artifact, blocks, settings)
        np.testing.assert_array_equal(from_blocks["behavior"], controlled["behavior"])
        assert from_blocks["behavior_control"]["held_out_sessions"] == ["20250919_120000"]

    def test_the_provenance_record_carries_what_the_dispatcher_reads(self, settings: dict,
                                                                     artifact: dict) -> None:
        """
        Description
        -----------
        The dispatcher reads ``behavior_control["features"]`` into every banked result and
        ``behavior_control["predicted_positions"]`` to tune the behavior prior, so the record must hold
        exactly those keys (plus the held-out sessions and settings hash): the control's features in order,
        and the predicted positions that ``control_predictions`` gives for the same block and sessions,
        which are also the positions the four embedding columns encode.

        Parameters
        ----------
        settings (dict)
            The shipped settings.
        artifact (dict)
            The two-feature, 40-lag control fixture.

        Returns
        -------
        None
        """
        generator = np.random.default_rng(5)
        design = {"behavior": generator.normal(size=(12, 80)), "feature_names": ["nose-nose", "other.speed"],
                  "neural": np.zeros((12, 1))}
        sessions = np.full(12, "20250919_120000")
        controlled, _n_lags = apply_behavior_control(design, artifact, sessions, settings)
        record = controlled["behavior_control"]
        assert set(record) == {"features", "held_out_sessions", "predicted_positions", "settings_sha256"}
        assert record["features"] == ["nose-nose", "other.speed"]
        expected = control_predictions(artifact, sessions, design["behavior"], settings)
        np.testing.assert_array_equal(record["predicted_positions"], expected)
        np.testing.assert_allclose(controlled["behavior"], torus_embedding(expected))

    def test_the_original_design_is_not_mutated(self, settings: dict, artifact: dict) -> None:
        """The caller keeps the raw block; an in-place swap would corrupt anything else holding it."""
        generator = np.random.default_rng(4)
        design = {"behavior": generator.normal(size=(20, 80)),
                  "feature_names": ["nose-nose", "other.speed"], "neural": np.zeros((20, 1))}
        apply_behavior_control(design, artifact, np.full(20, "20250919_120000"), settings)
        assert design["behavior"].shape == (20, 80)
        assert design["feature_names"] == ["nose-nose", "other.speed"]

    def test_a_session_the_control_has_no_fold_for_is_refused(self, settings: dict,
                                                              artifact: dict) -> None:
        """Every one of the unit's sessions must have been held out of its own fit, or the reduced score is
        in-sample; a session without a fold, even beside sessions with one, is refused."""
        design = {"behavior": np.zeros((5, 80)), "feature_names": ["nose-nose", "other.speed"],
                  "neural": np.zeros((5, 1))}
        with pytest.raises(KeyError, match=r"no fold for session \['20250923_120000'\]"):
            apply_behavior_control(design, artifact, np.full(5, "20250923_120000"), settings)
        mixed = np.array(["20250919_120000"] * 4 + ["20250923_120000"])
        with pytest.raises(KeyError, match="no fold for session"):
            apply_behavior_control(design, artifact, mixed, settings)
        with pytest.raises(ValueError, match="row sessions for 5 rows"):
            apply_behavior_control(design, artifact, np.full(4, "20250919_120000"), settings)

    def test_a_block_built_from_other_features_is_refused(self, settings: dict,
                                                          artifact: dict) -> None:
        """Columns that do not match the control's shape would be multiplied by the wrong weights."""
        design = {"behavior": np.zeros((5, 7)), "feature_names": ["nose-nose"],
                  "neural": np.zeros((5, 1))}
        with pytest.raises(ValueError, match="must be built from the control's own features"):
            apply_behavior_control(design, artifact, np.full(5, "20250919_120000"), settings)


class TestControlPredictions:
    """The stored coefficients must reproduce the fitted model's own predictions."""

    @pytest.fixture
    def settings(self, settings: dict) -> dict:
        """The shipped settings with the torus control on raw frame lags: the synthetic cohorts carry
        two-frame histories, which cannot carry the shipped 20-spline basis."""
        return raw_lag(settings)

    def test_a_known_linear_map_is_recovered(self, settings: dict) -> None:
        """coef_ and intercept_ are all predict() consumes, which is why only those are stored."""
        stored = {"features": ["nose-nose"], "n_lags": 2, "settings_sha256": "x",
                  "coefficients": {"20250919_120000": {"coef": np.array([[1.0, 0.0, 0.0, 0.0],
                                                                         [0.0, 0.0, 1.0, 0.0]]),
                                                       "intercept": np.array([0.0, 1.0, 0.0, 1.0])}}}
        predicted = control_predictions(stored, np.array(["20250919_120000"]), np.array([[1.0, 1.0]]), settings)
        assert predicted.shape == (1, 2)
        assert np.all((predicted >= 0.0) & (predicted < 1.0)), "a torus coordinate must be in [0, 1)"


class TestSplineControl:
    """The shipped torus control is the behavioral modeling's spline-basis model; the raw lags stay reproducible."""

    def test_the_raw_lag_estimator_is_the_nested_torus_regression(self, settings: dict) -> None:
        """
        Description
        -----------
        Under ``temporal_basis.type`` ``"none"`` with the block's shipped penalties (1.0, 0.01, order 1)
        the control is the nested decoding's own torus regression: the same weighted fit gives identical
        coefficients and intercept, so the raw-lag path reproduces every control fitted before the basis.

        Parameters
        ----------
        settings (dict)
            The shipped settings.

        Returns
        -------
        None
        """
        settings = raw_lag(settings)
        basis, block = manifold_control_basis(settings, 4)
        assert basis is None
        generator = np.random.default_rng(0)
        design = generator.normal(size=(60, 12))
        positions = generator.random((60, 2))
        weights = generator.random(60) + 0.5
        model = control_estimator(3, 4, settings, basis, block)
        model.fit(design, positions, sample_weight=weights)
        nested = NestedTorusRegression(n_behavior_features=3, n_lags=4, n_neural_columns=0, lambda_smooth=1.0,
                                       l2_reg=0.01, smoothness_derivative_order=1, period=1.0)
        nested.fit(design, positions, sample_weight=weights)
        np.testing.assert_allclose(model.coef_, nested.coef_, rtol=1e-12, atol=1e-14)
        np.testing.assert_allclose(model.intercept_, nested.intercept_, rtol=1e-12, atol=1e-14)

    def test_a_planted_filter_is_fitted_on_the_basis_and_recovered(self, settings: dict) -> None:
        """
        Description
        -----------
        A 40-lag synthetic cohort whose ``signal`` feature drives the first torus coordinate: each fold
        stores ``n_splines`` coefficients per feature, the planted feature's frame-domain filter
        (``basis @ coefficients``) sums to the slope of cos(2 pi x1) on the signal (as the raw-lag fit's
        coefficients do), the noise feature's filter is small beside it, behavior beats no behavior on every
        held-out day, and the artifact records the basis block it was fitted with.

        Parameters
        ----------
        settings (dict)
            The shipped settings (spline basis).

        Returns
        -------
        None
        """
        n_lags = 40
        settings = day_holdout(settings)
        cohort = synthetic_cohort(seed=0, planted=True, n_lags=n_lags)
        artifact = fit_control_models(cohort, ["noise_a", "signal"], settings, n_lags)
        block = settings["nested_vocal_decoding"]["manifold_control"]
        n_splines = block["temporal_basis"]["n_splines"]
        basis, _effective = manifold_control_basis(settings, n_lags)
        assert artifact["manifold_control"] == block
        assert artifact["n_columns_per_feature"] == n_splines
        cosine = np.cos(2.0 * np.pi * cohort["positions"][:, 0])
        signal_mean = cohort["design"][:, 0:n_lags].astype(np.float64).mean(axis=1)
        for session, fold in artifact["coefficients"].items():
            day = session[:8]
            assert fold["coef"].shape == (2 * n_splines, 4)
            train = cohort["days"] != day
            slope = np.polyfit(signal_mean[train], cosine[train], 1)[0]
            signal_filter = basis @ fold["coef"][n_splines:, 0]
            noise_filter = basis @ fold["coef"][:n_splines, 0]
            assert slope < -0.5
            assert signal_filter.sum() == pytest.approx(slope, rel=0.1)
            assert np.abs(noise_filter).max() < 0.1 * np.abs(signal_filter).max()
            assert artifact["per_day"][day]["behavior"] > artifact["per_day"][day]["no_behavior"]

    def test_predictions_project_the_unit_block_and_reproduce_the_folds(self, settings: dict) -> None:
        """
        Description
        -----------
        ``control_predictions`` receives a unit's histories at full lag, projects them onto the basis and
        applies the stored coefficients; on the cohort's own rows it must reproduce each fold's held-out
        predictions exactly.

        Parameters
        ----------
        settings (dict)
            The shipped settings (spline basis).

        Returns
        -------
        None
        """
        n_lags = 40
        cohort = synthetic_cohort(seed=1, planted=True, n_lags=n_lags)
        artifact = fit_control_models(cohort, ["signal", "noise_b"], settings, n_lags)
        columns = feature_columns(cohort["feature_names"], ["signal", "noise_b"], n_lags)
        stored = artifact["held_out_predictions"]["predicted_positions"]
        for session in SYNTHETIC_SESSIONS:
            rows = cohort["sessions"] == session
            predicted = control_predictions(artifact, cohort["sessions"][rows], cohort["design"][rows][:, columns],
                                            settings)
            np.testing.assert_allclose(predicted, stored[rows], atol=1e-9)
        # several sessions at once, in any order, each row from its own fold
        shuffled = np.random.default_rng(0).permutation(cohort["sessions"].size)
        predicted = control_predictions(artifact, cohort["sessions"][shuffled], cohort["design"][shuffled][:, columns],
                                        settings)
        np.testing.assert_allclose(predicted, stored[shuffled], atol=1e-9)

    def test_a_control_fitted_under_another_basis_is_refused(self, settings: dict, tmp_path) -> None:
        """
        Description
        -----------
        A control's basis and penalties are part of what it predicts. A raw-lag artifact must be refused
        under the spline settings by ``load_control_model`` (and its coefficients by
        ``control_predictions``), and must load under raw-lag settings; an artifact written before the
        basis was a setting carries no ``manifold_control`` record and is refused the same way.

        Parameters
        ----------
        settings (dict)
            The shipped settings (spline basis).
        tmp_path (pathlib.Path)
            Where the artifacts are written.

        Returns
        -------
        None
        """
        n_lags = 40
        cohort = synthetic_cohort(seed=0, planted=True, n_lags=n_lags)
        raw_settings = raw_lag(copy.deepcopy(settings))
        artifact = fit_control_models(cohort, ["signal"], raw_settings, n_lags)
        path = tmp_path / "control.pkl"
        write_control_model(artifact, str(path))
        for candidate in (settings, raw_settings):
            candidate["paths"]["behavior_control_model_path"]["manifold"] = str(path)
            candidate["nested_vocal_decoding"]["reduced_model_features"]["manifold"] = ["signal"]
        with pytest.raises(ValueError, match="lag basis and penalties"):
            load_control_model(settings, "manifold")
        with pytest.raises(ValueError, match="do not fit the settings' lag basis"):
            control_predictions(artifact, np.full(5, SYNTHETIC_SESSIONS[0]), cohort["design"][:5, :n_lags], settings)
        assert load_control_model(raw_settings, "manifold")["features"] == ["signal"]
        legacy = {key: value for key, value in artifact.items() if key != "manifold_control"}
        write_control_model(legacy, str(path))
        with pytest.raises(ValueError, match="raw frame lags, before the lag basis was a setting"):
            load_control_model(settings, "manifold")


class TestLoadControlModel:
    """A control out of step with its settings changes every added score and no reported value."""

    def test_drifted_features_raise(self, settings: dict, artifact: dict, tmp_path) -> None:
        """A stored control whose features differ from the settings' reduced-model features must raise
        ``ValueError`` ("behavior control drift") instead of being applied."""
        path = tmp_path / "control.pkl"
        write_control_model(artifact, str(path))
        settings["paths"]["behavior_control_model_path"]["manifold"] = str(path)
        settings["nested_vocal_decoding"]["reduced_model_features"]["manifold"] = ["nose-nose"]
        with pytest.raises(ValueError, match="behavior control drift"):
            load_control_model(settings, "manifold")

    def test_matching_features_load(self, settings: dict, artifact: dict, tmp_path) -> None:
        """A stored control whose features match the settings must load and return those features, so the
        drift guard does not refuse a valid control."""
        path = tmp_path / "control.pkl"
        write_control_model(artifact, str(path))
        settings["paths"]["behavior_control_model_path"]["manifold"] = str(path)
        settings["nested_vocal_decoding"]["reduced_model_features"]["manifold"] = list(
            artifact["features"])
        assert load_control_model(settings, "manifold")["features"] == artifact["features"]

    def test_the_control_is_written_into_a_directory_that_does_not_exist_yet(self, artifact: dict,
                                                                              tmp_path) -> None:
        """
        Description
        -----------
        The artifact's destination sits several directory levels below anything that exists, as a fresh
        results tree does; writing must create every missing parent and the pickle must load back equal
        to what was written.

        Parameters
        ----------
        artifact (dict)
            The two-feature control fixture.
        tmp_path (pathlib.Path)
            Root under which the missing directories are created.

        Returns
        -------
        None
        """
        path = tmp_path / "results" / "behavior" / "control.pkl"
        write_control_model(artifact, str(path))
        with path.open("rb") as handle:
            loaded = pickle.load(handle)
        assert loaded["features"] == artifact["features"]
        np.testing.assert_array_equal(loaded["coefficients"]["20250919_120000"]["coef"],
                                      artifact["coefficients"]["20250919_120000"]["coef"])

    def test_a_control_fitted_under_other_training_weights_is_refused(self, settings: dict, artifact: dict,
                                                                     tmp_path) -> None:
        """
        Description
        -----------
        The rows each fold was trained on are part of what the control predicts. A control fitted under
        the day construction must be refused when the settings weight the same day's sessions, naming both
        weightings; one written before the weights were a setting carries no record and is refused the
        same way; and under settings that match it loads.

        Parameters
        ----------
        settings (dict)
            The shipped settings.
        artifact (dict)
            The two-feature control fixture.
        tmp_path (pathlib.Path)
            Where the artifacts are written.

        Returns
        -------
        None
        """
        path = tmp_path / "control.pkl"
        settings["paths"]["behavior_control_model_path"]["manifold"] = str(path)
        settings["nested_vocal_decoding"]["reduced_model_features"]["manifold"] = list(artifact["features"])
        write_control_model({**artifact, "training_weights": {"same_day": 0.0, "other_days": 1.0}}, str(path))
        with pytest.raises(ValueError, match=r"training weights \{'same_day': 0.0, 'other_days': 1.0\}.*"
                                             r"control_training_weights.manifold = \{'same_day': 10.0"):
            load_control_model(settings, "manifold")
        legacy = {key: value for key, value in artifact.items() if key != "training_weights"}
        write_control_model(legacy, str(path))
        with pytest.raises(ValueError, match="before the training weights were a setting"):
            load_control_model(settings, "manifold")
        write_control_model(artifact, str(path))
        assert load_control_model(settings, "manifold")["training_weights"] == artifact["training_weights"]
        day_holdout(settings)
        with pytest.raises(ValueError, match="training weights"):
            load_control_model(settings, "manifold")

    def test_a_missing_control_names_the_dispatcher(self, settings: dict, tmp_path) -> None:
        """A missing control file must raise ``FileNotFoundError`` naming the behavior-control dispatcher, so the
        reader knows which job produces it."""
        settings["paths"]["behavior_control_model_path"]["manifold"] = str(
            tmp_path / "absent.pkl")
        with pytest.raises(FileNotFoundError, match="behavior-control dispatcher"):
            load_control_model(settings, "manifold")


class TestReducedModelFeaturesRepoint:
    """Either artifact shape may define the feature set, and both are checked against the freeze.

    A behavioral selection's FEATURE SET is adopted while its COEFFICIENTS never are -- the control
    is always refitted in domain, which is what the non-transferring fitted map requires. So the
    reader accepts both shapes and the drift assertion is what guards meaning, not the schema.
    """

    def test_a_behavioral_selection_feature_set_is_adopted(self, settings: dict,
                                                            tmp_path) -> None:
        """The selected set is the `final_model_features` of the one step that carries it -- here the
        last step, which was accepted, so its `current_features` (the model BEFORE its winner) lacks
        the last feature and must not be read."""
        path = tmp_path / "behavioral.pkl"
        chosen = ["allo_yaw-head", "self.neck_elevation", "head-head"]
        path.write_bytes(pickle.dumps({"steps": [
            {"selected_feature": chosen[0], "current_features": []},
            {"selected_feature": chosen[1], "current_features": chosen[:1]},
            {"selected_feature": chosen[2], "current_features": chosen[:2],
             "final_model_features": chosen}]}))
        settings["paths"]["behavior_selection_result_path"]["manifold"] = str(path)
        settings["nested_vocal_decoding"]["reduced_model_features"]["manifold"] = chosen
        assert reduced_model_features(settings, "manifold") == chosen

    def test_a_behavioral_selection_is_still_drift_checked(self, settings: dict,
                                                            tmp_path) -> None:
        """Adopting a feature set must not let a re-selection silently redefine the control."""
        path = tmp_path / "behavioral.pkl"
        path.write_bytes(pickle.dumps({"steps": [{"current_features": [],
                                                  "final_model_features": ["head-head"]}]}))
        settings["paths"]["behavior_selection_result_path"]["manifold"] = str(path)
        settings["nested_vocal_decoding"]["reduced_model_features"]["manifold"] = ["nose-nose"]
        with pytest.raises(ValueError, match="behavior selection drift"):
            reduced_model_features(settings, "manifold")

    @pytest.mark.parametrize("n_carriers", [0, 2])
    def test_a_selection_without_exactly_one_result_step_is_refused(self, settings: dict, tmp_path,
                                                                     n_carriers: int) -> None:
        """
        Description
        -----------
        A behavioral selection writes ``final_model_features`` to exactly one step. None (an
        unfinished run) or two (an ambiguous file) must raise rather than guess which list is meant.

        Parameters
        ----------
        settings (dict)
            The shipped settings.
        tmp_path (pathlib.Path)
            Where the fake selection is written.
        n_carriers (int)
            How many steps carry ``final_model_features``.

        Returns
        -------
        None
        """
        steps = [{"current_features": []}, {"current_features": ["head-head"]}]
        for step in steps[:n_carriers]:
            step["final_model_features"] = ["head-head"]
        path = tmp_path / "behavioral.pkl"
        path.write_bytes(pickle.dumps({"steps": steps}))
        settings["paths"]["behavior_selection_result_path"]["manifold"] = str(path)
        with pytest.raises(ValueError, match="carrying 'final_model_features'"):
            reduced_model_features(settings, "manifold")

    def test_an_unrecognized_artifact_is_refused(self, settings: dict, tmp_path) -> None:
        """Neither shape present would otherwise raise an unhelpful KeyError deep in the reader."""
        path = tmp_path / "mystery.pkl"
        path.write_bytes(pickle.dumps({"something_else": ["a"]}))
        settings["paths"]["behavior_selection_result_path"]["manifold"] = str(path)
        with pytest.raises(ValueError, match="neither a cohort selection result"):
            reduced_model_features(settings, "manifold")

    def test_a_cohort_selection_is_read_and_checked(self, settings: dict, tmp_path) -> None:
        """A cohort selection result's ``selected_features`` must be read and, when it matches the frozen
        settings list, returned unchanged."""
        path = tmp_path / "selection.pkl"
        chosen = ["nose-nose", "other.speed", "allo_yaw-nose"]
        path.write_bytes(pickle.dumps({"selected_features": chosen}))
        settings["paths"]["behavior_selection_result_path"]["manifold"] = str(path)
        settings["nested_vocal_decoding"]["reduced_model_features"]["manifold"] = chosen
        assert reduced_model_features(settings, "manifold") == chosen

    def test_drift_between_file_and_settings_raises(self, settings: dict, tmp_path) -> None:
        """Freezing alone lets the control drift; reading alone lets a re-run redefine the claim."""
        path = tmp_path / "selection.pkl"
        path.write_bytes(pickle.dumps({"selected_features": ["nose-nose"]}))
        settings["paths"]["behavior_selection_result_path"]["manifold"] = str(path)
        settings["nested_vocal_decoding"]["reduced_model_features"]["manifold"] = ["other.speed"]
        with pytest.raises(ValueError, match="behavior selection drift"):
            reduced_model_features(settings, "manifold")


class TestSessionVocalizationDesign:
    """The control trains on EXACTLY the rows the per-unit analysis scores: the analyzed vocalization set
    of the configured emitter, guarded against intrusions by the guard set, with every history ending at
    the frame before onset -- the frame the nested decoding builds the unit-side histories at."""

    SESSION, FPS, N_FRAMES = "20250101_000000", 10.0, 2000

    def _write(self, root: pathlib.Path, usvs: list, first_coordinates: list | None = None) -> None:
        """
        Description
        -----------
        Write a session's tracking-H5 header (``male``/``female`` tracks) and a USV summary carrying the
        torus-position, region and classifier columns the control reads.

        Parameters
        ----------
        root (pathlib.Path)
            The data root.
        usvs (list[tuple])
            ``(start, stop, emitter, noise, squeak)`` per row.
        first_coordinates (list | None)
            The ``qlvm1`` value per row (NaN marks a missing position); None writes 0.2 on every row.

        Returns
        -------
        None
            The files are written to disk.
        """
        video_dir = root / self.SESSION / "video" / f"{self.SESSION}_cam"
        video_dir.mkdir(parents=True)
        with h5py.File(video_dir / f"{self.SESSION}_points3d_translated_rotated_metric.h5", "w") as handle:
            handle["tracks"] = np.zeros((self.N_FRAMES, 2, 15, 3), dtype=np.float64)
            handle["recording_frame_rate"] = self.FPS
            handle.create_dataset("track_names", data=np.array([b"male", b"female"], dtype="S6"))
        audio_dir = root / self.SESSION / "audio"
        audio_dir.mkdir(parents=True)
        pls.DataFrame({"usv_id": list(range(len(usvs))),
                       "start": [row[0] for row in usvs], "stop": [row[1] for row in usvs],
                       "emitter": [row[2] for row in usvs],
                       "qlvm1": [0.2] * len(usvs) if first_coordinates is None else first_coordinates,
                       "qlvm2": [0.4] * len(usvs),
                       "qlvm_category": [1.0] * len(usvs),
                       "noise": [row[3] for row in usvs], "squeak": [row[4] for row in usvs],
                       }).write_csv(audio_dir / f"{self.SESSION}_usv_summary.csv")

    def _design(self, monkeypatch, tmp_path, settings: dict, emitter: str) -> dict:
        """
        Description
        -----------
        Run ``session_vocalization_design`` on the synthetic session with a one-feature kinematic series
        equal to the frame index, so a design column reveals the frame it was read at.

        Parameters
        ----------
        monkeypatch (pytest.MonkeyPatch)
            Patches the kinematic loader.
        tmp_path (pathlib.Path)
            The data root.
        settings (dict)
            The shipped settings, adjusted in place for the synthetic session.
        emitter (str)
            ``vocalizations.vocal_emitter``.

        Returns
        -------
        block (dict)
            As ``session_vocalization_design`` returns it.
        """
        self._write(tmp_path, [(50.0, 50.1, "male", False, False),
                               (60.0, 60.1, "male", True, False),     # noise: never a vocalization
                               (70.0, 70.1, "male", False, True),     # squeak: a different vocal type
                               (80.0, 80.1, "female", False, False),
                               (99.97, 99.99, "male", True, False),   # noise just before 100 s
                               (100.0, 100.1, "male", False, False)])
        settings["paths"]["data_root"] = str(tmp_path)
        settings["cohort"]["min_emitter_usvs_per_session"] = 1
        settings["vocalizations"]["vocal_emitter"] = emitter
        frames = pls.DataFrame({"f": np.arange(self.N_FRAMES, dtype=np.float64)})
        monkeypatch.setattr(control_module, "build_zscored_feature_frames",
                            lambda **_kwargs: ({self.SESSION: frames}, {self.SESSION: self.FPS}, {}, {}))
        return session_vocalization_design(str(tmp_path / self.SESSION), settings, 5)

    def test_noise_and_squeak_rows_are_not_trained_on(self, monkeypatch, tmp_path, settings: dict) -> None:
        """
        Repro basis: the control read the raw summary, so a noise row and a squeak row became training
        rows, and a noise row vetoed the vocalization after it as an "intrusion". It now keeps exactly
        the analyzed set (no noise, no squeaks), guarded by the guard set (no noise).
        """
        block = self._design(monkeypatch, tmp_path, settings, "self")
        np.testing.assert_allclose(block["vocalization_start"], [50.0, 100.0])
        assert block["n_kept"] == 2

    def test_vocal_emitter_all_trains_on_every_emitter(self, monkeypatch, tmp_path, settings: dict) -> None:
        """``'all'`` means no emitter filter; it used to index the empty name list and raise."""
        block = self._design(monkeypatch, tmp_path, settings, "all")
        np.testing.assert_allclose(block["vocalization_start"], [50.0, 80.0, 100.0])

    def test_the_history_ends_at_the_frame_the_nested_decoding_applies_it_at(
            self, monkeypatch, tmp_path, settings: dict) -> None:
        """The fit anchors are ``onset_history_anchor_frames`` -- the frame before onset -- the same frames
        ``nested_design`` builds the unit-side histories at."""
        block = self._design(monkeypatch, tmp_path, settings, "self")
        expected = onset_history_anchor_frames(block["vocalization_start"], self.FPS)
        np.testing.assert_array_equal(expected, [499, 999])
        np.testing.assert_allclose(block["design"][:, -1], expected)

    def test_every_filter_boundary_and_the_returned_block(self, monkeypatch, tmp_path, settings: dict) -> None:
        """
        Description
        -----------
        One session built so that each filter decides exactly one row at its boundary. The recorded male
        emits six analyzed vocalizations and the per-session minimum is set to exactly six, so the session
        must be kept (the minimum is inclusive). With ``n_lags = 500`` at 10 fps and a kinematic series of
        1,000 frames (the frame index, with frame 10 missing):

        - 49.90 s (anchor 498): one frame short of a full history -- dropped;
        - 50.00 s (anchor 499 = ``n_lags - 1``): exactly a full history -- KEPT;
        - 60.00 s: its ``qlvm1`` is missing -- dropped, and ONLY that row;
        - 70.12 s: a female vocalization (70.00-70.10 s) overlaps its 0.05 s pre-window [70.07, 70.12) --
          dropped as intruded;
        - 90.00 s (anchor 899): a female vocalization ENDS exactly at its window opening (89.95 s), which
          touches but does not overlap the window -- KEPT;
        - 100.10 s (anchor 1000 = the series length): its history would end past the session -- dropped.

        The kinematic loader must be asked for exactly this session, the configured kinematic features and
        the recorded animal (the first track). The returned block must carry exactly the documented keys:
        the session id, a float32 design whose last column is each kept anchor and whose frame-10 column is
        0 (a missing kinematic sample is filled with zero), the kept positions and regions, the feature
        names, the count and the onsets.

        Parameters
        ----------
        monkeypatch (pytest.MonkeyPatch)
            Patches the kinematic loader with a strict fake.
        tmp_path (pathlib.Path)
            The data root.
        settings (dict)
            The shipped settings, adjusted for the synthetic session.

        Returns
        -------
        None
        """
        nan = float("nan")
        rows = [(49.9, 49.92, "male", False, False, 0.2), (50.0, 50.1, "male", False, False, 0.3),
                (60.0, 60.1, "male", False, False, nan), (70.0, 70.1, "female", False, False, 0.2),
                (70.12, 70.2, "male", False, False, 0.2), (89.9, 89.95, "female", False, False, 0.2),
                (90.0, 90.1, "male", False, False, 0.6), (100.1, 100.2, "male", False, False, 0.2)]
        self._write(tmp_path, [row[:5] for row in rows], first_coordinates=[row[5] for row in rows])
        settings["paths"]["data_root"] = str(tmp_path)
        settings["cohort"]["min_emitter_usvs_per_session"] = 6
        settings["vocalizations"]["vocal_emitter"] = "self"
        series = np.arange(1000, dtype=np.float64)
        series[10] = np.nan
        frames = pls.DataFrame({"f": series})
        session_directory = str(tmp_path / self.SESSION)

        def strict_loader(*, session_dirs: list, kinematic_features: object, recorded_mouse_id: str) -> tuple:
            """
            Description
            -----------
            Keyword-only stand-in for ``build_zscored_feature_frames`` that checks what it is asked for and
            returns the one-feature frame-index series.

            Parameters
            ----------
            session_dirs (list)
                Must be exactly ``[session_directory]``.
            kinematic_features (object)
                Must be the settings' ``kinematic_features`` block.
            recorded_mouse_id (str)
                Must be ``"male"``, the first track.

            Returns
            -------
            loaded (tuple)
                ``(frames, camera_fps, names, suffixes)`` keyed by the session id.
            """
            assert session_dirs == [session_directory]
            assert kinematic_features == settings["kinematic_features"]
            assert recorded_mouse_id == "male"
            return {self.SESSION: frames}, {self.SESSION: self.FPS}, {}, {}

        monkeypatch.setattr(control_module, "build_zscored_feature_frames", strict_loader)
        block = session_vocalization_design(session_directory, settings, 500)
        assert set(block) == {"session_id", "design", "positions", "regions", "feature_names", "n_kept",
                              "vocalization_start"}
        assert block["session_id"] == self.SESSION
        np.testing.assert_allclose(block["vocalization_start"], [50.0, 90.0])
        assert block["n_kept"] == 2
        assert block["design"].dtype == np.float32
        assert block["design"].shape == (2, 500)
        np.testing.assert_array_equal(block["design"][:, -1], [499.0, 899.0])
        assert block["design"][0, 10] == 0.0
        np.testing.assert_allclose(block["positions"], [[0.3, 0.4], [0.6, 0.4]])
        np.testing.assert_array_equal(block["regions"], [1.0, 1.0])
        assert block["feature_names"] == ["f"]

    def _write_tracking_only(self, root: pathlib.Path, track_names: list) -> None:
        """
        Description
        -----------
        Write ONLY the session's tracking-H5 header, with as many tracks as ``track_names`` names and no
        USV summary, for the skip paths that are decided before (or by) the summary read.

        Parameters
        ----------
        root (pathlib.Path)
            The data root.
        track_names (list[bytes])
            The ``track_names`` to store, one per tracked animal.

        Returns
        -------
        None
            The file is written to disk.
        """
        video_dir = root / self.SESSION / "video" / f"{self.SESSION}_cam"
        video_dir.mkdir(parents=True)
        with h5py.File(video_dir / f"{self.SESSION}_points3d_translated_rotated_metric.h5", "w") as handle:
            handle["tracks"] = np.zeros((self.N_FRAMES, len(track_names), 15, 3), dtype=np.float64)
            handle["recording_frame_rate"] = self.FPS
            handle.create_dataset("track_names", data=np.array(track_names, dtype="S6"))

    def test_a_session_without_exactly_two_animals_is_skipped(self, tmp_path, settings: dict) -> None:
        """
        Description
        -----------
        The emitter mapping needs a recorded animal and ONE partner, so a three-animal session must come
        back as a skip whose reason names the track count, before any summary is read (none exists here,
        so reaching the summary read would raise a different reason).

        Parameters
        ----------
        tmp_path (pathlib.Path)
            The data root.
        settings (dict)
            The shipped settings, pointed at the synthetic data root.

        Returns
        -------
        None
        """
        self._write_tracking_only(tmp_path, [b"male", b"female", b"third"])
        settings["paths"]["data_root"] = str(tmp_path)
        block = session_vocalization_design(str(tmp_path / self.SESSION), settings, 5)
        assert block == {"session_id": self.SESSION, "reason": "3 tracked animals"}

    def test_a_session_without_a_summary_is_skipped_not_raised(self, tmp_path, settings: dict) -> None:
        """
        Description
        -----------
        A session with tracking but no USV summary is a property of that one session, so it must be
        skipped with the loader's ``FileNotFoundError`` message as the reason rather than abort the
        cohort assembly.

        Parameters
        ----------
        tmp_path (pathlib.Path)
            The data root.
        settings (dict)
            The shipped settings, pointed at the synthetic data root.

        Returns
        -------
        None
        """
        self._write_tracking_only(tmp_path, [b"male", b"female"])
        settings["paths"]["data_root"] = str(tmp_path)
        block = session_vocalization_design(str(tmp_path / self.SESSION), settings, 5)
        assert set(block) == {"session_id", "reason"}
        assert block["reason"].startswith("usv_summary not found")

    def test_a_summary_missing_the_configured_columns_raises(self, tmp_path, settings: dict) -> None:
        """
        Description
        -----------
        A summary lacking a configured torus column hits every session alike, so it must RAISE a
        ``KeyError`` naming exactly the absent column and the two settings to reconcile, instead of being
        skipped (which is how this control once went silently unfitted).

        Parameters
        ----------
        tmp_path (pathlib.Path)
            The data root; the summary is rewritten without ``qlvm2``.
        settings (dict)
            The shipped settings, pointed at the synthetic data root.

        Returns
        -------
        None
        """
        self._write(tmp_path, [(50.0, 50.1, "male", False, False)])
        summary = tmp_path / self.SESSION / "audio" / f"{self.SESSION}_usv_summary.csv"
        pls.read_csv(summary).drop("qlvm2").write_csv(summary)
        settings["paths"]["data_root"] = str(tmp_path)
        with pytest.raises(KeyError, match=re.escape("usv_summary lacks ['qlvm2']")):
            session_vocalization_design(str(tmp_path / self.SESSION), settings, 5)

    def test_too_few_emitter_vocalizations_are_skipped_with_the_count(self, tmp_path, settings: dict) -> None:
        """
        Description
        -----------
        The session carries four male rows, of which one is noise and one a squeak, plus one female row,
        so exactly two analyzed vocalizations from the recorded male remain. A per-session minimum of
        three must skip it with the reason ``"2 emitter vocalizations"`` -- the count AFTER the analyzed-set
        and emitter filters, not the raw row count (5) -- and before any kinematics are loaded (none are
        patched here, so loading them would fail).

        Parameters
        ----------
        tmp_path (pathlib.Path)
            The data root.
        settings (dict)
            The shipped settings, pointed at the synthetic data root with a minimum of 3.

        Returns
        -------
        None
        """
        self._write(tmp_path, [(50.0, 50.1, "male", False, False),
                               (60.0, 60.1, "male", True, False),
                               (70.0, 70.1, "male", False, True),
                               (80.0, 80.1, "female", False, False),
                               (100.0, 100.1, "male", False, False)])
        settings["paths"]["data_root"] = str(tmp_path)
        settings["cohort"]["min_emitter_usvs_per_session"] = 3
        settings["vocalizations"]["vocal_emitter"] = "self"
        block = session_vocalization_design(str(tmp_path / self.SESSION), settings, 5)
        assert block == {"session_id": self.SESSION, "reason": "2 emitter vocalizations"}

    def test_a_history_longer_than_any_onset_leaves_nothing(
            self, monkeypatch, tmp_path, settings: dict) -> None:
        """
        Description
        -----------
        The surviving onsets sit at anchor frames 499 and 999; a 2,000-frame history therefore runs off the
        start of the session for both, so nothing survives and the session is skipped with that reason
        rather than ``lagged_design`` raising on a negative start index.

        Parameters
        ----------
        monkeypatch (pytest.MonkeyPatch)
            Patches the kinematic loader.
        tmp_path (pathlib.Path)
            The data root.
        settings (dict)
            The shipped settings, adjusted for the synthetic session.

        Returns
        -------
        None
        """
        self._write(tmp_path, [(50.0, 50.1, "male", False, False), (100.0, 100.1, "male", False, False)])
        settings["paths"]["data_root"] = str(tmp_path)
        settings["cohort"]["min_emitter_usvs_per_session"] = 1
        frames = pls.DataFrame({"f": np.arange(self.N_FRAMES, dtype=np.float64)})
        monkeypatch.setattr(control_module, "build_zscored_feature_frames",
                            lambda **_kwargs: ({self.SESSION: frames}, {self.SESSION: self.FPS}, {}, {}))
        block = session_vocalization_design(str(tmp_path / self.SESSION), settings, self.N_FRAMES)
        assert block == {"session_id": self.SESSION, "reason": "no vocalization survives the filters"}


class TestLegacyCountKeys:
    """The stored count was renamed from ``n_calls`` to ``n_vocalizations``; older artifacts still read."""

    def test_an_old_artifact_is_read_under_the_new_names(self, settings: dict, artifact: dict,
                                                       tmp_path) -> None:
        """A control written before the rename (``n_calls`` at the top level and per day) loads with
        ``n_vocalizations`` in both places and no ``n_calls`` left."""
        old = {**artifact, "n_calls": 120, "per_day": {"20250919": {"n_calls": 120, "behavior": -3.4,
                                                                     "no_behavior": -3.5}}}
        path = tmp_path / "control.pkl"
        write_control_model(old, str(path))
        settings["paths"]["behavior_control_model_path"]["manifold"] = str(path)
        settings["nested_vocal_decoding"]["reduced_model_features"]["manifold"] = list(
            artifact["features"])
        loaded = load_control_model(settings, "manifold")
        assert loaded["n_vocalizations"] == 120
        assert loaded["per_day"]["20250919"]["n_vocalizations"] == 120
        assert "n_calls" not in loaded
        assert "n_calls" not in loaded["per_day"]["20250919"]

    def test_a_current_record_passes_through_unchanged_and_unmutated(self) -> None:
        """A record already on the new names is returned equal, and the input is never mutated."""
        record = {"n_vocalizations": 5, "per_day": {"d": {"n_vocalizations": 5}}}
        assert upgrade_legacy_counts(record) == record
        legacy = {"n_calls": 7}
        upgrade_legacy_counts(legacy)
        assert legacy == {"n_calls": 7}


class RecordingEstimator:
    """
    Description
    -----------
    A stand-in for the control estimator that RECORDS what each fold was fitted and asked to predict.

    The day holdout is the property under test, and it is invisible in a real estimator's output. This
    one stores, per instance, the rows it was trained on (read back from a design column that carries
    each USV's row index), the sample weights it received, and the rows it predicted; it predicts the
    plain mean of its training positions, so the expected held-out prediction for a day is computable by
    hand as the mean over the OTHER days.

    Parameters
    ----------
    n_features (int)
        Feature count the caller derived from the design; recorded for the test.
    n_lags (int)
        Lag count the caller passed; recorded for the test.
    registry (list)
        Shared list every new instance appends itself to.

    Returns
    -------
    estimator (RecordingEstimator)
        An unfitted recorder.
    """

    def __init__(self, n_features: int, n_lags: int, registry: list) -> None:
        """
        Description
        -----------
        Record the shape arguments and register the instance.

        Parameters
        ----------
        n_features (int)
            Feature count the caller derived from the design.
        n_lags (int)
            Lag count the caller passed.
        registry (list)
            Shared list this instance appends itself to.

        Returns
        -------
        None
        """
        self.shape = (n_features, n_lags)
        self.train_rows = None
        self.test_rows = None
        self.sample_weight = None
        self.mean_position = None
        self.snap = None
        registry.append(self)

    def fit(self, design: np.ndarray, positions: np.ndarray, sample_weight: np.ndarray) -> RecordingEstimator:
        """
        Description
        -----------
        Store the training rows (design column 0 holds each USV's row index), the weights, and the mean
        training position.

        Parameters
        ----------
        design (np.ndarray)
            Training design; column 0 is the row index.
        positions (np.ndarray)
            ``(n_train, 2)`` training positions.
        sample_weight (np.ndarray)
            Per-row training weights.

        Returns
        -------
        self (RecordingEstimator)
            The fitted recorder.
        """
        self.train_rows = design[:, 0].astype(np.int64)
        self.sample_weight = np.asarray(sample_weight, dtype=np.float64)
        self.mean_position = positions.mean(axis=0)
        return self

    def predict(self, design: np.ndarray, snap: bool) -> np.ndarray:
        """
        Description
        -----------
        Store the predicted rows and the ``snap`` flag, and predict the mean training position for every
        row.

        Parameters
        ----------
        design (np.ndarray)
            Test design; column 0 is the row index.
        snap (bool)
            The caller's snap flag; recorded so the test can confirm predictions are unsnapped.

        Returns
        -------
        predicted (np.ndarray)
            ``(n_test, 2)`` copies of the mean training position.
        """
        self.test_rows = design[:, 0].astype(np.int64)
        self.snap = snap
        return np.tile(self.mean_position, (design.shape[0], 1))


class TestHeldOutBySession:
    """Every session is predicted exactly once, by a model that never saw it, from the rows its weights name."""

    @pytest.fixture
    def settings(self, settings: dict) -> dict:
        """The shipped settings with the torus control on raw frame lags: the synthetic cohorts carry
        two-frame histories, which cannot carry the shipped 20-spline basis."""
        return raw_lag(settings)

    DAYS: ClassVar[np.ndarray] = np.array(["20250103"] * 3 + ["20250101"] * 4 + ["20250102"] * 5)
    SESSIONS: ClassVar[np.ndarray] = np.array(["20250103_a", "20250103_a", "20250103_b",
                                               "20250101_a", "20250101_a", "20250101_b", "20250101_b",
                                               "20250102_a", "20250102_a", "20250102_a", "20250102_b", "20250102_b"])
    REGIONS: ClassVar[np.ndarray] = np.array([1.0, 2.0, 1.0, 1.0, 1.0, 2.0, 1.0, 1.0, 2.0, 1.0, 1.0, 1.0])

    def _recorded_folds(self, monkeypatch, settings: dict, same_day: float, other_days: float) -> tuple:
        """
        Description
        -----------
        Run ``held_out_by_session`` on the twelve-row, three-day, six-session layout above with the
        recording estimator in place of the real one, and return the predictions with the recorded folds.

        Parameters
        ----------
        monkeypatch (pytest.MonkeyPatch)
            Replaces ``control_estimator`` with the recorder factory.
        settings (dict)
            The settings handed through to the function.
        same_day (float)
            Weight of the predicted session's day's other rows.
        other_days (float)
            Weight of the other days' rows.

        Returns
        -------
        predicted, registry (tuple)
            The held-out predictions and the list of recorders, one per fit.
        """
        n_rows = self.DAYS.size
        design = np.column_stack([np.arange(n_rows, dtype=np.float64), np.zeros(n_rows),
                                  np.zeros(n_rows), np.zeros(n_rows)])
        positions = np.column_stack([np.linspace(0.05, 0.6, n_rows), np.linspace(0.3, 0.4, n_rows)])
        registry: list = []
        monkeypatch.setattr(control_module, "control_estimator",
                            lambda n_features, n_lags, _settings, _basis, _block: RecordingEstimator(
                                n_features, n_lags, registry))
        predicted = held_out_by_session(design, positions, self.REGIONS, self.DAYS, self.SESSIONS, settings,
                                        2, same_day, other_days)
        return predicted, registry, positions

    def test_the_day_construction_fits_once_per_day_on_the_other_days(self, monkeypatch, settings: dict) -> None:
        """
        Description
        -----------
        Under same-day weight 0 and other-days weight 1 every session of a day shares one training set, so
        the function must fit ONCE per day (three fits for six sessions), each fold's training rows exactly
        the rows of the other days and its test rows exactly the day's, train and test disjoint and the test
        sets partitioning every row once; the weights it receives are the cohort-wide
        inverse-region-frequency weights restricted to the training rows (computed on the whole cohort, not
        refitted per fold); the feature count passed is ``n_columns // n_lags`` and predictions are
        requested unsnapped; and each held-out row's prediction equals the hand-computed mean of the other
        days' positions.

        Parameters
        ----------
        monkeypatch (pytest.MonkeyPatch)
            Replaces ``control_estimator`` with the recorder factory.
        settings (dict)
            The shipped settings (unused by the recorder, passed through by the function).

        Returns
        -------
        None
        """
        predicted, registry, positions = self._recorded_folds(monkeypatch, settings, 0.0, 1.0)
        days = self.DAYS
        assert len(registry) == 3
        weights = inverse_region_frequency_weights(self.REGIONS)
        seen_test_rows = []
        for fold in registry:
            held_out_days = set(days[fold.test_rows])
            assert len(held_out_days) == 1
            held_out = held_out_days.pop()
            np.testing.assert_array_equal(fold.test_rows, np.flatnonzero(days == held_out))
            np.testing.assert_array_equal(fold.train_rows, np.flatnonzero(days != held_out))
            assert held_out not in set(days[fold.train_rows])
            np.testing.assert_allclose(fold.sample_weight, weights[fold.train_rows])
            assert fold.shape == (2, 2)
            assert fold.snap is False
            expected = positions[days != held_out].mean(axis=0)
            np.testing.assert_allclose(predicted[days == held_out], np.tile(expected, ((days == held_out).sum(), 1)))
            seen_test_rows.extend(fold.test_rows.tolist())
        assert sorted(seen_test_rows) == list(range(days.size))
        assert np.isfinite(predicted).all()

    def test_same_day_rows_carry_their_weight_and_the_session_is_left_out(self, monkeypatch,
                                                                         settings: dict) -> None:
        """
        Description
        -----------
        Under same-day weight 10 and other-days weight 1 (the shipped torus weights) every session gets its
        own fit: six fits, each trained on every row but the session's own, with sample weights equal to the
        inverse-region-frequency weights times 10 on the day's other rows and times 1 elsewhere, and
        predicting exactly the session's rows.

        Parameters
        ----------
        monkeypatch (pytest.MonkeyPatch)
            Replaces ``control_estimator`` with the recorder factory.
        settings (dict)
            The shipped settings.

        Returns
        -------
        None
        """
        predicted, registry, _positions = self._recorded_folds(monkeypatch, settings, 10.0, 1.0)
        assert len(registry) == 6
        weights = inverse_region_frequency_weights(self.REGIONS)
        for fold in registry:
            held_out = set(self.SESSIONS[fold.test_rows])
            assert len(held_out) == 1
            session = held_out.pop()
            np.testing.assert_array_equal(fold.test_rows, np.flatnonzero(session == self.SESSIONS))
            np.testing.assert_array_equal(fold.train_rows, np.flatnonzero(session != self.SESSIONS))
            same_day = self.DAYS[fold.train_rows] == session[:8]
            np.testing.assert_allclose(fold.sample_weight, weights[fold.train_rows] * np.where(same_day, 10.0, 1.0))
        assert sorted(np.concatenate([fold.test_rows for fold in registry]).tolist()) == list(range(self.DAYS.size))
        assert np.isfinite(predicted).all()

    def test_a_same_day_only_rule_trains_on_the_sibling_sessions_alone(self, monkeypatch, settings: dict) -> None:
        """
        Description
        -----------
        Under same-day weight 1 and other-days weight 0 (the shipped onset weights) a session is predicted
        from its day's other sessions only: six fits, each trained on exactly the same-day rows outside the
        session, at the plain inverse-region-frequency weights.

        Parameters
        ----------
        monkeypatch (pytest.MonkeyPatch)
            Replaces ``control_estimator`` with the recorder factory.
        settings (dict)
            The shipped settings.

        Returns
        -------
        None
        """
        _predicted, registry, _positions = self._recorded_folds(monkeypatch, settings, 1.0, 0.0)
        assert len(registry) == 6
        weights = inverse_region_frequency_weights(self.REGIONS)
        for fold in registry:
            session = self.SESSIONS[fold.test_rows[0]]
            expected = np.flatnonzero((session[:8] == self.DAYS) & (session != self.SESSIONS))
            np.testing.assert_array_equal(fold.train_rows, expected)
            np.testing.assert_allclose(fold.sample_weight, weights[fold.train_rows])

    def test_the_folds_are_what_the_estimators_receive(self) -> None:
        """
        Description
        -----------
        ``session_folds`` is the one place every control's training rows come from. On the twelve-row
        layout it must: share one fold between a day's sessions under the day construction and give each
        session its own otherwise; put a session's own rows in no training set; weight same-day and
        other-day rows as asked and drop rows at weight zero; order sessions by id; refuse a session with
        no training rows (a day's only session under the same-day-only rule), a session whose rows span
        two days, and arrays of unequal length.

        Returns
        -------
        None
        """
        by_day = session_folds(self.SESSIONS, self.DAYS, 0.0, 1.0)
        assert [fold["sessions"] for fold in by_day] == [["20250101_a", "20250101_b"], ["20250102_a", "20250102_b"],
                                                         ["20250103_a", "20250103_b"]]
        np.testing.assert_array_equal(by_day[0]["test_rows"], np.flatnonzero(self.DAYS == "20250101"))
        np.testing.assert_array_equal(by_day[0]["train_rows"], np.flatnonzero(self.DAYS != "20250101"))
        np.testing.assert_array_equal(by_day[0]["train_weights"], np.ones(8))

        weighted = session_folds(self.SESSIONS, self.DAYS, 3.0, 0.5)
        assert [fold["sessions"] for fold in weighted] == [[session] for session in sorted(set(self.SESSIONS))]
        for fold in weighted:
            session = fold["sessions"][0]
            assert session not in set(self.SESSIONS[fold["train_rows"]])
            assert set(self.SESSIONS[fold["test_rows"]]) == {session}
            np.testing.assert_allclose(
                fold["train_weights"], np.where(self.DAYS[fold["train_rows"]] == session[:8], 3.0, 0.5))

        with pytest.raises(ValueError, match="leaves no training rows"):
            session_folds(np.array(["20250101_a", "20250101_a", "20250102_a"]),
                          np.array(["20250101", "20250101", "20250102"]), 1.0, 0.0)
        with pytest.raises(ValueError, match="rows of 2 recording days"):
            session_folds(np.array(["s", "s"]), np.array(["20250101", "20250102"]), 1.0, 1.0)
        with pytest.raises(ValueError, match="row sessions for"):
            session_folds(np.array(["s", "s"]), np.array(["20250101"]), 1.0, 1.0)

    def test_the_weights_are_read_and_checked_per_target(self, settings: dict) -> None:
        """
        Description
        -----------
        ``training_weights`` returns the shipped pair for each target (torus 10 / 1, categories 0 / 1,
        onset 1 / 0), as floats, and refuses a negative weight, a non-finite one, two zeros, and an unknown
        target.

        Parameters
        ----------
        settings (dict)
            The shipped settings.

        Returns
        -------
        None
        """
        assert training_weights(settings, "manifold") == (10.0, 1.0)
        assert training_weights(settings, "multinomial") == (0.0, 1.0)
        assert training_weights(settings, "onset") == (1.0, 0.0)
        block = settings["nested_vocal_decoding"]["control_training_weights"]
        block["manifold"] = {"same_day": -1.0, "other_days": 1.0}
        with pytest.raises(ValueError, match=r"manifold\.same_day must be a finite non-negative number"):
            training_weights(settings, "manifold")
        block["manifold"] = {"same_day": 1.0, "other_days": float("nan")}
        with pytest.raises(ValueError, match="other_days must be a finite non-negative number"):
            training_weights(settings, "manifold")
        block["manifold"] = {"same_day": 0.0, "other_days": 0.0}
        with pytest.raises(ValueError, match="leaves every training row out"):
            training_weights(settings, "manifold")
        with pytest.raises(ValueError, match="behavior control target must be one of"):
            training_weights(settings, "categories")

    def test_a_planted_feature_is_predicted_out_of_session(self, settings: dict) -> None:
        """
        Description
        -----------
        With the real estimator on the planted synthetic cohort under the shipped torus weights, the
        held-out predictions from the full design must track the truth closely (median wrap-aware error
        under 0.03 torus units, against a noise sd of 0.02 and a signal range of 0.3), while predictions
        from an all-zero design -- the no-behavior baseline -- can only recover the training mean and so
        miss by far more (median error above 0.05, the mean absolute value of ``0.15 * U(-1, 1)`` being
        0.075). The held-out macro score must order the two the same way.

        Parameters
        ----------
        settings (dict)
            The shipped settings (closed-form ridge, so the fit is fast).

        Returns
        -------
        None
        """
        cohort = synthetic_cohort(seed=0, planted=True)
        same_day, other_days = training_weights(settings, "manifold")
        predicted = held_out_by_session(cohort["design"], cohort["positions"], cohort["regions"], cohort["days"],
                                        cohort["sessions"], settings, SYNTHETIC_N_LAGS, same_day, other_days)
        blank = held_out_by_session(np.zeros_like(cohort["design"][:, :SYNTHETIC_N_LAGS]), cohort["positions"],
                                    cohort["regions"], cohort["days"], cohort["sessions"], settings,
                                    SYNTHETIC_N_LAGS, same_day, other_days)
        assert np.median(circular_error(predicted, cohort["positions"])) < 0.03
        assert np.median(circular_error(blank, cohort["positions"])) > 0.05
        assert (pooled_macro(predicted, cohort["positions"], cohort["regions"], settings)
                > pooled_macro(blank, cohort["positions"], cohort["regions"], settings))

    def test_same_day_weighting_tracks_a_map_that_differs_between_days(self, settings: dict) -> None:
        """
        Description
        -----------
        The reason the torus control weights the same day's sessions: a behavior-to-position map that
        differs between days. Here the planted slope's SIGN alternates by day, so the cohort fit on the
        other days (same-day weight 0) learns a map that is wrong for every day, while a fit that weights
        the day's other session ten times (the shipped torus weights) follows that day's map and the
        same-day-only fit (the shipped onset weights) follows it alone. The median held-out error must
        therefore fall from the day construction to the weighted one to the same-day-only one, and the
        day construction must predict worse than no behavior while the weighted one predicts better.

        Parameters
        ----------
        settings (dict)
            The shipped settings.

        Returns
        -------
        None
        """
        cohort = synthetic_cohort(seed=2, planted=True, per_day=60)
        sign = np.where(np.isin(cohort["days"], SYNTHETIC_DAYS[::2]), 1.0, -1.0)
        cohort["positions"][:, 0] = (0.25 + sign * (cohort["positions"][:, 0] - 0.25)) % 1.0
        errors = {}
        for weights in ((0.0, 1.0), (10.0, 1.0), (1.0, 0.0)):
            predicted = held_out_by_session(cohort["design"], cohort["positions"], cohort["regions"],
                                            cohort["days"], cohort["sessions"], settings, SYNTHETIC_N_LAGS, *weights)
            errors[weights] = float(np.median(circular_error(predicted, cohort["positions"])))
        blank = held_out_by_session(np.zeros_like(cohort["design"][:, :SYNTHETIC_N_LAGS]), cohort["positions"],
                                    cohort["regions"], cohort["days"], cohort["sessions"], settings,
                                    SYNTHETIC_N_LAGS, 0.0, 1.0)
        no_behavior = float(np.median(circular_error(blank, cohort["positions"])))
        assert errors[(0.0, 1.0)] > no_behavior
        assert errors[(10.0, 1.0)] < no_behavior
        assert errors[(0.0, 1.0)] > errors[(10.0, 1.0)] > errors[(1.0, 0.0)]
        assert errors[(1.0, 0.0)] < 0.03


class TestFitControlModels:
    """The per-session fit must recover the planted map and report what it was fitted on."""

    @pytest.fixture
    def settings(self, settings: dict) -> dict:
        """The shipped settings with the torus control on raw frame lags (the synthetic cohorts carry
        two-frame histories, which cannot carry the shipped 20-spline basis) and on the day construction,
        whose folds the hand-computed answers below are written for; the shipped weights are tested in
        ``test_the_shipped_weights_give_each_session_its_own_weighted_fit``."""
        return day_holdout(raw_lag(settings))

    def test_the_planted_coefficient_is_recovered_in_every_fold(self, settings: dict) -> None:
        """
        Description
        -----------
        The first torus coordinate is ``0.25 + 0.15 * signal``, so its cosine embedding is
        ``-sin(0.3 * pi * signal)``: decreasing in ``signal``. Each fold's coefficients for the cosine output
        on the two ``signal`` lag columns are first-order-smoothed and must therefore be near-equal, and
        their SUM must match the slope of an ordinary least-squares line of that cosine on the mean of the
        two lag columns, fitted on the same training days (within 5%: the ridge and smoothness penalties
        shrink it only slightly at this sample size). The noise feature's cosine coefficients must be an
        order of magnitude smaller. The features are requested as ``["noise_a", "signal"]``, so the
        signal's coefficients must sit in ROWS 2-3 -- the requested order, not the cohort's.

        Parameters
        ----------
        settings (dict)
            The shipped settings.

        Returns
        -------
        None
        """
        cohort = synthetic_cohort(seed=0, planted=True)
        artifact = fit_control_models(cohort, ["noise_a", "signal"], settings, SYNTHETIC_N_LAGS)
        assert sorted(artifact["coefficients"]) == SYNTHETIC_SESSIONS
        cosine = np.cos(2.0 * np.pi * cohort["positions"][:, 0])
        signal_columns = cohort["design"][:, 0:2].astype(np.float64).mean(axis=1)
        for session, fold in artifact["coefficients"].items():
            assert fold["coef"].shape == (4, 4)
            assert fold["intercept"].shape == (4,)
            train = cohort["days"] != session[:8]
            slope = np.polyfit(signal_columns[train], cosine[train], 1)[0]
            signal_coef = fold["coef"][2:4, 0]
            assert slope < -0.5
            assert signal_coef.sum() == pytest.approx(slope, rel=0.05)
            assert signal_coef[0] == pytest.approx(signal_coef[1], abs=0.05)
            assert np.abs(fold["coef"][0:2, 0]).max() < 0.1 * np.abs(signal_coef).max()

    def test_the_artifact_reports_scores_counts_and_provenance(self, settings: dict) -> None:
        """
        Description
        -----------
        The artifact must carry: the requested features and lag count; the training weights it was fitted
        under; one per-day entry per day holding that day's USV count (40) and a behavior score that BEATS
        that day's no-behavior score (the planted feature is real), and one per-session entry per session
        (20 USVs each) with the same two scores; a pooled held-out score above the pooled no-behavior
        score; the total USV count (160); the cohort's session ids and skip reasons copied through; and the
        SHA-256 of the exact settings it was fitted under, so a drifted control is detectable.

        Parameters
        ----------
        settings (dict)
            The shipped settings.

        Returns
        -------
        None
        """
        cohort = synthetic_cohort(seed=0, planted=True)
        artifact = fit_control_models(cohort, ["signal"], settings, SYNTHETIC_N_LAGS)
        assert artifact["features"] == ["signal"]
        assert artifact["n_lags"] == SYNTHETIC_N_LAGS
        assert artifact["training_weights"] == {"same_day": 0.0, "other_days": 1.0}
        assert sorted(artifact["per_day"]) == SYNTHETIC_DAYS
        for scores in artifact["per_day"].values():
            assert scores["n_vocalizations"] == 40
            assert scores["behavior"] > scores["no_behavior"]
        assert sorted(artifact["per_session"]) == SYNTHETIC_SESSIONS
        for scores in artifact["per_session"].values():
            assert scores["n_vocalizations"] == 20
            assert set(scores) == {"n_vocalizations", "behavior", "no_behavior"}
        assert artifact["held_out_score"] > artifact["no_behavior_score"]
        assert artifact["n_vocalizations"] == 160
        assert artifact["session_ids"] == cohort["session_ids"]
        assert artifact["skipped"] == cohort["skipped"]
        assert artifact["settings_sha256"] == compute_settings_sha256(settings)

    def test_the_stored_folds_reproduce_the_held_out_predictions(self, settings: dict) -> None:
        """
        Description
        -----------
        Only ``coef_`` and ``intercept_`` are stored, on the claim that they are all ``predict`` consumes.
        Re-predicting each session from its stored fold through ``control_predictions`` and re-scoring
        must therefore give back the artifact's own per-session behavior score to numerical precision, and
        the two sessions of a day, which share one training set here, must share one stored record.

        Parameters
        ----------
        settings (dict)
            The shipped settings.

        Returns
        -------
        None
        """
        cohort = synthetic_cohort(seed=1, planted=True)
        artifact = fit_control_models(cohort, ["signal", "noise_b"], settings, SYNTHETIC_N_LAGS)
        columns = feature_columns(cohort["feature_names"], ["signal", "noise_b"], SYNTHETIC_N_LAGS)
        for session in SYNTHETIC_SESSIONS:
            rows = cohort["sessions"] == session
            predicted = control_predictions(artifact, cohort["sessions"][rows], cohort["design"][rows][:, columns],
                                            settings)
            rescored = pooled_macro(predicted, cohort["positions"][rows], cohort["regions"][rows], settings)
            assert rescored == pytest.approx(artifact["per_session"][session]["behavior"], abs=1e-9)
        for day in SYNTHETIC_DAYS:
            assert artifact["coefficients"][f"{day}_120000"] is artifact["coefficients"][f"{day}_140000"]


    def test_each_fold_is_the_weighted_fit_on_the_other_days_and_scored_by_region(self,
                                                                               settings: dict) -> None:
        """
        Description
        -----------
        On the two-region cohort, every stored fold must equal -- to numerical precision -- a control
        fitted on the OTHER three days with the cohort-wide inverse-region-frequency weights restricted to
        those days. A fold fitted on its own day, or fitted unweighted, gives different coefficients
        (region 1 outnumbers region 2 by 55 to 25 per day, so the weights are far from uniform). The scores
        must be the region MACRO: each day's behavior score is the macro score of that fold's predictions
        on that day, each day's no-behavior score the macro score of the all-zero-design held-out
        predictions, and the two pooled scores the macro over every USV, all computed with the region
        labels directly from ``macro_von_mises_logscore``. The guard confirms the pooled-per-USV score
        differs here, so a dropped label is detectable.

        Parameters
        ----------
        settings (dict)
            The shipped settings.

        Returns
        -------
        None
        """
        cohort = two_region_cohort(seed=4)
        positions, regions, days = cohort["positions"], cohort["regions"], cohort["days"]
        artifact = fit_control_models(cohort, ["signal"], settings, SYNTHETIC_N_LAGS)
        design = cohort["design"][:, 0:SYNTHETIC_N_LAGS].astype(np.float64)
        weights = inverse_region_frequency_weights(regions)
        assert np.unique(weights).size == 2
        predicted = np.full_like(positions, np.nan)
        for day in SYNTHETIC_DAYS:
            train, test = days != day, days == day
            reference = control_estimator(1, SYNTHETIC_N_LAGS, settings,
                                          *manifold_control_basis(settings, SYNTHETIC_N_LAGS))
            reference.fit(design[train], positions[train], sample_weight=weights[train])
            fold = artifact["coefficients"][f"{day}_120000"]
            np.testing.assert_allclose(fold["coef"], reference.coef_, rtol=1e-10, atol=1e-12)
            np.testing.assert_allclose(fold["intercept"], reference.intercept_, rtol=1e-10, atol=1e-12)
            predicted[test] = reference.predict(design[test], snap=False)
        blank = held_out_by_session(np.zeros_like(design), positions, regions, days, cohort["sessions"], settings,
                                    SYNTHETIC_N_LAGS, 0.0, 1.0)
        for day in SYNTHETIC_DAYS:
            rows = days == day
            assert artifact["per_day"][day]["behavior"] == pytest.approx(
                macro_reference(predicted[rows], positions[rows], regions[rows]), abs=1e-9)
            assert artifact["per_day"][day]["no_behavior"] == pytest.approx(
                macro_reference(blank[rows], positions[rows], regions[rows]), abs=1e-9)
        assert artifact["held_out_score"] == pytest.approx(macro_reference(predicted, positions, regions), abs=1e-9)
        assert artifact["no_behavior_score"] == pytest.approx(macro_reference(blank, positions, regions), abs=1e-9)
        assert abs(macro_reference(predicted, positions, None) - artifact["held_out_score"]) > 0.05
        assert abs(macro_reference(blank, positions, None) - artifact["no_behavior_score"]) > 0.05

    def test_the_shipped_weights_give_each_session_its_own_weighted_fit(self, settings: dict) -> None:
        """
        Description
        -----------
        Under the shipped torus weights (same-day rows ten times the other days') every session's stored
        fold must equal -- to numerical precision -- a control fitted on EVERY other row with the
        inverse-region-frequency weights multiplied by 10 on the rows of the session's own day, and the
        two sessions of a day must no longer share a record. The no-behavior reference must be the
        intercept-only fit under the same weighting, and both per-session scores must be reported.

        Parameters
        ----------
        settings (dict)
            The raw-lag settings on the day construction, reset here to the shipped torus weights.

        Returns
        -------
        None
        """
        settings["nested_vocal_decoding"]["control_training_weights"]["manifold"] = {"same_day": 10.0,
                                                                                      "other_days": 1.0}
        cohort = two_region_cohort(seed=7)
        positions, regions, days, sessions = (cohort["positions"], cohort["regions"], cohort["days"],
                                              cohort["sessions"])
        artifact = fit_control_models(cohort, ["signal"], settings, SYNTHETIC_N_LAGS)
        assert artifact["training_weights"] == {"same_day": 10.0, "other_days": 1.0}
        design = cohort["design"][:, 0:SYNTHETIC_N_LAGS].astype(np.float64)
        region_weights = inverse_region_frequency_weights(regions)
        for session in SYNTHETIC_SESSIONS:
            train, test = sessions != session, sessions == session
            sample_weight = region_weights[train] * np.where(days[train] == session[:8], 10.0, 1.0)
            reference = control_estimator(1, SYNTHETIC_N_LAGS, settings,
                                          *manifold_control_basis(settings, SYNTHETIC_N_LAGS))
            reference.fit(design[train], positions[train], sample_weight=sample_weight)
            fold = artifact["coefficients"][session]
            np.testing.assert_allclose(fold["coef"], reference.coef_, rtol=1e-10, atol=1e-12)
            np.testing.assert_allclose(fold["intercept"], reference.intercept_, rtol=1e-10, atol=1e-12)
            blank = control_estimator(1, SYNTHETIC_N_LAGS, settings,
                                      *manifold_control_basis(settings, SYNTHETIC_N_LAGS))
            blank.fit(np.zeros((int(train.sum()), SYNTHETIC_N_LAGS)), positions[train], sample_weight=sample_weight)
            np.testing.assert_allclose(artifact["held_out_predictions"]["no_behavior"][test],
                                       blank.predict(np.zeros((int(test.sum()), SYNTHETIC_N_LAGS)), snap=False),
                                       atol=1e-9)
            assert np.isfinite(artifact["per_session"][session]["behavior"])
        for day in SYNTHETIC_DAYS:
            assert artifact["coefficients"][f"{day}_120000"] is not artifact["coefficients"][f"{day}_140000"]


class StubbedScores:
    """
    Description
    -----------
    A lookup that stands in for ``_score_candidate`` so the forward selection's ranking and acceptance
    rule can be driven with EXACT per-day scores.

    The real scorer fits and scores a model; its numbers are never round, so the boundaries of the
    acceptance rule (a gain less error of exactly zero, a gain above one nat) cannot be hit with it. This
    stub returns, for each candidate tuple, the per-day scores it was given; an unlisted candidate raises
    ``KeyError`` so an unexpected selection path fails loudly.

    Parameters
    ----------
    table (dict)
        ``{candidate_tuple: per_day_scores}``.

    Returns
    -------
    stub (StubbedScores)
        A callable with ``_score_candidate``'s signature.
    """

    def __init__(self, table: dict) -> None:
        """
        Description
        -----------
        Store the candidate-to-scores table.

        Parameters
        ----------
        table (dict)
            ``{candidate_tuple: per_day_scores}``.

        Returns
        -------
        None
        """
        self.table = table

    def __call__(self, arguments: tuple) -> tuple:
        """
        Description
        -----------
        Return the candidate, its tabled per-day scores, and their mean as the pooled score.

        Parameters
        ----------
        arguments (tuple)
            ``_score_candidate``'s argument tuple; only its last element (the candidate) is read.

        Returns
        -------
        result (tuple)
            ``(candidate, per_day, pooled)``.
        """
        candidate = arguments[-1]
        per_day = np.asarray(self.table[candidate], dtype=np.float64)
        return candidate, per_day, float(per_day.mean())


class TestSelectControlFeatures:
    """Forward selection must find a planted feature and refuse to invent one from noise."""

    @pytest.fixture
    def settings(self, settings: dict) -> dict:
        """The shipped settings with the torus control on raw frame lags: the synthetic cohorts carry
        two-frame histories, which cannot carry the shipped 20-spline basis."""
        return raw_lag(settings)

    def _select(self, tmp_path: pathlib.Path, settings: dict, planted: bool) -> dict:
        """
        Description
        -----------
        Build the seed-0 synthetic cohort, store its design as the ``.npy`` the workers memory-map, and run
        ``select_control_features`` with ``noise_a`` as the external reference and two requested workers.

        Parameters
        ----------
        tmp_path (pathlib.Path)
            Where the design ``.npy`` is written.
        settings (dict)
            The shipped settings.
        planted (bool)
            Whether ``signal`` drives position in the synthetic cohort.

        Returns
        -------
        selection (dict)
            As ``select_control_features`` returns it.
        """
        cohort = synthetic_cohort(seed=0, planted=planted)
        design_path = tmp_path / "design.npy"
        np.save(design_path, cohort["design"])
        return select_control_features(cohort, settings, SYNTHETIC_N_LAGS, 2, str(design_path),
                                       external_reference=["noise_a"])

    def test_the_planted_feature_is_selected_and_the_noise_is_not(self, tmp_path, settings: dict,
                                                                 serial_pools: type) -> None:
        """
        Description
        -----------
        With ``signal`` driving position, the first step must accept ``signal`` with a paired gain that
        clears its own standard error, the second step must REJECT the better of the two noise features
        (gain less error not above zero) and stop, and the selection must be exactly ``["signal"]``. The
        selected model's pooled score must beat the no-behavior score, the external reference (a noise
        feature chosen "elsewhere") must score below the selected model, and the bookkeeping (days, count,
        sessions, skips, settings hash) must describe the cohort it ran on. Each step opens one pool with
        the requested two workers and the module's pool context.

        Parameters
        ----------
        tmp_path (pathlib.Path)
            Where the design ``.npy`` is written.
        settings (dict)
            The shipped settings.
        serial_pools (type)
            The in-process executor class, whose recorded pool arguments are checked.

        Returns
        -------
        None
        """
        selection = self._select(tmp_path, settings, planted=True)
        assert selection["selected_features"] == ["signal"]
        assert [step["feature"] for step in selection["per_step"]] == ["signal"]
        first = selection["per_step"][0]
        assert first["paired_gain"] - first["standard_error"] > 0.0
        assert first["pooled"] == selection["pooled_score"]
        assert selection["rejected"]["feature"] in {"noise_a", "noise_b"}
        assert selection["rejected"]["paired_gain"] - selection["rejected"]["standard_error"] <= 0.0
        assert selection["pooled_score"] > selection["no_behavior_score"]
        assert selection["external_reference"]["features"] == ["noise_a"]
        assert selection["external_reference"]["pooled"] < selection["pooled_score"]
        assert selection["days"] == SYNTHETIC_DAYS
        assert selection["n_vocalizations"] == 160
        assert selection["session_ids"] == SYNTHETIC_SESSIONS
        assert selection["skipped"] == {"20250105_120000": "3 tracked animals"}
        assert selection["settings_sha256"] == compute_settings_sha256(settings)
        assert serial_pools.requested_workers == [2, 2]
        assert serial_pools.contexts == ["serial-context", "serial-context"]

    def test_pure_noise_selects_nothing(self, tmp_path, settings: dict, serial_pools: type) -> None:
        """
        Description
        -----------
        With no feature carrying position, the very first step must be rejected, so the selection is EMPTY,
        no step is recorded, and the reported pooled score is the no-behavior score itself (nothing was
        added to it). Only one pool is opened, because the loop stops at the first rejection.

        Parameters
        ----------
        tmp_path (pathlib.Path)
            Where the design ``.npy`` is written.
        settings (dict)
            The shipped settings.
        serial_pools (type)
            The in-process executor class, whose recorded pool arguments are checked.

        Returns
        -------
        None
        """
        selection = self._select(tmp_path, settings, planted=False)
        assert selection["selected_features"] == []
        assert selection["per_step"] == []
        assert selection["rejected"]["feature"] in set(SYNTHETIC_FEATURES)
        assert selection["rejected"]["paired_gain"] - selection["rejected"]["standard_error"] <= 0.0
        assert selection["pooled_score"] == selection["no_behavior_score"]
        assert serial_pools.requested_workers == [2]

    def test_no_external_reference_records_none(self, tmp_path, settings: dict, serial_pools: type) -> None:
        """
        Description
        -----------
        Without an external reference the result must record ``None`` for it rather than score an empty
        feature set; the selection itself is unaffected (still exactly ``["signal"]``).

        Parameters
        ----------
        tmp_path (pathlib.Path)
            Where the design ``.npy`` is written.
        settings (dict)
            The shipped settings.
        serial_pools (type)
            The in-process executor class (patched in; not inspected here).

        Returns
        -------
        None
        """
        cohort = synthetic_cohort(seed=0, planted=True)
        design_path = tmp_path / "design.npy"
        np.save(design_path, cohort["design"])
        selection = select_control_features(cohort, settings, SYNTHETIC_N_LAGS, 1, str(design_path))
        assert selection["external_reference"] is None
        assert selection["selected_features"] == ["signal"]
        assert serial_pools.requested_workers == [1, 1]


    def test_accepting_every_feature_ends_the_loop_without_a_rejection(self, tmp_path, settings: dict,
                                                                     serial_pools: type) -> None:
        """
        Description
        -----------
        A cohort whose ONLY feature is the planted one accepts it at the first step and then runs out of
        candidates, so the loop must end on exhaustion: the selection is ``["signal"]``, ``rejected`` is
        ``None`` (nothing was turned down), and exactly one pool was opened.

        Parameters
        ----------
        tmp_path (pathlib.Path)
            Where the design ``.npy`` is written.
        settings (dict)
            The shipped settings.
        serial_pools (type)
            The in-process executor class, whose recorded pool arguments are checked.

        Returns
        -------
        None
        """
        cohort = synthetic_cohort(seed=0, planted=True)
        cohort["design"] = np.ascontiguousarray(cohort["design"][:, :SYNTHETIC_N_LAGS])
        cohort["feature_names"] = ["signal"]
        design_path = tmp_path / "design.npy"
        np.save(design_path, cohort["design"])
        selection = select_control_features(cohort, settings, SYNTHETIC_N_LAGS, 1, str(design_path))
        assert selection["selected_features"] == ["signal"]
        assert selection["rejected"] is None
        assert selection["pooled_score"] == selection["per_step"][0]["pooled"]
        assert serial_pools.requested_workers == [1]


    @staticmethod
    def _stubbed_selection(monkeypatch, settings: dict, canonical: list, table: dict) -> dict:
        """
        Description
        -----------
        Run ``select_control_features`` with every model fit replaced, so the per-day scores are EXACTLY
        those tabled: the no-behavior baseline is 0.0 on every day (``held_out_by_session`` returns zeros
        and ``pooled_macro`` returns 0.0), and each candidate's per-day scores come from
        :class:`StubbedScores`. The paired gain of a candidate is therefore the mean of its tabled scores
        and its error their sample standard error.

        Parameters
        ----------
        monkeypatch (pytest.MonkeyPatch)
            Patches the scorer, the baseline and the score wrapper on the module under test.
        settings (dict)
            The shipped settings (only hashed).
        canonical (list)
            The cohort's feature names, in canonical order.
        table (dict)
            ``{candidate_tuple: per_day_scores}`` over four days.

        Returns
        -------
        selection (dict)
            As ``select_control_features`` returns it.
        """
        monkeypatch.setattr(control_module, "_score_candidate", StubbedScores(table))
        monkeypatch.setattr(control_module, "held_out_by_session",
                            lambda _blank, positions, *_rest: np.zeros_like(positions))
        monkeypatch.setattr(control_module, "pooled_macro", lambda *_args: 0.0)
        n_rows = 4 * len(SYNTHETIC_DAYS)
        cohort = {"design": np.zeros((n_rows, len(canonical) * SYNTHETIC_N_LAGS), dtype=np.float32),
                  "positions": np.full((n_rows, 2), 0.5), "regions": np.ones(n_rows),
                  "days": np.repeat(SYNTHETIC_DAYS, 4), "sessions": synthetic_sessions(4),
                  "feature_names": list(canonical), "session_ids": ["s"], "skipped": {}}
        return select_control_features(cohort, settings, SYNTHETIC_N_LAGS, 1, "unused.npy")

    @pytest.mark.usefixtures("serial_pools")
    def test_the_largest_gain_leads_not_the_smallest_error(self, monkeypatch, settings: dict) -> None:
        """
        Description
        -----------
        Two candidates both clear the rule at the first step: ``a`` gains 0.5 with a tiny error, ``b``
        gains only 0.3 with a large error. Ranking is by GAIN, so ``a`` must be taken first; ``b`` is then
        offered on top of ``a`` and scores exactly as ``a`` did (zero paired gain), so it is rejected.

        Parameters
        ----------
        monkeypatch (pytest.MonkeyPatch)
            Patches the scorers.
        settings (dict)
            The shipped settings.

        Returns
        -------
        None
        """
        a_scores = [0.5, 0.51, 0.49, 0.5]
        selection = self._stubbed_selection(monkeypatch, settings, ["a", "b"], {
            ("a",): a_scores, ("b",): [0.1, 0.5, 0.1, 0.5], ("a", "b"): a_scores})
        assert [step["feature"] for step in selection["per_step"]] == ["a"]
        assert selection["per_step"][0]["paired_gain"] == pytest.approx(0.5)
        assert selection["rejected"]["feature"] == "b"
        assert selection["rejected"]["paired_gain"] == pytest.approx(0.0)

    @pytest.mark.parametrize(("per_day", "accepted"), [
        pytest.param([0.0, 0.0, 0.0, 0.0], False, id="gain_less_error_exactly_zero"),
        pytest.param([-0.1, 0.1, -0.2, 0.1], False, id="negative_gain_inside_its_error"),
        pytest.param([0.5, 0.5, 0.5, 0.5], True, id="half_a_nat_with_no_spread"),
    ])
    @pytest.mark.usefixtures("serial_pools")
    def test_the_acceptance_boundary(self, monkeypatch, settings: dict, per_day: list, accepted: bool) -> None:
        """
        Description
        -----------
        The rule accepts a candidate only when its paired gain LESS its own standard error is strictly
        above zero. Three exact cases for a lone feature against a 0.0 baseline: a gain of 0 with error 0
        sits ON the boundary and must be rejected; a gain of -0.025 whose error (about 0.066) exceeds its
        magnitude must be rejected (adding the error instead of subtracting it would accept it); a gain of
        0.5 with no spread must be accepted (the bar is zero, not one nat).

        Parameters
        ----------
        monkeypatch (pytest.MonkeyPatch)
            Patches the scorers.
        settings (dict)
            The shipped settings.
        per_day (list)
            The lone candidate's per-day scores.
        accepted (bool)
            Whether the rule must accept it.

        Returns
        -------
        None
        """
        selection = self._stubbed_selection(monkeypatch, settings, ["a"], {("a",): per_day})
        assert selection["selected_features"] == (["a"] if accepted else [])
        assert (selection["rejected"] is None) == accepted

    @pytest.mark.usefixtures("serial_pools")
    def test_the_baseline_and_gains_are_region_macro_scores(self, tmp_path, settings: dict) -> None:
        """
        Description
        -----------
        On the two-region cohort the no-behavior score, each day's incumbent score and each candidate's
        per-day and pooled scores must all be REGION MACRO scores. The expected values are rebuilt
        independently: the all-zero-design and ``signal``-only held-out predictions from
        ``held_out_by_session`` under the shipped torus weights, scored per day and pooled with the region
        labels straight from
        ``macro_von_mises_logscore``. The first accepted step must be ``signal`` with exactly that paired
        gain and pooled score, and the reported no-behavior score must be the macro one; scoring without
        the labels would shift every one of them (the guard confirms by how much).

        Parameters
        ----------
        tmp_path (pathlib.Path)
            Where the design ``.npy`` is written.
        settings (dict)
            The shipped settings.

        Returns
        -------
        None
        """
        cohort = two_region_cohort(seed=5)
        positions, regions, days = cohort["positions"], cohort["regions"], cohort["days"]
        design_path = tmp_path / "design.npy"
        np.save(design_path, cohort["design"])
        selection = select_control_features(cohort, settings, SYNTHETIC_N_LAGS, 1, str(design_path))

        same_day, other_days = training_weights(settings, "manifold")
        blank = held_out_by_session(np.zeros_like(cohort["design"][:, :SYNTHETIC_N_LAGS]), positions, regions,
                                    days, cohort["sessions"], settings, SYNTHETIC_N_LAGS, same_day, other_days)
        signal = held_out_by_session(cohort["design"][:, :SYNTHETIC_N_LAGS], positions, regions, days,
                                     cohort["sessions"], settings, SYNTHETIC_N_LAGS, same_day, other_days)
        incumbent = np.array([macro_reference(blank[days == day], positions[days == day], regions[days == day])
                              for day in SYNTHETIC_DAYS])
        candidate = np.array([macro_reference(signal[days == day], positions[days == day], regions[days == day])
                              for day in SYNTHETIC_DAYS])
        expected_gain, expected_error = paired_gain(candidate, incumbent)
        assert selection["no_behavior_score"] == pytest.approx(macro_reference(blank, positions, regions),
                                                                abs=1e-9)
        first = selection["per_step"][0]
        assert first["feature"] == "signal"
        assert first["paired_gain"] == pytest.approx(expected_gain, abs=1e-9)
        assert first["standard_error"] == pytest.approx(expected_error, abs=1e-9)
        assert first["pooled"] == pytest.approx(macro_reference(signal, positions, regions), abs=1e-9)
        assert abs(macro_reference(blank, positions, None) - selection["no_behavior_score"]) > 0.05

    def test_a_candidate_is_scored_from_the_mapped_design_by_region(self, tmp_path, settings: dict) -> None:
        """
        Description
        -----------
        The worker body maps the stored design, takes the candidate's columns, fits and predicts held out
        by session under the torus control's weights, and scores. Its per-day and pooled scores for
        ``("noise_a", "signal")`` must equal the region macro scores of ``held_out_by_session`` on the same
        columns, and it must hand back the candidate it was given, unchanged.

        Parameters
        ----------
        tmp_path (pathlib.Path)
            Where the design ``.npy`` is written.
        settings (dict)
            The shipped settings.

        Returns
        -------
        None
        """
        cohort = two_region_cohort(seed=6)
        positions, regions, days = cohort["positions"], cohort["regions"], cohort["days"]
        design_path = tmp_path / "design.npy"
        np.save(design_path, cohort["design"])
        columns = feature_columns(cohort["feature_names"], ["noise_a", "signal"], SYNTHETIC_N_LAGS)
        candidate, per_day, pooled = control_module._score_candidate(
            (str(design_path), columns, positions, regions, days, cohort["sessions"], settings, SYNTHETIC_N_LAGS,
             ("noise_a", "signal")))
        predicted = held_out_by_session(cohort["design"][:, columns], positions, regions, days, cohort["sessions"],
                                        settings, SYNTHETIC_N_LAGS, *training_weights(settings, "manifold"))
        assert candidate == ("noise_a", "signal")
        np.testing.assert_allclose(per_day, [macro_reference(predicted[days == day], positions[days == day],
                                                             regions[days == day]) for day in SYNTHETIC_DAYS],
                                   atol=1e-9)
        assert pooled == pytest.approx(macro_reference(predicted, positions, regions), abs=1e-9)


class TestBehaviorHistoryLags:
    """The control's history length is derived from the encoding's ``history_pre_seconds``, never declared
    a second time."""

    def test_the_lag_count_is_the_history_at_the_shared_camera_rate(self, settings: dict,
                                                                     monkeypatch) -> None:
        """
        Description
        -----------
        Sessions whose measured camera rates differ slightly, as the real ones do (150.056-150.106 fps),
        all give ``floor(4 * rate) = 600`` lags with a 4 s history, the count the per-unit side builds,
        so they are accepted together.

        Parameters
        ----------
        settings (dict)
            The shipped settings.
        monkeypatch (pytest.MonkeyPatch)
            Replaces ``session_timebase`` with per-session rates near 150 fps.

        Returns
        -------
        None
        """
        rates = {"20250101_1": 150.056, "20250102_1": 150.1056, "20250103_1": 150.0}
        monkeypatch.setattr(control_module, "session_timebase", lambda _root, session: (["a", "b"], rates[session], 1000))
        settings["kinematic_encoding"]["history_pre_seconds"] = 4.0
        assert behavior_history_lags(settings, ["/d/20250101_1", "/d/20250102_1", "/d/20250103_1"]) == 600

    def test_sessions_at_different_camera_rates_are_refused(self, settings: dict, monkeypatch) -> None:
        """
        Description
        -----------
        150 and 120 fps give 600 and 480 lags for 4 s, so a session list mixing them must raise rather
        than build histories of two lengths.

        Parameters
        ----------
        settings (dict)
            The shipped settings.
        monkeypatch (pytest.MonkeyPatch)
            Replaces ``session_timebase`` with a rate that depends on the session.

        Returns
        -------
        None
        """
        rates = {"20250101_1": 150.0, "20250102_1": 120.0}
        monkeypatch.setattr(control_module, "session_timebase", lambda _root, session: (["a", "b"], rates[session], 1000))
        with pytest.raises(ValueError, match="history lengths"):
            behavior_history_lags(settings, ["/d/20250101_1", "/d/20250102_1"])

    def test_an_empty_session_list_is_refused(self, settings: dict) -> None:
        """With no session the camera rate, and so the lag count, is unknown."""
        with pytest.raises(ValueError, match="no session is listed"):
            behavior_history_lags(settings, [])


class TestAssembleCohort:
    """Per-session blocks are stacked in order, each USV keeps its day, and a bad cohort is refused."""

    @staticmethod
    def _block(session_id: str, n_kept: int, value: float, names: list) -> dict:
        """
        Description
        -----------
        A per-session block in the shape ``session_vocalization_design`` returns, filled with a constant so
        the stacked rows reveal which session they came from.

        Parameters
        ----------
        session_id (str)
            The session directory basename; its first eight characters are the day.
        n_kept (int)
            USVs the session contributes.
        value (float)
            Constant filling the design, positions and regions.
        names (list)
            The resolved feature names.

        Returns
        -------
        block (dict)
            ``session_id``, ``design`` (``(n_kept, 2)``), ``positions``, ``regions``, ``feature_names``,
            ``n_kept`` and ``vocalization_start``.
        """
        return {"session_id": session_id, "design": np.full((n_kept, 2), value, dtype=np.float32),
                "positions": np.full((n_kept, 2), value / 10.0), "regions": np.full(n_kept, value),
                "feature_names": list(names), "n_kept": n_kept, "vocalization_start": np.arange(n_kept, dtype=float)}

    def _patch(self, monkeypatch, blocks: dict) -> None:
        """
        Description
        -----------
        Replace ``session_vocalization_design`` with a lookup into ``blocks`` keyed by session directory,
        checking along the way that the worker shim passes the settings and lag count through unchanged.

        Parameters
        ----------
        monkeypatch (pytest.MonkeyPatch)
            Patches the per-session assembler on the module under test.
        blocks (dict)
            ``{session_directory: block}``.

        Returns
        -------
        None
        """
        def lookup(session_directory: str, run_settings: dict, n_lags: int) -> dict:
            """
            Description
            -----------
            Return the prepared block for ``session_directory`` after checking the forwarded arguments.

            Parameters
            ----------
            session_directory (str)
                The session directory the shim forwarded.
            run_settings (dict)
                The settings the shim forwarded; must be the sentinel dict.
            n_lags (int)
                The lag count the shim forwarded; must be 7.

            Returns
            -------
            block (dict)
                ``blocks[session_directory]``.
            """
            assert run_settings == {"sentinel": True}
            assert n_lags == 7
            return blocks[session_directory]

        monkeypatch.setattr(control_module, "session_vocalization_design", lookup)

    def test_blocks_are_stacked_in_order_with_days_and_skips(self, monkeypatch, serial_pools: type) -> None:
        """
        Description
        -----------
        Three listed sessions: two contribute 2 and 3 USVs (two different days), one is skipped with a
        reason. The result must stack the two contributing blocks in LISTED order (2 rows of 1.0 then 3 of
        2.0), give every USV the first eight characters of its session id as its day, list only the
        contributing session ids, carry the skip reason under the skipped session's id, keep the shared
        feature names, and open one pool with the requested worker count.

        Parameters
        ----------
        monkeypatch (pytest.MonkeyPatch)
            Patches the per-session assembler.
        serial_pools (type)
            The in-process executor class, whose recorded pool arguments are checked.

        Returns
        -------
        None
        """
        names = ["self.speed", "head-head"]
        self._patch(monkeypatch, {
            "/data/20250101_100000": self._block("20250101_100000", 2, 1.0, names),
            "/data/20250102_100000": {"session_id": "20250102_100000", "reason": "3 tracked animals"},
            "/data/20250103_100000": self._block("20250103_100000", 3, 2.0, names)})
        cohort = assemble_cohort(["/data/20250101_100000", "/data/20250102_100000", "/data/20250103_100000"],
                                 {"sentinel": True}, 7, 3)
        np.testing.assert_array_equal(cohort["design"][:, 0], [1.0, 1.0, 2.0, 2.0, 2.0])
        np.testing.assert_allclose(cohort["positions"][:, 1], [0.1, 0.1, 0.2, 0.2, 0.2])
        np.testing.assert_array_equal(cohort["regions"], [1.0, 1.0, 2.0, 2.0, 2.0])
        assert cohort["days"].tolist() == ["20250101"] * 2 + ["20250103"] * 3
        assert cohort["session_ids"] == ["20250101_100000", "20250103_100000"]
        assert cohort["skipped"] == {"20250102_100000": "3 tracked animals"}
        assert cohort["feature_names"] == names
        assert serial_pools.requested_workers == [3]
        assert serial_pools.contexts == ["serial-context"]

    def test_a_cohort_with_no_contributing_session_is_refused(self, monkeypatch, serial_pools: type) -> None:
        """
        Description
        -----------
        When every listed session is skipped there is nothing to fit, so the assembly must raise
        ``ValueError`` saying no session contributed, rather than return an empty design for the fit to
        fail on later.

        Parameters
        ----------
        monkeypatch (pytest.MonkeyPatch)
            Patches the per-session assembler.
        serial_pools (type)
            The in-process executor class (patched in; not inspected here).

        Returns
        -------
        None
        """
        self._patch(monkeypatch, {"/data/20250101_100000": {"session_id": "20250101_100000",
                                                            "reason": "0 emitter vocalizations"}})
        with pytest.raises(ValueError, match="no session contributed USVs"):
            assemble_cohort(["/data/20250101_100000"], {"sentinel": True}, 7, 1)
        assert serial_pools.requested_workers == [1]

    def test_sessions_resolving_different_features_are_refused(self, monkeypatch, serial_pools: type) -> None:
        """
        Description
        -----------
        Two sessions resolving the same features in a DIFFERENT order would stack design columns that do
        not line up, so the assembly must raise ``ValueError`` naming the offending (second) session.

        Parameters
        ----------
        monkeypatch (pytest.MonkeyPatch)
            Patches the per-session assembler.
        serial_pools (type)
            The in-process executor class, whose recorded pool arguments are checked.

        Returns
        -------
        None
        """
        self._patch(monkeypatch, {
            "/data/20250101_100000": self._block("20250101_100000", 2, 1.0, ["a", "b"]),
            "/data/20250102_100000": self._block("20250102_100000", 2, 2.0, ["b", "a"])})
        with pytest.raises(ValueError, match="20250102_100000 resolved a different feature set"):
            assemble_cohort(["/data/20250101_100000", "/data/20250102_100000"], {"sentinel": True}, 7, 1)
        assert serial_pools.requested_workers == [1]


CATEGORY_N_LAGS = 8


def category_settings(settings: dict) -> dict:
    """
    Description
    -----------
    The shipped settings set up for the categorical control on the tiny synthetic cohort: the
    multinomial target, a four-spline basis (the cohort's histories are eight frames long) and a short
    optimizer run, so a fold fits in about a second.

    Parameters
    ----------
    settings (dict)
        The shipped settings, a fresh copy.

    Returns
    -------
    settings (dict)
        The same dict, modified in place.
    """
    settings["vocalizations"]["vocal_target"] = "multinomial"
    block = settings["nested_vocal_decoding"]["category_control"]
    block["temporal_basis"]["n_splines"] = 4
    block["max_iter"] = 1500
    return settings


def category_cohort(seed: int, planted: bool, per_day: int = 90) -> dict:
    """
    Description
    -----------
    A tiny cohort in the shape ``assemble_cohort`` returns, whose acoustic category is KNOWN from one
    feature.

    Three features (``signal``, ``noise_a``, ``noise_b``) are drawn uniformly on [-1, 1] per USV and
    repeated over ``CATEGORY_N_LAGS`` lag columns with jitter of sd 0.05. When ``planted`` is True the
    category is 1, 2 or 3 as ``signal`` falls in the lower, middle or upper third (flipped at random for
    10% of USVs); when False it is drawn uniformly, independent of every feature.

    Parameters
    ----------
    seed (int)
        Seed of the ``numpy`` generator.
    planted (bool)
        Whether ``signal`` sets the category.
    per_day (int)
        USVs per recording day.

    Returns
    -------
    cohort (dict)
        ``design``, ``positions`` (unused here, uniform), ``regions`` (the category labels), ``days``,
        ``sessions`` (two per day), ``session_ids``, ``feature_names`` and ``skipped``.
    """
    generator = np.random.default_rng(seed)
    n_rows = len(SYNTHETIC_DAYS) * per_day
    base = generator.uniform(-1.0, 1.0, (n_rows, len(SYNTHETIC_FEATURES)))
    design = np.repeat(base, CATEGORY_N_LAGS, axis=1) + generator.normal(
        0.0, 0.05, (n_rows, len(SYNTHETIC_FEATURES) * CATEGORY_N_LAGS))
    if planted:
        labels = 1 + np.digitize(base[:, 0], [-1.0 / 3.0, 1.0 / 3.0])
        flip = generator.random(n_rows) < 0.1
        labels[flip] = generator.integers(1, 4, int(flip.sum()))
    else:
        labels = generator.integers(1, 4, n_rows)
    return {"design": design.astype(np.float32),
            "positions": generator.uniform(0.0, 1.0, (n_rows, 2)),
            "regions": labels.astype(np.float64),
            "days": np.repeat(SYNTHETIC_DAYS, per_day),
            "sessions": synthetic_sessions(per_day),
            "session_ids": list(SYNTHETIC_SESSIONS),
            "feature_names": list(SYNTHETIC_FEATURES), "skipped": {}}


class TestCategoryControl:
    """The categorical behavior control: the behavioral modeling's multinomial model, held out by day."""

    def test_a_planted_category_is_predicted_out_of_day(self, settings: dict) -> None:
        """The category one feature sets is predicted on every held-out day well above chance."""
        settings = category_settings(settings)
        fitted = fit_category_control_models(category_cohort(0, planted=True), ["signal", "noise_a"],
                                             settings, CATEGORY_N_LAGS)
        assert fitted["target"] == "multinomial"
        assert fitted["held_out_auc"] > 0.85
        assert all(day["auc"] > 0.75 for day in fitted["per_day"].values())
        assert fitted["held_out_log_score_gain"] > 0.0
        assert sorted(fitted["coefficients"]) == SYNTHETIC_SESSIONS
        assert fitted["training_weights"] == {"same_day": 0.0, "other_days": 1.0}
        # the day construction: a day's two sessions share one fit
        for day in SYNTHETIC_DAYS:
            assert fitted["coefficients"][f"{day}_120000"] is fitted["coefficients"][f"{day}_140000"]
        assert sorted(fitted["per_session"]) == SYNTHETIC_SESSIONS
        assert all(scores["n_vocalizations"] == 45 for scores in fitted["per_session"].values())

    def test_no_plant_predicts_at_chance(self, settings: dict) -> None:
        """With categories independent of every feature the held-out AUROC sits near 0.5."""
        settings = category_settings(settings)
        fitted = fit_category_control_models(category_cohort(1, planted=False), ["signal", "noise_a"],
                                             settings, CATEGORY_N_LAGS)
        assert abs(fitted["held_out_auc"] - 0.5) < 0.08

    def test_the_stored_folds_reproduce_the_held_out_scores(self, settings: dict) -> None:
        """Each session's evidence rebuilt from the stored arrays scores that session's stored AUROC
        exactly, is a probability distribution per USV, and comes out the same whether the sessions are
        predicted one at a time or all together."""
        settings = category_settings(settings)
        cohort = category_cohort(2, planted=True)
        features = ["signal", "noise_a"]
        fitted = fit_category_control_models(cohort, features, settings, CATEGORY_N_LAGS)
        columns = feature_columns(cohort["feature_names"], features, CATEGORY_N_LAGS)
        together = category_control_evidence(fitted, cohort["sessions"], cohort["design"][:, columns], settings)
        for session in SYNTHETIC_SESSIONS:
            rows = np.flatnonzero(cohort["sessions"] == session)
            evidence = category_control_evidence(fitted, cohort["sessions"][rows], cohort["design"][rows][:, columns],
                                                 settings)
            assert evidence.shape == (rows.size, 3)
            np.testing.assert_allclose(evidence.sum(axis=1), 1.0, rtol=1e-5)
            np.testing.assert_allclose(evidence, together[rows], rtol=1e-6)
            auc = macro_one_versus_rest_auc(evidence, cohort["regions"][rows].astype(np.int64),
                                            fitted["classes"])
            assert auc == pytest.approx(fitted["per_session"][session]["auc"], abs=1e-6)

    def test_a_category_seen_on_one_day_only_is_refused(self, settings: dict) -> None:
        """The fold holding that day out could never predict the category, so the fit raises."""
        settings = category_settings(settings)
        cohort = category_cohort(3, planted=True)
        cohort["regions"][cohort["days"] == SYNTHETIC_DAYS[0]] = 9.0
        with pytest.raises(ValueError, match="absent from the rows that train the fold"):
            fit_category_control_models(cohort, ["signal"], settings, CATEGORY_N_LAGS)

    def test_a_session_the_control_has_no_fold_for_is_refused(self, settings: dict) -> None:
        """Evidence is only ever drawn from the fold that held the USV's own session out."""
        settings = category_settings(settings)
        artifact = {"target": "multinomial", "features": ["signal"], "n_lags": CATEGORY_N_LAGS,
                    "classes": np.array([1, 2, 3]), "coefficients": {"20250101_120000": {}}}
        with pytest.raises(KeyError, match="no fold for session"):
            category_control_evidence(artifact, np.full(2, "20250102_120000"), np.zeros((2, CATEGORY_N_LAGS)),
                                      settings)

    def test_a_same_day_only_rule_fits_on_the_sibling_session_alone(self, settings: dict) -> None:
        """
        Description
        -----------
        Under same-day weight 1 and other-days weight 0 each session's stored fold must equal a fit of the
        same estimator on its day's other session alone (the rows ``replicated_rows`` selects), and the
        two sessions of a day must not share a record; a fractional weight is refused before any fit.

        Parameters
        ----------
        settings (dict)
            The shipped settings, set up for the categorical control.

        Returns
        -------
        None
        """
        settings = category_settings(settings)
        settings["nested_vocal_decoding"]["control_training_weights"]["multinomial"] = {"same_day": 1.0,
                                                                                         "other_days": 0.0}
        cohort = category_cohort(5, planted=True)
        fitted = fit_category_control_models(cohort, ["signal"], settings, CATEGORY_N_LAGS)
        assert fitted["training_weights"] == {"same_day": 1.0, "other_days": 0.0}
        columns = feature_columns(cohort["feature_names"], ["signal"], CATEGORY_N_LAGS)
        basis, block = control_module.category_control_basis(settings, CATEGORY_N_LAGS)
        design = control_module.project_lagged_design(cohort["design"][:, columns].astype(np.float64), 1,
                                                       basis).astype(np.float32)
        for day in SYNTHETIC_DAYS:
            first, second = f"{day}_120000", f"{day}_140000"
            assert fitted["coefficients"][first] is not fitted["coefficients"][second]
            sibling = cohort["sessions"] == second
            reference = control_module.category_control_estimator(1, basis, block, int(block["random_state"]))
            reference.fit(design[sibling], cohort["regions"][sibling])
            np.testing.assert_allclose(fitted["coefficients"][first]["coef"], reference.coef_, rtol=1e-5, atol=1e-6)
        settings["nested_vocal_decoding"]["control_training_weights"]["multinomial"] = {"same_day": 1.5,
                                                                                         "other_days": 1.0}
        with pytest.raises(ValueError, match="must hold whole numbers"):
            fit_category_control_models(cohort, ["signal"], settings, CATEGORY_N_LAGS)

    def test_whole_number_weights_repeat_the_rows(self) -> None:
        """``replicated_rows`` repeats each training row as many times as its weight, in order, and refuses
        a weight that is not a whole number."""
        np.testing.assert_array_equal(replicated_rows(np.array([4, 7, 9]), np.array([2.0, 1.0, 3.0]), "onset"),
                                      [4, 4, 7, 9, 9, 9])
        np.testing.assert_array_equal(replicated_rows(np.array([4, 7]), np.array([1.0, 1.0]), "onset"), [4, 7])
        with pytest.raises(ValueError, match=r"onset must hold whole numbers; got \[0\.5, 1\.0\]"):
            replicated_rows(np.array([4, 7]), np.array([0.5, 1.0]), "onset")

    def test_a_fold_fitted_before_the_effective_prior_was_stored_is_refused(self, settings: dict) -> None:
        """A fold record without ``effective_log_priors`` would be applied with a tilted prior, so it is
        refused with the instruction to refit."""
        settings = category_settings(settings)
        fold = {"coef": np.zeros((3, 20)), "intercept": np.zeros(3), "log_priors": np.full(3, np.log(1 / 3))}
        artifact = {"target": "multinomial", "features": ["signal"], "n_lags": CATEGORY_N_LAGS,
                    "classes": np.array([1, 2, 3]), "coefficients": {"20250101_120000": fold}}
        with pytest.raises(KeyError, match="refit the control"):
            category_control_evidence(artifact, np.full(2, "20250101_120000"), np.zeros((2, CATEGORY_N_LAGS)),
                                      settings)

    def test_the_macro_auroc_matches_scikit_learn(self) -> None:
        """The one-versus-rest macro AUROC equals scikit-learn's, ties included."""
        generator = np.random.default_rng(4)
        labels = generator.integers(0, 3, 200)
        probabilities = generator.dirichlet(np.ones(3), 200).round(2)
        expected = roc_auc_score(labels, probabilities / probabilities.sum(axis=1, keepdims=True),
                                 multi_class="ovr", average="macro")
        observed = macro_one_versus_rest_auc(probabilities / probabilities.sum(axis=1, keepdims=True),
                                             labels, np.array([0, 1, 2]))
        assert observed == pytest.approx(expected)


class TestDesignSessions:
    """The per-row sessions a unit's design hands to the controls."""

    def test_rows_resolve_to_their_recording_session(self) -> None:
        """Each design row's session is read off ``session_index`` through the events' ``session_ids``, and
        a block id resolves to the session it was cut from."""
        events = {"session_ids": ["20250101_120000", "20250101_140000#block2", "20250102_120000"]}
        design = {"session_index": np.array([2, 0, 1, 1, 0])}
        np.testing.assert_array_equal(design_sessions(events, design),
                                      ["20250102_120000", "20250101_120000", "20250101_140000",
                                       "20250101_140000", "20250101_120000"])
        assert design_sessions(events, {"session_index": np.array([], dtype=np.int64)}).shape == (0,)


class TestControlTargets:
    """Every target-dependent setting is keyed by target, and a control serves only its own target."""

    def test_a_control_for_the_other_target_is_refused(self, settings: dict, artifact: dict,
                                                       tmp_path) -> None:
        """A torus control cannot be loaded for the categorical target."""
        path = tmp_path / "control.pkl"
        write_control_model({**artifact, "target": "manifold"}, str(path))
        settings["paths"]["behavior_control_model_path"]["multinomial"] = str(path)
        settings["nested_vocal_decoding"]["reduced_model_features"]["multinomial"] = list(
            artifact["features"])
        with pytest.raises(ValueError, match="target mismatch"):
            load_control_model(settings, "multinomial")

    def test_an_untagged_control_is_read_as_a_torus_control(self, settings: dict, artifact: dict,
                                                            tmp_path) -> None:
        """Controls fitted before the categorical one existed carry no target and were all torus."""
        path = tmp_path / "control.pkl"
        write_control_model(artifact, str(path))
        settings["paths"]["behavior_control_model_path"]["manifold"] = str(path)
        settings["nested_vocal_decoding"]["reduced_model_features"]["manifold"] = list(artifact["features"])
        assert load_control_model(settings, "manifold")["target"] == "manifold"

    def test_each_target_reads_its_own_feature_list(self, settings: dict) -> None:
        """The frozen list follows the target asked for, whatever ``vocal_target`` says, with no selection
        file needed to read it."""
        settings["paths"]["behavior_selection_result_path"] = {"manifold": "/absent/a.pkl",
                                                               "multinomial": "/absent/b.pkl"}
        settings["vocalizations"]["vocal_target"] = "manifold"
        manifold = reduced_model_features(settings, "manifold", require_selection_file=False)
        multinomial = reduced_model_features(settings, "multinomial", require_selection_file=False)
        assert manifold == settings["nested_vocal_decoding"]["reduced_model_features"]["manifold"]
        assert multinomial == settings["nested_vocal_decoding"]["reduced_model_features"]["multinomial"]
        assert manifold != multinomial

    def test_an_unknown_target_is_refused(self, settings: dict) -> None:
        """A target outside ``CONTROL_TARGETS`` is refused before any file is read."""
        with pytest.raises(ValueError, match="behavior control target must be one of"):
            reduced_model_features(settings, "categories", require_selection_file=False)
        with pytest.raises(ValueError, match="behavior control target must be one of"):
            load_control_model(settings, "categories")


def onset_settings(settings: dict) -> dict:
    """
    Description
    -----------
    The shipped settings set up for the onset control on the tiny synthetic cohort: a four-spline basis
    (the cohort's histories are eight frames long) and a short optimizer run, so a fold fits in about a
    second.

    Parameters
    ----------
    settings (dict)
        The shipped settings, a fresh copy.

    Returns
    -------
    settings (dict)
        The same dict, modified in place.
    """

    block = settings["nested_vocal_decoding"]["onset_control"]
    block["temporal_basis"]["n_splines"] = 4
    block["max_iter"] = 1500
    return settings


def onset_cohort(seed: int, planted: bool, per_day: int = 120) -> dict:
    """
    Description
    -----------
    A tiny cohort in the shape ``assemble_onset_cohort`` returns, whose class is KNOWN from one
    feature: when ``planted`` a row is a USV onset (label 1) when ``signal`` is positive, with a tenth
    of the labels flipped; when not, the label is a coin independent of every feature. Each day's rows
    are split in two sessions, so the shipped same-day-only onset weights leave every session a sibling
    to be fitted on.

    Parameters
    ----------
    seed (int)
        Seed of the ``numpy`` generator.
    planted (bool)
        Whether ``signal`` drives the label.
    per_day (int)
        Rows per recording day.

    Returns
    -------
    cohort (dict)
        ``design`` (float32, ``(n, 3 * CATEGORY_N_LAGS)``), ``labels``, ``days``, ``sessions``,
        ``session_ids``, ``feature_names``, ``per_session`` and ``skipped``.
    """

    generator = np.random.default_rng(seed)
    n_rows = len(SYNTHETIC_DAYS) * per_day
    base = generator.uniform(-1.0, 1.0, (n_rows, len(SYNTHETIC_FEATURES)))
    design = np.repeat(base, CATEGORY_N_LAGS, axis=1) + generator.normal(
        0.0, 0.05, (n_rows, len(SYNTHETIC_FEATURES) * CATEGORY_N_LAGS))
    if planted:
        labels = (base[:, 0] > 0.0).astype(np.float64)
        flip = generator.random(n_rows) < 0.1
        labels[flip] = 1.0 - labels[flip]
    else:
        labels = (generator.random(n_rows) < 0.4).astype(np.float64)
    days = np.repeat(SYNTHETIC_DAYS, per_day)
    sessions = synthetic_sessions(per_day)
    return {"design": design.astype(np.float32), "labels": labels, "days": days, "sessions": sessions,
            "session_ids": list(SYNTHETIC_SESSIONS),
            "feature_names": list(SYNTHETIC_FEATURES),
            "per_session": {session: {"n_positive": int((labels[sessions == session] == 1).sum()),
                                      "n_tiles": int((labels[sessions == session] == 0).sum()),
                                      "n_tiles_before_cap": int((labels[sessions == session] == 0).sum())}
                            for session in SYNTHETIC_SESSIONS},
            "skipped": {}}


class TestOnsetControl:
    """The onset axis's cohort control: a two-class fit per held-out day on clean onsets against tiles."""

    def test_a_planted_label_is_predicted_out_of_day(self, settings: dict) -> None:
        """A label driven by ``signal`` is recovered on every held-out session under the shipped same-day-only
        weights; the artifact names the onset target, the two classes, the weights, one fold per session (no
        two sharing a record) and the per-session counts and scores."""
        settings = onset_settings(settings)
        cohort = onset_cohort(0, planted=True)
        fitted = fit_onset_control_models(cohort, ["signal", "noise_a"], settings, CATEGORY_N_LAGS)
        assert fitted["target"] == "onset"
        assert fitted["classes"].tolist() == [0, 1]
        assert fitted["training_weights"] == {"same_day": 1.0, "other_days": 0.0}
        assert fitted["held_out_auc"] > 0.85
        assert all(day["auc"] > 0.75 for day in fitted["per_day"].values())
        assert fitted["held_out_log_score_gain"] > 0.0
        assert sorted(fitted["coefficients"]) == SYNTHETIC_SESSIONS
        for day in SYNTHETIC_DAYS:
            assert fitted["coefficients"][f"{day}_120000"] is not fitted["coefficients"][f"{day}_140000"]
        assert fitted["n_vocalizations"] + fitted["n_tiles"] == 4 * 120
        assert sorted(fitted["per_session"]) == SYNTHETIC_SESSIONS
        for session, scores in fitted["per_session"].items():
            assert scores["n_positive"] == cohort["per_session"][session]["n_positive"]
            assert scores["n_vocalizations"] == scores["n_positive"]
            assert scores["auc"] > 0.75

    def test_no_plant_predicts_at_chance(self, settings: dict) -> None:
        """A coin label leaves the held-out AUROC at one half and the log-score gain at or below zero."""
        settings = onset_settings(settings)
        fitted = fit_onset_control_models(onset_cohort(1, planted=False), ["signal", "noise_a"], settings,
                                          CATEGORY_N_LAGS)
        assert abs(fitted["held_out_auc"] - 0.5) < 0.08
        assert fitted["held_out_log_score_gain"] < 0.02

    def test_the_stored_folds_reproduce_the_held_out_log_odds(self, settings: dict) -> None:
        """Each session's stored fold gives that session's rows the log-odds the fit scored them with, so
        the per-session AUROC and gain are reproduced from the artifact alone, one session at a time or all
        at once."""
        settings = onset_settings(settings)
        cohort = onset_cohort(2, planted=True)
        features = ["signal", "noise_a"]
        fitted = fit_onset_control_models(cohort, features, settings, CATEGORY_N_LAGS)
        columns = feature_columns(cohort["feature_names"], features, CATEGORY_N_LAGS)
        together = onset_control_log_odds(fitted, cohort["sessions"], cohort["design"][:, columns], settings)
        for session in SYNTHETIC_SESSIONS:
            rows = np.flatnonzero(cohort["sessions"] == session)
            log_odds = onset_control_log_odds(fitted, cohort["sessions"][rows], cohort["design"][rows][:, columns],
                                              settings)
            assert log_odds.shape == (rows.size,)
            np.testing.assert_allclose(log_odds, together[rows], rtol=1e-6, atol=1e-6)
            probability = 1.0 / (1.0 + np.exp(-log_odds))
            auc = area_under_roc(probability, cohort["labels"][rows])
            assert auc == pytest.approx(fitted["per_session"][session]["auc"], abs=1e-6)
            # the stored log-odds are float32 predictions; a gain rebuilt from them agrees to about 1e-8
            assert balanced_log_score_gain(log_odds, cohort["labels"][rows]) == pytest.approx(
                fitted["per_session"][session]["log_score_gain"], abs=1e-7)

    def test_a_session_with_one_class_in_training_is_refused(self, settings: dict) -> None:
        """Holding out a session must leave both classes in its training rows: under the shipped
        same-day-only weights a session trained on a one-class sibling is refused."""
        settings = onset_settings(settings)
        cohort = onset_cohort(3, planted=True)
        cohort["labels"][cohort["sessions"] == SYNTHETIC_SESSIONS[1]] = 1.0
        with pytest.raises(ValueError, match="one class only"):
            fit_onset_control_models(cohort, ["signal"], settings, CATEGORY_N_LAGS)

    def test_the_wrong_artifact_or_an_unseen_session_is_refused(self, settings: dict) -> None:
        """A multinomial artifact, a session the control has no fold for, or a design of the wrong width is
        refused."""
        settings = onset_settings(settings)
        artifact = {"target": "onset", "features": ["signal"], "n_lags": CATEGORY_N_LAGS,
                    "classes": np.array([0, 1]), "coefficients": {"20250101_120000": {}}}
        known = np.full(3, "20250101_120000")
        with pytest.raises(ValueError, match="needs an onset control"):
            onset_control_log_odds({**artifact, "target": "multinomial"}, known, np.zeros((3, 8)), settings)
        with pytest.raises(KeyError, match="no fold for session"):
            onset_control_log_odds(artifact, np.full(3, "20250109_120000"), np.zeros((3, 8)), settings)
        with pytest.raises(ValueError, match="columns but the control"):
            onset_control_log_odds(artifact, known, np.zeros((3, 5)), settings)

    def test_the_onset_control_is_loaded_at_its_own_key_and_checked(self, settings: dict, tmp_path) -> None:
        """``load_control_model(settings, "onset")`` reads ``paths.behavior_control_model_path.onset`` and
        checks the artifact's features against ``reduced_model_features.onset``."""
        settings = onset_settings(settings)
        fitted = fit_onset_control_models(onset_cohort(4, planted=True), ["signal"], settings, CATEGORY_N_LAGS)
        path = tmp_path / "onset_control.pkl"
        write_control_model(fitted, str(path))
        settings["paths"]["behavior_control_model_path"]["onset"] = str(path)
        settings["nested_vocal_decoding"]["reduced_model_features"]["onset"] = ["signal"]
        loaded = load_control_model(settings, "onset")
        assert loaded["target"] == "onset"
        assert loaded["features"] == ["signal"]
        settings["nested_vocal_decoding"]["reduced_model_features"]["onset"] = ["signal", "noise_a"]
        with pytest.raises(ValueError, match="drift"):
            load_control_model(settings, "onset")


class TestSessionOnsetDesign:
    """The per-session onset-control rows: clean USV onsets against quiet tiles, histories at the center."""

    def test_onsets_and_tiles_are_anchored_at_their_window_centers(self, monkeypatch, tmp_path, settings) -> None:
        """The recorded male's clean USVs are the positives (a noise row and the partner's USV are not),
        the tiles are the occurrence decoder's quiet tiles, and every row's history ends at the frame
        before its window's center: the onset for a USV, ``edge + pre_offset`` for a tile."""
        writer = TestSessionVocalizationDesign()
        session = writer.SESSION
        writer._write(tmp_path, [(50.0, 50.1, "male", False, False),
                                 (60.0, 60.1, "male", True, False),    # noise: never a vocalization
                                 (80.0, 80.1, "female", False, False),  # the partner's
                                 (100.0, 100.1, "male", False, False)])
        settings["paths"]["data_root"] = str(tmp_path)
        settings["cohort"]["min_emitter_usvs_per_session"] = 1
        settings["vocalizations"]["vocal_emitter"] = "self"
        settings["vocal_decoding"]["max_quiet_tiles_per_session"] = 25
        frames = pls.DataFrame({"f": np.arange(writer.N_FRAMES, dtype=np.float64)})
        monkeypatch.setattr(control_module, "build_zscored_feature_frames",
                            lambda **_kwargs: ({session: frames}, {session: writer.FPS}, {}, {}))
        n_lags = 5
        block = session_onset_design(str(tmp_path / session), settings, n_lags)
        assert "reason" not in block
        assert block["n_positive"] == 2
        assert 0 < block["n_tiles"] <= 25
        assert block["n_tiles_before_cap"] >= block["n_tiles"]
        assert block["labels"].tolist() == [1.0] * 2 + [0.0] * block["n_tiles"]
        window = settings["vocalizations"]["spike_window"]
        last_lag = block["design"][:, n_lags - 1]
        np.testing.assert_allclose(last_lag[:2], onset_history_anchor_frames(np.array([50.0, 100.0]), writer.FPS))
        tile_anchors = last_lag[2:]
        # Every tile sits outside the 4 s / 4 s guard band around the vocalizations of EVERY emitter
        # (the noise row at 60 s is not a vocalization and bands nothing): its window ends at least
        # clean_post_seconds before any start and begins at least history_pre_seconds after any stop.
        encoding = settings["kinematic_encoding"]
        centers = (tile_anchors + 1) / writer.FPS
        assert np.any(np.abs(centers - 60.0) < encoding["clean_post_seconds"])
        for start, stop in ((50.0, 50.1), (80.0, 80.1), (100.0, 100.1)):
            assert np.all((centers + window["width_seconds"] - window["pre_offset_seconds"]
                           <= start - encoding["clean_post_seconds"] + 1e-6)
                          | (centers - window["pre_offset_seconds"] >= stop + encoding["history_pre_seconds"] - 1e-6))
        assert block["feature_names"] == ["f"]

    def test_a_usv_without_a_torus_position_is_not_an_onset_row(self, monkeypatch, tmp_path, settings) -> None:
        """The unit side's USV windows come from its USV events, which drop a USV without a torus position;
        the control drops it too, so it is trained only on onsets a unit can score."""
        writer = TestSessionVocalizationDesign()
        session = writer.SESSION
        writer._write(tmp_path, [(50.0, 50.1, "male", False, False), (100.0, 100.1, "male", False, False)],
                      first_coordinates=[0.2, float("nan")])
        settings["paths"]["data_root"] = str(tmp_path)
        settings["cohort"]["min_emitter_usvs_per_session"] = 1
        settings["vocalizations"]["vocal_emitter"] = "self"
        frames = pls.DataFrame({"f": np.arange(writer.N_FRAMES, dtype=np.float64)})
        monkeypatch.setattr(control_module, "build_zscored_feature_frames",
                            lambda **_kwargs: ({session: frames}, {session: writer.FPS}, {}, {}))
        block = session_onset_design(str(tmp_path / session), settings, 5)
        assert block["n_positive"] == 1
        np.testing.assert_allclose(block["design"][0, 4], onset_history_anchor_frames(np.array([50.0]), writer.FPS))

    def test_a_session_with_one_tracked_animal_is_skipped(self, tmp_path, settings) -> None:
        """A session without two tracks contributes nothing, with the reason recorded."""
        settings["paths"]["data_root"] = str(tmp_path)
        writer = TestSessionVocalizationDesign()
        writer._write(tmp_path, [(50.0, 50.1, "male", False, False)])
        video = tmp_path / writer.SESSION / "video" / f"{writer.SESSION}_cam"
        with h5py.File(video / f"{writer.SESSION}_points3d_translated_rotated_metric.h5", "a") as handle:
            del handle["track_names"]
            handle.create_dataset("track_names", data=np.array([b"male"], dtype="S6"))
        block = session_onset_design(str(tmp_path / writer.SESSION), settings, 5)
        assert block["reason"] == "1 tracked animals"


class TestAssembleOnsetCohort:
    """Per-session onset blocks are stacked in order, each row keeps its day and session, the per-session
    counts are recorded, and a bad cohort is refused."""

    @staticmethod
    def _block(session_id: str, n_positive: int, n_tiles: int, value: float, names: list) -> dict:
        """
        Description
        -----------
        A per-session block in the shape ``session_onset_design`` returns: ``n_positive`` onset rows
        followed by ``n_tiles`` quiet-tile rows, the design filled with a constant so the stacked rows
        reveal which session they came from.

        Parameters
        ----------
        session_id (str)
            The session directory basename; its first eight characters are the day.
        n_positive (int)
            Clean USV onsets the session contributes (label 1).
        n_tiles (int)
            Quiet tiles the session contributes (label 0).
        value (float)
            Constant filling the design.
        names (list)
            The resolved feature names.

        Returns
        -------
        block (dict)
            ``session_id``, ``design`` (``(n_positive + n_tiles, 2)``), ``labels``, ``feature_names``,
            ``n_kept``, ``n_positive``, ``n_tiles`` and ``n_tiles_before_cap`` (twice ``n_tiles``).
        """
        return {"session_id": session_id,
                "design": np.full((n_positive + n_tiles, 2), value, dtype=np.float32),
                "labels": np.concatenate([np.ones(n_positive), np.zeros(n_tiles)]),
                "feature_names": list(names), "n_kept": n_positive + n_tiles,
                "n_positive": n_positive, "n_tiles": n_tiles, "n_tiles_before_cap": 2 * n_tiles}

    @staticmethod
    def _patch(monkeypatch, blocks: dict) -> None:
        """
        Description
        -----------
        Replace ``session_onset_design`` with a lookup into ``blocks`` keyed by session directory, checking
        along the way that the worker shim passes the settings and lag count through unchanged.

        Parameters
        ----------
        monkeypatch (pytest.MonkeyPatch)
            Patches the per-session assembler on the module under test.
        blocks (dict)
            ``{session_directory: block}``.

        Returns
        -------
        None
        """
        def lookup(session_directory: str, run_settings: dict, n_lags: int) -> dict:
            """
            Description
            -----------
            Return the prepared block for ``session_directory`` after checking the forwarded arguments.

            Parameters
            ----------
            session_directory (str)
                The session directory the shim forwarded.
            run_settings (dict)
                The settings the shim forwarded; must be the sentinel dict.
            n_lags (int)
                The lag count the shim forwarded; must be 7.

            Returns
            -------
            block (dict)
                ``blocks[session_directory]``.
            """
            assert run_settings == {"sentinel": True}
            assert n_lags == 7
            return blocks[session_directory]

        monkeypatch.setattr(control_module, "session_onset_design", lookup)

    def test_blocks_are_stacked_in_order_with_days_counts_and_skips(self, monkeypatch, serial_pools: type) -> None:
        """
        Description
        -----------
        Three listed sessions: the first contributes 2 onsets and 1 tile, the second is skipped with a
        reason, the third contributes 1 onset and 3 tiles on another day. The result must stack the two
        contributing blocks in LISTED order (3 rows of 1.0 then 4 of 2.0), keep each block's labels in
        place (onsets first, then tiles), give every row the first eight characters of its session id as
        its day and the whole id as its session, record each contributing session's positive and tile
        counts (with the tile count before the cap), carry the skip reason, keep the shared feature
        names, and open one pool with the requested worker count.

        Parameters
        ----------
        monkeypatch (pytest.MonkeyPatch)
            Patches the per-session assembler.
        serial_pools (type)
            The in-process executor class, whose recorded pool arguments are checked.

        Returns
        -------
        None
        """
        names = ["self.speed", "head-head"]
        self._patch(monkeypatch, {
            "/data/20250101_100000": self._block("20250101_100000", 2, 1, 1.0, names),
            "/data/20250102_100000": {"session_id": "20250102_100000",
                                      "reason": "0 clean onsets and 4 quiet tiles with a full history"},
            "/data/20250103_100000": self._block("20250103_100000", 1, 3, 2.0, names)})
        cohort = assemble_onset_cohort(["/data/20250101_100000", "/data/20250102_100000",
                                        "/data/20250103_100000"], {"sentinel": True}, 7, 3)
        np.testing.assert_array_equal(cohort["design"][:, 0], [1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0])
        np.testing.assert_array_equal(cohort["labels"], [1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0])
        assert cohort["days"].tolist() == ["20250101"] * 3 + ["20250103"] * 4
        assert cohort["sessions"].tolist() == ["20250101_100000"] * 3 + ["20250103_100000"] * 4
        assert cohort["session_ids"] == ["20250101_100000", "20250103_100000"]
        assert cohort["per_session"] == {
            "20250101_100000": {"n_positive": 2, "n_tiles": 1, "n_tiles_before_cap": 2},
            "20250103_100000": {"n_positive": 1, "n_tiles": 3, "n_tiles_before_cap": 6}}
        assert cohort["skipped"] == {"20250102_100000": "0 clean onsets and 4 quiet tiles with a full history"}
        assert cohort["feature_names"] == names
        assert serial_pools.requested_workers == [3]
        assert serial_pools.contexts == ["serial-context"]

    def test_a_cohort_with_no_contributing_session_is_refused(self, monkeypatch, serial_pools: type) -> None:
        """
        Description
        -----------
        When every listed session is skipped there is nothing to fit, so the assembly must raise
        ``ValueError`` saying no session contributes and naming the skipped session with its reason,
        rather than return an empty design for the fit to fail on later.

        Parameters
        ----------
        monkeypatch (pytest.MonkeyPatch)
            Patches the per-session assembler.
        serial_pools (type)
            The in-process executor class, whose recorded pool arguments are checked.

        Returns
        -------
        None
        """
        self._patch(monkeypatch, {"/data/20250101_100000": {"session_id": "20250101_100000",
                                                            "reason": "1 tracked animals"}})
        with pytest.raises(ValueError, match=r"no session contributes to the onset control.*1 tracked animals"):
            assemble_onset_cohort(["/data/20250101_100000"], {"sentinel": True}, 7, 1)
        assert serial_pools.requested_workers == [1]

    def test_sessions_resolving_different_features_are_refused(self, monkeypatch, serial_pools: type) -> None:
        """
        Description
        -----------
        Two sessions resolving the same features in a DIFFERENT order would stack design columns that do
        not line up, so the assembly must raise ``ValueError`` naming the offending (second) session.

        Parameters
        ----------
        monkeypatch (pytest.MonkeyPatch)
            Patches the per-session assembler.
        serial_pools (type)
            The in-process executor class, whose recorded pool arguments are checked.

        Returns
        -------
        None
        """
        self._patch(monkeypatch, {
            "/data/20250101_100000": self._block("20250101_100000", 2, 2, 1.0, ["a", "b"]),
            "/data/20250102_100000": self._block("20250102_100000", 2, 2, 2.0, ["b", "a"])})
        with pytest.raises(ValueError, match="20250102_100000 assembled features"):
            assemble_onset_cohort(["/data/20250101_100000", "/data/20250102_100000"], {"sentinel": True}, 7, 1)
        assert serial_pools.requested_workers == [1]
