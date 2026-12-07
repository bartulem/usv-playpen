"""
@author: bartulem
Unit tests for
``usv_playpen.modeling.jax_multinomial_logistic_regression`` — the
JAX/Optax smooth multinomial logistic classifier used for the vocal-
category analyses.

Coverage: end-to-end ("maximal") -- weight/bias initialization (the bias
is seeded from the empirical log-priors so the untrained softmax matches
the class marginal), then a full fit / predict / predict_proba cycle on a
small, well-separated 3-class synthetic problem where the model must reach
high accuracy. Reproducibility is pinned via ``random_state`` and the
constructor / fit validation paths are exercised. Further branches: the
balanced (prior-neutralized) prediction, the class-weighting and binary
expansion paths, verbose / convergence reporting, the fused ``lax`` loop, the
reflective order-2 smoothness boundary, and the focal-modulator clamp at
float32 saturation.
"""

from __future__ import annotations

import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

# See the bivariate test for the rationale: importing the optax-backed
# estimator emits a one-time JAX DeprecationWarning at collection time
# that `filterwarnings = ["error"]` would otherwise promote to an error.
with warnings.catch_warnings():
    warnings.simplefilter("ignore", DeprecationWarning)
    from usv_playpen.modeling.jax_multinomial_logistic_regression import (
        SmoothMultinomialLogisticRegression,
        _multinomial_loss_static,
        binary_logistic_basis,
        binary_logistic_coefficients,
        binary_logistic_design,
        binary_logistic_filter_shapes,
        binary_logistic_probability,
        fit_binary_logistic,
    )


def _make_separable_3class(n_per_class=80, n_inputs=4, seed=0):
    """
    Description
    -----------
    Synthesize a well-separated, balanced 3-class problem so a correct
    classifier reaches near-perfect training accuracy.

    Parameters
    ----------
    n_per_class (int)
        Samples per class.
    n_inputs (int)
        Width of the design matrix (the class centers use the first three
        columns, so it must be 4 here).
    seed (int)
        Seed for the NumPy default-RNG.

    Returns
    -------
    X (np.ndarray)
        ``(3 * n_per_class, n_inputs)`` design matrix, ``float64``.
    y (np.ndarray)
        ``(3 * n_per_class,)`` integer labels in ``{0, 1, 2}``.
    """

    rng = np.random.default_rng(seed)
    centers = np.array([
        [4.0, 0.0, 0.0, 0.0],
        [0.0, 4.0, 0.0, 0.0],
        [0.0, 0.0, 4.0, 0.0],
    ])
    X_chunks, y_chunks = [], []
    for cls, c in enumerate(centers):
        X_chunks.append(rng.normal(c, 0.4, size=(n_per_class, n_inputs)))
        y_chunks.append(np.full(n_per_class, cls))
    X = np.concatenate(X_chunks, axis=0).astype(np.float64)
    y = np.concatenate(y_chunks, axis=0)
    return X, y


def _fit_kwargs(n_inputs):
    """
    Description
    -----------
    Clean-fit hyperparameters: no smoothness penalty, light L2, uniform
    class weights (the synthetic data is already balanced).

    Parameters
    ----------
    n_inputs (int)
        Number of design columns, passed as ``n_features`` with one time bin.

    Returns
    -------
    kwargs (dict)
        Constructor keyword arguments for ``SmoothMultinomialLogisticRegression``.
    """

    return {
        "n_features": n_inputs, "n_time_bins": 1,
        "lambda_smooth": 0.0, "l2_reg": 1e-3, "focal_gamma": 0.0,
        "uniform_class_weights": True,
        "learning_rate": 0.05, "max_iter": 2000, "tol": 1e-7,
        "random_state": 0,
    }


def _make_imbalanced_3class(counts=(120, 60, 20), n_inputs=4, seed=2):
    """
    Description
    -----------
    Synthesize an imbalanced, well-separated 3-class problem.

    The class counts are deliberately uneven so the default (non-uniform)
    softened inverse-frequency class-weighting branch in ``fit`` is
    exercised — the rare class receives a larger alpha / smoothness
    weight than the common class.

    Parameters
    ----------
    counts (tuple of int)
        Per-class sample counts (length sets the number of classes).
    n_inputs (int)
        Width of the design matrix.
    seed (int)
        Seed for the NumPy default-RNG so the data is reproducible.

    Returns
    -------
    X (np.ndarray)
        ``(sum(counts), n_inputs)`` design matrix, ``float64``.
    y (np.ndarray)
        ``(sum(counts),)`` integer class labels.
    """

    rng = np.random.default_rng(seed)
    centers = np.array([
        [4.0, 0.0, 0.0, 0.0],
        [0.0, 4.0, 0.0, 0.0],
        [0.0, 0.0, 4.0, 0.0],
    ])
    X_chunks, y_chunks = [], []
    for cls, n in enumerate(counts):
        X_chunks.append(rng.normal(centers[cls], 0.4, size=(n, n_inputs)))
        y_chunks.append(np.full(n, cls))
    X = np.concatenate(X_chunks, axis=0).astype(np.float64)
    y = np.concatenate(y_chunks, axis=0)
    return X, y


def _make_binary(n_per_class=80, n_inputs=4, seed=3):
    """
    Description
    -----------
    Synthesize a well-separated 2-class problem.

    A binary target makes ``LabelBinarizer`` emit a single column, which
    triggers the ``Y_onehot = np.hstack([1 - Y_onehot, Y_onehot])``
    two-column expansion branch in ``fit``.

    Parameters
    ----------
    n_per_class (int)
        Samples per class.
    n_inputs (int)
        Width of the design matrix.
    seed (int)
        Seed for the NumPy default-RNG.

    Returns
    -------
    X (np.ndarray)
        Design matrix, ``float64``.
    y (np.ndarray)
        Integer ``{0, 1}`` labels.
    """

    rng = np.random.default_rng(seed)
    centers = np.array([
        [4.0, 0.0, 0.0, 0.0],
        [0.0, 4.0, 0.0, 0.0],
    ])
    X_chunks, y_chunks = [], []
    for cls, c in enumerate(centers):
        X_chunks.append(rng.normal(c, 0.4, size=(n_per_class, n_inputs)))
        y_chunks.append(np.full(n_per_class, cls))
    X = np.concatenate(X_chunks, axis=0).astype(np.float64)
    y = np.concatenate(y_chunks, axis=0)
    return X, y


class TestInitParams:
    """``_initialize_params``: weight shape and the log-prior bias seed."""

    def test_bias_equals_log_priors_and_weight_shape(self):
        """The bias is initialized verbatim from the supplied log-priors,
        and the weight matrix is ``(n_inputs, n_classes)``."""

        log_priors = jnp.log(jnp.array([0.2, 0.3, 0.5]))
        W, b = SmoothMultinomialLogisticRegression._initialize_params(
            n_inputs=4, n_classes=3, key=jax.random.PRNGKey(0), log_priors=log_priors,
        )
        assert W.shape == (4, 3)
        np.testing.assert_array_equal(np.asarray(b), np.asarray(log_priors))

    def test_log_prior_bias_reproduces_marginal_at_step_zero(self):
        """At step 0 (zero feature contribution) the softmax of the bias
        equals the empirical class prior."""

        priors = np.array([0.2, 0.3, 0.5])
        log_priors = jnp.log(jnp.array(priors))
        _, b = SmoothMultinomialLogisticRegression._initialize_params(
            4, 3, jax.random.PRNGKey(1), log_priors,
        )
        b = np.asarray(b)
        softmax = np.exp(b) / np.exp(b).sum()
        np.testing.assert_allclose(softmax, priors, atol=1e-6)


class TestConstructorValidation:
    """Constructor argument guards."""

    def test_bad_smoothness_order_raises(self):
        """Only first/second-order smoothness penalties are supported."""

        with pytest.raises(ValueError, match='smoothness_derivative_order must be 1 or 2'):
            SmoothMultinomialLogisticRegression(smoothness_derivative_order=0)


class TestFitPredictProba:
    """The fit / predict / predict_proba cycle on separable data."""

    def test_high_accuracy_on_separable_data(self):
        """The classifier reaches near-perfect accuracy on a cleanly
        separable 3-class problem; coef/classes carry the expected
        shapes."""

        X, y = _make_separable_3class()
        model = SmoothMultinomialLogisticRegression(**_fit_kwargs(X.shape[1])).fit(X, y)
        assert model.coef_.shape == (3, X.shape[1])
        np.testing.assert_array_equal(model.classes_, np.array([0, 1, 2]))
        acc = float(np.mean(model.predict(X) == y))
        assert acc > 0.97

    def test_grad_clip_norm_is_a_configurable_hyperparameter(self):
        """``grad_clip_norm`` replaces the previously hard-coded ``1.0`` global-norm
        clip: it is stored as an estimator hyperparameter and threaded into both
        optimizer builders (the default Python-loop step and the fused ``lax``
        loop), so a fit under a custom clip still trains to finite weights."""

        X, y = _make_separable_3class()
        model = SmoothMultinomialLogisticRegression(**{**_fit_kwargs(X.shape[1]), "grad_clip_norm": 0.5})
        assert model.grad_clip_norm == 0.5
        model.fit(X, y)
        assert np.all(np.isfinite(model.coef_))
        assert float(np.mean(model.predict(X) == y)) > 0.9

        lax_model = SmoothMultinomialLogisticRegression(
            **{**_fit_kwargs(X.shape[1]), "grad_clip_norm": 0.5, "_use_lax_loop": True}
        )
        lax_model.fit(X, y)
        assert np.all(np.isfinite(lax_model.coef_))

    def test_predict_proba_rows_sum_to_one(self):
        """Predicted probabilities form a valid distribution per sample."""

        X, y = _make_separable_3class()
        model = SmoothMultinomialLogisticRegression(**_fit_kwargs(X.shape[1])).fit(X, y)
        proba = model.predict_proba(X)
        assert proba.shape == (X.shape[0], 3)
        np.testing.assert_allclose(proba.sum(axis=1), np.ones(X.shape[0]), atol=1e-6)
        assert np.all(proba >= 0.0)

    def test_predict_returns_class_labels(self):
        """``predict`` returns labels drawn from the trained class set."""

        X, y = _make_separable_3class()
        model = SmoothMultinomialLogisticRegression(**_fit_kwargs(X.shape[1])).fit(X, y)
        preds = model.predict(X)
        assert set(np.unique(preds)).issubset({0, 1, 2})

    def test_reproducible_under_random_state(self):
        """Two fits with the same ``random_state`` produce identical
        coefficients."""

        X, y = _make_separable_3class()
        m1 = SmoothMultinomialLogisticRegression(**_fit_kwargs(X.shape[1])).fit(X, y)
        m2 = SmoothMultinomialLogisticRegression(**_fit_kwargs(X.shape[1])).fit(X, y)
        np.testing.assert_array_equal(m1.coef_, m2.coef_)
        np.testing.assert_array_equal(m1.intercept_, m2.intercept_)

    def test_wrong_column_count_raises(self):
        """``fit`` rejects an X whose width disagrees with
        ``n_features * n_time_bins``."""

        X, y = _make_separable_3class(n_inputs=4)
        with pytest.raises(ValueError, match=r'Input X has 4 columns, but init parameters expect'):
            SmoothMultinomialLogisticRegression(n_features=3, n_time_bins=1).fit(X, y)


class TestBalancedPrediction:
    """``balanced=True`` prediction, which removes the stored log-priors from the logits."""

    def test_predict_proba_balanced_subtracts_log_priors(self):
        """``predict_proba(balanced=True)`` subtracts the stored log-priors
        from the logits, yielding a valid distribution that differs from the
        unbalanced probabilities on an imbalanced fit."""

        X, y = _make_imbalanced_3class()
        kwargs = _fit_kwargs(X.shape[1])
        kwargs.update(uniform_class_weights=False)
        model = SmoothMultinomialLogisticRegression(**kwargs).fit(X, y)
        proba_bal = model.predict_proba(X, balanced=True)
        proba_raw = model.predict_proba(X, balanced=False)
        np.testing.assert_allclose(
            proba_bal.sum(axis=1), np.ones(X.shape[0]), atol=1e-6,
        )
        # On an imbalanced fit the prior-neutralized probabilities differ
        # from the raw ones (the log-prior subtraction is non-trivial).
        assert not np.allclose(proba_bal, proba_raw)

    def test_predict_balanced_returns_valid_labels(self):
        """``predict(balanced=True)`` routes through the balanced softmax and
        returns labels from the trained class set."""

        X, y = _make_imbalanced_3class()
        kwargs = _fit_kwargs(X.shape[1])
        kwargs.update(uniform_class_weights=False)
        model = SmoothMultinomialLogisticRegression(**kwargs).fit(X, y)
        preds = model.predict(X, balanced=True)
        assert set(np.unique(preds)).issubset({0, 1, 2})

    def test_balanced_log_odds_are_centered_under_class_weights(self):
        """A class-weighted fit on pure-noise features gives balanced log-odds centered on zero.

        The softened inverse-frequency weights make the intercept absorb only half the log class ratio,
        so subtracting the plain class frequencies would leave a constant tilt of half the log ratio
        toward the rarer class; subtracting the effective (weighted) prior removes it."""

        rng = np.random.default_rng(4)
        n_rare, n_common, n_inputs = 100, 1000, 3
        X = rng.standard_normal((n_rare + n_common, n_inputs))
        y = np.concatenate([np.ones(n_rare, dtype=int), np.zeros(n_common, dtype=int)])
        kwargs = _fit_kwargs(n_inputs)
        kwargs.update(uniform_class_weights=False, l2_reg=1e-2)
        model = SmoothMultinomialLogisticRegression(**kwargs).fit(X, y)
        proba = model.predict_proba(X, balanced=True)
        log_odds = np.log(proba[:, 1]) - np.log(proba[:, 0])
        half_log_ratio = 0.5 * np.log(n_common / n_rare)
        assert abs(float(log_odds.mean())) < 0.25
        plain = (X @ model.coef_.T + model.intercept_ - model.log_priors_)
        plain_log_odds = plain[:, 1] - plain[:, 0]
        assert abs(float(plain_log_odds.mean()) - half_log_ratio) < 0.25
        weighted_counts = model.class_weights_ * np.bincount(y)
        np.testing.assert_allclose(model.effective_log_priors_,
                                   np.log(weighted_counts / weighted_counts.sum() + 1e-8), atol=1e-5)

    def test_effective_prior_equals_plain_prior_under_uniform_weights(self):
        """With uniform class weights the effective prior is the plain class frequency."""

        X, y = _make_imbalanced_3class()
        model = SmoothMultinomialLogisticRegression(**_fit_kwargs(X.shape[1])).fit(X, y)
        np.testing.assert_allclose(model.class_weights_, np.ones(3), atol=1e-6)
        np.testing.assert_allclose(model.effective_log_priors_, model.log_priors_, atol=1e-5)


class TestClassWeightingBranches:
    """The softened inverse-frequency class weights and the binary two-column expansion."""

    def test_softened_inverse_frequency_weights(self):
        """With ``uniform_class_weights=False`` on imbalanced data the
        softened inverse-frequency class-weight branch in ``fit`` runs and
        the classifier still reaches high accuracy."""

        X, y = _make_imbalanced_3class()
        kwargs = _fit_kwargs(X.shape[1])
        kwargs.update(uniform_class_weights=False, focal_gamma=2.0)
        model = SmoothMultinomialLogisticRegression(**kwargs).fit(X, y)
        acc = float(np.mean(model.predict(X) == y))
        assert acc > 0.9

    def test_binary_target_expands_to_two_columns(self):
        """A binary target makes ``LabelBinarizer`` emit one column, which is
        expanded to two; the resulting model exposes two classes and
        classifies the separable problem accurately."""

        X, y = _make_binary()
        model = SmoothMultinomialLogisticRegression(**_fit_kwargs(X.shape[1])).fit(X, y)
        assert model.coef_.shape == (2, X.shape[1])
        np.testing.assert_array_equal(model.classes_, np.array([0, 1]))
        acc = float(np.mean(model.predict(X) == y))
        assert acc > 0.97


class TestVerboseAndConvergence:
    """Verbose progress output and the convergence bookkeeping of the Python loop."""

    def test_verbose_prints_convergence(self, capsys):
        """``verbose=True`` with a loose ``tol`` prints the start banner and
        the convergence message — exercising the verbose convergence branch
        in the Python for-loop path."""

        X, y = _make_separable_3class()
        kwargs = _fit_kwargs(X.shape[1])
        kwargs.update(verbose=True, tol=1e9, max_iter=600, learning_rate=1e-4)
        model = SmoothMultinomialLogisticRegression(**kwargs).fit(X, y)
        captured = capsys.readouterr().out
        assert "Starting JAX optimization" in captured
        assert model.converged_ is True
        assert "Converged at iteration" in captured

    def test_verbose_prints_periodic_loss(self, capsys):
        """``verbose=True`` with a tight ``tol`` (so the loop does not
        converge before step 500) prints the periodic ``Iter ...: Loss``
        progress line — exercising the verbose loss-print branch."""

        X, y = _make_separable_3class()
        kwargs = _fit_kwargs(X.shape[1])
        kwargs.update(verbose=True, tol=1e-12, max_iter=600, learning_rate=1e-3)
        SmoothMultinomialLogisticRegression(**kwargs).fit(X, y)
        captured = capsys.readouterr().out
        assert "Starting JAX optimization" in captured
        assert "Loss =" in captured

    def test_tiny_max_iter_does_not_converge(self):
        """A tiny ``max_iter`` (below the first 100-step convergence check)
        leaves ``converged_=False`` and caps ``n_iter_``."""

        X, y = _make_separable_3class()
        kwargs = _fit_kwargs(X.shape[1])
        kwargs.update(max_iter=5)
        model = SmoothMultinomialLogisticRegression(**kwargs).fit(X, y)
        assert model.converged_ is False
        assert model.n_iter_ == 5


class TestLaxLoopPath:
    """The fused ``jax.lax.while_loop`` training path."""

    def test_lax_loop_classifies_separable_data(self):
        """The fused ``jax.lax.while_loop`` training path (``_use_lax_loop
        =True``) classifies the separable problem, exercising
        ``_multinomial_train_loop_jit`` and ``_multinomial_loss_static``."""

        X, y = _make_separable_3class()
        kwargs = _fit_kwargs(X.shape[1])
        kwargs.update(_use_lax_loop=True, max_iter=1500)
        model = SmoothMultinomialLogisticRegression(**kwargs).fit(X, y)
        acc = float(np.mean(model.predict(X) == y))
        assert acc > 0.9
        assert model.n_iter_ > 0

    def test_lax_loop_converges_with_loose_tol(self):
        """With a loose ``tol`` the fused loop's in-graph convergence check
        fires, setting ``converged_=True`` before the iteration cap."""

        X, y = _make_separable_3class()
        kwargs = _fit_kwargs(X.shape[1])
        kwargs.update(_use_lax_loop=True, tol=1e9, max_iter=600)
        model = SmoothMultinomialLogisticRegression(**kwargs).fit(X, y)
        assert model.converged_ is True
        assert model.n_iter_ < 600


class TestSmoothnessBoundary:
    """The order-2 temporal-smoothness penalty uses reflective (Neumann)
    boundary conditions: in addition to the interior second-differences it
    penalizes the filter's edge SLOPE at each end (as if the filter were
    mirrored beyond the window). This constrains the endpoints exactly like the
    interior and removes the open-boundary edge blow-up, mirroring
    ``SmoothTorusManifoldRegression._smoothness_penalty``.
    """

    @staticmethod
    def _isolated_smooth_loss(W, b, n_feats, n_time, lam_smooth, class_weights, order):
        """
        Description
        -----------
        Return the smoothness term of the multinomial loss in isolation.

        Evaluating ``_multinomial_loss_static`` with an all-zero design matrix
        makes every logit equal to the bias ``b`` regardless of ``W``, so the
        focal data term is W-independent; with ``l2_reg=0`` the only remaining
        W-dependent term is the smoothness penalty. Because
        ``smooth_loss(0) == 0``, the difference ``loss(W) - loss(0)`` equals
        ``smooth_loss(W)`` exactly, letting the reflective-boundary formula be
        checked without reaching into the private penalty expression.

        Parameters
        ----------
        W (np.ndarray)
            Weight matrix of shape ``(n_feats * n_time, n_classes)``.
        b (np.ndarray)
            Bias vector of shape ``(n_classes,)``.
        n_feats (int)
            Number of features in the filter grid.
        n_time (int)
            Number of time bins per feature (``W`` is reshaped along this axis).
        lam_smooth (float)
            Smoothness regularization strength.
        class_weights (np.ndarray)
            Per-class weights of shape ``(n_classes,)`` applied to the penalty.
        order (int)
            Derivative order of the smoothness penalty (1 or 2).

        Returns
        -------
        smooth_loss (float)
            The isolated ``smooth_loss(W)`` value.
        """

        n_obs, n_classes = 8, W.shape[1]
        X = jnp.zeros((n_obs, n_feats * n_time), dtype=jnp.float32)
        rng = np.random.default_rng(0)
        Y = jnp.asarray(
            np.eye(n_classes)[rng.integers(0, n_classes, n_obs)], dtype=jnp.float32
        )
        sample_weight = jnp.ones(n_obs, dtype=jnp.float32)
        cw = jnp.asarray(class_weights, dtype=jnp.float32)
        W_j = jnp.asarray(W, dtype=jnp.float32)
        b_j = jnp.asarray(b, dtype=jnp.float32)
        args = (X, Y, sample_weight, n_feats, n_time,
                float(lam_smooth), 0.0, cw, 0.0, order)
        loss_w = float(_multinomial_loss_static((W_j, b_j), *args))
        loss_0 = float(_multinomial_loss_static((jnp.zeros_like(W_j), b_j), *args))
        return loss_w - loss_0

    def test_order2_penalizes_edge_slopes(self):
        """For order 2 the isolated smoothness penalty equals the reflective
        operator's value -- interior second-differences PLUS the two edge
        slopes -- and strictly exceeds the interior-only (open-boundary) value,
        proving the endpoints are genuinely constrained."""

        n_feats, n_time, n_classes = 2, 6, 3
        rng = np.random.default_rng(7)
        W = rng.standard_normal((n_feats * n_time, n_classes))
        b = rng.standard_normal(n_classes)
        class_weights = np.array([1.0, 0.7, 1.5])
        lam_smooth = 3.0

        actual = self._isolated_smooth_loss(
            W, b, n_feats, n_time, lam_smooth, class_weights, order=2
        )

        W_grid = W.reshape(n_feats, n_time, n_classes)
        interior = (np.diff(W_grid, n=2, axis=1) ** 2).sum(axis=(0, 1))
        left_slope = ((W_grid[:, 1, :] - W_grid[:, 0, :]) ** 2).sum(axis=0)
        right_slope = ((W_grid[:, -2, :] - W_grid[:, -1, :]) ** 2).sum(axis=0)
        reflective = interior + left_slope + right_slope
        expected = 0.5 * lam_smooth * float((reflective * class_weights).sum())
        interior_only = 0.5 * lam_smooth * float((interior * class_weights).sum())

        assert np.isclose(actual, expected, rtol=1e-4, atol=1e-5)
        assert actual > interior_only + 1e-6

    def test_order2_without_reflective_edges_is_the_plain_pspline_penalty(self):
        """With ``smoothness_reflective_edges=False`` the order-2 penalty is the
        interior (open-boundary) second-difference energy only -- pyGAM's penalty
        on spline coefficients -- with no edge-slope terms."""

        n_feats, n_time, n_classes = 2, 6, 3
        rng = np.random.default_rng(7)
        W = rng.standard_normal((n_feats * n_time, n_classes))
        b = rng.standard_normal(n_classes)
        class_weights = np.array([1.0, 0.7, 1.5])
        lam_smooth = 3.0
        X = jnp.zeros((8, n_feats * n_time), dtype=jnp.float32)
        Y = jnp.asarray(np.eye(n_classes)[rng.integers(0, n_classes, 8)], dtype=jnp.float32)
        args = (X, Y, jnp.ones(8, dtype=jnp.float32), n_feats, n_time, lam_smooth, 0.0,
                jnp.asarray(class_weights, dtype=jnp.float32), 0.0, 2, False)
        W_j = jnp.asarray(W, dtype=jnp.float32)
        b_j = jnp.asarray(b, dtype=jnp.float32)
        actual = float(_multinomial_loss_static((W_j, b_j), *args)) - float(_multinomial_loss_static((jnp.zeros_like(W_j), b_j), *args))

        interior = (np.diff(W.reshape(n_feats, n_time, n_classes), n=2, axis=1) ** 2).sum(axis=(0, 1))
        expected = 0.5 * lam_smooth * float((interior * class_weights).sum())
        assert np.isclose(actual, expected, rtol=1e-4, atol=1e-5)

    def test_reflective_edges_switch_reaches_the_fit(self):
        """The estimator stores the switch and fits with either setting."""

        rng = np.random.default_rng(1)
        X = rng.standard_normal((60, 6))
        y = rng.integers(0, 3, 60)
        for reflective in (True, False):
            model = SmoothMultinomialLogisticRegression(n_features=1, n_time_bins=6, smoothness_derivative_order=2,
                                                        smoothness_reflective_edges=reflective, max_iter=50).fit(X, y)
            assert model.smoothness_reflective_edges is reflective
            assert model.coef_.shape == (3, 6)

    def test_order1_has_no_boundary_augmentation(self):
        """The reflective augmentation is order-2 specific; a first-order
        penalty remains the plain forward-difference energy with no extra edge
        term, so the isolated loss matches the open-boundary formula exactly."""

        n_feats, n_time, n_classes = 1, 5, 2
        rng = np.random.default_rng(11)
        W = rng.standard_normal((n_feats * n_time, n_classes))
        b = rng.standard_normal(n_classes)
        class_weights = np.array([1.0, 1.0])
        lam_smooth = 2.0

        actual = self._isolated_smooth_loss(
            W, b, n_feats, n_time, lam_smooth, class_weights, order=1
        )

        W_grid = W.reshape(n_feats, n_time, n_classes)
        first_diff = (np.diff(W_grid, n=1, axis=1) ** 2).sum(axis=(0, 1))
        expected = 0.5 * lam_smooth * float((first_diff * class_weights).sum())

        assert np.isclose(actual, expected, rtol=1e-4, atol=1e-5)


class TestFocalSaturation:
    """The focal modulator's base is clamped at ``1e-7`` so an event whose float32 softmax
    probability rounds to exactly 1 (logit margin above ~17) no longer poisons the gradient."""

    @staticmethod
    def _saturated_problem():
        """
        Description
        -----------
        Three events, one feature with two frames, four classes; event 0 is separated by a
        logit margin of 25, so its ``p_t`` is exactly ``1.0`` in float32.

        Returns
        -------
        X (jnp.ndarray)
            (3, 2) float32 design.
        Y (jnp.ndarray)
            (3, 4) int32 one-hot targets (classes 0, 1, 2).
        params (tuple)
            ``(W, b)``: (2, 4) weights with ``W[0, 0] = 25`` and a (4,) zero bias.
        sw (jnp.ndarray)
            (3,) unit sample weights.
        cw (jnp.ndarray)
            (4,) unit class weights.
        """

        X = jnp.array([[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]], dtype=jnp.float32)
        Y = jnp.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]], dtype=jnp.int32)
        W = jnp.zeros((2, 4), dtype=jnp.float32).at[0, 0].set(25.0)
        b = jnp.zeros(4, dtype=jnp.float32)
        sw = jnp.ones(3, dtype=jnp.float32)
        cw = jnp.ones(4, dtype=jnp.float32)
        return X, Y, (W, b), sw, cw

    def test_saturated_event_is_exact_in_float32(self):
        """Precondition for the clamp tests: the fixture really saturates, i.e. event 0's float32
        ``p_t`` is exactly 1, which is what made ``(1 - p_t) ** gamma`` produce a NaN gradient."""
        X, Y, (W, b), _, _ = self._saturated_problem()
        pt = jnp.sum(jax.nn.softmax(X @ W + b, axis=-1) * Y, axis=1)
        assert float(pt[0]) == 1.0

    @pytest.mark.parametrize("gamma", [0.5, 1.0, 2.0])
    def test_gradient_is_finite_at_saturation(self, gamma):
        """Before the clamp ``gamma = 0.5`` gave ``-inf * 0 = NaN`` here (the per-fold failure of the
        raw-lag multinomial selection); every exponent must now give a finite gradient."""

        X, Y, params, sw, cw = self._saturated_problem()
        grads = jax.grad(_multinomial_loss_static)(params, X, Y, sw, 1, 2, 0.0, 0.0, cw, gamma, 1, True)
        assert bool(jnp.isfinite(grads[0]).all())
        assert bool(jnp.isfinite(grads[1]).all())

    def test_loss_unchanged_away_from_saturation(self):
        """For ``p_t < 1 - 1e-7`` the clamp is inactive: the loss equals the unclamped focal formula."""

        X, Y, (W, _), sw, cw = self._saturated_problem()
        W_mild = W.at[0, 0].set(2.0)
        b = jnp.zeros(4, dtype=jnp.float32)
        gamma = 0.5
        probs = jax.nn.softmax(X @ W_mild + b, axis=-1)
        pt = jnp.sum(probs * Y, axis=1)
        expected = jnp.mean((1.0 - pt) ** gamma * -jnp.log(pt + 1e-8))
        actual = _multinomial_loss_static((W_mild, b), X, Y, sw, 1, 2, 0.0, 0.0, cw, gamma, 1, True)
        assert float(jnp.abs(actual - expected)) < 1e-6

    def test_fit_with_fractional_gamma_stays_finite(self):
        """A full fit with the shipped ``focal_gamma = 0.5`` on separable data ends with finite weights."""

        X, y = _make_separable_3class()
        model = SmoothMultinomialLogisticRegression(**{**_fit_kwargs(X.shape[1]), "focal_gamma": 0.5}).fit(X, y)
        assert np.all(np.isfinite(model.coef_))
        assert float(np.mean(model.predict(X) == y)) > 0.9


def _binary_block(basis_type: str = 'bspline', n_splines: int = 6, tune: bool = False) -> dict:
    """
    Description
    -----------
    A small ``binary_logistic`` settings block for the two-class helpers: the shipped keys with a
    short optimizer and a few splines, so a synthetic fit takes a moment.

    Parameters
    ----------
    basis_type (str)
        ``'bspline'`` or ``'none'``.
    n_splines (int)
        Splines of the B-spline basis.
    tune (bool)
        The ``tune_regularization_bool`` flag.

    Returns
    -------
    block (dict)
        The settings block.
    """

    return {
        'bin_resizing_factor': 1,
        'lambda_smooth_fixed': 1e-3,
        'l2_reg_fixed': 1e-3,
        'smoothness_derivative_order': 1,
        'temporal_basis': {'type': basis_type, 'n_splines': n_splines, 'spline_order': 3,
                           'lambda_smooth_fixed': 1e-5, 'l2_reg_fixed': 1e-5, 'l2_lag_alpha': 0,
                           'lambda_smooth_decades_each_side': 2},
        'learning_rate': 0.05,
        'max_iter': 300,
        'tol': 1e-6,
        'random_state': 0,
        'verbose': False,
        'use_lax_loop': False,
        'focal_loss_gamma': 0.0,
        'tune_regularization_bool': tune,
        'tune_regularization_params': {'lambda_smooth_decades_each_side': 0, 'l2_reg_decades_each_side': 0,
                                       'inner_cv_folds': 2, 'inner_cv_scoring_metric': 'auc',
                                       'inner_cv_use_one_se_rule': False, 'inner_max_iter': 20},
    }


def _planted_two_class(history_frames: int = 24, n_per_class: int = 60, seed: int = 0) -> tuple:
    """
    Description
    -----------
    Two-class windows whose positive class carries a planted late-lag ramp on one feature and
    nothing on a second, noise-only feature.

    Parameters
    ----------
    history_frames (int)
        Frames per window.
    n_per_class (int)
        Windows per class.
    seed (int)
        Generator seed.

    Returns
    -------
    windows (list)
        ``[signal, noise]`` arrays of shape ``(2 * n_per_class, history_frames)``.
    labels (np.ndarray)
        ``(2 * n_per_class,)`` labels, positives first.
    ramp (np.ndarray)
        The planted ``(history_frames,)`` ramp.
    """

    rng = np.random.default_rng(seed)
    ramp = np.linspace(0.0, 1.0, history_frames) ** 2
    signal = rng.standard_normal((2 * n_per_class, history_frames))
    signal[:n_per_class] += 1.5 * ramp
    noise = rng.standard_normal((2 * n_per_class, history_frames))
    labels = np.concatenate([np.ones(n_per_class), np.zeros(n_per_class)])
    return [signal, noise], labels, ramp


class TestBinaryLogisticHelpers:
    """The two-class convenience layer the onset and category pipelines fit the JAX engine through."""

    def test_basis_has_one_row_per_frame_and_tuning_is_refused(self):
        """The B-spline block resolves to a ``(history_frames, n_splines)`` basis with the
        basis-level penalties; the raw-frame block resolves to no basis; a block that asks for
        regularization tuning is refused."""
        basis, hp = binary_logistic_basis(_binary_block('bspline', n_splines=6), 24)
        assert basis.shape == (24, 6)
        assert hp['lambda_smooth_fixed'] == 1e-5
        assert hp['smoothness_derivative_order'] == 2
        none_basis, none_hp = binary_logistic_basis(_binary_block('none'), 24)
        assert none_basis is None
        assert none_hp['smoothness_reflective_edges'] is True
        with pytest.raises(ValueError, match="tune_regularization_bool"):
            binary_logistic_basis(_binary_block('bspline', tune=True), 24)

    def test_design_stacks_feature_blocks_in_order(self):
        """The design is float32, one block of ``n_basis`` columns per feature in the order given,
        and the raw-frame design keeps every frame; a window of the wrong length is refused."""
        windows, _labels, _ramp = _planted_two_class()
        basis, _hp = binary_logistic_basis(_binary_block('bspline', n_splines=6), 24)
        design = binary_logistic_design(windows, basis)
        assert design.dtype == np.float32
        assert design.shape == (120, 12)
        np.testing.assert_allclose(design[:, :6], (windows[0] @ basis).astype(np.float32))
        raw = binary_logistic_design(windows, None)
        assert raw.shape == (120, 48)
        with pytest.raises(ValueError, match="frames"):
            binary_logistic_design([windows[0][:, :10]], basis)

    def test_fit_recovers_the_planted_filter_on_the_signal_feature(self):
        """A planted ramp on the first feature is recovered as a positively correlated log-odds filter
        there, the noise feature's filter stays small, positives score above one half, and the
        filter shapes are the basis image of the fitted coefficients."""
        windows, labels, ramp = _planted_two_class()
        basis, hp = binary_logistic_basis(_binary_block('bspline', n_splines=6), 24)
        design = binary_logistic_design(windows, basis)
        model = fit_binary_logistic(design, labels, 2, hp, 0)
        assert list(model.classes_) == [0, 1]
        shapes = binary_logistic_filter_shapes(model, basis, 2, 24)
        assert shapes.shape == (2, 24)
        assert np.corrcoef(shapes[0], ramp)[0, 1] > 0.8
        assert np.abs(shapes[1]).max() < np.abs(shapes[0]).max()
        coefficients = binary_logistic_coefficients(model)
        np.testing.assert_allclose(shapes[0], basis @ coefficients[:6], rtol=1e-5, atol=1e-6)
        probability = binary_logistic_probability(model, design)
        assert probability.shape == (120,)
        assert probability[labels == 1].mean() > 0.5 > probability[labels == 0].mean()

    def test_raw_frame_filter_shapes_are_the_coefficients(self):
        """Without a basis the filter of each feature is its block of coefficients, one per frame."""
        windows, labels, _ramp = _planted_two_class(history_frames=12, n_per_class=30)
        _basis, hp = binary_logistic_basis(_binary_block('none'), 12)
        model = fit_binary_logistic(binary_logistic_design(windows, None), labels, 2, hp, 1)
        shapes = binary_logistic_filter_shapes(model, None, 2, 12)
        np.testing.assert_allclose(shapes.ravel(), binary_logistic_coefficients(model))

    def test_fit_refuses_one_class_rows_and_a_ragged_design(self):
        """Training rows of one class, or a design whose width is not a multiple of the feature
        count, are refused before any fit."""
        windows, labels, _ramp = _planted_two_class(history_frames=12, n_per_class=20)
        _basis, hp = binary_logistic_basis(_binary_block('none'), 12)
        design = binary_logistic_design(windows, None)
        with pytest.raises(ValueError, match="both classes"):
            fit_binary_logistic(design, np.ones_like(labels), 2, hp, 0)
        with pytest.raises(ValueError, match="multiple"):
            fit_binary_logistic(design[:, :23], labels, 2, hp, 0)
