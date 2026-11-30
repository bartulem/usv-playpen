"""
@author: bartulem
Cross-session inter-vocalization-interval (inter-USV interval) aggregation and
plotting helpers.

These helpers are thin wrappers around :mod:`usv_playpen.analyses.mixture_model_utils`
intended to keep the inter-USV interval notebook declarative. Plot functions follow
the convention used in :mod:`usv_playpen.visualizations.usv_summary_statistics`:
most single-axis plot functions return ``(fig, ax, stats_dict)``; multi-axis
panels deviate as documented per function.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pls
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.ticker import MaxNLocator
from matplotlib.transforms import offset_copy

from ..analyses.compute_inter_usv_interval_distributions import (
    consecutive_interval_pairs,
)
from ..analyses.mixture_model_utils import (
    IGMixture,
    TMixture,
    gmm_quantile_logspace,
    ig_mixture_quantile_logspace,
    plot_gmm_fit,
    summarize_best_gmm,
    summarize_best_ig_mixture,
    summarize_best_t_mixture,
    t_mixture_quantile_logspace,
)
from ..analyses.usv_interval_archive import (
    read_usv_interval_h5,
    reconstruct_best_model,
)
from ..os_utils import configure_path

# `visualizations_settings.json`, loaded once at import: the mixture-component
# colours come from its shared `component_colors` block and every figure knob of
# this module (figure sizes, bin counts, opacities, inks, the broken-axis rule)
# from its `usv_interval_figures` block; the function defaults below read it, so
# they are evaluated after this load.
_VIZ_SETTINGS_PATH = (
    Path(__file__).parent.parent / "_parameter_settings" / "visualizations_settings.json"
)
with _VIZ_SETTINGS_PATH.open() as _vf:
    _VIZ_SETTINGS = json.load(_vf)
_INTERVAL_FIGURES = _VIZ_SETTINGS["usv_interval_figures"]


def plot_log_usv_interval_histograms(
    usv_interval_df: pls.DataFrame,
    bins: int,
    male_color: str,
    female_color: str,
    xlims: tuple,
    male_label: str = "male",
    female_label: str = "female",
) -> tuple[plt.Figure, plt.Axes, dict]:
    """
    Description
    -----------
    Histograms of ``log_interval`` for males and females overlaid on a
    single axis, normalised to integrate to 1 within each sex. Useful
    as a sanity check before any mixture model fitting.

    The caller is responsible for pre-filtering ``usv_interval_df`` to a single
    ``interval_type`` (the archive's interval table, read with
    :func:`load_intervals_from_h5`, holds one mode at a time; a frame
    holding both ``s2s`` and ``e2s`` rows would conflate the two modes
    in the histograms).

    Parameters
    ----------
    usv_interval_df (pls.DataFrame)
        Tidy interval table from :func:`load_intervals_from_h5`.
    bins (int)
        Number of histogram bins.
    male_color (str)
        Colour for the male histogram.
    female_color (str)
        Colour for the female histogram.
    male_label (str)
        Legend label for the male histogram, before its count; defaults to
        ``'male'``. When the two pools are different vocalizations -- the male's
        USVs against the female's squeaks -- the label has to say so,
        or the figure calls squeak intervals USV intervals.
    female_label (str)
        Legend label for the female histogram, before its count; defaults to
        ``'female'``.
    xlims (tuple)
        (low, high) bounds on the x-axis (in log-seconds). Required: the
        interval notebook passes ``analyses_settings.json ->
        compute_inter_usv_interval_distributions.plot_log_xlims`` (shipped
        [-5.0, 5.0]).

    Settings read
    -------------
    Knobs read at call time from the module's ``visualizations_settings.json``
    (loaded at import) rather than taken as keyword arguments:

    figsize (tuple)
        ``usv_interval_figures.log_histogram.figsize`` (shipped [5, 5]).
        Figure size.
    edge_color (str)
        ``usv_interval_figures.edge_color`` (shipped "#202020").
        Colour for the step-filled histogram edges. The two
        histograms' opacity is ``usv_interval_figures.log_histogram.alpha``
        (0.5) so the overlap of the pools stays readable.

    Returns
    -------
    f (plt.Figure)
        The created figure.
    ax (plt.Axes)
        The axes containing the histograms.
    stats (dict)
        Keys ``'n_M'``, ``'n_F'``, ``'median_M_sec'``, ``'median_F_sec'``.
    """

    figsize = tuple(_INTERVAL_FIGURES["log_histogram"]["figsize"])
    edge_color = _INTERVAL_FIGURES["edge_color"]

    male_log = usv_interval_df.filter(pls.col("sex") == "male")["log_interval"].to_numpy()
    female_log = usv_interval_df.filter(pls.col("sex") == "female")["log_interval"].to_numpy()

    f, ax = plt.subplots(figsize=figsize)
    if male_log.size:
        ax.hist(male_log, bins=bins, density=True, alpha=_INTERVAL_FIGURES["log_histogram"]["alpha"],
                histtype="stepfilled", color=male_color, edgecolor=edge_color,
                label=f"{male_label} (n={male_log.size})")
    if female_log.size:
        ax.hist(female_log, bins=bins, density=True, alpha=_INTERVAL_FIGURES["log_histogram"]["alpha"],
                histtype="stepfilled", color=female_color, edgecolor=edge_color,
                label=f"{female_label} (n={female_log.size})")
    ax.set_xlabel(r"$\mathrm{log}_{\mathrm{interval}}$ (s)")
    ax.set_ylabel("Density")
    ax.set_xlim(xlims)
    ax.legend()

    stats = {
        "n_M": int(male_log.size),
        "n_F": int(female_log.size),
        "median_M_sec": float(np.exp(np.median(male_log))) if male_log.size else float("nan"),
        "median_F_sec": float(np.exp(np.median(female_log))) if female_log.size else float("nan"),
    }
    return f, ax, stats

def plot_ic_curves(
    df_results: pls.DataFrame,
    male_color: str,
    female_color: str,
    ic_col: str = "bic",
    selected_n_components: dict | None = None,
) -> tuple[plt.Figure, tuple, dict]:
    """
    Description
    -----------
    Plots the *minimum* information criterion across repeats vs.
    ``n_components`` for each sex on **twin y-axes**: males on the
    left axis, females on the right. The two sexes typically have
    very different sample sizes and therefore very different IC
    magnitudes (BIC / ICL both scale with log-likelihood, which sums
    over N), making a shared axis illegible.

    The min reduction across reps is intentional: averaging blurs
    "this n_components is genuinely worse" with "EM got unlucky on
    these inits".

    The ``ic_col`` argument selects which criterion to plot
    (``'bic'``, ``'aic'``, ``'icl'``, or ``'cv_neg_loglik'``); the IC
    family is shown as a diagnostic only -- model selection is the
    bootstrap-LRT step-up rule. When ``selected_n_components`` is
    supplied, the K it nominates is highlighted as a larger filled
    circle outlined in black on top of the line plot. Each axis is
    colour-tinted to its sex so the reader cannot misread which curve
    goes with which scale.

    Parameters
    ----------
    df_results (pls.DataFrame)
        Tidy sweep table -- the archive's ``mixture_model_fits`` (via
        :func:`load_mixture_model_fits_from_h5`) or the tied ladder (via
        :func:`load_tied_ic_table_from_h5`). Must contain a column named
        ``ic_col``.
    male_color (str)
        Colour for the male curve (left y-axis).
    female_color (str)
        Colour for the female curve (right y-axis).
    ic_col (str)
        IC column to plot. Defaults to ``'bic'``.
    selected_n_components (dict | None)
        Mapping ``sex -> int K_selected`` from the bootstrap-LRT
        step-up rule. The matching K on each curve is highlighted
        with a larger filled circle. Defaults to ``None`` (no
        highlight).

    Settings read
    -------------
    Knobs read at call time from the module's ``visualizations_settings.json``
    (loaded at import) rather than taken as keyword arguments:

    figsize (tuple)
        ``usv_interval_figures.ic_curves.figsize`` (shipped [6, 4]).
        Figure size. The selected-K marker's outline is
        ``usv_interval_figures.edge_color``.

    Returns
    -------
    f (plt.Figure)
        The created figure.
    axes (tuple)
        ``(ax_left, ax_right)`` — the male and female axes.
    stats (dict)
        Mapping ``sex -> {'min_ic_per_K', 'selected_n_components'}``,
        where ``'min_ic_per_K'`` is a dict mapping ``int K`` to its
        minimum ``float`` IC value across reps and
        ``'selected_n_components'`` is the ``int`` K nominated by the
        bootstrap-LRT step-up rule (or ``None`` when no selection was
        supplied for that sex).
    """

    figsize = tuple(_INTERVAL_FIGURES["ic_curves"]["figsize"])

    f, ax_left = plt.subplots(figsize=figsize)
    ax_right = ax_left.twinx()

    axis_for = {"male": ax_left, "female": ax_right}
    color_for = {"male": male_color, "female": female_color}
    stats: dict = {}
    edge_color = _INTERVAL_FIGURES["edge_color"]

    present_sexes = set(df_results['sex'].unique().to_list())
    for sex in ("male", "female"):
        if sex not in present_sexes:
            continue
        sub = df_results.filter(pls.col('sex') == sex)
        min_ic = (
            sub.group_by('n_comp')
            .agg(pls.col(ic_col).min().alias(ic_col))
            .sort('n_comp')
        )
        n_arr = min_ic['n_comp'].to_numpy()
        b_arr = min_ic[ic_col].to_numpy()

        ax = axis_for[sex]
        col = color_for[sex]
        # uniform-size data points; no argmin / parsimony markers
        ax.plot(n_arr, b_arr, "-o", color=col, markersize=8)

        # filled circle (in the sex colour) outlined in black at the K
        # selected by the bootstrap-LRT step-up procedure (passed in by
        # the caller)
        if selected_n_components is not None and sex in selected_n_components:
            sel_n = int(selected_n_components[sex])
            n_list = [int(x) for x in n_arr]
            if sel_n in n_list:
                sel_idx = n_list.index(sel_n)
                sel_val = float(b_arr[sel_idx])
                # Selected K marker: a larger filled circle (in the sex
                # colour) outlined in black, drawn on top of the line
                # plot's small circle. The black edge alone identifies
                # the selected K -- no nested square.
                ax.scatter(
                    [sel_n], [sel_val],
                    s=300, marker="o",
                    color=col, edgecolors=edge_color,
                    linewidths=1.5, zorder=6,
                )

        ic_display = ({
            "bic": "BIC",
            "aic": "AIC",
            "icl": "ICL",
            "cv_neg_loglik": "CV-LL (deviance)",
        }[ic_col] if ic_col in {
            "bic": "BIC",
            "aic": "AIC",
            "icl": "ICL",
            "cv_neg_loglik": "CV-LL (deviance)",
        } else ic_col.upper())
        ax.set_ylabel(f"{sex}: min {ic_display} across reps", color=col)
        ax.tick_params(axis="y", labelcolor=col)
        for spine_pos in ("left",) if sex == "male" else ("right",):
            ax.spines[spine_pos].set_color(col)

        stats[sex] = {
            "min_ic_per_K": dict(zip([int(n) for n in n_arr], [float(b) for b in b_arr], strict=False)),
            "selected_n_components": (
                int(selected_n_components[sex])
                if selected_n_components is not None and sex in selected_n_components
                else None
            ),
        }

    ax_left.set_xlabel("n_components")
    # Component counts are integers; without this the axis ticks at 1.5, 2.5, ...
    ax_left.xaxis.set_major_locator(MaxNLocator(integer=True))
    # A sex with no rows (the tied analysis fits one pool) would leave its twin axis
    # drawn with an unlabelled 0-1 scale; hide it so the figure shows only data.
    present = set(df_results["sex"].unique().to_list())
    for sex, axis in (("male", ax_left), ("female", ax_right)):
        if sex not in present:
            axis.get_yaxis().set_visible(False)
            if sex == "female":
                axis.spines["right"].set_visible(False)
    return f, (ax_left, ax_right), stats


def plot_best_fit_with_annotations(
    intervals_sec: np.ndarray,
    mixture_model,
    mixture_model_order: np.ndarray,
    color: str,
    bins: int,
    xlims: tuple,
    tau: float,
    qq_inset_bbox: tuple | None = (0.62, 0.40, 0.34, 0.34),
    legend_corner: str = "upper right",
    auto_inset_below_legend: bool = False,
    auto_inset_size: tuple = (0.34, 0.30),
    show_components: bool = False,
    density_as_bin_means: bool = False,
) -> tuple[plt.Figure, plt.Axes, dict]:
    """
    Description
    -----------
    Wraps :func:`mixture_model_utils.plot_gmm_fit` and overlays a downward
    triangle on the mixture density curve at the location of each
    fitted component mean ``mu_k`` (each component's own peak in
    log-space, not the mixture-level local maxima). The bottom apex
    of every triangle sits exactly on the mixture curve; each
    triangle is labelled with a ``(letter)`` (``(a)``, ``(b)``,
    ...) above it. A text-only legend block (no marker glyphs)
    lists the same letters mapped to component medians in seconds
    (``exp(mu_k)``); the legend can be placed in any corner via
    ``legend_corner``.

    When ``qq_inset_bbox`` is supplied a Q-Q inset is drawn at that
    axes-fraction box, with axis labels and log-log scaling. The
    caller is responsible for picking a non-overlapping bbox for the
    chosen ``legend_corner``.

    Parameters
    ----------
    intervals_sec (np.ndarray)
        A (n_samples,) shape ndarray of strictly positive interval
        values (in seconds).
    mixture_model (GaussianMixture | TMixture)
        The fitted mixture in log-space.
    mixture_model_order (np.ndarray)
        Sort indices for the components (ascending by log-mean).
    color (str)
        Histogram fill colour and Q-Q-inset dot colour.
    bins (int)
        Number of histogram bins. Required: the interval notebook passes the
        per-sex ``bins_per_sex`` of ``analyses_settings.json ->
        compute_inter_usv_interval_distributions``.
    xlims (tuple)
        (low, high) bounds in log-space. Required: the interval notebook passes
        ``compute_inter_usv_interval_distributions.plot_log_xlims`` (shipped
        [-5.0, 5.0]).
    tau (float)
        Posterior threshold passed to
        :func:`mixture_model_utils.summarize_best_gmm` (used by the returned
        summary dict; no longer drawn on the plot). Required: the interval
        notebook passes ``compute_inter_usv_interval_distributions.tau``
        (shipped 0.5).
    qq_inset_bbox (tuple | None)
        Four-tuple ``(x, y, w, h)`` in axes fractions of the host
        axes specifying the Q-Q inset position. ``None`` disables
        the inset entirely. Defaults to ``(0.62, 0.40, 0.34, 0.34)``
        -- the upper-right area below a top-right text legend.
    legend_corner (str)
        Where to place the lettered text legend block. One of
        ``'upper right'``, ``'upper left'``, ``'lower right'``,
        ``'lower left'``. Defaults to ``'upper right'``.
    auto_inset_below_legend (bool)
        Auto-place the Q-Q inset directly under the rendered legend
        block; ignores ``qq_inset_bbox`` when True. Useful for
        variable-K runs where the legend height changes. Defaults
        to False.
    auto_inset_size (tuple)
        ``(width, height)`` in axes fractions used when
        ``auto_inset_below_legend`` is True. Defaults to
        ``(0.34, 0.30)``.
    density_as_bin_means (bool)
        Draw the mixture as the bar heights it predicts (its density averaged
        over each histogram bin) rather than as the point-wise curve. Bars are
        bin averages, so the point-wise curve rides above them wherever a bin
        straddles a peak -- an artifact of the comparison, not a misfit. Passed
        through to :func:`mixture_model_utils.plot_gmm_fit`; defaults to False.
    show_components (bool)
        If True, overlay each individual mixture component's pdf
        (weighted by its mixing weight) on the histogram. Each
        component is drawn with a distinct (colour, linestyle) pair
        from a fixed palette so overlapping components remain
        distinguishable; the original sex-coloured mixture-sum curve
        is preserved underneath. Defaults to False.

    Settings read
    -------------
    Knobs read at call time from the module's ``visualizations_settings.json``
    (loaded at import) rather than taken as keyword arguments:

    figsize (tuple)
        ``usv_interval_figures.best_fit.figsize`` (shipped [5, 5]).
        Figure size.
    edge_color (str)
        ``usv_interval_figures.edge_color`` (shipped "#202020").
        Histogram edge colour and triangle outline.
    qq_n_q (int)
        ``usv_interval_figures.best_fit.qq_quantiles`` (shipped 200).
        Number of quantile probabilities used by the Q-Q inset.
    axis_label_fontsize (int)
        ``usv_interval_figures.best_fit.axis_label_fontsize`` (shipped 12).
        Point size of the main axes' x- and y-axis labels.
    tick_label_fontsize (int)
        ``usv_interval_figures.best_fit.tick_label_fontsize`` (shipped 10).
        Point size of the main axes' tick labels.
    inset_axis_label_fontsize (int)
        ``usv_interval_figures.best_fit.inset_axis_label_fontsize`` (shipped 10).
        Point size of the Q-Q inset's axis labels; read and applied in
        :func:`_draw_qq_into_axes`.
    inset_tick_label_fontsize (int)
        ``usv_interval_figures.best_fit.inset_tick_label_fontsize`` (shipped 9).
        Point size of the Q-Q inset's tick labels; read and applied in
        :func:`_draw_qq_into_axes`.

    Returns
    -------
    f (plt.Figure)
        The created figure.
    ax (plt.Axes)
        The main (distribution) axes.
    summary (dict)
        Output of :func:`mixture_model_utils.summarize_best_gmm` (or
        :func:`mixture_model_utils.summarize_best_t_mixture` for t-mixtures),
        plus a ``'qq_pearson_r'`` key (NaN when ``qq_inset_bbox`` is
        None) recording the log-log Pearson correlation between
        empirical and model quantiles.
    """

    figsize = tuple(_INTERVAL_FIGURES["best_fit"]["figsize"])
    edge_color = _INTERVAL_FIGURES["edge_color"]
    qq_n_q = _INTERVAL_FIGURES["best_fit"]["qq_quantiles"]
    axis_label_fontsize = _INTERVAL_FIGURES["best_fit"]["axis_label_fontsize"]
    tick_label_fontsize = _INTERVAL_FIGURES["best_fit"]["tick_label_fontsize"]

    log_x = np.log(intervals_sec)
    f, ax = plot_gmm_fit(
        model=mixture_model,
        x=log_x,
        figsize=figsize,
        bins=bins,
        density_grid_points=_INTERVAL_FIGURES["best_fit"]["density_grid_points"],
        bin_mean_grid_points=_INTERVAL_FIGURES["best_fit"]["bin_mean_grid_points"],
        xlims=xlims,
        color=color,
        edge_color=edge_color,
        show_components=False,
        legend=False,
        density_as_bin_means=density_as_bin_means,
    )

    # The axis and tick labels carry their own point sizes, set above the
    # project-wide mplstyle defaults so the panel still reads once the figure
    # is scaled down in a layout; the Q-Q inset gets its own pair inside
    # `_draw_qq_into_axes`.
    ax.xaxis.label.set_fontsize(axis_label_fontsize)
    ax.yaxis.label.set_fontsize(axis_label_fontsize)
    ax.tick_params(axis="both", which="both", labelsize=tick_label_fontsize)

    # Reserve ~18% headroom above the densest histogram bar / curve
    # peak so the component labels and (when placed up top) the
    # text legend / Q-Q inset never collide with the top spine.
    y_lo, y_hi = ax.get_ylim()
    ax.set_ylim(y_lo, y_hi * 1.18)

    # dispatch on model class -- Gaussian path uses analytic boundaries
    # via summarize_best_gmm; Student-t path uses summarize_best_t_mixture
    # which leaves boundaries empty (decision boundaries between t-components
    # have no closed form and are not currently rendered).
    if isinstance(mixture_model, TMixture):
        summary = summarize_best_t_mixture(mixture_model, mixture_model_order)
    elif isinstance(mixture_model, IGMixture):
        summary = summarize_best_ig_mixture(mixture_model, mixture_model_order)
    else:
        summary = summarize_best_gmm(mixture_model, mixture_model_order, tau=tau)

    if show_components:
        _draw_mixture_components(
            ax, mixture_model, mixture_model_order, xlims=xlims,
            n_grid=_INTERVAL_FIGURES["best_fit"]["component_grid_points"],
            lw=_INTERVAL_FIGURES["best_fit"]["component_linewidth"],
        )

    logmeans = summary["logmeans"]
    qq_pearson_r = float("nan")

    if logmeans.size:
        # Triangle anchors: the argmax of each component's own drawn weighted
        # curve (posterior_k * mixture on a dense grid), so every triangle
        # sits on the visible peak of its component for ANY family --
        # symmetric log-space kernels peak at their means, skewed families
        # (inverse-Gaussian) peak left of them. The text legend still states
        # the component means from ``summary["logmeans"]``.
        anchor_grid = np.linspace(xlims[0], xlims[1], 2000).reshape(-1, 1)
        grid_mixture = np.exp(mixture_model.score_samples(anchor_grid))
        grid_posteriors = mixture_model.predict_proba(anchor_grid)
        anchor_x = np.empty(logmeans.size)
        for k_sorted in range(logmeans.size):
            k_orig = int(mixture_model_order[k_sorted])
            comp_curve = grid_posteriors[:, k_orig] * grid_mixture
            anchor_x[k_sorted] = float(anchor_grid[int(np.argmax(comp_curve)), 0])
        peaks_log = anchor_x.reshape(-1, 1)
        mixture_pdf_at_peaks = np.exp(mixture_model.score_samples(peaks_log))

        # Triangles: marker='v' is centred on the data point so the
        # bottom apex sits below the centre. Offsetting the marker
        # upward by half its height (in display points, via
        # offset_copy) lands the apex exactly on the curve.
        marker_size_pts2 = 80.0
        marker_height_pts = float(np.sqrt(marker_size_pts2)) * np.sqrt(3) / 2.0
        triangle_trans = offset_copy(
            ax.transData, fig=f, y=marker_height_pts / 2.0, units="points",
        )
        ax.scatter(
            anchor_x, mixture_pdf_at_peaks,
            marker="v", s=marker_size_pts2, color=color, edgecolors=edge_color,
            linewidths=1.0, zorder=6, clip_on=False,
            transform=triangle_trans,
        )

        letters = [f"({chr(ord('a') + k)})" for k in range(logmeans.size)]
        # The letter sits just above the triangle's top edge; offset
        # accounts for the marker height we just applied so the label
        # clears the triangle.
        label_offset_pts = marker_height_pts + 4.0
        for letter, mu_k, y_k in zip(letters, anchor_x, mixture_pdf_at_peaks, strict=False):
            ax.annotate(
                letter,
                xy=(mu_k, y_k),
                xytext=(0, label_offset_pts),
                textcoords="offset points",
                ha="center", va="bottom",
                fontsize=12, color=edge_color,
                clip_on=False,
            )

        # Text-only legend block: one line per (letter, median),
        # rendered as a single multi-line Text so the lines are
        # left-aligned within the block (each '(a) =', '(b) =' starts
        # at the same x). The block is anchored to the requested corner
        # via ha/va; matplotlib's `multialignment='left'` does the
        # internal alignment.
        legend_str = "\n".join(
            f"{letter} = {np.exp(mu_k):.3g} s"
            for letter, mu_k in zip(letters, logmeans, strict=False)
        )
        legend_text = _draw_text_legend(
            ax, legend_str,
            corner=legend_corner,
            color=edge_color,
            fontsize=12,
        )
    else:
        legend_text = None

    if auto_inset_below_legend and legend_text is not None:
        # Compute the legend's actual rendered bottom edge in axes-frac
        # so the inset can sit directly below it regardless of how many
        # components the legend lists. Requires drawing the canvas
        # first so the renderer can measure the text bbox.
        f.canvas.draw()
        renderer = f.canvas.get_renderer()
        legend_bbox_disp = legend_text.get_window_extent(renderer=renderer)
        legend_bbox_axes = legend_bbox_disp.transformed(ax.transAxes.inverted())
        legend_bottom = float(legend_bbox_axes.y0)
        legend_left = float(legend_bbox_axes.x0)

        w, h = float(auto_inset_size[0]), float(auto_inset_size[1])
        # The inset's "Model (s)" y-label and tick labels extend to the
        # *left* of the data box, so we need ~0.08 axes-frac of padding
        # between the legend's left edge and the inset's data box left
        # edge. Without this, the y-label crowds the (c)/(d) triangle
        # markers that sit just to the left.
        y_label_clearance = 0.08
        x = max(0.02, min(1.0 - w - 0.02, legend_left + y_label_clearance))
        # Sit the inset *just* below the legend; the user-provided
        # height is taken at face value, so if peaks crowd the inset
        # bottom the caller should shrink ``auto_inset_size``.
        y = max(0.05, legend_bottom - h - 0.02)
        ax_qq = ax.inset_axes([x, y, w, h])
        qq_pearson_r = _draw_qq_into_axes(
            ax_qq,
            intervals_sec=intervals_sec,
            mixture_model=mixture_model,
            dot_color=color,
            line_color=edge_color,
            n_q=qq_n_q,
            inset=True,
        )
    elif qq_inset_bbox is not None:
        ax_qq = ax.inset_axes(list(qq_inset_bbox))
        qq_pearson_r = _draw_qq_into_axes(
            ax_qq,
            intervals_sec=intervals_sec,
            mixture_model=mixture_model,
            dot_color=color,
            line_color=edge_color,
            n_q=qq_n_q,
            inset=True,
        )

    summary = dict(summary)
    summary["qq_pearson_r"] = qq_pearson_r
    return f, ax, summary


def _draw_text_legend(
    ax: plt.Axes,
    legend_str: str,
    *,
    corner: str = "upper right",
    color: str = "#202020",
    fontsize: int = 12,
    pad_axes_frac: float = 0.02,
):
    """
    Description
    -----------
    Anchors a single multi-line ``Text`` object to one of the four
    corners of ``ax`` with internal left-alignment, so each line's
    leading character (``(a) =``, ``(b) =``, ...) sits at the same
    x position regardless of how long the trailing seconds-value
    string ends up. A subtle white background panel separates the
    legend from histogram bars behind it. Returns the Text handle so
    the caller can measure its rendered bbox (used by the
    auto-inset-below-legend layout path).

    Parameters
    ----------
    ax (plt.Axes)
        Destination axes.
    legend_str (str)
        Multi-line string; one line per legend entry.
    corner (str)
        ``'upper right'`` / ``'upper left'`` / ``'lower right'`` /
        ``'lower left'``. Defaults to ``'upper right'``.
    color (str)
        Text colour.
    fontsize (int)
        Font size in points.
    pad_axes_frac (float)
        Padding from the axes edge in axes fractions.

    Returns
    -------
    text (matplotlib.text.Text)
        The rendered text handle.
    """

    if corner == "upper right":
        x_frac, y_frac, ha, va = 1.0 - pad_axes_frac, 1.0 - pad_axes_frac, "right", "top"
    elif corner == "upper left":
        x_frac, y_frac, ha, va = pad_axes_frac, 1.0 - pad_axes_frac, "left", "top"
    elif corner == "lower right":
        x_frac, y_frac, ha, va = 1.0 - pad_axes_frac, pad_axes_frac, "right", "bottom"
    elif corner == "lower left":
        x_frac, y_frac, ha, va = pad_axes_frac, pad_axes_frac, "left", "bottom"
    else:
        msg = f"_draw_text_legend: unknown corner={corner!r}."
        raise ValueError(msg)

    return ax.text(
        x_frac, y_frac, legend_str,
        transform=ax.transAxes,
        ha=ha, va=va,
        fontsize=fontsize, color=color,
        multialignment="left",
        bbox={"facecolor": "#FFFFFF", "alpha": 0.85, "edgecolor": "none", "pad": 4},
        clip_on=False,
        zorder=8,
    )


# Per-mixture-component line styles (dash patterns are code; the colours come
# from the shared `component_colors` block of `visualizations_settings.json`).
_COMPONENT_LINESTYLES: tuple[object, ...] = (
    "--",
    "-.",
    ":",
    (0, (3, 1, 1, 1)),
    (0, (5, 1)),
    (0, (1, 1)),
    (0, (3, 1, 1, 1, 1, 1)),
    (0, (5, 2, 1, 2)),
)
_COMPONENT_COLORS = _VIZ_SETTINGS["component_colors"]
_COMPONENT_PALETTE: tuple[tuple[str, object], ...] = tuple(
    zip(_COMPONENT_COLORS, _COMPONENT_LINESTYLES, strict=False)
)


def _draw_mixture_components(
    ax: plt.Axes,
    mixture_model,
    mixture_model_order: np.ndarray,
    *,
    xlims: tuple,
    n_grid: int,
    lw: float,
) -> None:
    """
    Description
    -----------
    Overlays the **shape** of each fitted mixture component on the
    host axes, scaled so its peak lies exactly on the black
    mixture-sum curve drawn by :func:`mixture_model_utils.plot_gmm_fit`. Each
    component is drawn with a distinct (colour, linestyle) pair from
    :data:`_COMPONENT_PALETTE`, cycling if the mixture has more
    components than palette entries.

    The standard mixture decomposition would plot
    ``posterior(k|x) * mixture(x)`` for each component, which sums
    exactly to the mixture but leaves a small visible gap between
    each component's peak and the black mixture curve (because at
    component k's mode, the mixture also receives contributions from
    every other component). For a "shape" view that sits flush
    against the mixture curve, each component is rescaled by
    ``1 / posterior(k | mu_k)`` so its value at ``x = mu_k`` equals
    ``mixture(mu_k)``. The component shape (ratio of values across
    x) is preserved; the components no longer sum to the mixture.

    Components are rendered in the order given by ``mixture_model_order``
    (ascending log-mean), so component ``(a)`` is the leftmost peak.

    Parameters
    ----------
    ax (plt.Axes)
        Destination axes (the main best-fit panel).
    mixture_model (GaussianMixture | TMixture)
        Fitted mixture in log-space.
    mixture_model_order (np.ndarray)
        Sort indices that map ascending-log-mean position -> original
        component index. ``mixture_model_order[0]`` is the index of component
        ``(a)`` in the model's internal arrays.
    xlims (tuple)
        ``(low, high)`` bounds in log-seconds within which to
        evaluate the per-component pdfs.
    n_grid (int)
        Number of evaluation points along the x-axis; the caller passes
        ``usv_interval_figures.best_fit.component_grid_points`` (500,
        matching :func:`mixture_model_utils.plot_gmm_fit`).
    lw (float)
        Line width for the component curves; the caller passes
        ``usv_interval_figures.best_fit.component_linewidth`` (1.5).

    Returns
    -------
    None
    """

    xx = np.linspace(xlims[0], xlims[1], n_grid).reshape(-1, 1)
    mixture_pdf = np.exp(mixture_model.score_samples(xx))           # shape (N,)
    posteriors = mixture_model.predict_proba(xx)                    # shape (N, K_orig)
    K = int(np.asarray(mixture_model_order).size)

    # Each curve is the component's WEIGHTED density w_k * p_k(x)
    # (equal to posterior_k(x) * mixture(x)), so the drawn components
    # sum exactly to the mixture curve and each sits under the total --
    # an honest decomposition of the fitted density. (The previous
    # peak-lifting normalization inflated broad or heavily overlapping
    # components far above their true contribution.)
    for k_sorted in range(K):
        k_orig = int(mixture_model_order[k_sorted])
        comp = posteriors[:, k_orig] * mixture_pdf
        col, ls = _COMPONENT_PALETTE[k_sorted % len(_COMPONENT_PALETTE)]
        ax.plot(
            xx.ravel(), comp,
            color=col, linestyle=ls, lw=lw, zorder=4,
        )


def _draw_qq_into_axes(
    ax: plt.Axes,
    *,
    intervals_sec: np.ndarray,
    mixture_model,
    dot_color: str,
    line_color: str,
    n_q: int,
    inset: bool = False,
) -> float:
    """
    Description
    -----------
    Renders a log-log Q-Q plot of empirical quantiles (in seconds)
    against model quantiles into the supplied axes; returns the
    log-space Pearson correlation as a goodness-of-fit summary.
    Internal helper shared by :func:`plot_qq` and the Q-Q inset of
    :func:`plot_best_fit_with_annotations`.

    Parameters
    ----------
    ax (plt.Axes)
        Destination axes (a fresh figure axes for the standalone
        plot, or the inset axes for the embedded variant).
    intervals_sec (np.ndarray)
        A (n_samples,) shape ndarray of strictly positive interval
        values.
    mixture_model (GaussianMixture | TMixture)
        The fitted mixture in log-space.
    dot_color (str)
        Colour for the empirical-vs-model quantile dots.
    line_color (str)
        Colour for the reference y=x diagonal (callers pass a settings value:
        ``usv_interval_figures.edge_color`` for the inset,
        ``usv_interval_figures.qq_plot.line_color`` for :func:`plot_qq`).
    n_q (int)
        Number of quantile probabilities (callers pass
        ``usv_interval_figures.best_fit.qq_quantiles`` for the inset,
        ``usv_interval_figures.qq_plot.n_quantiles`` for :func:`plot_qq`).
    inset (bool)
        If True, render in compact mode (smaller dots, the
        ``usv_interval_figures.best_fit`` inset label and tick point
        sizes, compact axis labels (Observed (s) / Model (s)) and no
        plot title). Defaults to False.

    Returns
    -------
    pearson_r (float)
        Log-space Pearson correlation between empirical and model
        quantiles.
    """

    qs = np.linspace(0.01, 0.99, n_q)
    obs_q = np.quantile(intervals_sec, qs)
    if isinstance(mixture_model, TMixture):
        model_q = np.exp(t_mixture_quantile_logspace(qs, mixture_model))
    elif isinstance(mixture_model, IGMixture):
        model_q = np.exp(ig_mixture_quantile_logspace(qs, mixture_model))
    else:
        model_q = np.exp(gmm_quantile_logspace(qs, mixture_model))

    # Larger, more opaque dots so the cloud reads at small inset sizes;
    # the standalone variant uses an even larger marker.
    dot_size = 14 if inset else 36
    dot_alpha = 0.9 if inset else 0.7
    ax.scatter(obs_q, model_q, s=dot_size, alpha=dot_alpha, color=dot_color, edgecolors="none")
    lo = float(min(obs_q.min(), model_q.min()))
    hi = float(max(obs_q.max(), model_q.max()))
    ax.plot([lo, hi], [lo, hi], "--", lw=1, color=line_color)
    ax.set_xscale("log")
    ax.set_yscale("log")

    if inset:
        inset_label_fontsize = _INTERVAL_FIGURES["best_fit"]["inset_axis_label_fontsize"]
        inset_tick_label_fontsize = _INTERVAL_FIGURES["best_fit"]["inset_tick_label_fontsize"]
        ax.tick_params(axis="both", which="both", labelsize=inset_tick_label_fontsize, length=2)
        # Inset retains compact axis labels so the diagnostic stays
        # self-describing without dominating the panel.
        ax.set_xlabel("Observed (s)", labelpad=2, fontsize=inset_label_fontsize)
        ax.set_ylabel("Model (s)", labelpad=2, fontsize=inset_label_fontsize)
        # Opaque white panel so the inset reads as a distinct object
        # against the histogram bars behind it.
        ax.set_facecolor("#ffffff")
        for spine in ax.spines.values():
            spine.set_color(line_color)
            spine.set_linewidth(0.8)
    else:
        ax.set_xlabel("Observed quantiles (s)")
        ax.set_ylabel("Model quantiles (s)")
        ax.set_title("Q-Q (mixture model vs. data)")

    log_obs = np.log(obs_q)
    log_mod = np.log(model_q)
    return float(np.corrcoef(log_obs, log_mod)[0, 1])


def plot_qq(
    intervals_sec: np.ndarray,
    mixture_model,
    dot_color: str,
    ax: plt.Axes | None = None,
) -> tuple[plt.Figure, plt.Axes, dict]:
    """
    Description
    -----------
    Q-Q plot of empirical quantiles (in seconds) against model
    quantiles obtained by inverting the analytic mixture model CDF (no
    Monte-Carlo noise). The reference y=x line is drawn in
    ``line_color`` (``usv_interval_figures.qq_plot.line_color``); the dots are drawn in
    ``dot_color`` (typically the male / female palette colour
    depending on the panel).

    When ``ax`` is supplied the plot is drawn into that axes (useful
    for embedding as an inset); otherwise a fresh figure of size
    ``figsize`` is created.

    Parameters
    ----------
    intervals_sec (np.ndarray)
        A (n_samples,) shape ndarray of strictly positive interval
        values.
    mixture_model (GaussianMixture | TMixture)
        The fitted mixture in log-space.
    dot_color (str)
        Colour for the empirical-vs-model quantile dots.
    ax (plt.Axes | None)
        Pre-existing axes to draw into; defaults to None (new
        figure).

    Settings read
    -------------
    Knobs read at call time from the module's ``visualizations_settings.json``
    (loaded at import) rather than taken as keyword arguments:

    figsize (tuple)
        ``usv_interval_figures.qq_plot.figsize`` (shipped [5, 5]).
        Figure size when ``ax`` is None.
    n_q (int)
        ``usv_interval_figures.qq_plot.n_quantiles`` (shipped 200).
        Number of quantile probabilities.
    line_color (str)
        ``usv_interval_figures.qq_plot.line_color`` (shipped "#202020").
        Colour for the reference y=x diagonal.

    Returns
    -------
    f (plt.Figure)
        The figure containing the Q-Q axes.
    ax (plt.Axes)
        The axes.
    stats (dict)
        Keys ``'pearson_r'`` (in log-space) for goodness-of-fit at a
        glance.
    """

    figsize = tuple(_INTERVAL_FIGURES["qq_plot"]["figsize"])
    n_q = _INTERVAL_FIGURES["qq_plot"]["n_quantiles"]
    line_color = _INTERVAL_FIGURES["qq_plot"]["line_color"]

    if ax is None:
        f, ax = plt.subplots(figsize=figsize)
    else:
        f = ax.figure

    pearson_r = _draw_qq_into_axes(
        ax,
        intervals_sec=intervals_sec,
        mixture_model=mixture_model,
        dot_color=dot_color,
        line_color=line_color,
        n_q=n_q,
        inset=False,
    )
    return f, ax, {"pearson_r": pearson_r}

def plot_bootstrap_lrt_panel(
    sweep: dict,
    alpha: float = 0.01,
    pair_title: str = "{key}: K={K_n} vs K={K_a}",
    obs_label: str = "LR_obs",
    threshold_label: str | None = None,
) -> tuple[plt.Figure, np.ndarray]:
    """
    Description
    -----------
    Renders one row per sex (male / female), one column per consecutive
    K-pair, showing the bootstrap null distribution of the LR
    statistic with the observed LR marked in red and the 99th-
    percentile of the null marked with a dotted line. The p-value is
    in each subplot's title.

    When the observed LR falls far above the bulk of the null
    distribution -- specifically when the gap between the rightmost
    null bin edge and ``LR_obs`` exceeds
    ``break_gap_factor * null_max``, where ``null_max`` is the largest
    null draw -- the cell is rendered as a horizontally split
    broken-axis pair: the left axes shows the null histogram on its
    own scale, the right axes shows ``LR_obs`` (and the 99% reference
    line if it falls on that side), and matching ``//`` slashes mark
    the discontinuity. This collapses the empty space that would
    otherwise dominate the cell when ``LR_obs`` is far from the null
    bulk.

    Parameters
    ----------
    sweep (dict)
        ``{key: {(K_null, K_alt): result}}`` as returned by
        :func:`load_lrt_sweep_from_h5` or :func:`load_peak_lrt_sweep_from_h5`.
    alpha (float)
        Level of the reference line, drawn at the ``1 - alpha`` null quantile;
        defaults to 0.01.
    pair_title (str)
        Format string for each cell's first title line, filled with ``key``,
        ``K_n`` and ``K_a``; defaults to ``'{key}: K={K_n} vs K={K_a}'``. The
        peak-count test passes ``'{key}: {K_n} vs {K_a} peaks'``.
    obs_label (str)
        Legend label for the observed-statistic line; defaults to ``'LR_obs'``.
        The session-corrected peak-count test draws the CORRECTED statistic here
        and labels it accordingly.
    threshold_label (str or None)
        Legend label for the reference line; defaults to None, which gives
        ``'null <100(1-alpha)>%'``.

    Settings read
    -------------
    Knobs read at call time from the module's ``visualizations_settings.json``
    (loaded at import) rather than taken as keyword arguments:

    figsize_per_panel (tuple)
        ``usv_interval_figures.bootstrap_lrt.figsize_per_panel`` (shipped [4, 3]).
        Width and height of each individual subplot in inches.
    break_gap_factor (float)
        ``usv_interval_figures.bootstrap_lrt.break_gap_factor`` (shipped 1.5).
        Threshold for triggering the broken-axis split. The break is
        applied when ``LR_obs - null_max > break_gap_factor *
        null_max`` (at the shipped 1.5 the gap must be at least 150% of the
        null's full width). The null
        histogram's bin count, fill and the observed-statistic line colour
        are ``bootstrap_lrt.bins`` / ``null_color`` / ``observed_color``.

    Returns
    -------
    f (plt.Figure)
        The created figure.
    axes (np.ndarray)
        Array of axes, shape ``(n_keys, n_pairs)``. Cells that were
        broken into two axes hold a 2-tuple ``(ax_left, ax_right)``
        instead of a single Axes; cells without a break hold a single
        Axes as before.
    """

    figsize_per_panel = tuple(_INTERVAL_FIGURES["bootstrap_lrt"]["figsize_per_panel"])
    break_gap_factor = _INTERVAL_FIGURES["bootstrap_lrt"]["break_gap_factor"]

    keys = list(sweep.keys())
    if not keys:
        f, ax = plt.subplots(figsize=figsize_per_panel)
        return f, np.array([[ax]], dtype=object)

    pairs_per_key = {k: sorted(sweep[k].keys()) for k in keys}
    n_pairs = max(len(p) for p in pairs_per_key.values())

    figsize = (figsize_per_panel[0] * n_pairs, figsize_per_panel[1] * len(keys))
    f = plt.figure(figsize=figsize)
    outer = f.add_gridspec(len(keys), n_pairs, hspace=0.45, wspace=0.35)

    axes = np.empty((len(keys), n_pairs), dtype=object)

    for row, key in enumerate(keys):
        for col, (K_n, K_a) in enumerate(pairs_per_key[key]):
            res = sweep[key][(K_n, K_a)]
            lr_null = np.asarray(res["lr_null"])
            # The reference line marks the threshold the test ACTUALLY uses. It was
            # pinned at the 99th percentile, i.e. an uncorrected alpha=0.01, while
            # the step-up selection applies a Bonferroni-corrected alpha over the
            # K comparisons -- so the drawn line sat left of the real decision
            # boundary and a statistic between the two read as significant when the
            # test had not called it so.
            null_p99 = (float(np.quantile(lr_null, 1.0 - alpha))
                        if lr_null.size else float("nan"))
            null_max = float(res["null_max"] if "null_max" in res else np.nan) if (res["null_max"] if "null_max" in res else None) is not None else (
                float(lr_null.max()) if lr_null.size else float("nan")
            )
            lr_obs = float(res["lr_obs"])
            gap = lr_obs - null_max
            need_break = (
                np.isfinite(null_max)
                and null_max > 0
                and gap > break_gap_factor * null_max
            )

            if need_break:
                # Two side-by-side axes inside this cell, sharing the
                # y-axis. Left axes covers the null bulk; right axes
                # covers LR_obs (plus the 99% line if it landed past
                # the break).
                inner = outer[row, col].subgridspec(1, 2, width_ratios=[3, 1], wspace=0.05)
                ax_l = f.add_subplot(inner[0, 0])
                ax_r = f.add_subplot(inner[0, 1], sharey=ax_l)

                _draw_lrt_cell_pair(
                    ax_l, ax_r, lr_null, lr_obs,
                    null_p99=null_p99,
                    alpha=alpha,
                    obs_label=obs_label,
                    threshold_label=threshold_label,
                )
                # Centre the title above the *whole* cell (both
                # sub-axes), not just over ``ax_l``. We derive the
                # cell's horizontal centre from the parent
                # SubplotSpec's figure-coord bbox so the title stays
                # centred regardless of the 3:1 width ratio between
                # ``ax_l`` and ``ax_r``.
                cell_bbox = outer[row, col].get_position(f)
                f.text(
                    (cell_bbox.x0 + cell_bbox.x1) / 2.0,
                    cell_bbox.y1 + 0.005,
                    f"{pair_title.format(key=key, K_n=K_n, K_a=K_a)}\np = {res['p_value']:.3f}",
                    ha="center", va="bottom",
                    fontsize=plt.rcParams["axes.titlesize"],
                )
                ax_l.set_xlabel("LR statistic")
                ax_l.set_ylabel("count")
                # Combine handles from both axes so LR_obs (drawn on the
                # right axes) appears in the same legend as the null
                # reference lines (drawn on the left axes).
                h_l, lbl_l = ax_l.get_legend_handles_labels()
                h_r, lbl_r = ax_r.get_legend_handles_labels()
                ax_l.legend(h_l + h_r, lbl_l + lbl_r, fontsize=8, loc="upper right")
                axes[row, col] = (ax_l, ax_r)
            else:
                ax = f.add_subplot(outer[row, col])
                ax.hist(
                    lr_null,
                    bins=_INTERVAL_FIGURES["bootstrap_lrt"]["bins"],
                    color=_INTERVAL_FIGURES["bootstrap_lrt"]["null_color"], edgecolor=_INTERVAL_FIGURES["edge_color"],
                    histtype="stepfilled",
                )
                ax.axvline(lr_obs, color=_INTERVAL_FIGURES["bootstrap_lrt"]["observed_color"], lw=2,
                           label=f"{obs_label} = {lr_obs:.1f}")
                threshold_text = (threshold_label if threshold_label is not None
                                  else f"null {100 * (1 - alpha):.4g}%")
                ax.axvline(null_p99, color=_INTERVAL_FIGURES["edge_color"], linestyle=":", lw=1,
                           label=f"{threshold_text} = {null_p99:.1f}")
                ax.set_title(f"{pair_title.format(key=key, K_n=K_n, K_a=K_a)}\n"
                             f"p = {res['p_value']:.3f}")
                ax.set_xlabel("LR statistic")
                ax.set_ylabel("count")
                ax.legend(fontsize=8)
                axes[row, col] = ax

        for col in range(len(pairs_per_key[key]), n_pairs):
            ax = f.add_subplot(outer[row, col])
            ax.axis("off")
            axes[row, col] = ax

    return f, axes


def _draw_lrt_cell_pair(
    ax_l: plt.Axes,
    ax_r: plt.Axes,
    lr_null: np.ndarray,
    lr_obs: float,
    *,
    null_p99: float,
    alpha: float = 0.01,
    obs_label: str = "LR_obs",
    threshold_label: str | None = None,
) -> None:
    """
    Description
    -----------
    Renders a single broken-axis LRT cell across the supplied left /
    right axes. The left axes shows the null histogram and the 99%
    reference line if it falls within the null's range; the right
    axes shows the observed LR (and the 99% line if it falls past
    the break). Spines are hidden on the inside edges and matching
    ``//`` slashes are drawn at the break.

    Internal helper for :func:`plot_bootstrap_lrt_panel`.

    Parameters
    ----------
    ax_l (plt.Axes)
        Left axes (covers null bulk).
    ax_r (plt.Axes)
        Right axes (covers LR_obs).
    lr_null (np.ndarray)
        Bootstrap null draws.
    lr_obs (float)
        Observed LR statistic.
    null_p99 (float)
        99th percentile of the null distribution.
    alpha (float)
        Level the reference line marks; used for its default label.
    obs_label (str)
        Legend label for the observed-statistic line; defaults to ``'LR_obs'``.
    threshold_label (str or None)
        Legend label for the reference line; defaults to None, which gives
        ``'null <100(1-alpha)>%'``.

    Returns
    -------
    None
    """

    threshold_text = (threshold_label if threshold_label is not None
                      else f"null {100 * (1 - alpha):.4g}%")
    null_min = float(lr_null.min()) if lr_null.size else 0.0
    null_max = float(lr_null.max()) if lr_null.size else 0.0
    pad_left = 0.08 * max(null_max - null_min, 1.0)
    left_lo = null_min - pad_left
    left_hi = null_max + pad_left

    # right pane focuses on lr_obs with a tight, symmetric pad
    right_pad = 0.05 * max(lr_obs - null_max, 1.0)
    right_lo = lr_obs - right_pad
    right_hi = lr_obs + right_pad

    # null histogram on the left axes
    ax_l.hist(
        lr_null,
        bins=_INTERVAL_FIGURES["bootstrap_lrt"]["bins"],
        color=_INTERVAL_FIGURES["bootstrap_lrt"]["null_color"], edgecolor=_INTERVAL_FIGURES["edge_color"],
        histtype="stepfilled",
    )
    # 99% reference line: drawn on whichever side it falls on
    if null_p99 <= left_hi:
        ax_l.axvline(null_p99, color=_INTERVAL_FIGURES["edge_color"], linestyle=":", lw=1,
                     label=f"{threshold_text} = {null_p99:.1f}")
    elif right_lo <= null_p99 <= right_hi:
        ax_r.axvline(null_p99, color=_INTERVAL_FIGURES["edge_color"], linestyle=":", lw=1,
                     label=f"{threshold_text} = {null_p99:.1f}")
    # observed LR on the right axes
    ax_r.axvline(lr_obs, color=_INTERVAL_FIGURES["bootstrap_lrt"]["observed_color"], lw=2,
                 label=f"{obs_label} = {lr_obs:.1f}")

    ax_l.set_xlim(left_lo, left_hi)
    ax_r.set_xlim(right_lo, right_hi)

    # Hide the inner spines plus only the *right* axes' tick marks
    # and labels. We deliberately do NOT call ``ax_r.set_yticks([])``
    # because ``ax_r`` shares its y-axis with ``ax_l`` (via
    # ``sharey=ax_l``); clearing the tick list on either side wipes
    # the shared y-axis on both, which used to leave ``ax_l`` with no
    # tick marks or labels at all. ``tick_params`` only toggles
    # *display*, not the underlying tick locator, so it is safe under
    # sharey.
    ax_l.spines["right"].set_visible(False)
    ax_r.spines["left"].set_visible(False)
    ax_r.tick_params(axis="y", which="both", left=False, labelleft=False)

    # Draw matching diagonal break markers ("//") via a marker shape rather
    # than line segments. Line segments drawn in axes coordinates render with
    # a slope of h/w in screen pixels, so the left and right halves of the
    # broken axis (which have different widths under the GridSpec width_ratios)
    # would otherwise show slashes at different visual angles. Markers are
    # sized in screen pixels, so the visual angle is identical on both sides.
    d = 0.5  # half-extent of the slash shape in marker units
    slash_marker = [(-1, -d), (1, d)]
    marker_kwargs = {
        "marker": slash_marker,
        "markersize": 10,
        "linestyle": "none",
        "color": "#202020",
        "mec": "#202020",
        "mew": 1,
        "clip_on": False,
    }
    ax_l.plot([1], [0], transform=ax_l.transAxes, **marker_kwargs)
    ax_r.plot([0], [0], transform=ax_r.transAxes, **marker_kwargs)


# HDF5 archive helpers for the notebook flow: the archive itself is written by
# InterUSVIntervalCalculator (the same code the CLI runs); these locate the
# most-recent archive in an output directory and read its tables back, so plot
# cells can survive a kernel restart.

def find_latest_archive(output_directory: str) -> Path:
    """
    Description
    -----------
    Locates the most-recent ``usv_interval_analysis_<YYYYMMDD>_<HHMMSS>.h5`` in
    ``output_directory``. Filenames are sorted lexicographically;
    because the timestamp is a fixed-width zero-padded string, this is
    equivalent to chronological order.

    Parameters
    ----------
    output_directory (str)
        Directory to scan; passed through :func:`configure_path`.

    Returns
    -------
    h5_path (pathlib.Path)
        Path of the newest archive.
    """

    out_dir = Path(configure_path(output_directory))
    candidates = sorted(out_dir.glob("usv_interval_analysis_*.h5"))
    if not candidates:
        msg = (
            f"find_latest_archive: no usv_interval_analysis_*.h5 in {out_dir}. "
            "Run the compute cells (or the generate-usv-interval-distributions CLI) first."
        )
        raise FileNotFoundError(
            msg
        )
    return candidates[-1]


# HDF5-driven plotting entry points: re-render figures from the single
# self-describing archive written by InterUSVIntervalCalculator. The compute path
# writes one ``usv_interval_analysis_<ts>.h5``; the plot cells call these helpers
# to load and render. This is the seam separating computation from
# visualisation in the notebook.


def load_lrt_sweep_from_h5(
    h5_path: str,
    interval_type: str,
) -> dict:
    """
    Description
    -----------
    Re-hydrates the ``sweep`` dict that :func:`plot_bootstrap_lrt_panel`
    draws, ``{sex: {(K_null, K_alt): result}}``, from the two tables stored
    inside the inter-USV interval HDF5 archive: ``/<mode>/bootstrap_lrt`` for the
    per-pair summary stats and ``/<mode>/bootstrap_lrt_null`` for the
    long-form null distributions used in :func:`plot_bootstrap_lrt_panel`.

    Archives whose sweep was session-corrected (they carry ``lr_corrected``
    and ``p_value_corrected``) are read the way :func:`load_peak_lrt_sweep_from_h5`
    reads the tied test: ``lr_obs`` and ``p_value`` hold the CORRECTED statistic
    and its p-value, because that is what the step-up decided on, and the raw
    ones move to ``lr_raw`` / ``p_value_raw`` next to ``design_effect``. Older
    archives, written before the correction existed, are read as they were.

    Parameters
    ----------
    h5_path (str)
        Path to the ``usv_interval_analysis_<ts>.h5`` archive (passed through
        :func:`configure_path`).
    interval_type (str)
        Mode label, ``'s2s'`` or ``'e2s'``.

    Returns
    -------
    sweep (dict)
        Mapping ``sex -> {(K_null, K_alt) -> result_dict}`` with
        every key the compute path wrote, including ``'lr_null'``
        as a numpy array, and -- for a session-corrected sweep --
        ``'lr_raw'``, ``'p_value_raw'`` and ``'design_effect'``.
    """

    archive = read_usv_interval_h5(h5_path)
    mode = (archive["modes"][interval_type] if interval_type in archive["modes"] else None)
    if mode is None:
        msg = (
            f"load_lrt_sweep_from_h5: interval_type={interval_type!r} "
            f"not found in archive {h5_path}."
        )
        raise ValueError(
            msg
        )
    summary_df = (mode["bootstrap_lrt"] if "bootstrap_lrt" in mode else None)
    null_df = (mode["bootstrap_lrt_null"] if "bootstrap_lrt_null" in mode else None)
    if summary_df is None or null_df is None:
        msg = (
            f"load_lrt_sweep_from_h5: archive {h5_path} is missing the "
            f"bootstrap-LRT tables for interval_type={interval_type!r} "
            "(was fit_mixture_model=true when the archive was written?)."
        )
        raise ValueError(
            msg
        )

    corrected = "lr_corrected" in summary_df.columns
    sweep: dict = {}
    for row in summary_df.iter_rows(named=True):
        sex = row["sex"]
        K_n = int(row["K_null"])
        K_a = int(row["K_alt"])
        sweep.setdefault(sex, {})
        sub = null_df.filter(
            (pls.col("sex") == sex)
            & (pls.col("K_null") == K_n)
            & (pls.col("K_alt") == K_a)
        ).sort("b")
        lr_null = sub["lr_b"].to_numpy()
        sweep[sex][(K_n, K_a)] = {
            "K_null": K_n,
            "K_alt": K_a,
            "B": int(row["B"]),
            "n_subsample": int(row["n_subsample"]),
            "model_class": str(row["model_class"]),
            "lr_obs": float(row["lr_obs"]),
            "lr_null": lr_null,
            "p_value": float(row["p_value"]),
            "null_mean": float(row["null_mean"]),
            "null_p95": float(row["null_p95"]),
            "null_max": float(row["null_max"]),
        }
        if corrected:
            sweep[sex][(K_n, K_a)].update({
                "lr_obs": float(row["lr_corrected"]),
                "p_value": float(row["p_value_corrected"]),
                "lr_raw": float(row["lr_obs"]),
                "p_value_raw": float(row["p_value"]),
                "design_effect": float(row["design_effect"]),
            })
    return sweep


def selected_K_from_h5(
    h5_path: str,
    interval_type: str,
) -> dict:
    """
    Description
    -----------
    Reads the per-sex step-up selected K from the mode group's
    ``/<mode>/attrs`` (``K_selected_male`` / ``K_selected_female``)
    in an inter-USV interval HDF5 archive and returns it as a ``{sex: K}`` dict ready
    to pass into :func:`plot_ic_curves` as the
    ``selected_n_components`` argument.

    Falls back to scanning the ``bootstrap_lrt`` table's
    ``K_selected_step_up`` column when the attributes are absent
    (older archives).

    Parameters
    ----------
    h5_path (str)
        Path to the inter-USV interval archive.
    interval_type (str)
        Mode label.

    Returns
    -------
    selected (dict)
        Mapping ``sex -> int K_selected``.
    """

    archive = read_usv_interval_h5(h5_path)
    mode = (archive["modes"][interval_type] if interval_type in archive["modes"] else None)
    if mode is None:
        msg = (
            f"selected_K_from_h5: interval_type={interval_type!r} "
            f"not found in archive {h5_path}."
        )
        raise ValueError(
            msg
        )

    attrs = mode["attrs"]
    selected: dict = {}
    for sex_key, attr_key in (("male", "K_selected_male"), ("female", "K_selected_female")):
        val = (attrs[attr_key] if attr_key in attrs else None)
        if val is not None and int(val) > 0:
            selected[sex_key] = int(val)

    if selected:
        return selected

    # Fallback: derive from the bootstrap_lrt table itself.
    df = (mode["bootstrap_lrt"] if "bootstrap_lrt" in mode else None)
    if df is None or df.height == 0:
        return {}
    for sex in df["sex"].unique().to_list():
        vals = df.filter(pls.col("sex") == sex)["K_selected_step_up"].unique().to_list()
        if vals:
            selected[sex] = int(vals[0])
    return selected


def load_intervals_from_h5(
    h5_path: str,
    interval_type: str,
) -> pls.DataFrame:
    """
    Description
    -----------
    Convenience loader for the tidy per-interval table archived inside
    an inter-USV interval HDF5 file. Returns a polars DataFrame with one row
    per interval (session, pool identity, interval in seconds and in log-space),
    pre-filtered to a single ``interval_type``.

    Parameters
    ----------
    h5_path (str)
        Path to the inter-USV interval archive.
    interval_type (str)
        Mode label.

    Returns
    -------
    df (pls.DataFrame)
        One row per inter-USV interval for the given interval_type.
    """

    archive = read_usv_interval_h5(h5_path)
    mode = (archive["modes"][interval_type] if interval_type in archive["modes"] else None)
    if mode is None:
        msg = (
            f"load_intervals_from_h5: interval_type={interval_type!r} "
            f"not found in archive {h5_path}."
        )
        raise ValueError(
            msg
        )
    return mode["intervals"]


def load_mixture_model_fits_from_h5(
    h5_path: str,
    interval_type: str,
) -> pls.DataFrame:
    """
    Description
    -----------
    Convenience loader for the Gaussian / t-mixture sweep table archived
    inside an inter-USV interval HDF5 file. Returns a polars DataFrame ready to pass
    to :func:`plot_ic_curves`.

    Parameters
    ----------
    h5_path (str)
        Path to the inter-USV interval archive.
    interval_type (str)
        Mode label.

    Returns
    -------
    df (pls.DataFrame)
        Tidy Gaussian/t-mixture sweep results, including the per-component
        parameter columns (``logmean_k`` / ``logsd_k`` / ``weight_k``
        / ``nu_k``) needed to reconstruct fitted models without
        refitting.
    """

    archive = read_usv_interval_h5(h5_path)
    mode = (archive["modes"][interval_type] if interval_type in archive["modes"] else None)
    if mode is None:
        msg = (
            f"load_mixture_model_fits_from_h5: interval_type={interval_type!r} "
            f"not found in archive {h5_path}."
        )
        raise ValueError(
            msg
        )
    df = (mode["mixture_model_fits"] if "mixture_model_fits" in mode else None)
    if df is None:
        msg = (
            f"load_mixture_model_fits_from_h5: archive {h5_path} contains no "
            f"mixture model sweep for interval_type={interval_type!r} "
            "(was fit_mixture_model=true when the archive was written?)."
        )
        raise ValueError(
            msg
        )
    return df


def load_best_fit_from_h5(
    h5_path: str,
    interval_type: str,
    sex: str,
    K: int,
    ic_col: str = "cv_neg_loglik",
):
    """
    Description
    -----------
    Reconstructs the best-rep fitted mixture for ``(sex, K)`` from the
    archived sweep, without re-running EM. Returns a
    ``(model, mixture_model_order)`` pair shaped exactly like the live compute
    path returns, suitable for direct use by
    :func:`plot_best_fit_with_annotations` and :func:`plot_qq`.

    The ``model_class`` (``'gauss'`` / ``'t'`` / ``'ig'``) is inferred from the
    archived row, so callers do not have to know which family the run
    used. Components are returned in ascending log-mean order; the
    returned ``mixture_model_order`` is therefore ``np.arange(K)``.

    Parameters
    ----------
    h5_path (str)
        Path to the inter-USV interval archive.
    interval_type (str)
        Mode label.
    sex (str)
        ``'male'`` / ``'female'``.
    K (int)
        Number of components for the row to extract.
    ic_col (str)
        Information criterion used to pick the best rep within
        ``(sex, K)``; defaults to ``'cv_neg_loglik'``.

    Returns
    -------
    model (GaussianMixture | TMixture)
        Reconstructed mixture; ``score_samples`` etc. work directly.
    mixture_model_order (np.ndarray)
        ``np.arange(K)`` (model is pre-sorted by ascending log-mean).
    """

    df = load_mixture_model_fits_from_h5(h5_path, interval_type)
    return reconstruct_best_model(df, sex=sex, K=int(K), ic_col=ic_col)


def serial_dependence_pairs(usv_interval_df: pls.DataFrame, sex: str) -> tuple[np.ndarray, np.ndarray]:
    """
    Description
    -----------
    Every (current interval, next interval) pair from consecutive rows of one animal in one session.

    The archived table is written session by session and, within a session, animal by animal in
    time order, so consecutive rows of one animal are its consecutive intervals; the pairing is
    :func:`..analyses.compute_inter_usv_interval_distributions.consecutive_interval_pairs`, the one
    the pipeline fits on.

    The animal is the ``emitter_id`` column. It matters whenever a session holds two animals of
    the same sex (a female-female session puts both females in the ``'female'`` pool), where
    pairing by session alone would chain the last interval of one female to the first of the
    other. Archives written before ``emitter_id`` existed hold one animal per sex per session,
    so for them the session alone identifies the animal and is used instead. The ``chain_id``
    column says which neighbouring intervals of one animal share their middle vocalization;
    an archive without it cannot tell a consecutive pair from one across a break and is
    refused.

    Parameters
    ----------
    usv_interval_df (pls.DataFrame)
        Tidy interval table for ONE interval type (columns ``session_id``, ``sex``, ``interval_s``,
        ``chain_id``, and ``emitter_id`` in archives that record it).
    sex (str)
        ``'male'`` or ``'female'``.

    Returns
    -------
    current (np.ndarray)
        A (n_pairs,) ndarray of current intervals, in seconds.
    following (np.ndarray)
        A (n_pairs,) ndarray of the interval that follows each, in seconds.

    Raises
    ------
    KeyError
        The table has no ``chain_id`` column (an archive written before it was recorded).
    """

    if "chain_id" not in usv_interval_df.columns:
        msg = ("The interval table has no 'chain_id' column, so consecutive intervals cannot be told from "
               "intervals across a break; re-run the interval computation to rewrite the archive.")
        raise KeyError(msg)
    subset = usv_interval_df.filter(pls.col("sex") == sex)
    sessions = subset["session_id"].to_numpy()
    animals = subset["emitter_id"].to_numpy() if "emitter_id" in subset.columns else sessions
    current, following, _ = consecutive_interval_pairs(
        subset["interval_s"].to_numpy(), sessions, animals, subset["chain_id"].to_numpy())
    return current, following


def load_serial_dependence_from_h5(
    h5_path: str | Path,
    interval_type: str,
    sex: str,
    vocal_class: str,
) -> tuple[pls.DataFrame, dict]:
    """
    Description
    -----------
    Reads one pool's archived serial-dependence fits.

    Parameters
    ----------
    h5_path (str | Path)
        Path to an interval archive written with ``fit_serial_dependence`` enabled.
    interval_type (str)
        ``'e2s'`` or ``'s2s'``.
    sex (str)
        ``'male'`` or ``'female'``.
    vocal_class (str)
        ``'usv'`` or ``'squeak'``.

    Returns
    -------
    curves (pls.DataFrame)
        The spline and bent line with their bands on a grid of the current interval
        (``current_ms``, ``spline_ms``, ``spline_low_ms``, ``spline_high_ms``, ``bent_ms``,
        ``bent_low_ms``, ``bent_high_ms``), ascending in ``current_ms``.
    fit (dict)
        The pool's ``serial_dependence_fit`` row: the bend and its interval, slope, flat level,
        coverage level, bootstrap size and solver diagnostics.

    Raises
    ------
    KeyError
        The archive holds no serial-dependence fit for this pool.
    """

    mode = read_usv_interval_h5(h5_path)["modes"][interval_type]
    if mode["serial_dependence_fit"] is None:
        msg = f"{h5_path} has no serial_dependence_fit for {interval_type}; was fit_serial_dependence enabled?"
        raise KeyError(msg)
    pool = (pls.col("sex") == sex) & (pls.col("vocal_class") == vocal_class)
    fit = mode["serial_dependence_fit"].filter(pool)
    if fit.height == 0:
        msg = f"{h5_path} has no serial-dependence fit for {sex} {vocal_class} ({interval_type})."
        raise KeyError(msg)
    return mode["serial_dependence_curves"].filter(pool).sort("current_ms"), fit.row(0, named=True)


def _draw_serial_dependence_panel(
    f: plt.Figure,
    ax: plt.Axes,
    log_current: np.ndarray,
    log_following: np.ndarray,
    color: str,
    current_ms: np.ndarray,
    line_ms: np.ndarray,
    low_ms: np.ndarray,
    high_ms: np.ndarray,
    line_label: str,
    boundary_ms: float | None,
    lims_ms: tuple,
    grid_bins: int,
    bend: tuple | None,
    colorbar: bool,
    vocal_label: str = "USV",
) -> None:
    """
    Description
    -----------
    One serial-dependence panel: the joint density of consecutive intervals with a fitted median
    line and its band drawn over it.

    Everything is drawn in log10(ms) coordinates with millisecond tick labels, on square axes.
    The ink colours (density ramp end, diagonal, bout boundary, band, fitted line) come from
    ``usv_interval_figures.serial_dependence``.

    Parameters
    ----------
    f (plt.Figure)
        Parent figure (for the colorbar).
    ax (plt.Axes)
        Panel.
    log_current, log_following (np.ndarray)
        log10 of the current / next intervals in ms.
    color (str)
        Density colour.
    current_ms, line_ms, low_ms, high_ms (np.ndarray)
        The fitted line and its band on a grid of the current interval, in ms.
    line_label (str)
        Legend label of the line.
    boundary_ms (float or None)
        Bout boundary drawn as a dotted vertical line, or None.
    lims_ms (tuple)
        Axis limits in ms, identical on both axes.
    grid_bins (int)
        Bins per axis of the 2-D histogram behind the density.
    bend (tuple or None)
        ``(bend_ms, low_ms, high_ms, level, y_ms)``: the bend drawn as a point with a horizontal
        interval, or None.
    colorbar (bool)
        Whether this panel carries the pair-count colorbar.
    vocal_label (str)
        Vocal type of the pool, written into the x-axis label as
        ``'current inter-<vocal_label> interval (ms)'``; defaults to ``'USV'``.

    Returns
    -------
    None
    """

    lim = (np.log10(lims_ms[0]), np.log10(lims_ms[1]))
    counts, x_edges, y_edges = np.histogram2d(log_current, log_following, bins=grid_bins,
                                              range=[lim, lim])
    shade = np.log10(counts.T + 1.0)
    panel_settings = _INTERVAL_FIGURES["serial_dependence"]
    cmap = LinearSegmentedColormap.from_list("serial_dependence",
                                             ["#FFFFFF", color, panel_settings["density_dark_color"]])
    cmap.set_under("#FFFFFF")
    mesh = ax.pcolormesh(0.5 * (x_edges[:-1] + x_edges[1:]), 0.5 * (y_edges[:-1] + y_edges[1:]),
                         shade, shading="gouraud", cmap=cmap,
                         norm=Normalize(np.log10(2.0), max(float(shade.max()), np.log10(3.0))),
                         rasterized=True)
    ax.plot(lim, lim, color=panel_settings["diagonal_color"], lw=0.8, ls=(0, (4, 3)))
    if boundary_ms is not None:
        # Round dots: a zero-length dash with round caps; the gap is in units of line width.
        ax.axvline(np.log10(boundary_ms), color=panel_settings["boundary_color"], lw=1.0, ls=(0, (0.01, 4.4)),
                   dash_capstyle="round", label=f"bout boundary ({boundary_ms:.0f} ms)")

    x = np.log10(current_ms)
    ax.fill_between(x, np.log10(low_ms), np.log10(high_ms), color=panel_settings["band_color"], alpha=0.25, lw=0,
                    zorder=3)
    ax.plot(x, np.log10(line_ms), color=panel_settings["line_color"], lw=1.0, zorder=4, label=line_label)
    if bend is not None:
        bend_ms, bend_low, bend_high, level, y_ms = bend
        ax.errorbar([np.log10(bend_ms)], [np.log10(y_ms)],
                    xerr=[[np.log10(bend_ms) - np.log10(bend_low)],
                          [np.log10(bend_high) - np.log10(bend_ms)]],
                    fmt="o", color=panel_settings["line_color"], ms=2.0, lw=0.8, capsize=1.5, zorder=5,
                    label=f"bend {bend_ms:.0f} ms ({bend_low:.0f}-{bend_high:.0f}, {level:.0f}%)")

    ticks = [t for t in (10, 30, 100, 300, 1000, 3000, 10000, 30000) if lims_ms[0] <= t <= lims_ms[1]]
    for axis in ("x", "y"):
        getattr(ax, f"set_{axis}ticks")(np.log10(ticks))
        getattr(ax, f"set_{axis}ticklabels")([f"{t:g}" for t in ticks])
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(f"current inter-{vocal_label} interval (ms)")
    # The legend sits at the top, just right of the bout boundary, in the sparse region between
    # the boundary line and the diagonal; anchored at the upper left it ran over the boundary.
    # Its longest entry (the bend) can still reach the diagonal, so it gets an opaque white
    # background drawn above the lines.
    legend_x = 0.0
    if boundary_ms is not None:
        legend_x = (np.log10(boundary_ms) - lim[0]) / (lim[1] - lim[0]) + 0.02
    legend = ax.legend(frameon=True, fontsize=5, loc="upper left", bbox_to_anchor=(legend_x, 1.0),
                       borderpad=0.3, handletextpad=0.5)
    legend.get_frame().set_facecolor("#FFFFFF")
    legend.get_frame().set_edgecolor("#FFFFFF")
    legend.get_frame().set_alpha(1.0)
    legend.set_zorder(10)

    if colorbar:
        cax = ax.inset_axes([1.04, 0.72, 0.045, 0.25])
        cb = f.colorbar(mesh, cax=cax)
        cb_ticks = [t for t in (2, 10, 100, 1000, 10000) if np.log10(t + 1.0) <= shade.max()]
        cb.set_ticks(np.log10(np.array(cb_ticks, dtype=float) + 1.0))
        cb.set_ticklabels([f"{t:g}" for t in cb_ticks])
        cb.ax.tick_params(labelsize=6)
        cax.set_title("pairs", fontsize=7, pad=3)


def plot_serial_dependence(
    pairs: tuple[np.ndarray, np.ndarray],
    color: str,
    curves: pls.DataFrame,
    fit: dict,
    boundary_ms: float | None = None,
    vocal_label: str = "USV",
) -> tuple[plt.Figure, np.ndarray, dict]:
    """
    Description
    -----------
    Serial dependence of consecutive inter-USV intervals: two panels, side by side, each the joint
    distribution of (current, next) interval with a fitted median line drawn over it.

    Serial dependence is the defining property of a bout: an interval inside a bout carries
    information about the one that follows it, a gap between bouts does not. Both panels show the
    same pairs; they differ in the median regression of the next interval on the current one,
    fitted by the pipeline (:func:`..analyses.compute_inter_usv_interval_distributions.fit_serial_dependence`)
    and read from the archive (:func:`load_serial_dependence_from_h5`):

    * **A: median spline** -- no assumed shape; the relation as the data give it.
    * **B: bent-line median fit** -- rising below a bend and flat above it, with the bend drawn
      as a point and its session-bootstrap interval as a horizontal bar. The bend is an estimate
      of the bout boundary from serial dependence alone, so it can be read against the
      ``boundary_ms`` line, which is the first mixture peak's bound.

    Each line carries its pointwise session-bootstrap band at the archived coverage level. The
    density is a 2-D histogram of the pairs on log axes, Gouraud-shaded; the grey dashed line is
    next = current; the axes are square and share one scale; a single pair-count colorbar sits
    outside the right panel.

    Parameters
    ----------
    pairs (tuple)
        ``(current, next)`` intervals in seconds, e.g. from :func:`serial_dependence_pairs`.
    color (str)
        Density colour (the pool's sex colour).
    curves (pls.DataFrame)
        The archived fitted curves of this pool.
    fit (dict)
        The archived ``serial_dependence_fit`` row of this pool.
    boundary_ms (float or None)
        Bout boundary drawn on both panels; None draws none. Defaults to None.
    vocal_label (str)
        Vocal type of the pool (e.g. ``'USV'`` or ``'squeak'``), written into both axis labels
        as ``'current / next inter-<vocal_label> interval (ms)'``; defaults to ``'USV'``.

    Settings read
    -------------
    Knobs read at call time from the module's ``visualizations_settings.json``
    (loaded at import) rather than taken as keyword arguments:

    lims_ms (tuple)
        ``usv_interval_figures.serial_dependence.lims_ms`` (shipped [15.0, 20000.0]).
        Axis limits in ms, identical on both axes.
    grid_bins (int)
        ``usv_interval_figures.serial_dependence.grid_bins`` (shipped 70).
        Bins per axis of the 2-D histogram.
    figsize (tuple)
        ``usv_interval_figures.serial_dependence.figsize`` (shipped [6.2, 2.6]).
        Figure size in inches.

    Returns
    -------
    f (plt.Figure)
        The figure.
    axes (np.ndarray)
        The two panels, spline then bent line.
    stats (dict)
        ``'n_pairs'`` (pairs drawn), ``'bend_ms'``, ``'bend_low_ms'``, ``'bend_high_ms'``,
        ``'level'``, ``'slope'`` and ``'flat_level_ms'`` from the fit.
    """

    lims_ms = tuple(_INTERVAL_FIGURES["serial_dependence"]["lims_ms"])
    grid_bins = _INTERVAL_FIGURES["serial_dependence"]["grid_bins"]
    figsize = tuple(_INTERVAL_FIGURES["serial_dependence"]["figsize"])

    current_ms = np.asarray(pairs[0], dtype=float) * 1000.0
    following_ms = np.asarray(pairs[1], dtype=float) * 1000.0
    keep = (current_ms > 0) & (following_ms > 0)
    log_current, log_following = np.log10(current_ms[keep]), np.log10(following_ms[keep])
    grid_ms = curves["current_ms"].to_numpy()

    f, axes = plt.subplots(1, 2, figsize=figsize)
    _draw_serial_dependence_panel(
        f, axes[0], log_current, log_following, color, grid_ms, curves["spline_ms"].to_numpy(),
        curves["spline_low_ms"].to_numpy(), curves["spline_high_ms"].to_numpy(),
        "median next interval (fit)", boundary_ms, lims_ms, grid_bins, bend=None, colorbar=False,
        vocal_label=vocal_label)
    bent_ms = curves["bent_ms"].to_numpy()
    _draw_serial_dependence_panel(
        f, axes[1], log_current, log_following, color, grid_ms, bent_ms,
        curves["bent_low_ms"].to_numpy(), curves["bent_high_ms"].to_numpy(),
        "median next interval (fit)", boundary_ms, lims_ms, grid_bins,
        bend=(fit["bend_ms"], fit["bend_low_ms"], fit["bend_high_ms"], fit["level"],
              float(np.exp(np.interp(np.log(fit["bend_ms"]), np.log(grid_ms), np.log(bent_ms))))),
        colorbar=True, vocal_label=vocal_label)
    axes[0].set_ylabel(f"next inter-{vocal_label} interval (ms)")
    axes[0].set_title("A: median spline", fontsize=7)
    axes[1].set_title("B: bent-line median fit", fontsize=7)

    stats = {
        "n_pairs": int(log_current.size),
        **{k: float(fit[k]) for k in ("bend_ms", "bend_low_ms", "bend_high_ms", "level", "slope",
                                      "flat_level_ms")},
    }
    return f, axes, stats


def load_tied_model_from_h5(
    h5_path: str | Path,
    interval_type: str,
    sex: str,
    vocal_class: str,
    n_peak: int | None = None,
) -> tuple[TMixture, np.ndarray, int, pls.DataFrame]:
    """
    Description
    -----------
    Rebuilds a fitted tied-scale ("peaks plus background") mixture from an interval archive.

    The archive stores the tied ladder one row per (peak count, component) in ``tied_fits``;
    this selects one pool and one peak count and reassembles the :class:`TMixture`, keeping
    the stored role order (peak components first) so the rebuilt model is exactly the fitted
    one. With ``n_peak`` left as None the peak count selected by the session-corrected
    step-up test is used, read from the mode's ``selected_n_peak_<sex>_<vocal_class>`` attribute.

    Parameters
    ----------
    h5_path (str | Path)
        Path to an interval archive written with ``fit_tied_model`` enabled.
    interval_type (str)
        ``'e2s'`` or ``'s2s'``.
    sex (str)
        ``'male'`` or ``'female'``.
    vocal_class (str)
        ``'usv'`` or ``'squeak'``.
    n_peak (int or None)
        Peak count to rebuild; defaults to None, meaning the selected count.

    Returns
    -------
    model (TMixture)
        The rebuilt mixture, peak components first.
    order (np.ndarray)
        Indices sorting its components by ascending log-location, for the plotting helpers.
    n_peak (int)
        The peak count rebuilt.
    rows (pls.DataFrame)
        The ``tied_fits`` rows it was built from, one per component.
    """

    archive = read_usv_interval_h5(h5_path)
    mode = archive["modes"][interval_type]
    fits = mode["tied_fits"]
    if fits is None:
        msg = f"{h5_path} has no tied_fits for {interval_type}; was fit_tied_model enabled?"
        raise KeyError(msg)
    if n_peak is None:
        n_peak = int(mode["attrs"][f"selected_n_peak_{sex}_{vocal_class}"])
    rows = fits.filter((pls.col("sex") == sex) & (pls.col("vocal_class") == vocal_class)
                       & (pls.col("n_peak") == n_peak)).sort("component")
    if rows.height == 0:
        msg = f"no tied fit for {sex} {vocal_class} {interval_type} at {n_peak} peak(s)."
        raise KeyError(msg)
    model = TMixture(
        weights=rows["weight"].to_numpy(),
        means=rows["logmean"].to_numpy(),
        covariances=rows["logscale"].to_numpy() ** 2,
        nus=rows["nu"].to_numpy(),
    )
    order = np.argsort(rows["logmean"].to_numpy())
    return model, order, int(n_peak), rows


def load_peak_lrt_sweep_from_h5(
    h5_path: str | Path,
    interval_type: str,
    sex: str,
    vocal_class: str,
) -> tuple[dict, float]:
    """
    Description
    -----------
    Reads the session-corrected peak-count test into the ``sweep`` layout that
    :func:`plot_bootstrap_lrt_panel` draws, so the tied analysis uses the same
    null-distribution panel as the unconstrained one.

    Each rung is keyed ``(n_peak_null, n_peak_alt)`` under the pool's ``sex``. The
    statistic placed in ``lr_obs`` is the CORRECTED one -- the observed ratio divided
    by the session design effect -- and ``p_value`` is its p-value, because that is
    the statistic the test decided on. The raw ratio and the design effect stay in
    the archive's ``peak_lrt`` table.

    Parameters
    ----------
    h5_path (str | Path)
        Path to an interval archive written with ``fit_tied_model`` enabled.
    interval_type (str)
        ``'e2s'`` or ``'s2s'``.
    sex (str)
        ``'male'`` or ``'female'``.
    vocal_class (str)
        ``'usv'`` or ``'squeak'``.

    Returns
    -------
    sweep (dict)
        ``{sex: {(n_null, n_alt): {'lr_obs', 'lr_null', 'p_value', 'null_max'}}}``.
    alpha (float)
        The per-rung (Bonferroni-corrected) level the test used.
    """

    mode = read_usv_interval_h5(h5_path)["modes"][interval_type]
    if mode["peak_lrt"] is None:
        msg = f"{h5_path} has no peak_lrt for {interval_type}; was fit_tied_model enabled?"
        raise KeyError(msg)
    pool = (pls.col("sex") == sex) & (pls.col("vocal_class") == vocal_class)
    rungs = mode["peak_lrt"].filter(pool).sort("n_peak_null")
    nulls = mode["peak_lrt_null"].filter(pool)
    sweep: dict = {sex: {}}
    for row in rungs.iter_rows(named=True):
        lr_null = nulls.filter(pls.col("n_peak_null") == row["n_peak_null"]).sort("b")["lr_b"].to_numpy()
        sweep[sex][(int(row["n_peak_null"]), int(row["n_peak_alt"]))] = {
            "lr_obs": float(row["lr_corrected"]),
            "lr_null": lr_null,
            "p_value": float(row["p_value_corrected"]),
            "null_max": float(lr_null.max()) if lr_null.size else float("nan"),
        }
    return sweep, float(rungs["alpha_used"][0])


def load_tied_ic_table_from_h5(
    h5_path: str | Path,
    interval_type: str,
    sex: str,
    vocal_class: str,
) -> pls.DataFrame:
    """
    Description
    -----------
    One information-criterion row per peak count of the tied ladder, in the column
    layout :func:`plot_ic_curves` reads (``sex``, ``n_comp``, ``rep``, ``bic``).

    ``n_comp`` holds the PEAK count, since that is the quantity the tied ladder
    varies; the background count is fixed and recorded in the archive. There is one
    fit per peak count, so ``rep`` is constant.

    Parameters
    ----------
    h5_path (str | Path)
        Path to an interval archive written with ``fit_tied_model`` enabled.
    interval_type (str)
        ``'e2s'`` or ``'s2s'``.
    sex (str)
        ``'male'`` or ``'female'``.
    vocal_class (str)
        ``'usv'`` or ``'squeak'``.

    Returns
    -------
    table (pls.DataFrame)
        Columns ``sex``, ``n_comp``, ``rep``, ``bic``, ``log_likelihood``,
        ``n_parameters``, one row per peak count.
    """

    fits = read_usv_interval_h5(h5_path)["modes"][interval_type]["tied_fits"]
    if fits is None:
        msg = f"{h5_path} has no tied_fits for {interval_type}; was fit_tied_model enabled?"
        raise KeyError(msg)
    return (fits.filter((pls.col("sex") == sex) & (pls.col("vocal_class") == vocal_class))
            .group_by("n_peak").agg(pls.col("bic").first(), pls.col("log_likelihood").first(),
                                   pls.col("n_parameters").first())
            .sort("n_peak")
            .select(pls.lit(sex).alias("sex"), pls.col("n_peak").alias("n_comp"),
                    pls.lit(0).alias("rep"), "bic", "log_likelihood", "n_parameters"))
