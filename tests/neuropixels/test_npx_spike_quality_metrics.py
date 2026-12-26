"""
@author: bartulem
Tests for ``usv_playpen.neuropixels.spike_quality_metrics``.

The orchestrator is mostly integration glue over real session data, so
these tests cover the pure-logic pieces that are both self-contained and
historically bug-prone: the metric-name / catalog-column bookkeeping and
the per-shank channel ordering.

Coverage: catalog-path resolution, the metric-name split and the 55-column
catalog, per-shank channel ordering, the session-in-catalog check and the
``run`` skip / overwrite behavior, ``SpikeQualityMetricsExtractor``
construction (paths, meta, metric-parameter overrides, hemisphere and meta
errors), the template / amplitude / unit-location / cross-session firing-rate
computations on duck-typed analyzer stubs, the idempotent session-catalog
merge, and the load / core / recording-dependent passes run through the real
SpikeInterface functions on a small synthetic recording (the high-pass filter,
the phy-peak main channel, and every stock quality metric the catalog takes).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import spikeinterface.full as si
from spikeinterface.metrics.quality.quality_metrics import get_quality_metric_list

from tests.conftest import write_kilosort_geometry
from usv_playpen.neuropixels.spike_quality_metrics import (
    CATALOG_COLUMNS,
    DEFAULT_TRIANGULATION_MAX_DISTANCE_UM,
    EXTENSION_PARAMS,
    QM_PARAMS,
    RECORDING_DEPENDENT_METRIC_NAMES,
    SPIKE_TRAIN_METRIC_NAMES,
    TEMPLATE_METRIC_PARAMS,
    SpikeQualityMetricsExtractor,
    _merge_metric_overrides,
)


def _new_extractor():
    """Build a bare extractor instance, bypassing ``__init__`` and its disk I/O.
    The metric-parameter attributes normally set from the settings block in
    ``__init__`` are populated from the module defaults so the compute methods
    (which read ``self.qm_params`` / ``self.extension_params`` /
    ``self.template_metric_params`` / ``self.triangulation_max_distance_um``)
    work on the __new__'d instance."""
    instance = SpikeQualityMetricsExtractor.__new__(SpikeQualityMetricsExtractor)
    instance.somatic_classifier = None
    instance.extension_params = EXTENSION_PARAMS
    instance.qm_params = QM_PARAMS
    instance.template_metric_params = TEMPLATE_METRIC_PARAMS
    instance.triangulation_max_distance_um = DEFAULT_TRIANGULATION_MAX_DISTANCE_UM
    return instance


def test_resolve_catalog_path_explicit_and_default():
    """
    Description
    -----------
    An explicit ``catalog_path`` is returned verbatim (as a ``Path``);
    ``None`` falls back to ``unit_catalog.csv`` beside the EPHYS root
    (the parent of the session's ephys directory).
    """

    extractor = _new_extractor()
    extractor.ephys_path = Path("/data/EPHYS/20240101_imec0")
    assert extractor._resolve_catalog_path("/x/custom.csv") == Path("/x/custom.csv")
    assert extractor._resolve_catalog_path(None) == Path("/data/EPHYS/unit_catalog.csv")


def test_metric_name_split_is_valid_and_disjoint():
    """
    Description
    -----------
    The spike-train and recording-dependent metric-name lists must be
    disjoint, every name must be a real stock-``spikeinterface==0.106.2``
    quality metric (this guards against version drift such as
    ``isolation_distance``/``l_ratio`` having merged into ``mahalanobis``),
    and :data:`QM_PARAMS` must only carry params for metrics that are
    actually requested — a stale params key raises a ``KeyError`` in
    ``compute_quality_metrics``.
    """
    spike_train = set(SPIKE_TRAIN_METRIC_NAMES)
    recording_dependent = set(RECORDING_DEPENDENT_METRIC_NAMES)
    valid_metric_names = set(get_quality_metric_list())

    assert spike_train.isdisjoint(recording_dependent)
    assert (spike_train | recording_dependent) <= valid_metric_names
    assert set(QM_PARAMS) <= (spike_train | recording_dependent)


def test_catalog_has_55_unique_columns():
    """
    Description
    -----------
    The per-session catalog schema must have exactly 55 columns with no
    duplicates — the row builder in ``build_session_catalog`` appends 55
    values positionally, so a schema drift would silently misalign every
    column. (47 base metrics + the 8 waveform-shape features.)
    """
    assert len(CATALOG_COLUMNS) == 55
    assert len(set(CATALOG_COLUMNS)) == 55


@pytest.mark.parametrize("channel_map", [None, [0, 1, 4, 2, 3]])
def test_write_channel_order_per_shank_orders_by_electrode_position(tmp_path, channel_map):
    """
    Description
    -----------
    :meth:`write_channel_order_per_shank` must group recording channels
    by their Kilosort shank label (1-indexed physical shank) and order
    each shank's channels by axial position ascending — tip outward —
    leaving shanks with no channels empty. The output JSON uses
    0-indexed ``shank_N`` keys, so the filter is
    ``ks_shank == json_shank + 1``. The listed numbers are recording
    channel numbers, so the result is the same whether Kilosort's rows
    are in recording order or grouped by shank (the second map).
    """
    extractor = _new_extractor()
    # Synthetic Kilosort sidecar files. 5 recording channels: 3 on shank 1
    # at axials 75/30/135, 2 on shank 2 at axials 120/45.
    ks_dir = write_kilosort_geometry(
        tmp_path / "kilosort4",
        np.array([
            [27.0,  75.0],
            [27.0,  30.0],
            [277.0, 120.0],
            [277.0, 45.0],
            [27.0,  135.0],
        ]),
        np.array([1, 1, 2, 2, 1]),
        channel_map,
    )
    extractor.ks_path = ks_dir

    out_path = extractor.write_channel_order_per_shank(output_dir=tmp_path)
    assert out_path == tmp_path / 'channel_order_per_shank.json'

    info = json.loads(out_path.read_text())
    assert info['shank_0'] == [1, 0, 4]   # axials 30, 75, 135 (tip outward)
    assert info['shank_1'] == [3, 2]      # axials 45, 120
    assert info['shank_2'] == []
    assert info['shank_3'] == []


def _write_stub_catalog(path):
    """
    Write a minimal global ``unit_catalog.csv`` covering two sessions and
    two probes — only the three columns the catalog-presence check reads
    (``rec_date``, ``mouse_id``, ``unit_id``). The 20241107 session has
    both ``imec0`` and ``imec1`` rows; the 20250909 session has ``imec0``
    only.
    """
    pd.DataFrame(
        {
            'rec_date': [20241107, 20241107, 20241107, 20250909],
            'mouse_id': ['158112_0', '158112_0', '158112_0', '158112_0'],
            'unit_id': ['imec0_0', 'imec0_1', 'imec1_0', 'imec0_0'],
        }
    ).to_csv(path, index=False)


def test_is_session_in_catalog_false_when_catalog_missing(tmp_path):
    """
    Description
    -----------
    :meth:`is_session_in_catalog` must return ``False`` — not raise —
    when the global catalog file does not exist yet, so the very first
    run of a session is never mistaken for an already-cataloged one.
    """
    extractor = _new_extractor()
    extractor.session_date = '20241107'
    extractor.mouse_id = '158112_0'
    extractor.probe_id = 'imec0'

    assert extractor.is_session_in_catalog(tmp_path / 'unit_catalog.csv') is False


def test_is_session_in_catalog_matches_on_rec_date_mouse_probe(tmp_path):
    """
    Description
    -----------
    :meth:`is_session_in_catalog` must report a session + probe as
    present only when ``rec_date``, ``mouse_id`` and the ``{probe_id}_``
    ``unit_id`` prefix all match — the exact identity
    :meth:`build_session_catalog` drops on — so the catalog check and the
    in-place catalog update can never disagree about what is already
    there.
    """
    catalog_path = tmp_path / 'unit_catalog.csv'
    _write_stub_catalog(catalog_path)

    extractor = _new_extractor()
    extractor.mouse_id = '158112_0'

    # present: both probes of the 20241107 session are cataloged
    extractor.session_date, extractor.probe_id = '20241107', 'imec0'
    assert extractor.is_session_in_catalog(catalog_path) is True
    extractor.session_date, extractor.probe_id = '20241107', 'imec1'
    assert extractor.is_session_in_catalog(catalog_path) is True

    # absent: 20250909 has only imec0 rows, so its imec1 is not cataloged
    extractor.session_date, extractor.probe_id = '20250909', 'imec1'
    assert extractor.is_session_in_catalog(catalog_path) is False

    # absent: a different mouse never matches, even on a cataloged date
    extractor.session_date, extractor.probe_id = '20241107', 'imec0'
    extractor.mouse_id = '999999_0'
    assert extractor.is_session_in_catalog(catalog_path) is False


def test_run_skips_pipeline_when_session_already_cataloged(tmp_path):
    """
    Description
    -----------
    With ``overwrite=False`` (the default) and the session + probe
    already in the catalog, :meth:`run` must return the existing rows
    without touching the recording — proven here by the bare extractor
    carrying none of the attributes :meth:`load` needs, so any attempt to
    compute would raise ``AttributeError``. The returned frame,
    :attr:`session_catalog` and :attr:`catalog_path` must all reflect the
    cataloged rows for this session + probe.
    """
    catalog_path = tmp_path / 'unit_catalog.csv'
    _write_stub_catalog(catalog_path)

    extractor = _new_extractor()
    extractor.session_date = '20241107'
    extractor.mouse_id = '158112_0'
    extractor.probe_id = 'imec0'

    session_catalog = extractor.run(catalog_path=catalog_path)

    assert list(session_catalog['unit_id']) == ['imec0_0', 'imec0_1']
    assert extractor.catalog_path == catalog_path
    assert list(extractor.session_catalog['unit_id']) == ['imec0_0', 'imec0_1']


def test_run_overwrite_true_bypasses_the_catalog_skip(tmp_path):
    """
    Description
    -----------
    ``overwrite=True`` must bypass the catalog-presence check even when
    the session + probe is already cataloged — :meth:`run` then proceeds
    straight into :meth:`check_kilosort_geometry` and :meth:`load`,
    which on this bare extractor (no ``meta_path``, ``ephys_path`` and
    friends) raise ``AttributeError``. Reaching that error is the proof
    the skip gate was not taken.
    """
    catalog_path = tmp_path / 'unit_catalog.csv'
    _write_stub_catalog(catalog_path)

    extractor = _new_extractor()
    extractor.session_date = '20241107'
    extractor.mouse_id = '158112_0'
    extractor.probe_id = 'imec0'

    with pytest.raises(AttributeError):
        extractor.run(catalog_path=catalog_path, overwrite=True)


# Stub SpikeInterface objects — duck-typed stand-ins exposing only the
# handful of attributes / methods the recording-free metric methods read,
# so the template / amplitude / unit-location / catalog logic can be
# exercised without a real SortingAnalyzer or recording stream.


class _StubExtension:
    """
    Description
    -----------
    Minimal analyzer-extension stand-in. ``get_data`` returns the array
    handed in; ``waveforms`` extensions also carry an ``nbefore`` index
    and the ``random_spikes`` extension exposes ``get_random_spikes``.
    """

    def __init__(self, data=None, nbefore=None, random_spikes=None):
        """Store the extension payload, waveform ``nbefore`` index and random-spike table."""
        self._data = data
        self.nbefore = nbefore
        self._random_spikes = random_spikes

    def get_data(self):
        """Return the stored extension array, as ``AnalyzerExtension.get_data`` would."""
        return self._data

    def get_random_spikes(self):
        """Return the stored random-spike table of the ``random_spikes`` extension."""
        return self._random_spikes


class _StubSparsity:
    """Stand-in for ``ChannelSparsity`` exposing only ``mask`` and the
    per-unit channel-index mapping the metric methods consult."""

    def __init__(self, mask=None, unit_id_to_channel_indices=None):
        """Store the sparsity mask and the per-unit channel-index mapping."""
        self.mask = mask
        self.unit_id_to_channel_indices = unit_id_to_channel_indices


class _StubAnalyzer:
    """Duck-typed ``SortingAnalyzer`` carrying the unit ids, sampling
    frequency, channel locations, sparsity and a name→extension map."""

    def __init__(self, unit_ids, sampling_frequency=None,
                 channel_locations=None, sparsity=None, extensions=None):
        """Store the analyzer attributes and the name-to-extension map."""
        self.unit_ids = unit_ids
        self.sampling_frequency = sampling_frequency
        self._channel_locations = channel_locations
        self.sparsity = sparsity
        self._extensions = extensions or {}

    def get_channel_locations(self):
        """Return the stored probe channel coordinates."""
        return self._channel_locations

    def get_extension(self, name):
        """Return the named extension stub, raising ``KeyError`` if the code asks for one not provided."""
        return self._extensions[name]


class _StubSorting:
    """Stand-in for ``BaseSorting`` exposing per-unit spike trains and the
    ``ch`` peak-channel property."""

    def __init__(self, spike_trains=None, ch=None):
        """Store the per-unit spike trains and the ``ch`` peak-channel property."""
        self._spike_trains = spike_trains or {}
        self._ch = ch

    def get_unit_spike_train(self, unit_id):
        """Return the stored spike-sample array for ``unit_id``."""
        return self._spike_trains[unit_id]

    def get_property(self, key):
        """Return the peak channels, failing if anything but the ``ch`` property is requested."""
        assert key == 'ch'
        return self._ch


class _StubRecording:
    """Stand-in for ``BaseRecording`` exposing only the total sample count."""

    def __init__(self, n_samples):
        """Store the total recording sample count."""
        self._n = n_samples

    def get_num_samples(self):
        """Return the stored total sample count."""
        return self._n


def _biphasic(amp, n_samples=60, trough=20, peak=35):
    """
    Description
    -----------
    Build a single-channel action-potential-shaped waveform: a negative
    trough at sample ``trough`` and a smaller positive rebound at
    ``peak``, scaled by ``amp``.

    Returns
    -------
    numpy.ndarray
        Length-``n_samples`` waveform.
    """

    t = np.arange(n_samples)
    trough_bump = -1.0 * np.exp(-0.5 * ((t - trough) / 2.5) ** 2)
    peak_bump = 0.4 * np.exp(-0.5 * ((t - peak) / 3.0) ** 2)
    return amp * (trough_bump + peak_bump)


def _make_meta(ephys_path):
    """Write a minimal ``concatenated_*.ap.meta`` with the keys the
    constructor parses (imSampRate / probe type / imroTbl / snsGeomMap)."""
    ephys_path.mkdir(parents=True, exist_ok=True)
    (ephys_path / "concatenated_run.ap.meta").write_text(
        "imSampRate=30000.0\n"
        "imAiRangeMax=0.62\n"
        "imMaxInt=2048\n"
        "imDatPrb_type=2013\n"
        "~imroTbl=(2013,384)(0 3 1 0 576)(1 3 1 0 577)\n"
        "~snsGeomMap=(0,0)(0:27:0:1)(0:59:0:1)\n"
    )


def test_constructor_resolves_paths_and_parses_meta(tmp_path):
    """
    Description
    -----------
    Construction resolves the EPHYS / Kilosort / channel-locations paths
    and parses the single ``concatenated_*.ap.meta`` into ``meta`` — all
    without reading any recording data.
    """

    _make_meta(tmp_path / "EPHYS" / "20240101_imec0")
    extractor = SpikeQualityMetricsExtractor(
        os_cup_loc=tmp_path, mouse_id="M1", session_date="20240101",
        probe_id="imec0", hemisphere="R",
    )
    assert extractor.ks_path == tmp_path / "EPHYS" / "20240101_imec0" / "kilosort4"
    assert extractor.channel_locations_file.name == "channel_locations.json"
    assert extractor.meta["imSampRate"] == "30000.0"


def test_merge_metric_overrides_two_level():
    """
    Description
    -----------
    ``_merge_metric_overrides`` layers a partial override onto a defaults dict
    in place: a dict-valued key updates the matching sub-dict key-by-key
    (leaving its unnamed sub-keys intact), while a scalar / new key replaces or
    adds the whole entry, and ``None`` is a no-op.
    """

    base = {"a": {"x": 1, "y": 2}, "b": 5}
    _merge_metric_overrides(base, {"a": {"y": 20, "z": 30}, "c": 9})
    assert base == {"a": {"x": 1, "y": 20, "z": 30}, "b": 5, "c": 9}

    untouched = {"a": {"x": 1}}
    _merge_metric_overrides(untouched, None)
    assert untouched == {"a": {"x": 1}}


def test_constructor_applies_metric_param_overrides(tmp_path):
    """
    Description
    -----------
    The constructor starts from the module-default metric-parameter dicts and
    layers the ``extension_params`` / ``quality_metric_params`` /
    ``template_metric_params`` / ``triangulation_max_distance_um`` /
    ``highpass_cutoff_hz`` overrides onto
    them, so a named sub-key is overridden while its siblings keep the defaults,
    and the module-level constants are never mutated.
    """

    _make_meta(tmp_path / "EPHYS" / "20240101_imec0")
    extractor = SpikeQualityMetricsExtractor(
        os_cup_loc=tmp_path, mouse_id="M1", session_date="20240101",
        probe_id="imec0", hemisphere="R",
        extension_params={"waveforms": {"ms_before": 1.0}},
        quality_metric_params={"isi_violation": {"isi_threshold_ms": 2.0}},
        template_metric_params={"spread_threshold": 0.5},
        triangulation_max_distance_um=750,
        highpass_cutoff_hz=150.0,
    )
    # Overridden values applied.
    assert extractor.extension_params["waveforms"]["ms_before"] == 1.0
    assert extractor.qm_params["isi_violation"]["isi_threshold_ms"] == 2.0
    assert extractor.template_metric_params["spread_threshold"] == 0.5
    assert extractor.triangulation_max_distance_um == 750
    assert extractor.highpass_cutoff_hz == 150.0
    # Sibling defaults preserved (not clobbered by the partial override).
    assert extractor.extension_params["waveforms"]["ms_after"] == EXTENSION_PARAMS["waveforms"]["ms_after"]
    assert extractor.qm_params["rp_violation"]["refractory_period_ms"] == QM_PARAMS["rp_violation"]["refractory_period_ms"]
    assert extractor.template_metric_params["min_r2_exp_decay"] == TEMPLATE_METRIC_PARAMS["min_r2_exp_decay"]
    # Module-level constants must not be mutated by construction.
    assert EXTENSION_PARAMS["waveforms"]["ms_before"] == 0.7
    assert QM_PARAMS["isi_violation"]["isi_threshold_ms"] == 1.5


def test_default_triangulation_max_distance_um_is_1000():
    """The monopolar-triangulation reach defaults to the historical 1000 µm."""

    assert DEFAULT_TRIANGULATION_MAX_DISTANCE_UM == 1000


def test_constructor_rejects_invalid_hemisphere(tmp_path):
    """
    Description
    -----------
    The hemisphere must be ``'L'`` or ``'R'``; any other value raises
    ``ValueError`` before any path resolution or file access.
    """

    with pytest.raises(ValueError, match="hemisphere must be 'L' or 'R'"):
        SpikeQualityMetricsExtractor(
            os_cup_loc=tmp_path, mouse_id="M1", session_date="20240101",
            probe_id="imec0", hemisphere="X",
        )


def test_constructor_raises_when_no_meta_found(tmp_path):
    """
    Description
    -----------
    With no ``concatenated_*.ap.meta`` under the EPHYS directory the
    constructor raises ``FileNotFoundError``.
    """

    (tmp_path / "EPHYS" / "20240101_imec0").mkdir(parents=True)
    with pytest.raises(FileNotFoundError, match=r"No concatenated_.*ap.meta"):
        SpikeQualityMetricsExtractor(
            os_cup_loc=tmp_path, mouse_id="M1", session_date="20240101",
            probe_id="imec0", hemisphere="R",
        )


def test_constructor_raises_on_multiple_meta(tmp_path):
    """
    Description
    -----------
    Two ``concatenated_*.ap.meta`` files are ambiguous and raise
    ``RuntimeError``.
    """

    ephys = tmp_path / "EPHYS" / "20240101_imec0"
    ephys.mkdir(parents=True)
    for name in ("concatenated_a.ap.meta", "concatenated_b.ap.meta"):
        (ephys / name).write_text("imSampRate=30000.0\nimroTbl=(2013,384)\nsnsGeomMap=(0,0)\n")
    with pytest.raises(RuntimeError, match="Multiple concatenated"):
        SpikeQualityMetricsExtractor(
            os_cup_loc=tmp_path, mouse_id="M1", session_date="20240101",
            probe_id="imec0", hemisphere="R",
        )


def _write_cluster_waveforms(extractor, directory, cluster_waveforms, n_sorted_clusters):
    """Write ``clusters.waveforms.npy`` and a ``spike_clusters.npy`` whose largest
    cluster id is ``n_sorted_clusters - 1`` under ``directory``, and point the bare
    extractor at them, as :meth:`_classify_somatic_from_cluster_waveforms` reads
    both."""
    extractor.cluster_waveforms_file = directory / "clusters.waveforms.npy"
    np.save(extractor.cluster_waveforms_file, cluster_waveforms)
    extractor.ks_path = directory / "kilosort4"
    extractor.ks_path.mkdir()
    np.save(extractor.ks_path / "spike_clusters.npy", np.arange(n_sorted_clusters))


def test_compute_template_metrics_populates_all_keys(tmp_path):
    """
    Description
    -----------
    :meth:`_compute_template_metrics` computes, per unit, the single-
    channel metrics (peak-to-valley, peak/trough ratio, half-width,
    repolarization / recovery slopes) on the extremum channel and the
    multi-channel metrics (exp_decay, spread) on the sparse template,
    and takes the somatic flag and its shape features from the unit's
    cluster waveform. With a clean biphasic template on channel 0 every
    key is produced and ``somatic`` is a bool.
    """

    extractor = _new_extractor()
    _write_cluster_waveforms(extractor, tmp_path, np.stack([_biphasic(a) for a in (1.0, 0.7)], axis=1)[None, :, :], 1)
    n_channels = 4
    amps = np.array([1.0, 0.7, 0.4, 0.2])
    template = np.stack([_biphasic(a) for a in amps], axis=1)   # (60, 4)
    extractor.dense_templates = template[None, :, :]            # (1, 60, 4)
    channel_locations = np.column_stack([np.zeros(n_channels), np.arange(n_channels) * 30.0])
    extractor.analyzer = _StubAnalyzer(
        unit_ids=np.array([0]),
        sampling_frequency=30000.0,
        channel_locations=channel_locations,
        sparsity=_StubSparsity(mask=np.ones((1, n_channels), dtype=bool)),
    )

    extractor._compute_template_metrics()
    metrics = extractor.template_metrics[0]
    expected = {
        'peak_to_valley', 'peak_trough_ratio', 'half_width',
        'repolarization_slope', 'recovery_slope', 'somatic',
        'exp_decay', 'spread',
        'main_trough_size', 'main_peak_before_size', 'main_peak_after_size',
        'main_peak_before_width', 'main_trough_width', 'peak1_to_peak2_ratio',
        'trough_to_peak2_ratio', 'main_peak_to_trough_ratio',
    }
    assert set(metrics) == expected
    assert isinstance(metrics['somatic'], bool)


def test_classify_somatic_reads_the_cluster_waveform_not_the_recording_template(tmp_path):
    """
    Description
    -----------
    The somatic flag comes from the unit's cluster waveform. A recording
    template whose baseline sits far above zero (which would read as
    non-somatic) does not change the flag of a unit whose cluster
    waveform is a clean trough-dominated spike, and the shape features
    equal those of the cluster waveform.
    """

    extractor = _new_extractor()
    cluster_waveforms = np.zeros((3, 60, 2))
    cluster_waveforms[2, :, 1] = _biphasic(1.0)
    cluster_waveforms[2, :, 0] = _biphasic(0.5)
    cluster_waveforms[0, :, 0] = _biphasic(1.0)
    cluster_waveforms[1, :, 0] = _biphasic(1.0)
    _write_cluster_waveforms(extractor, tmp_path, cluster_waveforms, 3)

    classification = extractor._classify_somatic_from_cluster_waveforms(unit_ids=np.array([2]), sampling_frequency=30000.0)
    assert classification[2]['somatic'] is True
    assert classification[2]['main_trough_size'] == pytest.approx(np.abs(_biphasic(1.0)).max())

    channel_locations = np.column_stack([np.zeros(2), np.arange(2) * 30.0])
    shifted_template = np.stack([_biphasic(1.0) + 2.0, _biphasic(0.5) + 2.0], axis=1)
    extractor.dense_templates = np.zeros((1, 60, 2))
    extractor.dense_templates[0] = shifted_template
    extractor.analyzer = _StubAnalyzer(
        unit_ids=np.array([2]),
        sampling_frequency=30000.0,
        channel_locations=channel_locations,
        sparsity=_StubSparsity(mask=np.ones((1, 2), dtype=bool)),
    )
    extractor._compute_template_metrics()
    assert extractor.template_metrics[2]['somatic'] is True
    assert extractor.template_metrics[2]['main_trough_size'] == classification[2]['main_trough_size']


def test_classify_somatic_rejects_a_stale_or_missing_export(tmp_path):
    """
    Description
    -----------
    The cluster waveforms must describe the current sorting. A missing
    ``clusters.waveforms.npy`` raises ``FileNotFoundError``; a cluster
    count that differs from the sorting's, or a unit whose waveform is
    all zeros, raises ``ValueError``.
    """

    extractor = _new_extractor()
    extractor.cluster_waveforms_file = tmp_path / "clusters.waveforms.npy"
    with pytest.raises(FileNotFoundError, match="alignment export"):
        extractor._classify_somatic_from_cluster_waveforms(unit_ids=np.array([0]), sampling_frequency=30000.0)

    cluster_waveforms = np.zeros((2, 60, 2))
    cluster_waveforms[0, :, 0] = _biphasic(1.0)
    _write_cluster_waveforms(extractor, tmp_path, cluster_waveforms, 3)
    with pytest.raises(ValueError, match="predates the current curation"):
        extractor._classify_somatic_from_cluster_waveforms(unit_ids=np.array([0]), sampling_frequency=30000.0)

    np.save(extractor.ks_path / "spike_clusters.npy", np.arange(2))
    with pytest.raises(ValueError, match="no usable waveform"):
        extractor._classify_somatic_from_cluster_waveforms(unit_ids=np.array([1]), sampling_frequency=30000.0)


def test_compute_amplitude_metrics_returns_per_unit_frame():
    """
    Description
    -----------
    :meth:`_compute_amplitude_metrics` reads each unit's windowed
    waveforms, takes the per-spike amplitude at the extremum channel, and
    returns a frame of ``amplitude_cutoff`` / ``amplitude_cv_*`` /
    ``amplitude_median`` / ``sd_ratio``. A unit with no random spikes
    yields an all-NaN row.
    """

    extractor = _new_extractor()
    n_sparse, n_samples, nbefore = 3, 60, 20
    n_spikes = 40
    # Unit 0's waveforms: a biphasic on sparse channel 1 (the extremum).
    waveforms = np.zeros((n_spikes, n_samples, n_sparse))
    rng = np.random.default_rng(0)
    for s in range(n_spikes):
        waveforms[s, :, 1] = _biphasic(1.0 + 0.05 * rng.standard_normal())
    random_spikes = np.zeros(n_spikes, dtype=[('unit_index', 'i8'), ('sample_index', 'i8')])
    random_spikes['unit_index'] = 0
    random_spikes['sample_index'] = np.linspace(0, 2_900_000, n_spikes).astype(np.int64)

    extractor.analyzer = _StubAnalyzer(
        unit_ids=np.array([0, 1]),
        sampling_frequency=30000.0,
        sparsity=_StubSparsity(
            unit_id_to_channel_indices={0: np.array([0, 1, 2]), 1: np.array([0, 1, 2])},
        ),
        extensions={
            'noise_levels': _StubExtension(data=np.array([1.0, 1.0, 1.0, 1.0])),
            'waveforms': _StubExtension(data=waveforms, nbefore=nbefore),
            'random_spikes': _StubExtension(random_spikes=random_spikes),
        },
    )
    extractor.recording = _StubRecording(n_samples=3_000_000)
    extractor.dense_templates = np.zeros((2, n_samples, 4))
    extractor.dense_templates[0, :, 1] = _biphasic(1.0)
    extractor.sorting = _StubSorting(spike_trains={0: np.arange(200)})

    frame = extractor._compute_amplitude_metrics()
    assert list(frame.columns) == [
        'amplitude_cutoff', 'amplitude_cv_median', 'amplitude_cv_range',
        'amplitude_median', 'sd_ratio',
    ]
    assert list(frame.index) == [0, 1]
    assert np.isfinite(frame.loc[0, 'amplitude_median'])
    assert frame.loc[1].isna().all()   # empty-waveforms unit


@pytest.mark.parametrize("channel_map", [None, [2, 3, 0, 1]])
@pytest.mark.parametrize("hemisphere", ["R", "L"])
def test_compute_unit_locations_locks_region_to_peak_shank(tmp_path, hemisphere, channel_map):
    """
    Description
    -----------
    :meth:`compute_unit_locations` joins IBL anatomy by physical position
    (ignoring non-``channel_`` keys such as ``origin``), restricts the
    candidate channels to the unit's template-peak shank, triangulates,
    and assigns the closest channel's brain region. A template peaking on
    shank 1 (recording channels 2/3) yields a closest channel on that
    shank and its region, for both the right- and left-hemisphere AP-fold
    signs. The template columns and the reported channel are recording
    channel numbers, so the result must not depend on the order of
    Kilosort's rows: with the second map Kilosort lists shank 1 first,
    and reading its geometry files without translating through
    ``channel_map.npy`` would place the unit on shank 0 in PAG.
    """

    extractor = _new_extractor()
    extractor.hemisphere = hemisphere
    extractor.shank_spacing_microns = 250
    extractor.shank_width_microns = 70

    ks = write_kilosort_geometry(
        tmp_path / "kilosort4",
        np.array([[0, 0], [0, 20], [250, 0], [250, 20]], dtype=np.int64),
        np.array([0, 0, 1, 1], dtype=np.int64),
        channel_map,
    )
    extractor.ks_path = ks

    cl = tmp_path / "channel_locations.json"
    cl.write_text(json.dumps({
        "channel_0": {"lateral": 0, "axial": 0, "x": 0.0, "y": 0.0, "z": 0.0, "brain_region": "PAG"},
        "channel_1": {"lateral": 0, "axial": 20, "x": 0.0, "y": 20.0, "z": 0.0, "brain_region": "PAG"},
        "channel_2": {"lateral": 250, "axial": 0, "x": 10.0, "y": 0.0, "z": 0.0, "brain_region": "VISp"},
        "channel_3": {"lateral": 250, "axial": 20, "x": 10.0, "y": 20.0, "z": 0.0, "brain_region": "VISp"},
        "origin": {"x": 0.0, "y": 0.0, "z": 0.0},
    }))
    extractor.channel_locations_file = cl

    template = np.zeros((60, 4))
    template[:, 2] = _biphasic(5.0)    # peak amplitude on channel 2 (shank 1)
    template[:, 3] = _biphasic(2.0)
    extractor.dense_templates = template[None, :, :]
    extractor.analyzer = _StubAnalyzer(
        unit_ids=np.array([0]),
        sparsity=_StubSparsity(unit_id_to_channel_indices={0: np.array([0, 1, 2, 3])}),
    )

    extractor.compute_unit_locations()
    loc = extractor.unit_locations[0]
    assert loc['location'].shape == (3,)
    assert int(loc['closest_channel']) in (2, 3)
    assert loc['brain_region'] == "VISp"


@pytest.mark.parametrize("channel_map", [None, [2, 0, 1]])
def test_check_kilosort_geometry_passes_when_kilosort_matches_the_recording(tmp_path, channel_map):
    """
    Description
    -----------
    :meth:`check_kilosort_geometry` compares, per recording channel, the
    electrode positions in Kilosort's output with the ones the SpikeGLX
    metadata of the recording reports. When the probe file handed to
    Kilosort described the recorded electrodes it must pass, whatever
    order Kilosort's rows are in.
    """
    extractor = _new_extractor()
    extractor.session_date, extractor.probe_id = '20250101', 'imec0'
    extractor.meta_path = tmp_path / "concatenated_run.ap.meta"
    extractor.meta_path.write_text(
        "imDatPrb_type=2013\n"
        "~snsGeomMap=(NP2013,4,250,70)(0:27:0:1)(0:59:0:1)(1:27:15:1)\n"
    )
    extractor.ks_path = write_kilosort_geometry(
        tmp_path / "kilosort4",
        np.array([[27.0, 0.0], [59.0, 0.0], [277.0, 15.0]]),
        np.array([1, 1, 2]),
        channel_map,
    )
    extractor.meta = {'imSampRate': '30000.25'}
    (extractor.ks_path / "params.py").write_text("n_channels_dat = 385\nsample_rate = 30000.25\n")
    extractor.check_kilosort_geometry()


def test_check_kilosort_geometry_stops_on_a_sampling_rate_that_is_not_the_recordings(tmp_path):
    """
    Description
    -----------
    The phy reader takes the sorting's sampling rate from ``params.py``.
    When that file carries the nominal 30000 Hz while the recording's
    metadata gives the calibrated headstage rate,
    :meth:`check_kilosort_geometry` must raise, naming the session, even
    though the electrode positions agree.
    """
    extractor = _new_extractor()
    extractor.session_date, extractor.probe_id = '20250101', 'imec0'
    extractor.meta_path = tmp_path / "concatenated_run.ap.meta"
    extractor.meta_path.write_text(
        "imDatPrb_type=2013\n"
        "~snsGeomMap=(NP2013,4,250,70)(0:27:0:1)(0:59:0:1)(1:27:15:1)\n"
    )
    extractor.ks_path = write_kilosort_geometry(
        tmp_path / "kilosort4",
        np.array([[27.0, 0.0], [59.0, 0.0], [277.0, 15.0]]),
        np.array([1, 1, 2]),
    )
    extractor.meta = {'imSampRate': '30000.25'}
    (extractor.ks_path / "params.py").write_text("n_channels_dat = 385\nsample_rate = 30000.0\n")
    with pytest.raises(ValueError, match=r"20250101 imec0: sample_rate in .*params\.py is 30000\.0 Hz"):
        extractor.check_kilosort_geometry()


def test_check_kilosort_geometry_stops_on_a_probe_file_of_another_recording(tmp_path):
    """
    Description
    -----------
    When Kilosort was run with a probe file made for a different
    electrode selection (here the same layout 720 um further up the
    shanks), its positions differ from the recorded electrodes and
    :meth:`check_kilosort_geometry` must raise, naming the session.
    """
    extractor = _new_extractor()
    extractor.session_date, extractor.probe_id = '20250101', 'imec0'
    extractor.meta_path = tmp_path / "concatenated_run.ap.meta"
    extractor.meta_path.write_text(
        "imDatPrb_type=2013\n"
        "~snsGeomMap=(NP2013,4,250,70)(0:27:0:1)(0:59:0:1)(1:27:15:1)\n"
    )
    extractor.ks_path = write_kilosort_geometry(
        tmp_path / "kilosort4",
        np.array([[27.0, 720.0], [59.0, 720.0], [277.0, 735.0]]),
        np.array([1, 1, 2]),
    )
    with pytest.raises(ValueError, match="20250101 imec0: the electrode positions in Kilosort's output differ"):
        extractor.check_kilosort_geometry()


def test_run_checks_kilosort_geometry_before_loading_the_recording(tmp_path, monkeypatch):
    """
    Description
    -----------
    :meth:`run` must compare Kilosort's geometry with the recording
    before it loads anything: a probe file of another recording has to
    stop the pipeline at the start, not after the metrics were computed.
    """
    extractor = _new_extractor()
    extractor.session_date, extractor.mouse_id, extractor.probe_id = '20250101', 'mouse', 'imec0'
    steps = []

    def failing_check():
        steps.append('check')
        error_message = 'geometry mismatch'
        raise ValueError(error_message)

    monkeypatch.setattr(extractor, 'check_kilosort_geometry', failing_check)
    monkeypatch.setattr(extractor, 'load', lambda: steps.append('load'))
    with pytest.raises(ValueError, match='geometry mismatch'):
        extractor.run(catalog_path=tmp_path / 'unit_catalog.csv', overwrite=True)
    assert steps == ['check']


@pytest.mark.parametrize("channel_map", [None, [2, 3, 0, 1]])
def test_check_unit_locations_against_kilosort_templates(tmp_path, channel_map, capsys):
    """
    Description
    -----------
    :meth:`check_unit_locations_against_kilosort_templates` compares
    each unit with the recording channel where Kilosort's template
    peaks (here recording channel 2, on the second shank). A unit
    assigned to recording channel 3 and located 20 um from the template
    peak electrode passes; the same unit located 500 um away stops the
    run on the median distance, and the same unit assigned to recording
    channel 0 (the other shank) stops it on the shank. All three hold
    whatever order Kilosort's rows are in.
    """
    extractor = _new_extractor()
    extractor.session_date, extractor.probe_id = '20250101', 'imec0'
    extractor.ks_path = write_kilosort_geometry(
        tmp_path / "kilosort4",
        np.array([[0, 0], [0, 20], [250, 0], [250, 20]], dtype=np.float64),
        np.array([1, 1, 2, 2], dtype=np.int64),
        channel_map,
    )
    kilosort_row_of_recording_channel = np.argsort(np.load(extractor.ks_path / "channel_map.npy"))
    templates = np.zeros((1, 5, 4), dtype=np.float32)
    templates[0, 2, kilosort_row_of_recording_channel[2]] = -10.0
    np.save(extractor.ks_path / "templates.npy", templates)
    np.save(extractor.ks_path / "spike_templates.npy", np.zeros(4, dtype=np.int64))
    np.save(extractor.ks_path / "spike_clusters.npy", np.full(4, 5, dtype=np.int64))
    extractor.channel_locations_file = tmp_path / "channel_locations.json"
    extractor.channel_locations_file.write_text(json.dumps({
        "channel_0": {"lateral": 0, "axial": 0, "x": 0.0, "y": 0.0, "z": 0.0, "brain_region": "PAG"},
        "channel_1": {"lateral": 0, "axial": 20, "x": 0.0, "y": 0.0, "z": 20.0, "brain_region": "PAG"},
        "channel_2": {"lateral": 250, "axial": 0, "x": 250.0, "y": 0.0, "z": 0.0, "brain_region": "MRN"},
        "channel_3": {"lateral": 250, "axial": 20, "x": 250.0, "y": 0.0, "z": 20.0, "brain_region": "MRN"},
        "origin": {"bregma": [0, 0, 0]},
    }))

    extractor.unit_locations = {5: {'location': np.array([250.0, 0.0, 20.0]), 'closest_channel': 3, 'brain_region': 'MRN'}}
    assert extractor.check_unit_locations_against_kilosort_templates() == (0, 20.0)
    assert "median distance" in capsys.readouterr().out

    extractor.unit_locations = {5: {'location': np.array([250.0, 0.0, 500.0]), 'closest_channel': 3, 'brain_region': 'MRN'}}
    with pytest.raises(ValueError, match=r"median distance .* is 500 um"):
        extractor.check_unit_locations_against_kilosort_templates()

    extractor.unit_locations = {5: {'location': np.array([0.0, 0.0, 0.0]), 'closest_channel': 0, 'brain_region': 'PAG'}}
    with pytest.raises(ValueError, match="different shank"):
        extractor.check_unit_locations_against_kilosort_templates()


def test_compute_cross_session_firing_rates(tmp_path):
    """
    Description
    -----------
    :meth:`_compute_cross_session_firing_rates` reads ``changepoints_info``,
    finds the sessions a unit's cluster-data ``.npy`` appears in, and
    returns the per-session recording list, probe / headstage serials and
    the median firing rate (spike count / session video time).
    """

    extractor = _new_extractor()
    extractor.probe_id = 'imec0'
    ephys = tmp_path / "EPHYS" / "20240101_imec0"
    ephys.mkdir(parents=True)
    extractor.ephys_path = ephys

    root = tmp_path / "raw" / "session_one"
    (root / "video").mkdir(parents=True)
    (root / "video" / "x_camera_frame_count_dict.json").write_text(
        json.dumps({"total_video_time_least": 100.0})
    )
    cluster_data = root / "ephys" / "imec0" / "cluster_data"
    cluster_data.mkdir(parents=True)
    np.save(cluster_data / "imec0_cl0000_ch005_good.npy", np.zeros((1, 250)))

    (ephys / "changepoints_info_x.json").write_text(json.dumps({
        "sess1": {
            "root_directory": str(root),
            "imec_probe_sn": "PSN123",
            "headstage_sn": "HS9",
        }
    }))

    result = extractor._compute_cross_session_firing_rates(
        {0: "imec0_cl0000_ch005_good.npy"}
    )
    assert result[0]['rec_sessions'] == ["session_one"]
    assert result[0]['probe_sn'] == "PSN123"
    assert result[0]['hs_sn'] == "HS9"
    assert result[0]['median_fr'] == 2.5   # 250 spikes / 100 s


def _full_quality_metrics_frame(unit_ids):
    """Build a quality-metrics DataFrame with every column
    :meth:`build_session_catalog` reads, indexed by ``unit_ids``."""
    columns = [
        'amplitude_cutoff', 'amplitude_cv_median', 'amplitude_cv_range',
        'amplitude_median', 'firing_range', 'firing_rate', 'isi_violations_ratio',
        'isi_violations_count', 'num_spikes', 'presence_ratio', 'rp_contamination',
        'sd_ratio', 'snr', 'sync_spike_2', 'sync_spike_4', 'sync_spike_8',
        'd_prime', 'isolation_distance', 'l_ratio', 'silhouette',
        'nn_hit_rate', 'nn_miss_rate',
    ]
    data = {c: [float(i) for i in range(len(unit_ids))] for c in columns}
    return pd.DataFrame(data, index=list(unit_ids))


def _template_metrics_for(unit_ids):
    """Build a per-unit template-metrics dict with the keys
    :meth:`build_session_catalog` reads."""
    keys = ('peak_to_valley', 'peak_trough_ratio', 'half_width',
            'repolarization_slope', 'recovery_slope', 'exp_decay', 'spread',
            'main_trough_size', 'main_peak_before_size', 'main_peak_after_size',
            'main_peak_before_width', 'main_trough_width', 'peak1_to_peak2_ratio',
            'trough_to_peak2_ratio', 'main_peak_to_trough_ratio')
    return {u: {**dict.fromkeys(keys, 0.1), 'somatic': True} for u in unit_ids}


def test_build_session_catalog_assembles_rows_and_merges_idempotently(tmp_path):
    """
    Description
    -----------
    :meth:`build_session_catalog` assembles one row per unit (with the
    55-column schema), writes the global catalog, and on a second call
    replaces this session's rows rather than duplicating them. Units that
    appear in no recording session are skipped.
    """

    extractor = _new_extractor()
    extractor.session_date = '20240101'
    extractor.mouse_id = 'M1'
    extractor.probe_id = 'imec0'
    extractor.kilosort_version = '4'
    extractor.phy_curated = True

    ks = tmp_path / "kilosort4"
    ks.mkdir()
    pd.DataFrame({'cluster_id': [0, 1], 'group': ['good', 'mua']}).to_csv(
        ks / 'cluster_info.tsv', sep='\t', index=False
    )
    extractor.ks_path = ks

    unit_ids = np.array([0, 1])
    extractor.analyzer = _StubAnalyzer(
        unit_ids=unit_ids,
        extensions={'noise_levels': _StubExtension(data=np.full(10, 0.5))},
    )
    extractor.sorting = _StubSorting(ch=np.array([5, 6]))
    extractor.template_metrics = _template_metrics_for(unit_ids)
    extractor.unit_locations = {
        u: {'location': np.array([1.0, 2.0, 3.0]), 'closest_channel': 5, 'brain_region': 'PAG'}
        for u in unit_ids
    }
    extractor.quality_metrics = _full_quality_metrics_frame(unit_ids)

    # Unit 0 appears in a session; unit 1 appears in none (gets skipped).
    extractor._compute_cross_session_firing_rates = lambda _unit_file_names: {
        0: {'rec_sessions': ['s1'], 'probe_sn': 'P', 'hs_sn': 'H', 'median_fr': 1.5},
        1: {'rec_sessions': [], 'probe_sn': 'P', 'hs_sn': 'H', 'median_fr': np.nan},
    }

    catalog_path = tmp_path / 'unit_catalog.csv'
    session_catalog = extractor.build_session_catalog(catalog_path=catalog_path, write=True)
    assert list(session_catalog.columns) == CATALOG_COLUMNS
    assert session_catalog.shape[0] == 1                      # unit 1 skipped
    assert session_catalog.loc[0, 'unit_id'] == 'imec0_cl0000_ch005_good'
    assert extractor.catalog_path == catalog_path

    # Idempotent re-merge: the same session's rows are replaced, not duplicated.
    extractor.build_session_catalog(catalog_path=catalog_path, write=True)
    on_disk = pd.read_csv(catalog_path)
    assert (on_disk['unit_id'] == 'imec0_cl0000_ch005_good').sum() == 1


def test_load_and_compute_passes_run_on_real_spikeinterface(tmp_path, monkeypatch):
    """
    Description
    -----------
    The load, core and recording-dependent passes run through the real
    SpikeInterface functions on a small synthetic recording (16 channels, 5
    units, 20 s), with only the two file readers replaced. The other tests in
    this module use duck-typed stand-ins, which keep passing when a
    SpikeInterface release renames an argument or redefines a metric; this one
    fails instead.

    It checks that the SpikeGLX reader is called with exactly the arguments it
    accepts, that the analyzer's recording is the high-pass filtered one, that
    each unit's main channel is the sorting's ``ch`` property even where the
    averaged waveform is largest on another channel, and that both passes
    return every stock quality-metric column the catalog takes, with a finite
    positive ``snr`` for every unit.
    """

    _make_meta(tmp_path / "EPHYS" / "20240101_imec0")
    recording, sorting = si.generate_ground_truth_recording(
        durations=[20.0], sampling_frequency=30000.0, num_channels=16, num_units=5, seed=0,
    )
    scout_analyzer = si.create_sorting_analyzer(sorting=sorting, recording=recording, sparse=False, format="memory")
    scout_analyzer.compute(["random_spikes", "templates"], progress_bar=False)
    largest_waveform_channels = np.abs(scout_analyzer.get_extension("templates").get_data()).max(axis=1).argmax(axis=1)
    # the curated peak channel of the first unit sits one channel away from the
    # channel its averaged waveform is largest on, as can happen after curation
    peak_channels = largest_waveform_channels.copy()
    peak_channels[0] = peak_channels[0] + 1 if peak_channels[0] < 15 else peak_channels[0] - 1
    sorting.set_property("ch", peak_channels)

    reader_kwargs = {}

    def _fake_read_spikeglx(**kwargs):
        """Stand in for the SpikeGLX reader: record the arguments and return the synthetic recording."""
        reader_kwargs.update(kwargs)
        return recording

    monkeypatch.setattr(si, "read_spikeglx", _fake_read_spikeglx)
    monkeypatch.setattr(si, "read_phy", lambda **_kwargs: sorting)

    extractor = SpikeQualityMetricsExtractor(
        os_cup_loc=tmp_path, mouse_id="M1", session_date="20240101",
        probe_id="imec0", hemisphere="R",
        job_kwargs={"n_jobs": 1, "chunk_duration": "1s", "progress_bar": False},
        # the shipped bins (60 s, 5 s) are longer than this recording allows
        quality_metric_params={"presence_ratio": {"bin_duration_s": 5}, "firing_range": {"bin_size_s": 1}},
    )
    extractor.load()

    assert set(reader_kwargs) == {"folder_path", "stream_id", "use_names_as_ids"}
    assert type(extractor.recording).__name__ == "HighpassFilterRecording"
    assert extractor.recording.get_dtype() == np.dtype("float32")
    main_channels = np.asarray(extractor.analyzer.get_main_channels(outputs="index", with_dict=False))
    np.testing.assert_array_equal(main_channels, peak_channels)
    assert main_channels[0] != largest_waveform_channels[0]

    extractor.compute_metrics()
    assert {"num_spikes", "firing_rate", "firing_range", "presence_ratio", "isi_violations_ratio",
            "rp_contamination", "sync_spike_2"} <= set(extractor.spike_train_metrics.columns)

    # the template metrics read the alignment export's cluster waveforms from
    # disk, which this synthetic session does not have
    monkeypatch.setattr(extractor, "_compute_template_metrics", lambda: None)
    extractor.compute_recording_dependent_metrics()

    assert {"snr", "d_prime", "isolation_distance", "l_ratio", "nn_hit_rate", "nn_miss_rate", "silhouette",
            "amplitude_cutoff", "amplitude_cv_median", "amplitude_cv_range", "amplitude_median",
            "sd_ratio"} <= set(extractor.quality_metrics.columns)
    snr = extractor.quality_metrics["snr"].to_numpy(dtype=float)
    assert snr.shape == (5,)
    assert np.all(np.isfinite(snr))
    assert np.all(snr > 0)
