"""
@author: bartulem
Session-wide pytest configuration and shared synthetic-data writers for the suite.

It forces a headless Qt platform under WSL, snapshots the SHA-256 of every file under
``src/usv_playpen`` at session start (read back by ``tests/test_src_integrity.py``, which is
reordered to run last), and provides the broadband-memmap writer, the synthetic QLVM category
bundle writer and the ``qlvm_category_bundle`` fixture that redirects the bundle loader to it.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

from usv_playpen import os_utils

# If running under WSL
# Ensure Qt uses a headless platform during tests (no X server required).
# This must be set before the first QApplication is created.
if sys.platform.startswith("linux") and "microsoft" in os.uname().release.lower():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


# Source-tree integrity baseline
#
# We snapshot SHA-256 hashes of every file under ``src/usv_playpen`` at the
# very start of the pytest session, and ``tests/test_src_integrity.py``
# (forced to run last by ``pytest_collection_modifyitems`` below) compares
# the post-run state against this baseline. Any test that mutates a tracked
# package file as a side effect -- the way
# ``test_conduct_recording_cli_invokes_controller_and_dumps_metadata``
# silently zeroed ``_config/_metadata.yaml`` on every run between
# commits a87717a and 75b0ab2 and shipped the empty YAML in v0.10.1 /
# v0.10.2 -- will now fail loudly with a per-file diff instead of leaving
# a trail of corrupted artifacts in working trees and releases.

SRC_TREE_ROOT = Path(__file__).resolve().parent.parent / "src" / "usv_playpen"

# Generated / cache artifacts that legitimately fluctuate during a test
# run; never include them in the integrity hash.
_INTEGRITY_EXCLUDE_DIRS = {"__pycache__", ".pytest_cache", ".mypy_cache", "__marimo__"}
_INTEGRITY_EXCLUDE_FILES = {"_version.py", ".DS_Store"}
_INTEGRITY_EXCLUDE_SUFFIXES = {".pyc", ".pyo"}


def _hash_src_tree() -> dict[str, str]:
    """
    Description
    -----------
    Walks ``SRC_TREE_ROOT`` and returns a mapping of relative path -> SHA-256
    hex digest of file contents for every tracked package file, skipping
    runtime / build artifacts (see ``_INTEGRITY_EXCLUDE_*``).

    Parameters
    ----------

    Returns
    -------
    digests (dict[str, str])
        Keys are paths relative to ``SRC_TREE_ROOT`` (POSIX separators);
        values are 64-character lowercase SHA-256 hex digests.
    """

    digests: dict[str, str] = {}
    for path in SRC_TREE_ROOT.rglob("*"):
        if not path.is_file():
            continue
        if any(part in _INTEGRITY_EXCLUDE_DIRS for part in path.parts):
            continue
        if path.name in _INTEGRITY_EXCLUDE_FILES:
            continue
        if path.suffix in _INTEGRITY_EXCLUDE_SUFFIXES:
            continue
        rel = path.relative_to(SRC_TREE_ROOT).as_posix()
        digests[rel] = hashlib.sha256(path.read_bytes()).hexdigest()
    return digests


def pytest_sessionstart(session):
    """
    Description
    -----------
    Pytest session hook -- captures the SHA-256 baseline of every file
    under ``src/usv_playpen`` before any test runs and stashes it on
    ``session.config`` for the integrity test to read at session end.

    Parameters
    ----------
    session (pytest.Session)
        Pytest session object.

    Returns
    -------
    None
    """

    session.config._src_tree_baseline = _hash_src_tree()


def pytest_collection_modifyitems(items):
    """
    Description
    -----------
    Ensure ``tests/test_src_integrity.py`` always runs LAST so the file
    integrity comparison observes the cumulative effect of every other
    test (including ones that legitimately write into the package -- e.g.
    GUI startup re-saving ``_metadata.yaml`` after
    ``sync_equipment_dynamic_fields`` -- AND ones that mutate it as an
    unintended side effect, which is what we want to surface).

    Parameters
    ----------
    items (list[pytest.Item])
        Collected test items; reordered in place.

    Returns
    -------
    None
    """

    integrity_items = []
    other_items = []
    for item in items:
        if "test_src_integrity" in item.nodeid:
            integrity_items.append(item)
        else:
            other_items.append(item)
    items[:] = other_items + integrity_items


def write_kilosort_geometry(ks_dir: Path, positions_by_recording_channel: np.ndarray,
                            shanks_by_recording_channel: np.ndarray,
                            channel_map: list[int] | None = None) -> Path:
    """
    Description
    -----------
    Write the three Kilosort geometry files (``channel_map.npy``,
    ``channel_positions.npy``, ``channel_shanks.npy``) for a probe whose
    electrodes are described in recording channel order.

    Kilosort stores its geometry by Kilosort row: row ``i`` of the two
    geometry files describes recording channel ``channel_map[i]``. A test
    states the geometry once, by recording channel, and picks the channel
    map; with a map other than the identity the two numberings differ, as
    they do for a probe file that lists the electrodes grouped by shank,
    which is the case every consumer of these files must handle.

    Parameters
    ----------
    ks_dir (Path)
        Directory to write into; created when missing.
    positions_by_recording_channel (np.ndarray)
        ``(n_channels, 2)`` array of ``(lateral, axial)`` positions,
        indexed by recording channel number.
    shanks_by_recording_channel (np.ndarray)
        ``(n_channels,)`` array of shank labels, indexed by recording
        channel number.
    channel_map (list[int] | None)
        Recording channel number of each Kilosort row; ``None`` writes
        the identity (Kilosort rows in recording order).

    Returns
    -------
    ks_dir (Path)
        The directory written.
    """
    positions_by_recording_channel = np.asarray(positions_by_recording_channel)
    shanks_by_recording_channel = np.asarray(shanks_by_recording_channel)
    if channel_map is None:
        channel_map = list(range(positions_by_recording_channel.shape[0]))
    channel_map = np.asarray(channel_map, dtype=np.int64)
    ks_dir.mkdir(parents=True, exist_ok=True)
    np.save(ks_dir / "channel_map.npy", channel_map)
    np.save(ks_dir / "channel_positions.npy", positions_by_recording_channel[channel_map])
    np.save(ks_dir / "channel_shanks.npy", shanks_by_recording_channel[channel_map])
    return ks_dir


def write_recording_metadata_and_matching_kilosort_geometry(ephys_dir: Path, ks_dir: Path) -> None:
    """
    Description
    -----------
    Write, for a synthetic probe folder, the SpikeGLX metadata of a
    concatenated recording of three electrodes and the Kilosort geometry
    files that describe the same three electrodes, with a ``params.py``
    carrying the recording's sampling rate (30000.25 Hz).

    The spike export compares Kilosort's electrode positions and sampling
    rate with the recording's before it reads any spike, so every
    synthetic layout it runs on needs both. The three electrodes sit at
    (27, 0) and (59, 0) um on the first shank and (277, 15) um on the
    second (shank pitch 250 um), in recording channel order.

    Parameters
    ----------
    ephys_dir (Path)
        The probe's EPHYS folder; ``concatenated_run.ap.meta`` is written
        into it.
    ks_dir (Path)
        The Kilosort output folder inside it; created when missing.

    Returns
    -------
    None
    """
    ephys_dir.mkdir(parents=True, exist_ok=True)
    (ephys_dir / "concatenated_run.ap.meta").write_text(
        "imDatPrb_type=2013\n"
        "imSampRate=30000.25\n"
        "~snsGeomMap=(NP2013,4,250,70)(0:27:0:1)(0:59:0:1)(1:27:15:1)\n"
    )
    write_kilosort_geometry(
        ks_dir,
        np.array([[27.0, 0.0], [59.0, 0.0], [277.0, 15.0]]),
        np.array([1, 1, 2]),
    )
    (ks_dir / "params.py").write_text("n_channels_dat = 385\nsample_rate = 30000.25\n")


def write_broadband_audio(root: Path, channels: list[tuple[str, np.ndarray]], sampling_rate: int = 250000,
                          low_band_variance: list[float] | None = None) -> Path:
    """
    Description
    -----------
    Writes a synthetic session's broadband memmap the way ``broadband-filter-audio`` lays it out:
    ``<root>/audio/broadband_filtered/<id>_concatenated_audio_broadband_filtered_<sr>_<n>_<ch>_int16.mmap``
    (int16, samples x channels, columns in the order given, which must be the sorted source wav names)
    plus the filter's record ``line_noise.json`` (complete, naming the memmap and the source wav of
    every column, and holding every column's low-band variance -- zeros unless ``low_band_variance``
    is given, so the channel weights are the broadband variances), which the audio classifiers read
    through ``detect_usv_noise.squeak_audio_channels``.

    Parameters
    ----------
    root (Path)
        Session root directory.
    channels (list[tuple[str, np.ndarray]])
        ``(source wav name, int16 samples)`` per channel, in sorted name order, all the same length.
    sampling_rate (int)
        Sampling rate in Hz.
    low_band_variance (list[float] | None)
        Per-column low-band variance written to the record; zeros when None.

    Returns
    -------
    mmap_path (Path)
        The written memmap.
    """

    names = [name for name, _ in channels]
    assert names == sorted(names), "broadband columns follow the sorted source wav names"
    data = np.stack([np.asarray(samples, dtype=np.int16) for _, samples in channels], axis=1)
    folder = root / "audio" / "broadband_filtered"
    folder.mkdir(parents=True, exist_ok=True)
    mmap_path = folder / (f"{names[0].split('_')[1]}_concatenated_audio_broadband_filtered_"
                          f"{sampling_rate}_{data.shape[0]}_{data.shape[1]}_int16.mmap")
    data.tofile(mmap_path)
    record = {
        "complete": True,
        "output": {"file": mmap_path.name, "folder": "audio/broadband_filtered", "dtype": "int16",
                   "sampling_rate": sampling_rate, "n_samples": int(data.shape[0]), "n_channels": int(data.shape[1]),
                   "column_order": "sorted source wav names"},
        "sources": [{"column": column, "file": name, "bytes": 0} for column, name in enumerate(names)],
        "low_band_variance": {"method": "synthetic", "windows": 0, "window_s": 0.0, "seed": 0, "unit": "(int16 / 32768)^2",
                              "per_column": [float(v) for v in (low_band_variance if low_band_variance is not None else [0.0] * len(names))]},
    }
    (folder / "line_noise.json").write_text(json.dumps(record))
    return mmap_path


def write_qlvm_category_bundle(directory: Path, resolution: int = 20) -> Path:
    """
    Description
    -----------
    Writes a small synthetic QLVM category bundle in the build-qlvm-categories
    layout (``category_grids.npz``, ``category_nomenclature.json``,
    ``build_config.json``): four quadrant categories R-1..R-4 on a periodic
    ``resolution`` x ``resolution`` grid indexed ``[y, x]`` (R-1 bottom-left,
    R-2 bottom-right, R-3 top-left, R-4 top-right), full agreement, a density that
    grows along x, and label positions at the quadrant centers.

    Parameters
    ----------
    directory (Path)
        Directory to write into (created if missing).
    resolution (int)
        Pixels per side; even.

    Returns
    -------
    directory (Path)
        The bundle directory.
    """

    directory.mkdir(parents=True, exist_ok=True)
    half = resolution // 2
    label_grid = np.ones((resolution, resolution), dtype=np.int16)
    label_grid[:half, half:] = 2
    label_grid[half:, :half] = 3
    label_grid[half:, half:] = 4
    density = np.tile(np.linspace(0.5, 2.0, resolution), (resolution, 1))
    np.savez_compressed(
        directory / "category_grids.npz",
        label_grid=label_grid,
        agreement=np.ones((resolution, resolution)),
        reference_grid=label_grid.copy(),
        content_change=np.zeros((resolution, resolution)),
        basins=label_grid.astype(np.int32),
        density=density,
    )
    centers = {1: (0.25, 0.25), 2: (0.75, 0.25), 3: (0.25, 0.75), 4: (0.75, 0.75)}
    descriptions = ["simple", "biphones", "intermediate", "complex"]
    nomenclature = {
        "grid_resolution": resolution,
        "n_categories": 4,
        "uncertain_agreement": 0.6,
        "n_votes": 10,
        "n_vocalizations": 400,
        "categories": [
            {"grid_label": label, "name": f"R-{label}", "description": descriptions[label - 1], "n_vocalizations": 100,
             "share": 0.25, "uncertain_share": 0.0, "label_x": centers[label][0], "label_y": centers[label][1]}
            for label in range(1, 5)
        ],
    }
    (directory / "category_nomenclature.json").write_text(json.dumps(nomenclature))
    build_config = {
        "build_qlvm_categories": {"grid_resolution": resolution, "n_categories": 4},
        "positions_file": "/synthetic/positions.csv",
        "positions_file_sha256": "0123456789abcdef" * 4,
        "properties_file": "/synthetic/properties.npz",
        "n_vocalizations": 400,
        "n_sessions": 4,
        "n_basins": 4,
        "n_votes": 10,
        "built": "2026-10-03T12:00:00",
    }
    (directory / "build_config.json").write_text(json.dumps(build_config))
    return directory


@pytest.fixture
def qlvm_category_bundle(tmp_path, monkeypatch):
    """
    Description
    -----------
    A synthetic QLVM category bundle (:func:`write_qlvm_category_bundle`) that
    ``os_utils.load_qlvm_category_bundle`` -- the one loader every category-grid
    consumer goes through -- reads for the duration of the test, instead of the
    production bundle ``os_utils.QLVM_CATEGORY_BUNDLE_DIRECTORY``.

    Parameters
    ----------
    tmp_path (Path)
        Pytest's per-test directory.
    monkeypatch (pytest.MonkeyPatch)
        Pytest's monkeypatch fixture.

    Returns
    -------
    directory (Path)
        The bundle directory.
    """

    directory = write_qlvm_category_bundle(tmp_path / "category_bundle")
    monkeypatch.setattr(os_utils, "QLVM_CATEGORY_BUNDLE_DIRECTORY", str(directory))
    return directory
