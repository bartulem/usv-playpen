"""
@author: bartulem
Mock-based tests for das_inference and assign_vocalizations.

Both modules orchestrate external CLI tools (DAS as a module of the running
interpreter, vocalocator via conda) and rely on file-system state. These tests substitute every subprocess
call and provide synthetic disk fixtures so the orchestration logic itself can
be exercised without any external software installed.

Coverage: FindMouseVocalizations construction, DAS command-line inference (one
subprocess per wav), summarize_das_findings (no annotations, unknown or excluded
channels, merge across channels, quality gates, the summary CSV and histogram,
the atomic write, the long-interval refusal), the cross-channel merge, the
consensus re-merge, the seam-ladder repair, prepare_for_vocalocator (animal-id
encoding, track names, the audio band, an existing dataset), the Vocalocator
wrapper (kwargs, subprocess invocation and timeout, calibration lookup, emitter
assignment), the confidence-set angle binning and the shipped
assign_vocalizations settings block.
"""

from __future__ import annotations

import importlib.resources
import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock

import h5py
import matplotlib as mpl
import numpy as np
import polars as pls
import pytest
import soundfile as sf
import yaml

# Headless matplotlib for the das_inference plotting code path.
mpl.use("Agg")

import usv_playpen
from usv_playpen.processing.assign_vocalizations import (
    Vocalocator,
    vocalocator_subprocess_timeout_s,
)
from usv_playpen.processing.assign_vocalizations_utils import are_points_in_conf_set
from usv_playpen.processing.das_inference import (
    _DAS_ANNOTATION_FILE_RE,
    FindMouseVocalizations,
    _greedy_merge_segments,
    _ladder_gap_leading_stops,
    _remerge_from_consensus,
    _repaired_facing_edges,
    _write_usv_summary_csv,
)


@pytest.mark.parametrize(("name", "expected"), [
    # real DAS annotation names: the chNN token sits before the pipeline suffix
    ("m_260421185826_ch01_cropped_to_video_hpss_filtered_annotations.csv", ("m", "ch01")),
    ("s_230207213541_ch12_cropped_to_video_hpss_filtered_annotations.csv", ("s", "ch12")),
    # short form (chNN immediately before annotations) must still match
    ("m_230207213541_ch01_annotations.csv", ("m", "ch01")),
    # invalid: wrong device prefix, or no channel token
    ("x_foo_ch01_annotations.csv", None),
    ("m_foo_annotations.csv", None),
])
def test_das_annotation_regex_matches_real_filenames(name, expected):
    """The DAS annotation filename regex pulls the device prefix and the chNN token
    out of real annotation names (pipeline suffix or short form) and rejects a
    wrong prefix or a missing channel token, since the channel it reads decides
    which audio channel each annotation is attributed to."""
    m = _DAS_ANNOTATION_FILE_RE.match(name)
    assert (m.groups() if m else None) == expected


# Shared parameter fixture

@pytest.fixture
def processing_settings():
    """Loads processing_settings.json from the package — same fixture pattern
    as test_process.py uses, but local-scoped so test_inference doesn't depend
    on test_process being collected first."""
    package_dir = Path(usv_playpen.__file__).parent
    with (package_dir / '_parameter_settings' / 'processing_settings.json').open('r') as f:
        return json.load(f)

# FindMouseVocalizations

def test_find_mouse_vocalizations_init_loads_defaults_when_no_input_dict(tmp_path):
    """input_parameter_dict=None now reliably loads the package defaults from
    processing_settings.json. The old branch that tried to read a nonexistent
    'usv_inference.root_directory' key (raising KeyError) was removed."""
    fmv = FindMouseVocalizations(root_directory=str(tmp_path))
    # Defaults loaded — the FindMouseVocalizations sub-block must be present.
    assert "das_command_line_inference" in fmv.input_parameter_dict
    assert fmv.root_directory == str(tmp_path)


def test_find_mouse_vocalizations_init_root_directory_can_be_none():
    """Construction is permitted without a root_directory; downstream methods
    will raise when they try to use it. This mirrors the documented optional
    nature of the kwarg without crashing in the constructor itself."""
    fmv = FindMouseVocalizations()
    assert fmv.root_directory is None
    assert "das_command_line_inference" in fmv.input_parameter_dict


def test_find_mouse_vocalizations_init_with_full_kwargs(processing_settings, tmp_path):
    """Both root_directory and input_parameter_dict provided → no JSON load."""
    fmv = FindMouseVocalizations(
        root_directory=str(tmp_path),
        input_parameter_dict=processing_settings,
        message_output=lambda *_a, **_kw: None,
    )
    assert fmv.root_directory == str(tmp_path)
    assert fmv.input_parameter_dict is processing_settings["usv_inference"]["FindMouseVocalizations"]


def test_das_command_line_inference_invokes_subprocess_per_wav(processing_settings,
                                                                tmp_path, mocker):
    """For every .wav under audio/hpss_filtered/, we should fire one
    subprocess.Popen call to `<this interpreter> -m das.cli predict ...` that
    names that single file, the legacy model checkpoint, and
    audio/das_annotations/ as the output directory, with the settings'
    durations (seconds) converted to milliseconds."""
    hpss_dir = tmp_path / "audio" / "hpss_filtered"
    hpss_dir.mkdir(parents=True)
    (hpss_dir / "ch1.wav").write_bytes(b"\x00")
    (hpss_dir / "ch2.wav").write_bytes(b"\x00")

    popen_mock = mocker.patch("usv_playpen.processing.das_inference.subprocess.Popen",
                              return_value=MagicMock(returncode=0))
    mocker.patch("usv_playpen.processing.das_inference.wait_for_subprocesses",
                 return_value=[0])
    mocker.patch("usv_playpen.processing.das_inference.smart_wait")

    fmv = FindMouseVocalizations(
        root_directory=str(tmp_path),
        input_parameter_dict=processing_settings,
        message_output=lambda *_a, **_kw: None,
    )
    fmv.das_command_line_inference()

    das_params = processing_settings["usv_inference"]["FindMouseVocalizations"]["das_command_line_inference"]
    das_dir = tmp_path / "audio" / "das_annotations"

    # One Popen per .wav, each naming exactly one input file
    assert popen_mock.call_count == 2
    data_dirs = []
    for call in popen_mock.call_args_list:
        argv = call.kwargs["args"]
        assert argv[:4] == [sys.executable, "-m", "das.cli", "predict"]
        assert "conda" not in argv
        data_dirs.append(argv[argv.index("--data-dir") + 1])
        assert argv[argv.index("--output-dir") + 1] == str(das_dir)
        assert argv[argv.index("--checkpoint") + 1].endswith(f"{das_params['model_name_base']}_model.h5")
        assert argv[argv.index("--segment-threshold-low") + 1] == str(das_params["segment_confidence_threshold"])
        assert argv[argv.index("--segment-threshold-high") + 1] == str(das_params["segment_confidence_threshold"])
        assert float(argv[argv.index("--min-syllable-ms") + 1]) == pytest.approx(das_params["segment_minlen"] * 1000.0)
        assert float(argv[argv.index("--fill-gap-ms") + 1]) == pytest.approx(das_params["segment_fillgap"] * 1000.0)
        assert argv[argv.index("--batch-size") + 1] == str(das_params["das_batch_size"])
    assert data_dirs == [str(hpss_dir / "ch1.wav"), str(hpss_dir / "ch2.wav")]

    # The output directory exists for DAS to write into
    assert das_dir.is_dir()


def test_das_command_line_inference_creates_save_dir_even_if_no_annotations(
    processing_settings, tmp_path, mocker
):
    """Even with zero outputs, the das_annotations dir should be created."""
    hpss_dir = tmp_path / "audio" / "hpss_filtered"
    hpss_dir.mkdir(parents=True)
    (hpss_dir / "ch1.wav").write_bytes(b"\x00")

    mocker.patch("usv_playpen.processing.das_inference.subprocess.Popen",
                 return_value=MagicMock(returncode=0))
    mocker.patch("usv_playpen.processing.das_inference.wait_for_subprocesses",
                 return_value=[0])
    mocker.patch("usv_playpen.processing.das_inference.smart_wait")

    fmv = FindMouseVocalizations(
        root_directory=str(tmp_path),
        input_parameter_dict=processing_settings,
        message_output=lambda *_a, **_kw: None,
    )
    fmv.das_command_line_inference()

    assert (tmp_path / "audio" / "das_annotations").is_dir()


def test_summarize_das_findings_handles_no_annotations(processing_settings,
                                                        tmp_path, mocker):
    """When the das_annotations directory is missing entirely, the method stops at
    its up-front `is_dir()` guard with a FileNotFoundError naming the missing
    annotations, before the audio-loading phase, and writes no summary (the
    preprocessing run records it as a failed session)."""
    msgs: list[str] = []
    mocker.patch("usv_playpen.processing.das_inference.smart_wait")

    fmv = FindMouseVocalizations(
        root_directory=str(tmp_path),
        input_parameter_dict=processing_settings,
        message_output=msgs.append,
    )
    # No audio/das_annotations dir exists → the guard raises before any glob
    # of the audio tree.
    with pytest.raises(FileNotFoundError, match="No DAS annotations"):
        fmv.summarize_das_findings()
    assert not list(tmp_path.glob("audio/*_usv_summary.csv"))


def test_summarize_das_findings_skips_unrecognized_filename(processing_settings,
                                                             tmp_path, mocker):
    """A filename that doesn't match `<device>_..._<chXX>_annotations.csv`
    is logged + skipped instead of crashing the run with a KeyError."""
    annot_dir = tmp_path / "audio" / "das_annotations"
    annot_dir.mkdir(parents=True)
    # Bad filename: missing the device prefix entirely.
    pls.DataFrame({
        "start_seconds": [0.1], "stop_seconds": [0.2], "name": ["call"],
    }).write_csv(annot_dir / "garbage_filename.csv")

    msgs: list[str] = []
    mocker.patch("usv_playpen.processing.das_inference.smart_wait")
    mocker.patch("usv_playpen.processing.das_inference.load_session_metadata",
                 return_value=(None, None))
    mocker.patch("usv_playpen.processing.das_inference.save_session_metadata")

    fmv = FindMouseVocalizations(
        root_directory=str(tmp_path),
        input_parameter_dict=processing_settings,
        message_output=msgs.append,
    )
    fmv.summarize_das_findings()  # must not raise

    assert any("does not match expected" in m for m in msgs)


def test_summarize_das_findings_zero_after_merge(processing_settings, tmp_path,
                                                  mocker):
    """An annotations dir that exists but contains only noise rows yields
    0 merged USVs and the method returns without crashing.

    The post-fix regex parser tolerates timestamps with arbitrary embedded
    underscores (e.g. "20260101_120000"), so this test uses such a name to
    pin that behavior."""
    annot_dir = tmp_path / "audio" / "das_annotations"
    annot_dir.mkdir(parents=True)
    pls.DataFrame({
        "start_seconds": [0.1],
        "stop_seconds": [0.2],
        "name": ["noise"],
    }).write_csv(annot_dir / "m_20260101_120000_ch01_annotations.csv")

    mocker.patch("usv_playpen.processing.das_inference.smart_wait")
    # load_session_metadata may attempt yaml IO; mock it.
    mocker.patch("usv_playpen.processing.das_inference.load_session_metadata",
                 return_value=(None, None))
    mocker.patch("usv_playpen.processing.das_inference.save_session_metadata")

    fmv = FindMouseVocalizations(
        root_directory=str(tmp_path),
        input_parameter_dict=processing_settings,
        message_output=lambda *_a, **_kw: None,
    )
    fmv.summarize_das_findings()
    # n_usv = 0 → no histogram .svg, no summary CSV written
    assert list((tmp_path / "audio").glob("*.svg")) == []
    # And the function did not raise.


# Vocalocator


def _make_vocalocator(tmp_path, processing_settings, **extras):
    """
    Description
    -----------
    Builds a Vocalocator on the session root ``tmp_path`` with the given settings
    and a silent message output, so each test only spells out the keyword
    arguments it is about.

    Parameters
    ----------
    tmp_path : pathlib.Path
        The session root directory.
    processing_settings : dict
        The processing settings passed as ``input_parameter_dict``.
    **extras : dict
        Further keyword arguments forwarded to the Vocalocator constructor.

    Returns
    -------
    Vocalocator
        The constructed instance.
    """
    return Vocalocator(
        root_directory=str(tmp_path),
        input_parameter_dict=processing_settings,
        message_output=lambda *_a, **_kw: None,
        **extras,
    )


@pytest.mark.parametrize(
    ("subjects", "expected_codes"),
    [
        ((("mouse_A", "male"), ("mouse_B", "female")), [0, 1]),
        ((("mouse_A", "female"), ("mouse_B", "female")), [1, 1]),
        ((("mouse_A", "male"), ("mouse_B", "male")), [0, 0]),
    ],
)
def test_prepare_for_vocalocator_animal_id_encodes_subject_sex(
    tmp_path, processing_settings, mocker, subjects, expected_codes
):
    """The dset.h5 animal_id field must carry per-animal SEX codes (0=male,
    1=female) from the metadata Subjects -- not np.arange, which is only
    coincidentally right for courtship and wrong for same-sex sessions."""
    mocker.patch("usv_playpen.processing.assign_vocalizations.smart_wait")
    _build_prepare_for_vocalocator_layout(tmp_path, processing_settings, subjects=subjects)

    voc = _make_vocalocator(tmp_path, processing_settings)
    voc.prepare_for_vocalocator()

    with h5py.File(tmp_path / "audio" / "sound_localization" / "dset.h5", "r") as f:
        animal_id = f["animal_id"][:]
    # two USVs in the fixture -> the codes are tiled across USVs
    assert animal_id.shape == (2, 2)
    for row in animal_id:
        assert list(row) == expected_codes


def test_prepare_for_vocalocator_strips_track_name_whitespace(
    tmp_path, processing_settings, mocker
):
    """Track h5 files in the wild carry stray whitespace in track_names (e.g.
    b' 158800_0'); the Subjects match must strip it rather than failing loud on
    a name that is correct modulo padding."""
    mocker.patch("usv_playpen.processing.assign_vocalizations.smart_wait")
    _build_prepare_for_vocalocator_layout(
        tmp_path, processing_settings, subjects=(("mouse_A", "male"), ("mouse_B", "female"))
    )
    track_h5 = tmp_path / "video" / "track" / "20230101_points3d_translated_rotated_metric.h5"
    with h5py.File(track_h5, "r+") as f:
        del f["track_names"]
        f.create_dataset("track_names", data=np.array([b" mouse_A", b"mouse_B "]))

    voc = _make_vocalocator(tmp_path, processing_settings)
    voc.prepare_for_vocalocator()

    with h5py.File(tmp_path / "audio" / "sound_localization" / "dset.h5", "r") as f:
        animal_id = f["animal_id"][:]
    for row in animal_id:
        assert list(row) == [0, 1]


def test_prepare_for_vocalocator_unmatched_track_fails_loud(
    tmp_path, processing_settings, mocker
):
    """A track name with no matching subject_id in the metadata Subjects must
    raise rather than silently writing wrong sex codes."""
    mocker.patch("usv_playpen.processing.assign_vocalizations.smart_wait")
    _build_prepare_for_vocalocator_layout(tmp_path, processing_settings)
    # rewrite the metadata with a subject id that matches no track
    (tmp_path / "sess_metadata.yaml").write_text(yaml.dump(
        {"Subjects": [{"subject_id": "mouse_A", "sex": "male"},
                      {"subject_id": "somebody_else", "sex": "female"}]}
    ))

    voc = _make_vocalocator(tmp_path, processing_settings)
    with pytest.raises(ValueError, match="mouse_B"):
        voc.prepare_for_vocalocator()


def test_vocalocator_init_rejects_unknown_kwargs():
    """Unknown keyword arguments (typos) raise TypeError at construction instead
    of being silently stored, so a mistyped settings key is caught immediately."""
    with pytest.raises(TypeError, match=r"unexpected keyword argument"):
        Vocalocator(foo=1, bar="baz", message_output=lambda *_a, **_kw: None)


def test_vocalocator_init_accepts_expected_kwargs():
    """The documented kwargs are still accepted and exposed as attributes."""
    voc = Vocalocator(root_directory="/x", input_parameter_dict={},
                      message_output=lambda *_a, **_kw: None)
    assert voc.root_directory == "/x"
    assert voc.input_parameter_dict == {}


def test_vocalocator_run_vocalocator_subprocess_invocation(tmp_path, processing_settings, mocker):
    """run_vocalocator runs the subprocess and writes assessment_assn.npy."""
    # minimal disk setup needed before the method's calls
    audio_dir = tmp_path / "audio"
    audio_dir.mkdir()
    video_dir = tmp_path / "video" / "track"
    video_dir.mkdir(parents=True)
    sl_dir = audio_dir / "sound_localization"
    sl_dir.mkdir()

    # tracking H5 + USV summary CSV (both required by the method's
    # first_match_or_raise calls).
    track_h5 = video_dir / "20230207213549_points3d_translated_rotated_metric.h5"
    with h5py.File(track_h5, "w") as f:
        f.create_dataset("track_names", data=np.array([b"M", b"F"]))
    pls.DataFrame({
        "usv_id": ["0001", "0002"],
        "start": [0.1, 0.2],
        "stop": [0.15, 0.25],
        "duration": [0.05, 0.05],
        "peak_amp_ch": [0.0, 0.0],
        "mean_amp_ch": [0.0, 0.0],
        "chs_count": [1.0, 1.0],
        "chs_detected": ["[0]", "[0]"],
        "emitter": [None, None],
    }).write_csv(audio_dir / "sess_usv_summary.csv")

    # assessment.h5 produced "by the subprocess"
    assessment_h5 = sl_dir / "assessment.h5"
    n_voc = 2
    raw = np.zeros((n_voc, 27), dtype=np.float32)
    scaled = np.zeros((n_voc, 2, 3, 3), dtype=np.float32)  # (n_voc, n_mice, n_nodes, n_dims)
    arena_dims = [400.0, 300.0]
    model_config = {"DATA": {"ARENA_DIMS": arena_dims}}
    with h5py.File(assessment_h5, "w") as f:
        f.create_dataset("raw_model_output", data=raw)
        f.create_dataset("scaled_locations", data=scaled)
        f.attrs["model_config"] = json.dumps(model_config)

    # mock everything subprocess-y
    mocker.patch("usv_playpen.processing.assign_vocalizations.subprocess.run",
                 return_value=MagicMock(returncode=0))
    mocker.patch("usv_playpen.processing.assign_vocalizations.smart_wait")
    mocker.patch("usv_playpen.processing.assign_vocalizations.load_session_metadata",
                 return_value=(None, None))
    mocker.patch("usv_playpen.processing.assign_vocalizations.save_session_metadata")
    # get_conf_sets_6d / are_points_in_conf_set are imported at module top;
    # patch them to return small synthetic outputs.
    mocker.patch("usv_playpen.processing.assign_vocalizations.get_conf_sets_6d",
                 return_value=(np.zeros((n_voc, 1)),
                               np.zeros((n_voc, 1)),
                               np.zeros((n_voc, 1))))
    mocker.patch("usv_playpen.processing.assign_vocalizations.are_points_in_conf_set",
                 return_value=np.array([True, False]))

    # The 'vcl_model_directory' setting may point to a path that doesn't
    # exist on this host; that's fine because we mocked subprocess.run.
    voc = _make_vocalocator(tmp_path, processing_settings)
    voc.run_vocalocator()

    # assignment npy was written
    assert (sl_dir / "assessment_assn.npy").is_file()


def test_vocalocator_subprocess_timeout_setting(tmp_path, processing_settings, mocker):
    """vocalocator.subprocess_timeout_hours sets each subprocess's budget (null, the
    shipped value, waits however long it runs); a subprocess that overruns it stops
    the step with a RuntimeError naming the command, and a non-positive budget is
    refused."""
    audio_dir = tmp_path / "audio"
    audio_dir.mkdir()
    video_dir = tmp_path / "video"
    video_dir.mkdir()
    with h5py.File(video_dir / "20230207213549_points3d_translated_rotated_metric.h5", "w") as f:
        f.create_dataset("track_names", data=np.array([b"M", b"F"]))
    pls.DataFrame({"usv_id": ["x"]}).write_csv(audio_dir / "x_usv_summary.csv")
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    np.savez(model_dir / "calibration.npz", x=np.array([0.0]))
    processing_settings['vocalocator']['vcl_model_directory'] = str(model_dir)
    mocker.patch("usv_playpen.processing.assign_vocalizations.smart_wait")
    assert processing_settings['vocalocator']['subprocess_timeout_hours'] is None
    assert vocalocator_subprocess_timeout_s(processing_settings) is None
    processing_settings['vocalocator']['subprocess_timeout_hours'] = 0.5
    assert vocalocator_subprocess_timeout_s(processing_settings) == 1800.0
    sub_run = mocker.patch(
        "usv_playpen.processing.assign_vocalizations.subprocess.run",
        side_effect=subprocess.TimeoutExpired(cmd=["conda", "run", "vocalocatorssl"], timeout=1800.0),
    )
    voc = Vocalocator(root_directory=str(tmp_path), input_parameter_dict=processing_settings, message_output=lambda *_a: None)
    with pytest.raises(RuntimeError, match=r"did not finish within 1800 s and was killed: conda run vocalocatorssl"):
        voc.run_vocalocator_ssl()
    assert sub_run.call_args.kwargs["timeout"] == 1800.0
    processing_settings['vocalocator']['subprocess_timeout_hours'] = 0
    with pytest.raises(ValueError, match="must be positive or null"):
        vocalocator_subprocess_timeout_s(processing_settings)


def test_vocalocator_run_vocalocator_ssl_refuses_two_calibrations(tmp_path, processing_settings, mocker):
    """Two *cal*.npz files in the model directory raise a ValueError naming both
    before any subprocess runs, instead of the first sorted one being used."""
    audio_dir = tmp_path / "audio"
    audio_dir.mkdir()
    video_dir = tmp_path / "video"
    video_dir.mkdir()
    with h5py.File(video_dir / "20230207213549_points3d_translated_rotated_metric.h5", "w") as f:
        f.create_dataset("track_names", data=np.array([b"M", b"F"]))
    pls.DataFrame({"usv_id": ["x"]}).write_csv(audio_dir / "x_usv_summary.csv")
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    for name in ("cal.npz", "old_cal.npz"):
        np.savez(model_dir / name, x=np.array([0.0]))
    processing_settings['vocalocator']['vcl_model_directory'] = str(model_dir)
    mocker.patch("usv_playpen.processing.assign_vocalizations.smart_wait")
    sub_run = mocker.patch("usv_playpen.processing.assign_vocalizations.subprocess.run")
    voc = Vocalocator(root_directory=str(tmp_path), input_parameter_dict=processing_settings, message_output=lambda *_a: None)
    with pytest.raises(ValueError, match="2 calibration NPZ files"):
        voc.run_vocalocator_ssl()
    assert sub_run.call_count == 0


def test_vocalocator_run_vocalocator_ssl_handles_missing_calibration(tmp_path,
                                                                     processing_settings,
                                                                     mocker):
    """When no *cal*.npz file is in model_directory, run_vocalocator_ssl raises a
    RuntimeError naming the missing calibration NPZ before any subprocess runs."""
    # Set up the minimum disk layout to reach the calibration check.
    audio_dir = tmp_path / "audio"
    audio_dir.mkdir()
    video_dir = tmp_path / "video"
    video_dir.mkdir()
    track_h5 = video_dir / "20230207213549_points3d_translated_rotated_metric.h5"
    with h5py.File(track_h5, "w") as f:
        f.create_dataset("track_names", data=np.array([b"M", b"F"]))
    pls.DataFrame({"usv_id": ["x"]}).write_csv(audio_dir / "x_usv_summary.csv")

    # Point vcl_model_directory at an empty dir (no cal.npz anywhere).
    empty_model_dir = tmp_path / "empty_model"
    empty_model_dir.mkdir()
    processing_settings['vocalocator']['vcl_model_directory'] = str(empty_model_dir)

    mocker.patch("usv_playpen.processing.assign_vocalizations.smart_wait")
    sub_run = mocker.patch("usv_playpen.processing.assign_vocalizations.subprocess.run")

    msgs: list[str] = []
    voc = Vocalocator(
        root_directory=str(tmp_path),
        input_parameter_dict=processing_settings,
        message_output=msgs.append,
    )
    with pytest.raises(RuntimeError, match="calibration NPZ"):
        voc.run_vocalocator_ssl()

    # No subprocess call was issued because the calibration file wasn't found.
    assert sub_run.call_count == 0


def test_vocalocator_run_vocalocator_ssl_empty_assignments_no_crash(tmp_path,
                                                                    processing_settings,
                                                                    mocker):
    """An empty predictions array (zero vocalizations) must not raise
    ZeroDivisionError in the percentage reporting; the run logs a 'no
    vocalizations' message and still writes the (empty) emitter column."""
    audio_dir = tmp_path / "audio"
    audio_dir.mkdir()
    (audio_dir / "sound_localization").mkdir()
    video_dir = tmp_path / "video"
    video_dir.mkdir()
    track_h5 = video_dir / "20230207213549_points3d_translated_rotated_metric.h5"
    with h5py.File(track_h5, "w") as f:
        f.create_dataset("track_names", data=np.array([b"M", b"F"]))
    # Empty usv_summary (0 rows) to match the 0 assignments.
    usv_csv = audio_dir / "x_usv_summary.csv"
    pls.DataFrame({"usv_id": []}, schema={"usv_id": pls.String}).write_csv(usv_csv)

    # Model dir with a calibration npz so the *cal*.npz glob succeeds.
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    np.savez(model_dir / "calibration.npz", x=np.array([0.0]))
    processing_settings['vocalocator']['vcl_model_directory'] = str(model_dir)

    # Predictions archive with an EMPTY assignments array.
    np.savez(audio_dir / "sound_localization" / "model_predictions.npz",
             assignments=np.array([], dtype=np.int64))

    mocker.patch("usv_playpen.processing.assign_vocalizations.smart_wait")
    mocker.patch("usv_playpen.processing.assign_vocalizations.subprocess.run")
    mocker.patch("usv_playpen.processing.assign_vocalizations.load_session_metadata",
                 return_value=(None, None))

    msgs: list[str] = []
    voc = Vocalocator(
        root_directory=str(tmp_path),
        input_parameter_dict=processing_settings,
        message_output=msgs.append,
    )
    voc.run_vocalocator_ssl()   # must not raise ZeroDivisionError

    assert any("No vocalizations to assign" in m for m in msgs)
    out = pls.read_csv(usv_csv)
    assert "emitter" in out.columns
    assert out.height == 0


# summarize_das_findings — happy path with synthetic multi-channel data


def _make_summary_fixture(tmp_path: Path,
                          n_usv: int = 3,
                          channels: tuple = ("ch01", "ch02"),
                          n_audio_channels: int = 24,
                          sampling_rate: int = 250000) -> Path:
    """Builds the on-disk inputs that summarize_das_findings expects:

    1. <root>/audio/das_annotations/m_<ts>_<chN>_annotations.csv — one per channel.
    2. <root>/audio/hpss_filtered/sess_concatenated_audio_hpss_filtered_<sr>_<n_samples>_<n_ch>_int16.mmap —
       a memmap audio file whose name encodes the sample rate, sample count,
       channel count, and dtype.
    """
    annot_dir = tmp_path / "audio" / "das_annotations"
    annot_dir.mkdir(parents=True)

    # Write per-channel CSVs with `n_usv` real USVs + 1 noise row each
    for ch in channels:
        rows = []
        for i in range(n_usv):
            rows.append({
                "start_seconds": 0.1 + i * 0.5,
                "stop_seconds":  0.15 + i * 0.5,
                "name": "call",
            })
        rows.append({
            "start_seconds": 100.0, "stop_seconds": 100.5, "name": "noise",
        })
        pls.DataFrame(rows).write_csv(annot_dir / f"m_20260101_{ch}_annotations.csv")

    # Build a small audio memmap. The summarize_das_findings filename parser
    # expects: ..._<sr>_<n_samples>_<n_channels>_<dtype>.mmap (split by '_').
    hpss_dir = tmp_path / "audio" / "hpss_filtered"
    hpss_dir.mkdir(parents=True)
    n_samples = int(sampling_rate * 5)  # 5 seconds of audio
    audio = np.zeros((n_samples, n_audio_channels), dtype=np.int16)
    # Inject the SAME waveform on every channel at the USV start times (a
    # real USV reaches all microphones with one shared time-frequency
    # pattern), so the correlation/coherence gate scores the fixture USVs as
    # genuine rather than as uncorrelated per-channel noise.
    rng = np.random.default_rng(0)
    for i in range(n_usv):
        s = int((0.1 + i * 0.5) * sampling_rate)
        e = int((0.15 + i * 0.5) * sampling_rate)
        audio[s:e, :] = rng.integers(-10000, 10000, size=(e - s, 1), dtype=np.int16)
    fname = f"sess_concatenated_audio_hpss_filtered_{sampling_rate}_{n_samples}_{n_audio_channels}_int16.mmap"
    audio.tofile(hpss_dir / fname)
    return tmp_path


def test_summarize_das_findings_writes_summary_csv_and_histogram(
    processing_settings, tmp_path, mocker
):
    """End-to-end: 2 channels × 3 USVs each, all overlapping → 3 merged USVs.
    The function should write a `<sess>_usv_summary.csv` plus a
    `<sess>_usv_signal_correlation_histogram.png` (the correlation/coherence
    cutoff figure; no viz settings are passed, so it uses the project-wide
    `png` default)."""
    _make_summary_fixture(tmp_path, n_usv=3, channels=("ch01", "ch02"))

    mocker.patch("usv_playpen.processing.das_inference.smart_wait")
    mocker.patch("usv_playpen.processing.das_inference.load_session_metadata",
                 return_value=(None, None))
    mocker.patch("usv_playpen.processing.das_inference.save_session_metadata")

    fmv = FindMouseVocalizations(
        root_directory=str(tmp_path),
        input_parameter_dict=processing_settings,
        message_output=lambda *_a, **_kw: None,
    )
    fmv.summarize_das_findings()

    audio_dir = tmp_path / "audio"
    # Histogram written (png — the project-wide default format)
    histograms = list(audio_dir.glob("*_usv_signal_correlation_histogram.png"))
    assert len(histograms) == 1
    # Summary CSV written
    summaries = list(audio_dir.glob("*_usv_summary.csv"))
    assert len(summaries) == 1
    df = pls.read_csv(str(summaries[0]))
    # Schema columns are stable
    assert set(df.columns) >= {
        "usv_id", "start", "stop", "duration", "peak_amp_ch", "mean_amp_ch",
        "chs_count", "chs_detected", "emitter",
    }


def test_usv_id_is_six_digit_zero_padded_and_widens_past_the_pad(tmp_path):
    """usv_id is zero-padded to six digits, which keeps the column a string
    through every read/write cycle and keeps lexicographic order equal to
    numeric order. Six rather than four because the busiest session measured
    carries 5,135 USVs: four digits leaves under 2x headroom, and crossing
    9,999 would emit mixed-width ids that no longer sort numerically. The pad
    is a MINIMUM width, so ids past the pad widen instead of truncating and
    uniqueness is never at risk."""
    def _interval(idx):
        """Return a minimal merged-interval dict starting at ``idx`` seconds and
        lasting 50 ms, carrying every key the summary writer reads."""
        return {
            'start': float(idx), 'stop': float(idx) + 0.05,
            'peak_amp_ch': 0.0, 'mean_amp_ch': 0.0,
            'chs_count': 1, 'chs_detected': [0],
        }

    out_path = tmp_path / "x_usv_summary.csv"
    _write_usv_summary_csv([_interval(i) for i in range(3)], out_path)
    ids = pls.read_csv(str(out_path), schema_overrides={"usv_id": pls.String})["usv_id"].to_list()

    assert ids == ["000000", "000001", "000002"]
    assert all(len(one_id) == 6 for one_id in ids)

    # A session larger than the pad widens rather than truncating, so ids stay
    # unique; only the uniform width (and with it numeric sort order) is lost.
    assert f"{1234567:06d}" == "1234567"


def test_write_usv_summary_csv_replaces_atomically(tmp_path, mocker):
    """The DAS summary is written to a temporary sibling and renamed into place,
    so a write that dies part-way leaves the earlier summary byte-identical and
    no temporary file behind."""
    out_path = tmp_path / "x_usv_summary.csv"
    out_path.write_text("usv_id,start,stop\n000000,0.0,0.1\n")
    before = out_path.read_bytes()

    def _failing_write(_self, file, *_args, **_kwargs):
        """
        Description
        -----------
        Stands in for polars.DataFrame.write_csv: writes a truncated CSV to the
        target path and then fails, the way a write that dies part-way would.

        Parameters
        ----------
        _self : polars.DataFrame
            The frame being written (unused).
        file : str
            The target path the summary writer writes to.
        *_args : tuple
            Further positional arguments (unused).
        **_kwargs : dict
            Further keyword arguments (unused).

        Returns
        -------
        None
            Never returns; always raises OSError("disk full").
        """
        Path(file).write_text("usv_id,sta")
        message = "disk full"
        raise OSError(message)

    mocker.patch.object(pls.DataFrame, "write_csv", _failing_write)
    interval = {'start': 0.0, 'stop': 0.05, 'peak_amp_ch': 0.0, 'mean_amp_ch': 0.0, 'chs_count': 1, 'chs_detected': [0]}
    with pytest.raises(OSError, match="disk full"):
        _write_usv_summary_csv([interval], out_path)
    assert out_path.read_bytes() == before
    assert [path.name for path in tmp_path.iterdir()] == [out_path.name]


def test_summarize_das_findings_no_filter_keeps_all_and_skips_quality_checks(
    processing_settings, tmp_path, mocker
):
    """With filter_putative_noise_bool=False the Phase-4 amplitude/spectrogram
    rejection is skipped entirely: every merged USV is kept and written to the
    summary CSV as-is, no histogram figure is produced, and the peak/mean
    amplitude channels stay at their 0.0 placeholders (never computed)."""
    _make_summary_fixture(tmp_path, n_usv=3, channels=("ch01", "ch02"))

    processing_settings["usv_inference"]["FindMouseVocalizations"][
        "summarize_das_findings"
    ]["filter_putative_noise_bool"] = False

    mocker.patch("usv_playpen.processing.das_inference.smart_wait")
    mocker.patch("usv_playpen.processing.das_inference.load_session_metadata",
                 return_value=(None, None))
    mocker.patch("usv_playpen.processing.das_inference.save_session_metadata")

    fmv = FindMouseVocalizations(
        root_directory=str(tmp_path),
        input_parameter_dict=processing_settings,
        message_output=lambda *_a, **_kw: None,
    )
    fmv.summarize_das_findings()

    audio_dir = tmp_path / "audio"
    # No histogram figure is written when filtering is disabled (any format).
    assert list(audio_dir.glob("*_usv_signal_correlation_histogram.*")) == []
    # Summary CSV is still written, with all 3 merged USVs retained.
    summaries = list(audio_dir.glob("*_usv_summary.csv"))
    assert len(summaries) == 1
    df = pls.read_csv(str(summaries[0]))
    assert df.height == 3
    # Amplitude channels were never computed → all at the 0.0 placeholder.
    assert df["peak_amp_ch"].to_list() == [0.0, 0.0, 0.0]
    assert df["mean_amp_ch"].to_list() == [0.0, 0.0, 0.0]


def test_summarize_das_findings_skips_unknown_channel_filename(
    processing_settings, tmp_path, mocker
):
    """A filename with a channel index outside the m_ch01..s_ch12 range is
    logged as "unrecognized device/channel" and skipped (no crash)."""
    annot_dir = tmp_path / "audio" / "das_annotations"
    annot_dir.mkdir(parents=True)
    # ch99 is not in ch_conversion_dict (which only has ch01..ch12 for m/s)
    pls.DataFrame({
        "start_seconds": [0.1], "stop_seconds": [0.2], "name": ["call"],
    }).write_csv(annot_dir / "m_20260101_ch99_annotations.csv")

    mocker.patch("usv_playpen.processing.das_inference.smart_wait")
    mocker.patch("usv_playpen.processing.das_inference.load_session_metadata",
                 return_value=(None, None))
    mocker.patch("usv_playpen.processing.das_inference.save_session_metadata")

    msgs: list[str] = []
    fmv = FindMouseVocalizations(
        root_directory=str(tmp_path),
        input_parameter_dict=processing_settings,
        message_output=msgs.append,
    )
    fmv.summarize_das_findings()  # must not raise

    assert any("unrecognized device/channel" in m for m in msgs)


def test_summarize_das_findings_single_usv_writes_csv_and_counts_it(
    processing_settings, tmp_path, mocker
):
    """A session with exactly one merged USV must still write the summary CSV
    (one row, with peak/mean amplitude channels filled in) and record
    session_usv_count == 1.

    The correlation/coherence cutoffs are absolute, so the lone USV is gated
    exactly like any other candidate (the fixture's correlated waveform passes)
    rather than being kept or dropped by a special case -- the historic bare
    `n_usv > 1` gate silently discarded real lone detections. No histogram is
    produced for a single USV (there is no distribution to plot)."""
    _make_summary_fixture(tmp_path, n_usv=1, channels=("ch01",))

    metadata = {"Session": {}}
    mocker.patch("usv_playpen.processing.das_inference.smart_wait")
    mocker.patch("usv_playpen.processing.das_inference.load_session_metadata",
                 return_value=(metadata, tmp_path / "meta.yaml"))
    saved = mocker.patch("usv_playpen.processing.das_inference.save_session_metadata")

    fmv = FindMouseVocalizations(
        root_directory=str(tmp_path),
        input_parameter_dict=processing_settings,
        message_output=lambda *_a, **_kw: None,
    )
    fmv.summarize_das_findings()

    audio_dir = tmp_path / "audio"
    summaries = list(audio_dir.glob("*_usv_summary.csv"))
    assert len(summaries) == 1
    df = pls.read_csv(str(summaries[0]))
    assert df.height == 1
    # The lone USV is counted (not zeroed) and the metadata is saved.
    assert metadata["Session"]["session_usv_count"] == 1
    saved.assert_called_once()
    # No correlation/variance histogram for a single USV (any format).
    assert list(audio_dir.glob("*_histogram.*")) == []


def test_summarize_das_findings_missing_mmap_reports_real_cause(
    processing_settings, tmp_path, mocker
):
    """Regression: when annotations exist and merge to >1 USV but the
    concatenated audio mmap is absent, the raised error must name the real
    failure (a missing file) rather than falsely claiming "no annotations".

    Before the fix, the bare `sorted(...glob('*.mmap'))[0]` raised an
    IndexError that the broad except swallowed under the misleading
    "No DAS annotations found" wording, sending anyone debugging a genuinely
    missing audio file down the wrong path. The except now surfaces the
    exception type and message; the no-annotations case is handled separately
    by an up-front guard that early-returns before this phase.
    """
    _make_summary_fixture(tmp_path, n_usv=2, channels=("ch01", "ch02"))
    # Remove the audio mmap so Phase 4's lookup fails with the annotations
    # still present on disk.
    for mmap_path in (tmp_path / "audio" / "hpss_filtered").glob("*.mmap"):
        mmap_path.unlink()

    mocker.patch("usv_playpen.processing.das_inference.smart_wait")
    mocker.patch("usv_playpen.processing.das_inference.load_session_metadata",
                 return_value=(None, None))
    mocker.patch("usv_playpen.processing.das_inference.save_session_metadata")

    msgs: list[str] = []
    fmv = FindMouseVocalizations(
        root_directory=str(tmp_path),
        input_parameter_dict=processing_settings,
        message_output=msgs.append,
    )
    with pytest.raises(RuntimeError) as raised:
        fmv.summarize_das_findings()

    reported = str(raised.value).lower()
    # The real cause is reported (a missing file), not the misleading
    # "no annotations" wording, and the step fails instead of returning.
    assert "filenotfounderror" in reported
    assert "no das annotations" not in reported


# Phase 3 merge — greedy interval union


def _write_channel_annotations(annot_dir, channel: str, intervals: list) -> None:
    """Write one channel's DAS annotation CSV from ``(start, stop)`` pairs."""
    pls.DataFrame([{"start_seconds": start, "stop_seconds": stop, "name": "call"}
                   for start, stop in intervals]).write_csv(
        annot_dir / f"m_20260101_{channel}_annotations.csv")


def _run_merge_only(tmp_path, mocker, processing_settings, channel_intervals: dict):
    """Run summarize_das_findings with Phase-4 rejection off and return the summary.

    Only the merge is under test, so the noise filter is disabled and the audio
    memmap is silent; what comes back is exactly what Phase 3 produced.
    """
    annot_dir = tmp_path / "audio" / "das_annotations"
    annot_dir.mkdir(parents=True)
    for channel, intervals in channel_intervals.items():
        _write_channel_annotations(annot_dir, channel, intervals)

    sampling_rate, n_audio_channels = 250000, 24
    hpss_dir = tmp_path / "audio" / "hpss_filtered"
    hpss_dir.mkdir(parents=True)
    n_samples = int(sampling_rate * 5)
    np.zeros((n_samples, n_audio_channels), dtype=np.int16).tofile(
        hpss_dir / f"sess_concatenated_audio_hpss_filtered_{sampling_rate}_{n_samples}_{n_audio_channels}_int16.mmap")

    processing_settings["usv_inference"]["FindMouseVocalizations"][
        "summarize_das_findings"]["filter_putative_noise_bool"] = False
    mocker.patch("usv_playpen.processing.das_inference.smart_wait")
    mocker.patch("usv_playpen.processing.das_inference.load_session_metadata",
                 return_value=(None, None))
    mocker.patch("usv_playpen.processing.das_inference.save_session_metadata")

    FindMouseVocalizations(
        root_directory=str(tmp_path),
        input_parameter_dict=processing_settings,
        message_output=lambda *_a, **_kw: None,
    ).summarize_das_findings()

    summaries = list((tmp_path / "audio").glob("*_usv_summary.csv"))
    assert len(summaries) == 1
    return pls.read_csv(str(summaries[0]))


def test_merge_single_usv_spans_the_outermost_channel(processing_settings, tmp_path, mocker):
    """One vocalization heard on several channels becomes one USV spanning the union of
    their detections, so the channel that heard the faint edges sets the bounds."""
    df = _run_merge_only(tmp_path, mocker, processing_settings, {
        "ch01": [(0.100, 0.150)],
        "ch02": [(0.104, 0.146)],
        "ch03": [(0.098, 0.152)],
    })
    assert df.height == 1
    assert df["start"][0] == pytest.approx(0.098)
    assert df["stop"][0] == pytest.approx(0.152)
    assert df["chs_count"][0] == 3


def test_merge_separated_usvs_stay_separate(processing_settings, tmp_path, mocker):
    """USVs with real silence between them are never joined."""
    df = _run_merge_only(tmp_path, mocker, processing_settings, {
        "ch01": [(0.10, 0.15), (0.50, 0.55)],
        "ch02": [(0.10, 0.15), (0.50, 0.55)],
    })
    assert df.height == 2
    assert df["start"].to_list() == pytest.approx([0.10, 0.50])


def test_merge_bridging_segment_joins_usvs(processing_settings, tmp_path, mocker):
    """A single channel whose detection spans the gap joins the USVs either side.

    This is the accepted cost of the union: transitive overlap means one long
    detection fuses its neighbors. The coverage-watershed merge that replaced it
    avoided this but clipped faint USV edges to do so, which is the worse error,
    so the behavior is pinned here deliberately rather than guarded against.
    """
    df = _run_merge_only(tmp_path, mocker, processing_settings, {
        "ch01": [(0.10, 0.15), (0.30, 0.35)],
        "ch02": [(0.10, 0.15), (0.30, 0.35)],
        "ch03": [(0.10, 0.35)],
    })
    assert df.height == 1
    assert df["start"][0] == pytest.approx(0.10)
    assert df["stop"][0] == pytest.approx(0.35)


def test_merge_output_is_sorted_and_schema_complete(processing_settings, tmp_path, mocker):
    """Rows come out ordered by start time and carry the full summary schema."""
    df = _run_merge_only(tmp_path, mocker, processing_settings, {
        "ch01": [(0.50, 0.55), (0.10, 0.15)],
        "ch02": [(0.50, 0.55), (0.10, 0.15)],
    })
    assert df["start"].to_list() == sorted(df["start"].to_list())
    assert set(df.columns) >= {"usv_id", "start", "stop", "duration",
                               "peak_amp_ch", "mean_amp_ch", "chs_count",
                               "chs_detected", "emitter"}
    assert df["peak_amp_ch"].to_list() == [0.0, 0.0]


def test_summarize_das_findings_skips_metadata_excluded_channel(
    processing_settings, tmp_path, mocker
):
    """A channel listed in the session metadata's excluded_channels must
    contribute no detections: its annotation file is skipped in Phase 1, so no
    merged USV carries its index in chs_detected."""
    _make_summary_fixture(tmp_path, n_usv=3, channels=("ch01", "ch02"))

    processing_settings["usv_inference"]["FindMouseVocalizations"][
        "summarize_das_findings"
    ]["filter_putative_noise_bool"] = False

    mocker.patch("usv_playpen.processing.das_inference.smart_wait")
    mocker.patch("usv_playpen.processing.das_inference.load_session_metadata",
                 return_value=(None, None))
    mocker.patch("usv_playpen.processing.das_inference.save_session_metadata")
    mocker.patch("usv_playpen.processing.das_inference.read_excluded_audio_channels",
                 return_value=["m_ch02"])

    fmv = FindMouseVocalizations(
        root_directory=str(tmp_path),
        input_parameter_dict=processing_settings,
        message_output=lambda *_a, **_kw: None,
    )
    fmv.summarize_das_findings()

    summaries = list((tmp_path / "audio").glob("*_usv_summary.csv"))
    assert len(summaries) == 1
    df = pls.read_csv(str(summaries[0]))
    # every USV was detected on both fixture channels; with m_ch02 (index 1)
    # excluded only m_ch01 (index 0) may appear in chs_detected.
    assert df.height == 3
    for chs in df["chs_detected"].to_list():
        assert "1" not in chs.strip("[]").replace(" ", "").split(",")


def _make_gate_fixture(tmp_path: Path, channels: tuple, audio: np.ndarray,
                       sampling_rate: int = 250000) -> None:
    """Write per-channel annotation CSVs (one 50 ms USV at 0.1 s per channel)
    plus the given 24-channel audio as the hpss mmap, for gate-behavior tests."""
    annot_dir = tmp_path / "audio" / "das_annotations"
    annot_dir.mkdir(parents=True)
    for ch in channels:
        pls.DataFrame([
            {"start_seconds": 0.1, "stop_seconds": 0.15, "name": "call"},
        ]).write_csv(annot_dir / f"m_20260101_{ch}_annotations.csv")
    hpss_dir = tmp_path / "audio" / "hpss_filtered"
    hpss_dir.mkdir(parents=True)
    fname = f"sess_concatenated_audio_hpss_filtered_{sampling_rate}_{audio.shape[0]}_{audio.shape[1]}_int16.mmap"
    audio.tofile(hpss_dir / fname)


def _run_summarize(tmp_path: Path, processing_settings: dict, mocker,
                   excluded: list | None = None) -> pls.DataFrame:
    """Run summarize_das_findings on the fixture session and return the summary."""
    mocker.patch("usv_playpen.processing.das_inference.smart_wait")
    mocker.patch("usv_playpen.processing.das_inference.load_session_metadata",
                 return_value=(None, None))
    mocker.patch("usv_playpen.processing.das_inference.save_session_metadata")
    mocker.patch("usv_playpen.processing.das_inference.read_excluded_audio_channels",
                 return_value=excluded or [])
    FindMouseVocalizations(
        root_directory=str(tmp_path),
        input_parameter_dict=processing_settings,
        message_output=lambda *_a, **_kw: None,
    ).summarize_das_findings()
    summaries = list((tmp_path / "audio").glob("*_usv_summary.csv"))
    assert len(summaries) == 1
    return pls.read_csv(str(summaries[0]))


def test_summarize_das_findings_drops_array_incoherent_candidate(
    processing_settings, tmp_path, mocker
):
    """A candidate whose two detected channels agree with each other but whose
    pattern is absent from the array's loudest channels (a localized artifact)
    passes the correlation term but fails the coherence term -> dropped."""
    sr = 250000
    rng = np.random.default_rng(0)
    audio = np.zeros((sr, 24), dtype=np.int16)
    s, e = int(0.1 * sr), int(0.15 * sr)
    # detected pair shares one waveform...
    audio[s:e, 0:2] = rng.integers(-5000, 5000, size=(e - s, 1), dtype=np.int16)
    # ...but three OTHER channels carry louder, mutually independent noise, so
    # the top-3-by-energy ranking lands on incoherent content.
    for ch in (2, 3, 4):
        audio[s:e, ch] = rng.integers(-15000, 15000, size=e - s, dtype=np.int16)
    _make_gate_fixture(tmp_path, ("ch01", "ch02"), audio)

    df = _run_summarize(tmp_path, processing_settings, mocker)
    assert df.height == 0


def test_summarize_das_findings_drops_single_channel_blip(
    processing_settings, tmp_path, mocker
):
    """A single-channel detection whose pattern appears on no other channel (the
    classic isolated noise blip) is gated by coherence alone -> dropped. This is
    the behavior that replaced the retired single-channel variance test."""
    sr = 250000
    rng = np.random.default_rng(0)
    audio = np.zeros((sr, 24), dtype=np.int16)
    s, e = int(0.1 * sr), int(0.15 * sr)
    audio[s:e, 0] = rng.integers(-10000, 10000, size=e - s, dtype=np.int16)
    _make_gate_fixture(tmp_path, ("ch01",), audio)

    df = _run_summarize(tmp_path, processing_settings, mocker)
    assert df.height == 0


def test_summarize_das_findings_excluded_channel_cannot_fail_amplitude_check(
    processing_settings, tmp_path, mocker
):
    """A loud artifact on a hardware-excluded channel must not become the
    peak-amplitude channel and knock out a genuine USV via condition_0: the
    amplitude scan runs over eligible channels only."""
    sr = 250000
    rng = np.random.default_rng(0)
    audio = np.zeros((sr, 24), dtype=np.int16)
    s, e = int(0.1 * sr), int(0.15 * sr)
    # a genuine USV: one shared waveform on every channel...
    audio[s:e, :] = rng.integers(-8000, 8000, size=(e - s, 1), dtype=np.int16)
    # ...plus a much louder artifact on the excluded channel m_ch04 (column 3).
    audio[s:e, 3] = rng.integers(-30000, 30000, size=e - s, dtype=np.int16)
    _make_gate_fixture(tmp_path, ("ch01", "ch02"), audio)

    df = _run_summarize(tmp_path, processing_settings, mocker, excluded=["m_ch04"])
    assert df.height == 1
    assert df["peak_amp_ch"][0] != 3.0


def _build_prepare_for_vocalocator_layout(tmp_path, settings, subjects=(("mouse_A", "male"), ("mouse_B", "female"))):
    """
    Description
    -----------
    Build the on-disk inputs `Vocalocator.prepare_for_vocalocator` reads and
    point the settings' arena `calibration_file_loc` at a synthetic arena
    session:

      <root>/audio/hpss_filtered/sess_concatenated_audio_hpss_filtered_<sr>_<n>_<ch>_int16.mmap
      <root>/audio/sess_usv_summary.csv          (start/stop columns)
      <root>/video/track/<date>_points3d_translated_rotated_metric.h5
      <root>/video/track/sess_camera_frame_count_dict.json
      <root>/sess_metadata.yaml                  (Subjects with per-animal sex)
      <arena>/video/<date>_points3d_translated_rotated_metric.h5  (NWSE corners)

    Parameters
    ----------
    tmp_path (pathlib.Path)
        Per-test temp directory (the session root).
    settings (dict)
        Processing settings to mutate in place (sets calibration_file_loc).
    subjects (tuple)
        Per-animal ``(subject_id, sex)`` pairs, in track order; written both as
        the track h5's ``track_names`` and the metadata yaml's ``Subjects``.

    Returns
    -------
    None
    """

    sr, n_samples, n_chan = 250000, 4800, 4
    audio_dir = tmp_path / "audio"
    (audio_dir / "hpss_filtered").mkdir(parents=True)
    mmap_path = audio_dir / "hpss_filtered" / f"sess_concatenated_audio_hpss_filtered_{sr}_{n_samples}_{n_chan}_int16.mmap"
    np.zeros((n_samples, n_chan), dtype=np.int16).tofile(mmap_path)

    pls.DataFrame({
        "start": [0.002, 0.008],
        "stop":  [0.006, 0.012],
    }).write_csv(audio_dir / "sess_usv_summary.csv")

    video_track = tmp_path / "video" / "track"
    video_track.mkdir(parents=True)
    tracks = np.zeros((10, 2, 3, 3), dtype="float64")
    tracks[...] = np.random.default_rng(0).uniform(-0.3, 0.3, size=tracks.shape)
    with h5py.File(video_track / "20230101_points3d_translated_rotated_metric.h5", "w") as f:
        f.create_dataset("tracks", data=tracks)
        f.create_dataset("node_names", data=np.array([b"Nose", b"Head", b"TTI"]))
        f.create_dataset("track_names", data=np.array([sid.encode() for sid, _sex in subjects]))
    (tmp_path / "sess_metadata.yaml").write_text(yaml.dump(
        {"Subjects": [{"subject_id": sid, "sex": sex} for sid, sex in subjects]}
    ))
    (video_track / "sess_camera_frame_count_dict.json").write_text(
        json.dumps({"median_empirical_camera_sr": 150.0})
    )

    arena_base = tmp_path / "arena_cal"
    arena_video = arena_base / "video"
    arena_video.mkdir(parents=True)
    arena_tracks = np.zeros((1, 1, 4, 3), dtype="float64")
    arena_tracks[0, 0, 0, :] = (0.0, 1.0, 0.0)    # North
    arena_tracks[0, 0, 1, :] = (-1.0, 0.0, 0.0)   # West
    arena_tracks[0, 0, 2, :] = (0.0, -1.0, 0.0)   # South
    arena_tracks[0, 0, 3, :] = (1.0, 0.0, 0.0)    # East
    with h5py.File(arena_video / "20230101_points3d_translated_rotated_metric.h5", "w") as f:
        f.create_dataset("tracks", data=arena_tracks)
        f.create_dataset(
            "node_names", data=np.array([b"North", b"West", b"South", b"East"])
        )

    settings["anipose_operations"]["ConvertTo3D"]["conduct_anipose_triangulation"][
        "calibration_file_loc"
    ] = str(arena_base)


def test_prepare_for_vocalocator_writes_dset_h5(tmp_path, processing_settings, mocker):
    """
    Description
    -----------
    ``prepare_for_vocalocator`` must slice the concatenated-audio mmap at each
    USV's sample window, gather the track locations at the USV-onset video
    frames, read the arena dimensions, and write a vocalocator ``dset.h5``
    bundling audio / ``node_names`` / ``locations`` / ``length_idx`` /
    ``animal_id``.

    Parameters
    ----------
    tmp_path (pathlib.Path)
        Per-test temp directory used as the session root.
    processing_settings (dict)
        Package processing-settings fixture.
    mocker (pytest_mock.MockerFixture)
        Used to no-op the interactive ``smart_wait``.

    Returns
    -------
    None
    """

    mocker.patch("usv_playpen.processing.assign_vocalizations.smart_wait")
    _build_prepare_for_vocalocator_layout(tmp_path, processing_settings)

    voc = _make_vocalocator(tmp_path, processing_settings)
    voc.prepare_for_vocalocator()

    dset = tmp_path / "audio" / "sound_localization" / "dset.h5"
    assert dset.is_file(), "vocalocator dset.h5 not written"
    with h5py.File(dset, "r") as f:
        assert "node_names" in f
        assert "locations" in f
        assert "length_idx" in f
        # Two USVs -> length_idx is a cumulative-sum of length 3 ([0, l0, l0+l1]).
        assert f["length_idx"].shape == (3,)
        assert float(f.attrs["audio_sr"]) == 250000.0


@pytest.mark.parametrize("band", ["ultrasonic", "broadband"])
def test_prepare_for_vocalocator_reads_the_configured_audio_band(tmp_path, processing_settings, mocker, band):
    """
    Description
    -----------
    ``vocalocator.vcl_audio_band`` picks the memmap the vocalocator dataset is cut
    from: ``ultrasonic`` the 30 kHz high-passed ``audio/hpss_filtered`` memmap (the shipped
    default, the band the current models were trained on), ``broadband`` the 2 kHz
    high-passed ``audio/broadband_filtered`` one. With both present, the dataset
    must carry the configured file's samples.

    Parameters
    ----------
    tmp_path (pathlib.Path)
        Per-test temp directory used as the session root.
    processing_settings (dict)
        Package processing-settings fixture.
    mocker (pytest_mock.MockerFixture)
        Used to no-op the interactive ``smart_wait``.
    band (str)
        The configured band.

    Returns
    -------
    None
    """

    assert processing_settings['vocalocator']['vcl_audio_band'] == 'ultrasonic'
    mocker.patch("usv_playpen.processing.assign_vocalizations.smart_wait")
    _build_prepare_for_vocalocator_layout(tmp_path, processing_settings)
    usv_mmap = next((tmp_path / "audio" / "hpss_filtered").glob("*.mmap"))
    broadband_dir = tmp_path / "audio" / "broadband_filtered"
    broadband_dir.mkdir()
    broadband_mmap = broadband_dir / usv_mmap.name.replace("hpss_filtered", "broadband_filtered")
    np.full(usv_mmap.stat().st_size // 2, 7, dtype=np.int16).tofile(broadband_mmap)
    processing_settings['vocalocator']['vcl_audio_band'] = band

    _make_vocalocator(tmp_path, processing_settings).prepare_for_vocalocator()

    with h5py.File(tmp_path / "audio" / "sound_localization" / "dset.h5", "r") as f:
        audio = f["audio"][()]
    # the dataset stores int16 audio scaled to [-1, 1]: the broadband file holds 7s,
    # the usv file zeros
    expected = 7 / 32768 if band == "broadband" else 0.0
    assert np.allclose(audio.astype(np.float64), expected, atol=1e-6)


def test_prepare_for_vocalocator_rejects_an_unknown_audio_band(tmp_path, processing_settings, mocker):
    """
    Description
    -----------
    A ``vocalocator.vcl_audio_band`` other than ``ultrasonic`` / ``broadband`` raises
    before any file is read.

    Parameters
    ----------
    tmp_path (pathlib.Path)
        Per-test temp directory used as the session root.
    processing_settings (dict)
        Package processing-settings fixture.
    mocker (pytest_mock.MockerFixture)
        Used to no-op the interactive ``smart_wait``.

    Returns
    -------
    None
    """

    mocker.patch("usv_playpen.processing.assign_vocalizations.smart_wait")
    # the band's former name, no longer accepted
    processing_settings['vocalocator']['vcl_audio_band'] = 'usv'
    with pytest.raises(ValueError, match="vcl_audio_band"):
        _make_vocalocator(tmp_path, processing_settings).prepare_for_vocalocator()


def test_prepare_for_vocalocator_skips_when_dset_exists(tmp_path, processing_settings, mocker):
    """
    Description
    -----------
    When ``dset.h5`` already exists the method must short-circuit (the
    ``if not output_path_file.exists()`` guard), leaving the existing file
    byte-for-byte untouched.

    Parameters
    ----------
    tmp_path (pathlib.Path)
        Per-test temp directory used as the session root.
    processing_settings (dict)
        Package processing-settings fixture.
    mocker (pytest_mock.MockerFixture)
        Used to no-op the interactive ``smart_wait``.

    Returns
    -------
    None
    """

    mocker.patch("usv_playpen.processing.assign_vocalizations.smart_wait")
    _build_prepare_for_vocalocator_layout(tmp_path, processing_settings)
    sl_dir = tmp_path / "audio" / "sound_localization"
    sl_dir.mkdir(parents=True)
    sentinel = sl_dir / "dset.h5"
    sentinel.write_bytes(b"SENTINEL")

    voc = _make_vocalocator(tmp_path, processing_settings)
    voc.prepare_for_vocalocator()

    assert sentinel.read_bytes() == b"SENTINEL", "existing dset.h5 was overwritten"


def _build_ssl_common(tmp_path, *, n_voc=3):
    """
    Description
    -----------
    Build the inputs common to both `run_vocalocator_ssl` paths: a tracking
    H5 with two named tracks, a `*_usv_summary.csv` with `n_voc` rows, and
    the `audio/sound_localization/` output directory.

    Parameters
    ----------
    tmp_path (pathlib.Path)
        Session root.
    n_voc (int)
        Number of USV rows in the summary CSV.

    Returns
    -------
    sl_dir (pathlib.Path)
        The `audio/sound_localization` directory.
    """

    video_track = tmp_path / "video" / "track"
    video_track.mkdir(parents=True)
    with h5py.File(video_track / "20230101_points3d_translated_rotated_metric.h5", "w") as f:
        f.create_dataset("track_names", data=np.array([b"M", b"F"]))

    audio_dir = tmp_path / "audio"
    audio_dir.mkdir()
    pls.DataFrame({
        "start":    [0.1 * i for i in range(n_voc)],
        "stop":     [0.1 * i + 0.05 for i in range(n_voc)],
        "duration": [0.05] * n_voc,
    }).write_csv(audio_dir / "sess_usv_summary.csv")

    sl_dir = audio_dir / "sound_localization"
    sl_dir.mkdir()
    return sl_dir


def test_run_vocalocator_ssl_no_calibration_file_returns_early(
    tmp_path, processing_settings, mocker,
):
    """
    Description
    -----------
    With no ``*cal*.npz`` in the model directory, the ``StopIteration`` from
    ``next(...)`` must become a RuntimeError raised before any attempt to read
    model predictions or launch the inference subprocess.

    Parameters
    ----------
    tmp_path (pathlib.Path)
        Per-test temp directory used as the session root.
    processing_settings (dict)
        Package processing-settings fixture.
    mocker (pytest_mock.MockerFixture)
        Used to no-op ``smart_wait`` and to spy on ``subprocess.run``.

    Returns
    -------
    None
    """

    mocker.patch("usv_playpen.processing.assign_vocalizations.smart_wait")
    _build_ssl_common(tmp_path)
    model_dir = tmp_path / "model"
    model_dir.mkdir()  # intentionally empty -> no cal npz
    processing_settings["vocalocator"]["vcl_model_directory"] = str(model_dir)

    run_mock = mocker.patch(
        "usv_playpen.processing.assign_vocalizations.subprocess.run",
        return_value=MagicMock(returncode=0),
    )
    messages: list[str] = []
    voc = _make_vocalocator(tmp_path, processing_settings)
    voc.message_output = messages.append
    with pytest.raises(RuntimeError, match="No calibration NPZ"):
        voc.run_vocalocator_ssl()

    assert run_mock.call_count == 0, "subprocess should not run without a cal file"


def test_run_vocalocator_ssl_full_path_writes_emitter_column(
    tmp_path, processing_settings, mocker,
):
    """
    Description
    -----------
    With a calibration NPZ present and the inference subprocess mocked,
    ``run_vocalocator_ssl`` must read ``model_predictions.npz``, map per-USV
    assignment indices to track names (``-1`` -> unassigned), write the
    ``emitter`` column back to the USV-summary CSV, and update the session
    metadata.

    Parameters
    ----------
    tmp_path (pathlib.Path)
        Per-test temp directory used as the session root.
    processing_settings (dict)
        Package processing-settings fixture.
    mocker (pytest_mock.MockerFixture)
        Used to no-op ``smart_wait``, stub the inference subprocess, and
        patch the metadata load / save helpers.

    Returns
    -------
    None
    """

    mocker.patch("usv_playpen.processing.assign_vocalizations.smart_wait")
    sl_dir = _build_ssl_common(tmp_path, n_voc=3)

    model_dir = tmp_path / "model"
    model_dir.mkdir()
    np.savez(model_dir / "arena_cal.npz", dummy=np.zeros(1))
    processing_settings["vocalocator"]["vcl_model_directory"] = str(model_dir)

    # assignments: voc0 -> M(0), voc1 -> F(1), voc2 -> unassigned(-1)
    np.savez(sl_dir / "model_predictions.npz", assignments=np.array([0, 1, -1]))

    mocker.patch(
        "usv_playpen.processing.assign_vocalizations.subprocess.run",
        return_value=MagicMock(returncode=0),
    )
    metadata = {"Session": {}, "Subjects": [{"subject_id": "M"}, {"subject_id": "F"}]}
    meta_path = tmp_path / "sess_metadata.yaml"
    mocker.patch(
        "usv_playpen.processing.assign_vocalizations.load_session_metadata",
        return_value=(metadata, meta_path),
    )
    save_mock = mocker.patch(
        "usv_playpen.processing.assign_vocalizations.save_session_metadata"
    )

    voc = _make_vocalocator(tmp_path, processing_settings)
    voc.run_vocalocator_ssl()

    out_df = pls.read_csv(str(tmp_path / "audio" / "sess_usv_summary.csv"))
    assert out_df["emitter"].to_list() == ["M", "F", None]
    assert metadata["Session"]["session_usv_assigned"] is True
    assert save_mock.call_count == 1


def test_are_points_in_conf_set_angle_binning():
    """
    Description
    -----------
    Lock the bin convention shared by the PDF grid built in `get_conf_sets_6d`
    and the lookup `are_points_in_conf_set` performs. Spatially, the PDF is
    sampled at the 100 grid coordinates `linspace(-dim/2, dim/2, 100)` per axis,
    so a query point is mapped to its nearest grid coordinate by digitizing
    against the 99 MIDPOINTS between adjacent grid coordinates. Angularly, the
    45-bin histogram has edges `linspace(-pi, pi, 46, endpoint=True)`, so
    head->nose yaw is digitized against those 46 edges (with the closed +pi
    right edge folded back into the last bin). A point is reported in-set iff
    the matching 4D-confidence-set cell is True, guarding against a future
    divergence of the two binnings (which would silently mis-assign
    vocalizations).

    Parameters
    ----------

    Returns
    -------
    None
    """

    arena = np.array([100.0, 100.0])
    points = np.zeros((1, 2, 3))
    points[0, 0, :2] = [10.0, 20.0]   # nose (node 0)
    points[0, 1, :2] = [0.0, 0.0]     # head (node 1)

    # replicate exactly the indexing are_points_in_conf_set performs
    yaw = np.arctan2(20.0, 10.0)
    y_grid = np.linspace(-50.0, 50.0, 100)
    x_grid = np.linspace(-50.0, 50.0, 100)
    y_bins = 0.5 * (y_grid[1:] + y_grid[:-1])
    x_bins = 0.5 * (x_grid[1:] + x_grid[:-1])
    angle_bins = np.linspace(-np.pi, np.pi, 46, endpoint=True)
    y_idx = int(np.digitize(20.0, y_bins))
    x_idx = int(np.digitize(10.0, x_bins))
    a_idx = int(np.clip(np.digitize(yaw, angle_bins) - 1, 0, angle_bins.shape[0] - 2))
    assert 0 <= a_idx <= 44

    conf = np.zeros((1, 100, 100, 45), dtype=bool)
    conf[0, y_idx, x_idx, a_idx] = True
    assert bool(are_points_in_conf_set(conf, points, arena, grid_resolution=(100, 100), n_angle_bins=46)[0]) is True

    conf[0, y_idx, x_idx, a_idx] = False
    assert bool(are_points_in_conf_set(conf, points, arena, grid_resolution=(100, 100), n_angle_bins=46)[0]) is False


def test_are_points_in_conf_set_honors_grid_resolution():
    """
    Description
    -----------
    ``are_points_in_conf_set`` must sample the confidence set on the supplied
    ``grid_resolution`` / ``n_angle_bins`` rather than a hard-coded 100x100x46,
    so a smaller configured grid is indexed consistently (this is the same
    settings value ``get_conf_sets_6d`` builds the sets on).

    Parameters
    ----------

    Returns
    -------
    None
    """

    arena = np.array([100.0, 100.0])
    points = np.zeros((1, 2, 3))
    points[0, 0, :2] = [10.0, 20.0]   # nose (node 0)
    points[0, 1, :2] = [0.0, 0.0]     # head (node 1)

    grid_resolution = (10, 10)
    n_angle_bins = 8

    yaw = np.arctan2(20.0, 10.0)
    y_grid = np.linspace(-50.0, 50.0, grid_resolution[1])
    x_grid = np.linspace(-50.0, 50.0, grid_resolution[0])
    y_bins = 0.5 * (y_grid[1:] + y_grid[:-1])
    x_bins = 0.5 * (x_grid[1:] + x_grid[:-1])
    angle_bins = np.linspace(-np.pi, np.pi, n_angle_bins, endpoint=True)
    y_idx = int(np.digitize(20.0, y_bins))
    x_idx = int(np.digitize(10.0, x_bins))
    a_idx = int(np.clip(np.digitize(yaw, angle_bins) - 1, 0, angle_bins.shape[0] - 2))

    conf = np.zeros((1, grid_resolution[1], grid_resolution[0], n_angle_bins - 1), dtype=bool)
    conf[0, y_idx, x_idx, a_idx] = True
    assert bool(are_points_in_conf_set(
        conf, points, arena, grid_resolution=grid_resolution, n_angle_bins=n_angle_bins,
    )[0]) is True


def test_shipped_assign_vocalizations_block_schema():
    """The confidence-set hyperparameters are read from the shipped
    ``assign_vocalizations`` block of ``processing_settings.json`` rather than
    hard-coded, so the block must expose the expected keys with sane types."""

    settings_traversable = importlib.resources.files("usv_playpen").joinpath(
        "_parameter_settings", "processing_settings.json"
    )
    block = json.loads(settings_traversable.read_text())["assign_vocalizations"]
    assert set(block) >= {
        "temperature", "grid_resolution", "n_angle_bins",
        "n_samples", "confidence_level", "angle_pdf_seed",
    }
    assert len(block["grid_resolution"]) == 2
    assert 0.0 <= float(block["confidence_level"]) <= 1.0


def test_phase4_all_zero_window_fails_loud(tmp_path, processing_settings, mocker):
    """A truncated/corrupt concatenated mmap (all-zero audio where DAS detected
    USVs) must raise, not silently classify real USVs as noise."""
    _make_summary_fixture(tmp_path, n_usv=3, channels=("ch01", "ch02"))
    # Zero the entire mmap: DAS detections exist but the concatenated audio has
    # no content at their windows (the truncated-write failure signature).
    mmap_file = next((tmp_path / "audio" / "hpss_filtered").glob("*.mmap"))
    n_samples = int(mmap_file.name.split("_")[-3])
    n_ch = int(mmap_file.name.split("_")[-2])
    np.zeros((n_samples, n_ch), dtype=np.int16).tofile(mmap_file)

    mocker.patch("usv_playpen.processing.das_inference.smart_wait")
    mocker.patch("usv_playpen.processing.das_inference.load_session_metadata",
                 return_value=(None, None))
    mocker.patch("usv_playpen.processing.das_inference.save_session_metadata")

    fmv = FindMouseVocalizations(
        root_directory=str(tmp_path),
        input_parameter_dict=processing_settings,
        message_output=lambda *_a, **_kw: None,
    )
    with pytest.raises(ValueError, match="All-zero audio window"):
        fmv.summarize_das_findings()


# repair_seam_snapped_boundaries — seam-ladder detection + snippet repair


def test_ladder_gap_leading_stops_exact_fingerprint_detected():
    """A gap of exactly k*stride+1 samples is the legacy seam fingerprint and
    must be flagged; the leading segment's stop time is returned."""
    fs, stride = 250000, 8128
    starts = np.array([0.1, (37625 + 2 * stride + 1) / fs, 1.0])
    stops = np.array([37625 / fs, 0.9, 1.05])
    leading = _ladder_gap_leading_stops(
        start_seconds=starts, stop_seconds=stops, sampling_rate=fs,
        stride_samples=stride, tolerance_samples=2, max_rung=6,
    )
    assert leading.tolist() == [37625 / fs]


def test_ladder_gap_leading_stops_rejects_off_ladder_and_high_rungs():
    """Gaps off the sample-exact ladder, or beyond max_rung, are not flagged."""
    fs, stride = 250000, 8128
    # off-ladder by 118 samples at rung 2
    starts_off = np.array([0.1, (37625 + 2 * stride + 119) / fs])
    stops_off = np.array([37625 / fs, 0.9])
    assert len(_ladder_gap_leading_stops(starts_off, stops_off, fs, stride, 2, 6)) == 0
    # exact ladder but rung 7 > max_rung 6
    starts_high = np.array([0.1, (37625 + 7 * stride + 1) / fs])
    assert len(_ladder_gap_leading_stops(starts_high, stops_off, fs, stride, 2, 6)) == 0


def test_ladder_gap_leading_stops_empty_and_single_input():
    """Fewer than two segments cannot form a gap; the result is empty."""
    fs, stride = 250000, 8128
    empty = np.empty(0, dtype=float)
    assert len(_ladder_gap_leading_stops(empty, empty, fs, stride, 2, 6)) == 0
    one = np.array([0.1])
    assert len(_ladder_gap_leading_stops(one, one + 0.05, fs, stride, 2, 6)) == 0


def test_repaired_facing_edges_outward_recovery_and_inward_clamp():
    """The re-detection extends edges outward into the recorded gap; an inward
    suggestion (snippet channel heard less than the merge) clamps to the
    recorded boundary because the seam artifact only ever clips edges."""
    # snippet-relative segments: call1 0.050-0.101, call2 0.156-0.210
    ann_starts = np.array([0.050, 0.156])
    ann_stops = np.array([0.101, 0.210])
    edges = _repaired_facing_edges(
        annotation_starts=ann_starts, annotation_stops=ann_stops,
        snippet_offset=0.05, stop_first=0.150, start_second=0.214,
        mid_first=0.125, mid_second=0.237, max_boundary_shift=0.034,
    )
    assert edges is not None
    new_stop_first, new_start_second = edges
    assert new_stop_first == pytest.approx(0.151)   # outward by 1 ms
    assert new_start_second == pytest.approx(0.206)  # outward by 8 ms
    # inward suggestion on both edges -> both clamp to recorded values
    edges_clamped = _repaired_facing_edges(
        annotation_starts=np.array([0.050, 0.170]),
        annotation_stops=np.array([0.090, 0.210]),
        snippet_offset=0.05, stop_first=0.150, start_second=0.214,
        mid_first=0.125, mid_second=0.237, max_boundary_shift=0.034,
    )
    assert edges_clamped == (0.150, 0.214)


def test_repaired_facing_edges_joined_or_missing_returns_none():
    """A re-detection that joins both USVs into one segment, or misses a
    USV's midpoint entirely, is unrepairable and returns None."""
    # one segment spans both midpoints -> joined
    assert _repaired_facing_edges(
        annotation_starts=np.array([0.050]), annotation_stops=np.array([0.210]),
        snippet_offset=0.05, stop_first=0.150, start_second=0.214,
        mid_first=0.125, mid_second=0.237, max_boundary_shift=0.034,
    ) is None
    # second USV undetected
    assert _repaired_facing_edges(
        annotation_starts=np.array([0.050]), annotation_stops=np.array([0.101]),
        snippet_offset=0.05, stop_first=0.150, start_second=0.214,
        mid_first=0.125, mid_second=0.237, max_boundary_shift=0.034,
    ) is None


def test_repaired_facing_edges_cap_rejects_oversized_shift():
    """An outward correction larger than max_boundary_shift is rejected."""
    assert _repaired_facing_edges(
        annotation_starts=np.array([0.050, 0.120]),
        annotation_stops=np.array([0.101, 0.210]),
        snippet_offset=0.05, stop_first=0.150, start_second=0.214,
        mid_first=0.125, mid_second=0.237, max_boundary_shift=0.034,
    ) is None  # onset recovery would be 44 ms > 34 ms cap


def test_repaired_facing_edges_rejects_edges_that_would_overlap():
    """Each edge is clamped outward on its own, so a re-detection whose trailing segment starts inside the
    leading USV's recorded extent would give the second USV a start before the first USV's stop; such a
    pair is rejected (None) rather than written as two overlapping USVs."""
    assert _repaired_facing_edges(
        annotation_starts=np.array([0.10, 0.195]), annotation_stops=np.array([0.19, 0.40]),
        snippet_offset=0.8, stop_first=1.000, start_second=1.0164,
        mid_first=0.95, mid_second=1.0582, max_boundary_shift=0.034,
    ) is None


def _make_seam_repair_fixture(tmp_path: Path, with_ladder: bool = True) -> Path:
    """Builds the on-disk inputs repair_seam_snapped_boundaries expects:

    1. <root>/audio/<sess>_usv_summary.csv — three USVs; the first pair's gap
       is 64 ms (inside the rung-2 width gate), the second pair's gap is far
       off any rung. An extra `qlvm1` column stands in for enrichment columns
       that the atomic rewrite must preserve.
    2. <root>/audio/das_annotations/ — one m_ch01 CSV whose first gap is
       exactly 2*8128+1 samples (the seam fingerprint) when `with_ladder`,
       or 118 samples off it when not; plus a noise row.
    3. <root>/audio/hpss_filtered/ — a real 0.4 s zeros WAV at 250 kHz for the
       sampling-rate probe and the snippet excision.
    """
    fs, stride = 250000, 8128
    audio_dir = tmp_path / "audio"
    annot_dir = audio_dir / "das_annotations"
    hpss_dir = audio_dir / "hpss_filtered"
    annot_dir.mkdir(parents=True)
    hpss_dir.mkdir(parents=True)

    pls.DataFrame({
        "usv_id": ["0000", "0001", "0002"],
        "start": [0.100, 0.214, 0.500],
        "stop": [0.150, 0.260, 0.520],
        "duration": [0.050, 0.046, 0.020],
        "emitter": ["m1", "m1", "m1"],
        "qlvm1": [0.11, 0.22, 0.33],
    }).write_csv(audio_dir / f"{tmp_path.name}_usv_summary.csv")

    raw_stop_first = 37625 / fs  # 0.1505 s, within 0.5 ms of the merged stop
    gap_samples = 2 * stride + 1 if with_ladder else 2 * stride + 119
    pls.DataFrame({
        "start_seconds": [0.0995, (37625 + gap_samples) / fs, 0.5],
        "stop_seconds": [raw_stop_first, 0.2605, 0.52],
        "name": ["call", "call", "call"],
    }).write_csv(annot_dir / "m_250716104250_ch01_cropped_to_video_hpss_filtered_annotations.csv")

    sf.write(
        file=str(hpss_dir / "m_250716104250_ch01_cropped_to_video_hpss_filtered.wav"),
        data=np.zeros(int(0.4 * fs), dtype=np.int16),
        samplerate=fs,
        subtype="PCM_16",
    )
    return tmp_path


def test_seam_repair_corrects_flagged_pair_and_preserves_columns(
    processing_settings, tmp_path, mocker
):
    """Happy path: the seam-snapped pair is flagged (width gate + raw ladder
    corroboration), one das predict runs on the snippet folder, the facing
    edges move outward per the re-detection, durations follow, enrichment
    columns survive the atomic rewrite, a report is written, and the snippet
    folder is cleaned up."""
    _make_seam_repair_fixture(tmp_path, with_ladder=True)
    snippet_dir = tmp_path / "audio" / "seam_repair_snippets"

    def _fake_wait(**_kwargs):
        """Stand in for ``wait_for_subprocesses``: write the snippet annotation CSV
        the real das predict run would produce and report a zero exit code."""
        # stand in for das predict on the snippet folder: recover 1 ms of
        # USV-1 tail and 8 ms of USV-2 onset (snippet offset is 0.050 s)
        pls.DataFrame({
            "start_seconds": [0.050, 0.156],
            "stop_seconds": [0.101, 0.210],
            "name": ["call", "call"],
        }).write_csv(snippet_dir / "pair00000_annotations.csv")
        return [0]

    mocker.patch("usv_playpen.processing.das_inference.smart_wait")
    popen_mock = mocker.patch(
        "usv_playpen.processing.das_inference.subprocess.Popen",
        return_value=MagicMock(returncode=0),
    )
    mocker.patch(
        "usv_playpen.processing.das_inference.wait_for_subprocesses",
        side_effect=_fake_wait,
    )

    fmv = FindMouseVocalizations(
        root_directory=str(tmp_path),
        input_parameter_dict=processing_settings,
        message_output=lambda *_a, **_kw: None,
    )
    fmv.repair_seam_snapped_boundaries()

    argv = popen_mock.call_args.kwargs["args"]
    assert argv[:4] == [sys.executable, "-m", "das.cli", "predict"]
    assert argv[argv.index("--data-dir") + 1] == str(snippet_dir)
    assert argv[argv.index("--output-dir") + 1] == str(snippet_dir)
    assert argv[argv.index("--batch-size") + 1] == str(
        processing_settings["usv_inference"]["FindMouseVocalizations"]["das_command_line_inference"]["das_batch_size"]
    )
    df = pls.read_csv(
        str(tmp_path / "audio" / f"{tmp_path.name}_usv_summary.csv"),
        schema_overrides={"usv_id": pls.String},
    )
    assert df["stop"][0] == pytest.approx(0.151)
    assert df["start"][1] == pytest.approx(0.206)
    assert df["duration"][0] == pytest.approx(0.051)
    assert df["duration"][1] == pytest.approx(0.054)
    # untouched row and enrichment columns preserved
    assert df["start"][2] == pytest.approx(0.500)
    assert df["usv_id"].to_list() == ["0000", "0001", "0002"]
    assert df["qlvm1"].to_list() == pytest.approx([0.11, 0.22, 0.33])
    assert df["emitter"].to_list() == ["m1", "m1", "m1"]
    report = json.loads((tmp_path / "audio" / f"{tmp_path.name}_seam_repair_report.json").read_text())
    assert report["n_flagged"] == 1
    assert report["n_repaired"] == 1
    assert report["pairs"][0]["outcome"] == "repaired"
    assert not snippet_dir.exists()


def test_seam_repair_routes_subprocess_messages_to_message_output(
    processing_settings, tmp_path, mocker
):
    """Regression: the seam-repair ``wait_for_subprocesses`` wait did not pass
    ``message_output``, so its progress / failure lines went to the built-in
    print() instead of the GUI / CLI logger. The wait must receive the
    instance's own ``message_output``."""
    _make_seam_repair_fixture(tmp_path, with_ladder=True)
    wait_kwargs: list[dict] = []

    def _fake_wait(**kwargs):
        """Record the wait's keyword arguments and report a zero exit code
        (no snippet annotations are written, so every pair is ``no_change``)."""
        wait_kwargs.append(kwargs)
        return [0]

    mocker.patch("usv_playpen.processing.das_inference.smart_wait")
    mocker.patch(
        "usv_playpen.processing.das_inference.subprocess.Popen",
        return_value=MagicMock(returncode=0),
    )
    mocker.patch(
        "usv_playpen.processing.das_inference.wait_for_subprocesses",
        side_effect=_fake_wait,
    )

    msgs: list = []
    fmv = FindMouseVocalizations(
        root_directory=str(tmp_path),
        input_parameter_dict=processing_settings,
        message_output=msgs.append,
    )
    fmv.repair_seam_snapped_boundaries()

    assert len(wait_kwargs) == 1
    assert "message_output" in wait_kwargs[0]
    assert wait_kwargs[0]["message_output"] is fmv.message_output


def test_seam_repair_no_ladder_is_a_noop_without_subprocess(
    processing_settings, tmp_path, mocker
):
    """Without the microsecond-exact raw fingerprint, the width-gate pair is
    not corroborated: no das run, the summary is byte-identical, and the
    report records zero flags."""
    _make_seam_repair_fixture(tmp_path, with_ladder=False)
    summary_path = tmp_path / "audio" / f"{tmp_path.name}_usv_summary.csv"
    before = summary_path.read_text()

    mocker.patch("usv_playpen.processing.das_inference.smart_wait")
    popen_mock = mocker.patch(
        "usv_playpen.processing.das_inference.subprocess.Popen",
        return_value=MagicMock(returncode=0),
    )

    fmv = FindMouseVocalizations(
        root_directory=str(tmp_path),
        input_parameter_dict=processing_settings,
        message_output=lambda *_a, **_kw: None,
    )
    fmv.repair_seam_snapped_boundaries()

    assert popen_mock.call_count == 0
    assert summary_path.read_text() == before
    report = json.loads((tmp_path / "audio" / f"{tmp_path.name}_seam_repair_report.json").read_text())
    assert report["n_flagged"] == 0


def test_summarize_das_findings_gates_seam_repair_on_settings_bool(
    processing_settings, tmp_path, mocker
):
    """summarize_das_findings invokes the repair when seam_repair_bool is true
    and skips it when false."""
    _make_summary_fixture(tmp_path, n_usv=3, channels=("ch01", "ch02"))

    mocker.patch("usv_playpen.processing.das_inference.smart_wait")
    mocker.patch("usv_playpen.processing.das_inference.load_session_metadata",
                 return_value=(None, None))
    mocker.patch("usv_playpen.processing.das_inference.save_session_metadata")
    repair_mock = mocker.patch.object(FindMouseVocalizations, "repair_seam_snapped_boundaries")

    settings_on = json.loads(json.dumps(processing_settings))
    settings_on["usv_inference"]["FindMouseVocalizations"]["summarize_das_findings"]["seam_repair_bool"] = True
    fmv = FindMouseVocalizations(
        root_directory=str(tmp_path),
        input_parameter_dict=settings_on,
        message_output=lambda *_a, **_kw: None,
    )
    fmv.summarize_das_findings()
    assert repair_mock.call_count == 1

    settings_off = json.loads(json.dumps(processing_settings))
    settings_off["usv_inference"]["FindMouseVocalizations"]["summarize_das_findings"]["seam_repair_bool"] = False
    fmv_off = FindMouseVocalizations(
        root_directory=str(tmp_path),
        input_parameter_dict=settings_off,
        message_output=lambda *_a, **_kw: None,
    )
    fmv_off.summarize_das_findings()
    assert repair_mock.call_count == 1


def test_greedy_merge_segments_unions_overlapping_and_separates_disjoint():
    """_greedy_merge_segments unions overlapping segments and keeps disjoint ones apart."""
    segments = [(0.0, 0.1, 'ch01'), (0.05, 0.2, 'ch02'), (0.5, 0.6, 'ch01')]
    merged = _greedy_merge_segments(segments)
    assert len(merged) == 2
    assert merged[0]['start'] == 0.0
    assert merged[0]['stop'] == 0.2
    assert merged[0]['chs_detected'] == {'ch01', 'ch02'}
    assert len(merged[0]['segments']) == 2
    assert merged[1]['start'] == 0.5
    assert merged[1]['stop'] == 0.6


def test_consensus_remerge_recovers_usvs_masked_by_one_channel():
    """One channel fusing a run of USVs must not dictate the merged boundary."""
    segments = []
    for index in range(4):
        start = 0.30 * index
        for channel in (f'ch{n:02d}' for n in range(1, 6)):
            segments.append((start, start + 0.06, channel))
    segments.append((0.0, 0.96, 'ch06'))          # the lone fused detection
    merged = _greedy_merge_segments(sorted(segments, key=lambda seg: seg[0]))
    assert len(merged) == 1
    assert merged[0]['stop'] - merged[0]['start'] > 0.9

    corrected, n_split = _remerge_from_consensus(
        merged, min_duration_s=0.25, span_factor=2.0,
        max_dissenting_channels=2, min_agreeing_channels=3, max_depth=4,
        min_gap_s=0.0,
    )
    assert n_split == 1
    assert len(corrected) == 4
    assert all(sub['stop'] - sub['start'] < 0.1 for sub in corrected)
    # the set-aside channel spans every sub-interval, so it stays credited
    assert all('ch06' in sub['chs_detected'] for sub in corrected)


def test_consensus_remerge_leaves_agreed_long_intervals_alone():
    """A long interval every channel agrees on is not touched."""
    segments = [(0.0, 0.8, f'ch{n:02d}') for n in range(1, 7)]
    merged = _greedy_merge_segments(sorted(segments, key=lambda seg: seg[0]))
    corrected, n_split = _remerge_from_consensus(
        merged, min_duration_s=0.25, span_factor=2.0,
        max_dissenting_channels=2, min_agreeing_channels=3, max_depth=4,
        min_gap_s=0.0,
    )
    assert n_split == 0
    assert len(corrected) == 1
    assert corrected[0]['stop'] - corrected[0]['start'] == pytest.approx(0.8)


def test_consensus_remerge_ignores_short_intervals():
    """Ordinary-length intervals are never examined, whatever the channel spread."""
    segments = [(0.0, 0.02, 'ch01'), (0.0, 0.02, 'ch02'), (0.0, 0.02, 'ch03'),
                (0.0, 0.20, 'ch04')]
    merged = _greedy_merge_segments(sorted(segments, key=lambda seg: seg[0]))
    corrected, n_split = _remerge_from_consensus(
        merged, min_duration_s=0.25, span_factor=2.0,
        max_dissenting_channels=2, min_agreeing_channels=3, max_depth=4,
        min_gap_s=0.0,
    )
    assert n_split == 0
    assert len(corrected) == 1


def test_consensus_remerge_needs_enough_agreeing_channels():
    """With too few channels left after setting dissenters aside, nothing is changed."""
    segments = [(0.0, 0.06, 'ch01'), (0.30, 0.36, 'ch02'), (0.0, 0.96, 'ch03')]
    merged = _greedy_merge_segments(sorted(segments, key=lambda seg: seg[0]))
    corrected, n_split = _remerge_from_consensus(
        merged, min_duration_s=0.25, span_factor=2.0,
        max_dissenting_channels=2, min_agreeing_channels=3, max_depth=4,
        min_gap_s=0.0,
    )
    assert n_split == 0
    assert len(corrected) == 1


def test_consensus_remerge_recurses_into_its_own_sub_intervals():
    """A channel fusing two USVs INSIDE a long interval is invisible to a single pass.

    Dissent is judged against the median longest-segment of the WHOLE interval, so a
    channel bridging only two adjacent USVs does not stand out when the interval also
    contains a genuinely long USV that lifts that median. Observed in 20240311_143803
    at 300.816 s: a 779 ms interval with a 96 ms median, where the channels fusing two
    30-40 ms USVs sat at 102-107 ms -- 1.1x, nowhere near the threshold. Re-testing
    each sub-interval against its own, much shorter, median is what exposes them.

    The fixture reproduces that shape: a long 300 ms USV every channel agrees on lifts
    the parent median, so the channel fusing the final close pair (110 ms) reads as
    ordinary at the top level and only becomes an outlier once the sub-interval is
    judged on its own.
    """
    segments = []
    for channel in (f'ch{n:02d}' for n in range(1, 8)):
        segments.append((0.00, 0.30, channel))        # the long USV, lifts the median
        segments.append((0.50, 0.55, channel))
        segments.append((0.80, 0.85, channel))
        segments.append((1.10, 1.15, channel))        # the close pair, 20 ms apart:
        segments.append((1.17, 1.22, channel))        # above the segmenter's own floor
    segments.append((0.00, 1.22, 'ch08'))             # spans everything -> pass-1 dissenter
    segments.append((1.10, 1.22, 'ch09'))             # fuses only the close pair
    segments.sort(key=lambda seg: seg[0])
    merged = _greedy_merge_segments(segments)
    assert len(merged) == 1

    shallow, _ = _remerge_from_consensus(_greedy_merge_segments(segments),
                                         0.08, 2.0, 2, 3, max_depth=0, min_gap_s=0.015)
    deep, _ = _remerge_from_consensus(_greedy_merge_segments(segments),
                                      0.08, 2.0, 2, 3, max_depth=4, min_gap_s=0.015)
    assert len(shallow) == 4, "one pass cannot separate the close pair"
    assert len(deep) == 5, "recursion separates it"


def test_consensus_remerge_credits_an_outer_dissenter_on_pieces_cut_deeper():
    """A channel set aside at the top level is credited in ``chs_detected`` on every final piece its own
    segment covers, including the pieces a deeper level cuts: the deeper level rebuilds its pieces from
    segments that never held the outer dissenter's segment, so the credit must be applied after the
    recursion, not only to the top-level sub-intervals.

    The fixture is the nested one above: ch08 spans everything and is set aside at the top level; the
    close pair is separated only one level down, where ch09 is set aside.
    """
    segments = []
    for channel in (f'ch{n:02d}' for n in range(1, 8)):
        segments.append((0.00, 0.30, channel))
        segments.append((0.50, 0.55, channel))
        segments.append((0.80, 0.85, channel))
        segments.append((1.10, 1.15, channel))
        segments.append((1.17, 1.22, channel))
    segments.append((0.00, 1.22, 'ch08'))
    segments.append((1.10, 1.22, 'ch09'))
    segments.sort(key=lambda seg: seg[0])

    deep, _ = _remerge_from_consensus(_greedy_merge_segments(segments),
                                      0.08, 2.0, 2, 3, max_depth=4, min_gap_s=0.015)
    assert len(deep) == 5
    assert all('ch08' in piece['chs_detected'] for piece in deep)
    assert [len(piece['chs_detected']) for piece in deep] == [8, 8, 8, 9, 9]


def test_consensus_remerge_preserves_the_outer_boundaries():
    """Only internal cuts come from the consensus; the outer edges stay the union's.

    Setting a channel aside for the split also removes its contribution to the
    interval's own start and stop, and that contribution is the faint onset or offset
    only the nearest microphone registered -- exactly what the union exists to keep.
    Measured before this was fixed: 20250919_145712 at 100.059 s lost 11.2 ms off its
    start, and 20240311_143803 at 1102.237 s lost 27.1 ms off its end.
    """
    segments = []
    for start in (0.10, 0.40, 0.70):
        for channel in (f'ch{n:02d}' for n in range(1, 6)):
            segments.append((start, start + 0.05, channel))
    segments.append((0.00, 0.90, 'ch06'))          # alone in carrying both outer edges
    segments.sort(key=lambda seg: seg[0])
    merged = _greedy_merge_segments(segments)
    union_start, union_stop = merged[0]['start'], merged[0]['stop']

    corrected, n_split = _remerge_from_consensus(merged, 0.08, 2.0, 2, 3, max_depth=4, min_gap_s=0.0)
    assert n_split >= 1
    assert corrected[0]['start'] == pytest.approx(union_start)
    assert corrected[-1]['stop'] == pytest.approx(union_stop)


def test_summarize_rejects_implausibly_long_intervals(processing_settings, tmp_path, mocker):
    """An interval longer than max_usv_duration_s never reaches the noise checks.

    Phase 4 asks whether a detection correlates across channels, which broadband
    noise does perfectly well: 20240229_163242 carried six "USVs" with a median
    duration of 3,074 ms on all 24 channels and every one survived it. Duration is
    the discriminator those checks cannot supply.
    """
    _make_summary_fixture(tmp_path, n_usv=3, channels=("ch01", "ch02"))
    mocker.patch("usv_playpen.processing.das_inference.smart_wait")
    mocker.patch("usv_playpen.processing.das_inference.load_session_metadata",
                 return_value=(None, None))
    mocker.patch("usv_playpen.processing.das_inference.save_session_metadata")

    settings = json.loads(json.dumps(processing_settings))
    block = settings["usv_inference"]["FindMouseVocalizations"]["summarize_das_findings"]
    block["filter_putative_noise_bool"] = False
    block["max_usv_duration_bool"] = True
    block["max_usv_duration_s"] = 0.05          # below every fixture interval

    messages = []
    FindMouseVocalizations(
        root_directory=str(tmp_path),
        input_parameter_dict=settings,
        message_output=lambda *a, **_k: messages.append(" ".join(str(x) for x in a)),
    ).summarize_das_findings()
    assert any("Rejected" in m and "longer than" in m for m in messages), messages


def test_consensus_remerge_will_not_cut_at_a_gap_the_segmenter_could_not_make():
    """A cut needs a gap DAS itself could have produced.

    DAS runs with --segment-fillgap 0.015, so it closes any gap under 15 ms within a
    channel: over 221,522 within-channel gaps in six sessions, 99.87% are >= 15 ms.
    A finer gap in the merged output is manufactured by taking the union across
    channels and cutting it again, and left alone it puts boundaries inside USVs --
    20250928_172408 at 565.074 s was cut into 18 ms and 133 ms pieces divided by
    0.1 ms.
    """
    segments = []
    for channel in (f'ch{n:02d}' for n in range(1, 6)):
        segments.append((0.00, 0.05, channel))
        segments.append((0.055, 0.10, channel))       # 5 ms apart: below the floor
    segments.append((0.00, 0.10, 'ch06'))             # the dissenter spanning both
    segments.sort(key=lambda seg: seg[0])
    merged = _greedy_merge_segments(segments)

    _unfloored, _ = _remerge_from_consensus(_greedy_merge_segments(segments),
                                            0.08, 2.0, 2, 3, max_depth=4, min_gap_s=0.0)
    floored, _ = _remerge_from_consensus(_greedy_merge_segments(segments),
                                         0.08, 2.0, 2, 3, max_depth=4, min_gap_s=0.015)
    assert len(floored) == 1, "a 5 ms gap is finer than the segmenter's own resolution"
    assert floored[0]['start'] == pytest.approx(merged[0]['start'])
    assert floored[0]['stop'] == pytest.approx(merged[0]['stop'])


def _make_minimal_vocalocator_session(tmp_path, processing_settings):
    """
    Description
    -----------
    Lays out the smallest session tree both ``run_vocalocator`` and
    ``run_vocalocator_ssl`` need to reach their subprocess invocations: a
    3D track H5 (two track names) under ``video/``, a one-row USV summary
    CSV under ``audio/``, and a model directory holding exactly one
    ``calibration.npz``, which ``vocalocator.vcl_model_directory`` is
    pointed at.

    Parameters
    ----------
    tmp_path : pathlib.Path
        The session root directory.
    processing_settings : dict
        The processing settings; ``vocalocator.vcl_model_directory`` is
        rewritten in place.

    Returns
    -------
    model_dir : pathlib.Path
        The model directory the settings now point at.
    """
    audio_dir = tmp_path / "audio"
    (audio_dir / "sound_localization").mkdir(parents=True)
    video_dir = tmp_path / "video"
    video_dir.mkdir()
    with h5py.File(
        video_dir / "20230207213549_points3d_translated_rotated_metric.h5", "w"
    ) as f:
        f.create_dataset("track_names", data=np.array([b"M", b"F"]))
    pls.DataFrame({"usv_id": ["x"]}).write_csv(audio_dir / "x_usv_summary.csv")
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    np.savez(model_dir / "calibration.npz", x=np.array([0.0]))
    processing_settings["vocalocator"]["vcl_model_directory"] = str(model_dir)
    return model_dir


def test_run_vocalocator_assess_timeout_raises_runtime_error(
    tmp_path, processing_settings, mocker
):
    """
    Description
    -----------
    A ``vocalocator.assess`` subprocess that overruns the
    ``vocalocator.subprocess_timeout_hours`` budget stops
    ``run_vocalocator`` with a RuntimeError that names the budget in
    whole seconds and the killed command, chained from the
    ``TimeoutExpired``. The budget passed to ``subprocess.run`` is the
    setting converted to seconds (0.25 h -> 900 s), and no assessment
    output is read afterwards.

    Parameters
    ----------
    tmp_path : pathlib.Path
        The session root directory.
    processing_settings : dict
        The shipped processing settings.
    mocker : pytest_mock.MockerFixture
        Patches ``subprocess.run`` and ``smart_wait``.

    Returns
    -------
    None
    """
    _make_minimal_vocalocator_session(tmp_path, processing_settings)
    processing_settings["vocalocator"]["subprocess_timeout_hours"] = 0.25
    mocker.patch("usv_playpen.processing.assign_vocalizations.smart_wait")
    sub_run = mocker.patch(
        "usv_playpen.processing.assign_vocalizations.subprocess.run",
        side_effect=subprocess.TimeoutExpired(
            cmd=["conda", "run", "vocalocator.assess"], timeout=900.0
        ),
    )
    voc = _make_vocalocator(tmp_path, processing_settings)
    with pytest.raises(
        RuntimeError,
        match=r"^The vocalocator subprocess did not finish within 900 s and was killed: conda run vocalocator\.assess\.$",
    ) as excinfo:
        voc.run_vocalocator()
    assert isinstance(excinfo.value.__cause__, subprocess.TimeoutExpired)
    assert sub_run.call_count == 1
    assert sub_run.call_args.kwargs["timeout"] == 900.0
    assess_args = sub_run.call_args.kwargs["args"]
    assert assess_args[assess_args.index("-m") + 1] == "vocalocator.assess"
    assert not (
        tmp_path / "audio" / "sound_localization" / "assessment_assn.npy"
    ).exists()


def test_run_vocalocator_ssl_failed_subprocess_raises_runtime_error(
    tmp_path, processing_settings, mocker
):
    """
    Description
    -----------
    A ``vocalocatorssl`` subprocess that exits non-zero
    (``CalledProcessError``) stops ``run_vocalocator_ssl`` with a
    RuntimeError naming the exit code and the failed command, chained
    from the ``CalledProcessError``; the assignment subprocess never runs
    and the USV summary CSV keeps its original columns (no ``emitter``).

    Parameters
    ----------
    tmp_path : pathlib.Path
        The session root directory.
    processing_settings : dict
        The shipped processing settings.
    mocker : pytest_mock.MockerFixture
        Patches ``subprocess.run`` and ``smart_wait``.

    Returns
    -------
    None
    """
    _make_minimal_vocalocator_session(tmp_path, processing_settings)
    mocker.patch("usv_playpen.processing.assign_vocalizations.smart_wait")
    sub_run = mocker.patch(
        "usv_playpen.processing.assign_vocalizations.subprocess.run",
        side_effect=subprocess.CalledProcessError(
            returncode=3, cmd=["conda", "run", "vocalocatorssl"]
        ),
    )
    voc = _make_vocalocator(tmp_path, processing_settings)
    with pytest.raises(
        RuntimeError,
        match=r"^The vocalocator-ssl subprocess failed \(exit code 3\): conda run vocalocatorssl\.$",
    ) as excinfo:
        voc.run_vocalocator_ssl()
    assert isinstance(excinfo.value.__cause__, subprocess.CalledProcessError)
    assert sub_run.call_count == 1
    assert pls.read_csv(tmp_path / "audio" / "x_usv_summary.csv").columns == ["usv_id"]
