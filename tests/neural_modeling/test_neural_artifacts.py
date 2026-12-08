"""
@author: bartulem
Unit tests for ``usv_playpen.neural_modeling.neural_artifacts``.

Coverage: the merged per-unit file. The properties that matter are the ones the design turns on --
one analysis's section survives another analysis's write, provenance travels with the results (per
file and per section), and a payload is stored as given.
"""

from __future__ import annotations

import json
import pathlib

from usv_playpen.neural_modeling.neural_artifacts import (
    build_provenance,
    read_unit_artifact,
    section_is_current,
    unit_artifact_path,
    write_unit_section,
)

SETTINGS_PATH = (pathlib.Path(__file__).resolve().parents[2] / "src" / "usv_playpen"
                 / "_parameter_settings" / "neural_modeling_settings.json")
UNIT = {"unit_uid": "m1_20250101_imec0_cl0001", "mouse_id": "m1", "unit_id": "imec0_cl0001",
        "brain_area": "PAG", "courtship_sessions": ["a", "b"], "vocal_sessions": ["a"],
        "emitter_usvs_per_session": {"a": 500, "b": 3}}


def _settings() -> dict:
    """
    Description
    -----------
    Loads the shipped neural-modeling settings fresh from disk, so a test that mutates the dictionary
    cannot leak the change into another test.

    Parameters
    ----------
    None.

    Returns
    -------
    settings (dict)
        The parsed ``neural_modeling_settings.json``.
    """
    with SETTINGS_PATH.open() as handle:
        return json.load(handle)


class TestMergedFile:

    """The one-file-per-unit artifact: section merging, identity and provenance, and the file path."""
    def test_a_later_section_does_not_clobber_an_earlier_one(self, tmp_path):
        """The whole point of one file per unit: analyses run at different times, on different cohorts,
        and each must be able to write without destroying the others."""
        settings = _settings()
        write_unit_section(str(tmp_path), UNIT, "kinematic_encoding", {"quiet_p": 1e-6}, settings)
        write_unit_section(str(tmp_path), UNIT, "vocalization_identity", {"gain": 0.057}, settings)
        write_unit_section(str(tmp_path), UNIT, "vocal_occurrence", {"nats": 0.14}, settings)

        artifact = read_unit_artifact(str(tmp_path), UNIT["unit_uid"])
        assert artifact["kinematic_encoding"] == {"quiet_p": 1e-6}
        assert artifact["vocalization_identity"] == {"gain": 0.057}
        assert artifact["vocal_occurrence"] == {"nats": 0.14}

    def test_rewriting_a_section_replaces_only_that_section(self, tmp_path):
        """Rewriting one section must replace its payload while leaving the other sections intact, so a rerun of
        one analysis cannot erase another's results."""
        settings = _settings()
        write_unit_section(str(tmp_path), UNIT, "kinematic_encoding", {"quiet_p": 1e-6}, settings)
        write_unit_section(str(tmp_path), UNIT, "vocalization_identity", {"gain": 0.057}, settings)
        write_unit_section(str(tmp_path), UNIT, "vocalization_identity", {"gain": 0.061}, settings)

        artifact = read_unit_artifact(str(tmp_path), UNIT["unit_uid"])
        assert artifact["vocalization_identity"] == {"gain": 0.061}
        assert artifact["kinematic_encoding"] == {"quiet_p": 1e-6}

    def test_identity_and_provenance_travel_with_the_results(self, tmp_path):
        """A number without the configuration that produced it cannot be checked later."""
        write_unit_section(str(tmp_path), UNIT, "kinematic_encoding", {"quiet_p": 1e-6}, _settings())
        artifact = read_unit_artifact(str(tmp_path), UNIT["unit_uid"])

        assert artifact["identity"]["vocal_sessions"] == ["a"]
        assert artifact["identity"]["emitter_usvs_per_session"] == {"a": 500, "b": 3}
        assert set(artifact["provenance"]) == {"settings_sha256", "git_commit", "git_dirty",
                                               "package_version"}
        assert len(artifact["provenance"]["settings_sha256"]) == 64

    def test_the_settings_hash_moves_when_the_settings_do(self):
        """Changing a single setting (``fdr_q``) must change the stored settings hash, otherwise two runs with
        different configurations would be indistinguishable in the provenance."""
        settings = _settings()
        before = build_provenance(settings)["settings_sha256"]
        settings["inference"]["fdr_q"] = 0.1
        assert build_provenance(settings)["settings_sha256"] != before

    def test_a_missing_file_reads_as_empty_rather_than_raising(self, tmp_path):
        """Reading a unit that was never written must return an empty dict, so the first write and any reader of
        an unanalyzed unit do not need a special case."""
        assert read_unit_artifact(str(tmp_path), "nobody") == {}

    def test_the_path_is_named_for_the_unit(self, tmp_path):
        """The artifact path must be ``<unit_uid>.pkl``, so a unit's results are found by its identifier alone."""
        assert unit_artifact_path(str(tmp_path), "u1").name == "u1.pkl"


class TestPayloadsAreStoredAsGiven:
    """A section's payload is stored exactly as the analysis built it."""

    def test_p_values_and_metrics_are_stored_unchanged(self, tmp_path):
        """Plain p-values and metrics must be stored unchanged, since they are the numbers a later cohort
        correction reads."""
        write_unit_section(str(tmp_path), UNIT, "kinematic_encoding",
                           {"quiet_p": 1e-6, "quiet_d2": 0.15, "transfer_slope": 0.44}, _settings())
        assert read_unit_artifact(str(tmp_path), UNIT["unit_uid"])["kinematic_encoding"]["quiet_d2"] == 0.15

    def test_nested_per_session_data_is_stored_unchanged(self, tmp_path):
        """The kinematic encoding stores every vocal frame's 0/1 spike labels as `labels`, nested inside a list
        of per-session records; nested data must come back as written."""
        payload = {"transfer_per_session": [{"labels": [0.0, 1.0, 0.0], "auroc": 0.6}]}
        write_unit_section(str(tmp_path), UNIT, "kinematic_encoding", payload, _settings())
        stored = read_unit_artifact(str(tmp_path), UNIT["unit_uid"])["kinematic_encoding"]
        assert stored["transfer_per_session"][0]["labels"] == [0.0, 1.0, 0.0]


class TestSectionProvenance:
    """Each section records the settings it was written under, so a resumed run can tell what is current."""

    def test_a_section_written_under_these_settings_is_current(self, tmp_path):
        """A section just written is current under the settings it was written with."""
        settings = _settings()
        write_unit_section(str(tmp_path), UNIT, "vocal_occurrence", {"p": 0.01}, settings)
        assert section_is_current(read_unit_artifact(str(tmp_path), UNIT["unit_uid"]), "vocal_occurrence", settings)

    def test_a_section_written_under_other_settings_is_not_current(self, tmp_path):
        """A later write under new settings must not make an earlier section look current: the file-level
        provenance names only the last writer, the per-section record names each."""
        old, new = _settings(), _settings()
        new["inference"]["shuffle_seed"] = int(new["inference"]["shuffle_seed"]) + 1
        write_unit_section(str(tmp_path), UNIT, "vocal_occurrence", {"p": 0.01}, old)
        write_unit_section(str(tmp_path), UNIT, "vocal_gating", {"ran": False}, new)
        artifact = read_unit_artifact(str(tmp_path), UNIT["unit_uid"])
        assert not section_is_current(artifact, "vocal_occurrence", new)
        assert section_is_current(artifact, "vocal_gating", new)

    def test_a_missing_section_or_record_is_not_current(self):
        """No section, or a section from before per-section provenance, must be recomputed."""
        settings = _settings()
        assert not section_is_current({}, "vocal_occurrence", settings)
        assert not section_is_current({"vocal_occurrence": {"p": 0.01}}, "vocal_occurrence", settings)
