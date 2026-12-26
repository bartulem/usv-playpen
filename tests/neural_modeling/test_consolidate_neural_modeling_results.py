"""
@author: bartulem
Unit tests for ``usv_playpen.neural_modeling.consolidate_neural_modeling_results``.

Coverage: reading one unit's p-values with every way a test can be missing (the two gating families
among them), the false-discovery procedures, the transfer state, the category rules (including that a
missing test is neither a pass nor a failure, that a Transformer OR is the intersection of the corrected
quiet and nested passes and outranks a gating pass, that a Transformer AND needs the interaction to beat
the main effect of the input the unit is otherwise tuned to, that a gating pass alone names no category,
and that the transfer decides nothing), and the cohort consolidation -- correction within each area or pooled, the
exclusion of single-session units and of whole recording days, the report's floor requirements,
exclusion counts, transformation branches and transfer states, a group left with nothing to correct --
and the command line, which re-keys every unit's brain area from the catalog (the manifest's label kept
beside it, the re-key reported), writes the cohort table and report, never reads the files of an excluded
day, and warns when the unit files disagree on their settings.
"""

from __future__ import annotations

import pickle
import sys

import numpy as np
import polars as pls
import pytest

from usv_playpen.neural_modeling import (
    consolidate_neural_modeling_results as consolidation,
)
from usv_playpen.neural_modeling.consolidate_neural_modeling_results import (
    CATEGORIES,
    TESTS,
    TRANSFER_STATES,
    TRANSFORMATION_BRANCHES,
    classify_unit,
    consolidate,
    correlation_matrix,
    fdr_reject,
    null_z,
    split_excluded_days,
    transfer_state,
    unit_row,
)
from usv_playpen.neural_modeling.neural_significance import benjamini_hochberg


def _catalog(tmp_path, records: list, moved: dict | None = None) -> str:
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
        Cohort-manifest records.
    moved (dict | None)
        ``{unit_uid: brain_area}`` for the units whose catalog area differs from the record's.

    Returns
    -------
    catalog_path (str)
        Path to the written CSV.
    """
    parts = [record["unit_uid"].split("_", 2) for record in records]
    areas = [moved[record["unit_uid"]] if moved and record["unit_uid"] in moved else record["brain_area"]
             for record in records]
    path = tmp_path / "unit_catalog.csv"
    pls.DataFrame({"mouse_id": [mouse for mouse, _date, _unit in parts],
                   "rec_date": [int(date) for _mouse, date, _unit in parts],
                   "unit_id": [unit for _mouse, _date, unit in parts],
                   "brain_area": areas}).write_csv(path)
    return str(path)


def _record(uid: str, area: str = "PAG", single: bool = False, rec_date: int = 20250919) -> dict:
    """
    Description
    -----------
    A cohort-manifest record with the fields the consolidation reads.

    Parameters
    ----------
    uid (str)
        The unit's identifier.
    area (str)
        Its brain area.
    single (bool)
        Whether it was recorded in one session (tested on blocks).
    rec_date (int)
        Its recording day, as the manifest stores it.

    Returns
    -------
    record (dict)
        The manifest record.
    """
    return {"unit_uid": uid, "brain_area": area, "block_split": {"n_blocks": 5} if single else None,
            "n_courtship_sessions": 1 if single else 3, "n_vocal_sessions": 3, "rec_date": rec_date}


def _artifact(p: float = 1e-3, slope: float = 0.4, gating=None, null_draws: int = 1000) -> dict:
    """
    Description
    -----------
    A result file in which every test ran with the same p-value.

    Parameters
    ----------
    p (float)
        The p-value of every test.
    slope (float)
        The transfer slope.
    gating (dict | None)
        The gating section; ``None`` writes it as not run.
    null_draws (int)
        Length of the stored encoding nulls.

    Returns
    -------
    artifact (dict)
        The result file.
    """
    null = np.linspace(-1.0, 1.0, null_draws)
    return {"kinematic_encoding": {"quiet_p": p, "transfer_p": p, "transfer_slope": slope,
                                   "quiet_score": 3.0, "transfer_score": 2.0,
                                   "quiet_null": null, "transfer_null": null},
            "vocal_occurrence": {"p": p, "z": 9.0, "gain": 0.3, "response_sign": "elevated", "n_shuffles": 1000},
            "vocalization_identity_manifold": {"p": p, "z": 8.0, "gain": 0.05, "target": "manifold",
                                               "n_permutations": 1000},
            "nested_vocal_decoding_manifold": {"p": p, "z": 7.0, "added": 0.02, "n_permutations": 1000,
                                               "behavior_over_no_behavior": 0.01},
            # The categorical target carries its own, distinct numbers, so a test reading the wrong
            # target would see them.
            "vocalization_identity_multinomial": {"p": 0.5, "z": 0.1, "gain": 0.001, "target": "multinomial",
                                                  "n_permutations": 5000},
            "nested_vocal_decoding_multinomial": {"p": 0.6, "z": -0.2, "added": -0.001, "n_permutations": 1000,
                                                  "behavior_over_no_behavior": 0.03},
            "nested_vocal_decoding_onset": {"p": p, "z": 6.0, "added": 0.015, "n_shuffles": 1000,
                                            "behavior_over_no_behavior": 0.02, "target": "onset"},
            "vocal_gating": gating if gating is not None else {"ran": False, "reason": "no_vocal_tuning"}}


SETTINGS = {"inference": {"fdr_q": 0.05, "fdr_method": "bh", "include_single_session_units": False},
            "cohort": {"pool_areas": False}, "vocalizations": {"vocal_target": "manifold"}}


class TestUnitRow:
    """Reading one unit's p-values, and every way a test can be missing."""

    def test_a_unit_with_every_test_reads_every_p_value(self):
        """Each test's p-value is read from its own section, the encoding z-scores from the stored nulls."""
        row = unit_row(_record("u"), _artifact(p=2e-3), "manifold")
        assert all(row[f"p_{test}"] == pytest.approx(2e-3) for test in TESTS if not test.startswith("gating"))
        assert row["z_quiet"] == pytest.approx(null_z(3.0, np.linspace(-1, 1, 1000)))
        assert row["reason_gating"] == row["reason_gating_pose"] == "no_vocal_tuning"
        assert np.isnan(row["p_gating"])
        assert np.isnan(row["p_gating_pose"])

    def test_the_manifest_label_is_carried_beside_the_area(self):
        """A record that was not re-keyed carries its area as the manifest's label; a re-keyed one carries the
        catalog's area and the label it came with."""
        plain = unit_row(_record("u"), _artifact(), "manifold")
        assert (plain["brain_area"], plain["brain_area_manifest"]) == ("PAG", "PAG")
        rekeyed = unit_row({**_record("u"), "brain_area": "MRN", "brain_area_manifest": "PAG"}, _artifact(), "manifold")
        assert (rekeyed["brain_area"], rekeyed["brain_area_manifest"]) == ("MRN", "PAG")

    def test_the_two_gating_families_are_read_from_one_section(self):
        """The section's ``p_unit`` feeds ``gating`` and its ``p_unit_pose`` feeds ``gating_pose``, each with
        its own feature, floor flag and z; a section written before the second family existed has that
        test missing, with the reason, and the first family intact."""
        features = {"head-head": {"sigma_margin": 40.0}, "self.speed": {"sigma_margin": 6.0}}
        gating = {"ran": True, "p_unit": 19 / 2001, "p_unit_feature": "head-head", "p_unit_at_floor": True,
                  "p_unit_pose": 0.3, "p_unit_pose_feature": "self.speed", "p_unit_pose_at_floor": False,
                  "n_draws": 2000, "per_feature": features}
        row = unit_row(_record("u"), _artifact(gating=gating), "manifold")
        assert row["p_gating"] == pytest.approx(19 / 2001)
        assert row["gating_feature"] == "head-head"
        assert row["gating_at_floor"] is True
        assert row["z_gating"] == pytest.approx(40.0)
        assert row["p_gating_pose"] == pytest.approx(0.3)
        assert row["gating_pose_feature"] == "self.speed"
        assert row["gating_pose_at_floor"] is False
        assert row["z_gating_pose"] == pytest.approx(6.0)
        assert row["reason_gating"] is None
        assert row["reason_gating_pose"] is None
        older = {key: value for key, value in gating.items() if "pose" not in key}
        row = unit_row(_record("u"), _artifact(gating=older), "manifold")
        assert row["p_gating"] == pytest.approx(19 / 2001)
        assert np.isnan(row["p_gating_pose"])
        assert row["reason_gating_pose"] == "no_p_value"
        assert row["gating_pose_feature"] is None
        assert row["gating_pose_at_floor"] is False

    def test_an_unrun_unit_is_missing_everywhere_never_failed(self):
        """A unit with no result file has a NaN p-value and a ``not_run`` reason for every test."""
        row = unit_row(_record("u"), {}, "manifold")
        assert all(np.isnan(row[f"p_{test}"]) for test in TESTS)
        assert all(row[f"reason_{test}"] == "not_run" for test in TESTS)
        assert not row["has_results"]

    def test_a_section_written_as_not_run_carries_its_reason(self):
        """A vocal section written as not vocal-testable is missing, with that reason."""
        artifact = _artifact()
        artifact["vocal_occurrence"] = {"ran": False, "reason": "not_vocal_testable", "n_vocal_sessions": 1}
        row = unit_row(_record("u"), artifact, "manifold")
        assert np.isnan(row["p_occurrence"])
        assert row["reason_occurrence"] == "not_vocal_testable"

    @pytest.mark.parametrize(("flags", "reason"), [({"no_scoreable_fold": True}, "no_scoreable_fold"),
                                                   ({"no_model": True}, "no_model")])
    def test_an_encoding_without_a_p_value_names_why(self, flags, reason):
        """A NaN transfer p from a unit with no scoreable fold or no model is missing with that reason."""
        artifact = _artifact()
        artifact["kinematic_encoding"].update({"transfer_p": float("nan"), **flags})
        assert unit_row(_record("u"), artifact, "manifold")["reason_transfer"] == reason

    def test_the_tested_target_supplies_identity_and_nested_and_both_are_described(self):
        """``target`` picks which sections are tested; both targets' numbers are copied as descriptors."""
        artifact = _artifact(p=2e-3)
        manifold = unit_row(_record("u"), artifact, "manifold")
        multinomial = unit_row(_record("u"), artifact, "multinomial")
        assert manifold["p_identity"] == pytest.approx(2e-3)
        assert manifold["p_nested"] == pytest.approx(2e-3)
        assert manifold["behavior_gain"] == pytest.approx(0.01)
        assert multinomial["p_identity"] == pytest.approx(0.5)
        assert multinomial["p_nested"] == pytest.approx(0.6)
        assert multinomial["behavior_gain"] == pytest.approx(0.03)
        assert multinomial["identity_target"] == "multinomial"
        for row in (manifold, multinomial):
            assert row["p_identity_manifold"] == pytest.approx(2e-3)
            assert row["p_identity_multinomial"] == pytest.approx(0.5)
            assert row["nested_effect_multinomial"] == pytest.approx(-0.001)
            assert row["behavior_gain_multinomial"] == pytest.approx(0.03)

    def test_null_z_is_undefined_for_a_constant_or_absent_null(self):
        """A z-score needs a null with spread."""
        assert np.isnan(null_z(1.0, None))
        assert np.isnan(null_z(1.0, np.ones(10)))


class TestFdrReject:
    """The false-discovery procedures."""

    def test_bh_is_the_shared_benjamini_hochberg(self):
        """``'bh'`` gives exactly the shared procedure's rejections, and NaN p-values are never counted."""
        p_values = np.array([1e-4, 0.004, 0.02, 0.5, np.nan])
        expected = benjamini_hochberg(p_values, 0.05)[0]
        np.testing.assert_array_equal(fdr_reject(p_values, 0.05, "bh"), expected)
        assert not fdr_reject(p_values, 0.05, "bh")[-1]

    def test_by_is_stricter(self):
        """Benjamini-Yekutieli divides q by the harmonic number of m, so it rejects no more than BH."""
        p_values = np.array([1e-4, 0.004, 0.012, 0.02, 0.5])
        assert fdr_reject(p_values, 0.05, "by").sum() < fdr_reject(p_values, 0.05, "bh").sum()

    def test_an_unknown_method_is_refused(self):
        """A misspelled method must raise naming the key, not fall back to BH."""
        with pytest.raises(ValueError, match="fdr_method"):
            fdr_reject(np.array([0.01]), 0.05, "BH")


class TestTransferState:
    """The transfer read as a property of a unit."""

    @pytest.mark.parametrize(("passed", "slope", "state"), [
        (None, float("nan"), "untested"),
        (False, 0.3, "not_detected"),
        (True, 0.3, "transferring"),
        (True, -0.3, "reversed"),
    ])
    def test_the_four_states(self, passed, slope, state):
        """Untested when it could not run, not detected when tested and failing, transferring with a
        positive slope, reversed with a negative one."""
        assert transfer_state(passed, slope) == state
        assert state in TRANSFER_STATES


class TestClassifyUnit:
    """The five categories, first match wins, with their subclasses and modifiers."""

    @staticmethod
    def _passes(**states) -> dict:
        """
        Description
        -----------
        Every test failed, then the given overrides.

        Parameters
        ----------
        **states (bool | None)
            ``test=state`` overrides.

        Returns
        -------
        passes (dict)
            ``{test: state}``.
        """
        return {**dict.fromkeys(TESTS, False), **states}

    def test_transformer_or_is_quiet_with_a_nested_pass(self):
        """Quiet with nested makes the content branch, with nested onset the onset branch, with both
        both; the transfer plays no part and is carried as a state."""
        both = self._passes(quiet=True, nested=True, nested_onset=True)
        category, modifiers = classify_unit(both, float("nan"))
        assert category == "Transformer OR"
        assert modifiers["subclasses"] == "content+onset"
        assert modifiers["transfer_state"] == "not_detected"
        onset_only = self._passes(quiet=True, nested_onset=True, transfer=None)
        category, modifiers = classify_unit(onset_only, float("nan"))
        assert category == "Transformer OR"
        assert modifiers["subclasses"] == "onset"
        assert modifiers["transfer_state"] == "untested"

    def test_the_transfer_is_a_property_never_a_criterion(self):
        """The same quiet-and-nested unit is a Transformer OR whether its transfer passes, fails, could
        not run or is reversed; only ``transfer_state`` changes."""
        for transfer, slope, state in ((True, 0.4, "transferring"), (False, 0.4, "not_detected"),
                                       (None, float("nan"), "untested"), (True, -0.4, "reversed")):
            category, modifiers = classify_unit(self._passes(quiet=True, nested=True, transfer=transfer), slope)
            assert category == "Transformer OR"
            assert modifiers["transfer_state"] == state

    def test_the_marginal_decoding_is_a_note_not_a_requirement(self):
        """A content Transformer OR needs no identity pass; whether identity passed is noted."""
        without = self._passes(quiet=True, nested=True)
        with_identity = self._passes(quiet=True, nested=True, identity=True)
        assert classify_unit(without, 0.4)[1]["marginal_decoding"] == "none"
        assert classify_unit(with_identity, 0.4)[1]["marginal_decoding"] == "content"
        assert classify_unit(self._passes(quiet=True, identity=True), 0.4)[1]["marginal_decoding"] is None

    def test_both_components_must_pass_and_a_missing_one_is_not_a_pass(self):
        """A missing quiet or nested test makes no Transformer OR: the unit falls to the rule its other
        passes meet."""
        assert classify_unit(self._passes(quiet=None, nested=True), 0.4)[0] == "Buffer USV"
        assert classify_unit(self._passes(quiet=True, nested=None, identity=True), 0.4)[0] == "Buffer POSE"

    def test_transformer_or_outranks_a_gating_pass(self):
        """A unit meeting a branch is a Transformer OR whatever gating says: both tunings are present on
        their own, and the gating passes are carried as modifiers."""
        category, modifiers = classify_unit(self._passes(quiet=True, nested=True, gating=True, gating_pose=True), 0.4)
        assert category == "Transformer OR"
        assert modifiers["subclasses"] == "content"
        assert modifiers["transformation_branches"] == "content"
        assert modifiers["gated"] is True
        assert modifiers["gated_pose"] is True
        assert modifiers["marginal_decoding"] == "none"
        assert classify_unit(self._passes(quiet=True, nested_onset=True, gating=True), 0.4)[0] == "Transformer OR"
        assert classify_unit(self._passes(quiet=True, identity=True), 0.4)[1]["transformation_branches"] == ""

    def test_transformer_and_by_the_vocal_route(self):
        """Without quiet tuning, a vocal pass with a gating pass is a Transformer AND (the interaction beats
        the vocal main effect), subclass ``vocal``; a missing quiet test counts as not passing."""
        category, modifiers = classify_unit(self._passes(identity=True, gating=True), float("nan"))
        assert category == "Transformer AND"
        assert modifiers["subclasses"] == "vocal"
        assert modifiers["gated"] is True
        assert modifiers["gated_pose"] is False
        assert modifiers["transformation_branches"] == ""
        for vocal in ("occurrence", "nested", "nested_onset"):
            assert classify_unit(self._passes(quiet=None, gating=True, **{vocal: True}), float("nan"))[0] == "Transformer AND"
        # the pose family passing as well changes nothing on this route
        assert classify_unit(self._passes(identity=True, gating=True, gating_pose=True), 0.4)[1]["subclasses"] == "vocal"

    def test_transformer_and_by_the_pose_route(self):
        """With quiet tuning and no nested pass, the interaction must also beat the quiet main effect
        (``gating_pose``): then a Transformer AND, subclass ``pose``, with or without a marginal vocal
        pass; a gating pass of the first family alone leaves the unit a Buffer POSE, gated."""
        category, modifiers = classify_unit(self._passes(quiet=True, gating=True, gating_pose=True), 0.4)
        assert category == "Transformer AND"
        assert modifiers["subclasses"] == "pose"
        assert modifiers["gated_pose"] is True
        category, modifiers = classify_unit(self._passes(quiet=True, identity=True, gating=True, gating_pose=True), 0.4)
        assert category == "Transformer AND"
        assert modifiers["vocal_tests_passed"] == "identity"
        category, modifiers = classify_unit(self._passes(quiet=True, identity=True, gating=True), 0.4)
        assert category == "Buffer POSE"
        assert modifiers["gated"] is True
        assert modifiers["gated_pose"] is False
        assert classify_unit(self._passes(quiet=True, gating_pose=None, gating=True), 0.4)[0] == "Buffer POSE"

    def test_a_gating_pass_alone_names_no_category(self):
        """Neither tuning present: a gating pass of either family is a modifier on None."""
        for states in ({"gating": True}, {"gating": True, "gating_pose": True}):
            category, modifiers = classify_unit(self._passes(**states), float("nan"))
            assert category == "None"
            assert modifiers["gated"] is True

    @pytest.mark.parametrize("nested", [False, None])
    def test_a_marginal_vocal_pass_without_a_nested_pass_is_a_buffer_pose(self, nested):
        """Quiet with a vocal pass whose nested test failed or could not run is a Buffer POSE: the vocal pass
        and the transfer are carried as modifiers, and there is no subclass."""
        passes = self._passes(quiet=True, transfer=True, identity=True, nested=nested)
        category, modifiers = classify_unit(passes, 0.4)
        assert category == "Buffer POSE"
        assert modifiers["subclasses"] == ""
        assert modifiers["vocal_tests_passed"] == "identity"
        assert modifiers["transfer_state"] == "transferring"

    @pytest.mark.parametrize(("states", "subclasses"), [
        ({"occurrence": True}, "onset"),
        ({"occurrence": True, "nested_onset": True}, "onset_beyond_behavior"),
        ({"identity": True}, "content"),
        ({"nested": True}, "content_beyond_behavior"),
        ({"occurrence": True, "identity": True, "nested": True}, "onset+content_beyond_behavior"),
    ])
    def test_vocal_subclasses_combine_and_the_nested_test_replaces_its_marginal(self, states, subclasses):
        """A vocal unit without quiet tuning carries one subclass per aspect that passes."""
        category, modifiers = classify_unit(self._passes(**states), float("nan"))
        assert category == "Buffer USV"
        assert modifiers["subclasses"] == subclasses

    def test_a_missing_quiet_test_still_allows_a_buffer_usv(self):
        """A unit whose kinematic encoding never ran is not quiet-tuned, so a vocal pass makes it a Buffer USV."""
        assert classify_unit(self._passes(quiet=None, transfer=None, identity=True), float("nan"))[0] == "Buffer USV"

    @pytest.mark.parametrize(("states", "slope", "state"), [
        ({"quiet": True}, float("nan"), "not_detected"),
        ({"quiet": True, "transfer": None}, float("nan"), "untested"),
        ({"quiet": True, "transfer": True}, 0.3, "transferring"),
        ({"quiet": True, "transfer": True}, -0.3, "reversed"),
    ])
    def test_a_buffer_pose_carries_the_transfer_as_a_modifier(self, states, slope, state):
        """Quiet tuning with no vocal signal is a Buffer POSE in every transfer state, with no subclass."""
        category, modifiers = classify_unit(self._passes(**states), slope)
        assert category == "Buffer POSE"
        assert modifiers["subclasses"] == ""
        assert modifiers["transfer_state"] == state

    def test_nothing_passing_is_none(self):
        """No test passing gives None, with no subclass."""
        category, modifiers = classify_unit(self._passes(), float("nan"))
        assert category == "None"
        assert modifiers["subclasses"] == ""

    def test_every_category_is_named(self):
        """The rules use exactly the five declared categories, in priority order, and the two branches
        are the quiet encoding with one nested test each."""
        assert CATEGORIES == ("Transformer OR", "Transformer AND", "Buffer USV", "Buffer POSE", "None")
        assert TRANSFORMATION_BRANCHES == {"content": ("quiet", "nested"), "onset": ("quiet", "nested_onset")}


class TestConsolidate:
    """The cohort consolidation."""

    def test_each_area_is_corrected_on_its_own(self):
        """A PAG unit at p = 0.004 passes among 5 PAG units; adding 200 null VTA units changes nothing for it,
        while pooling the areas makes it fail."""
        cohort = [_record(f"pag{i}") for i in range(5)] + [_record(f"vta{i}", "VTA") for i in range(200)]
        artifacts = {f"pag{i}": _artifact(p=0.004) for i in range(5)}
        artifacts.update({f"vta{i}": _artifact(p=0.9) for i in range(200)})
        table, report = consolidate(cohort, artifacts, SETTINGS)
        assert table.filter(table["unit_uid"] == "pag0")["pass_quiet"][0] is True
        assert set(report) >= {"PAG", "VTA"}
        pooled, _ = consolidate(cohort, artifacts, {**SETTINGS, "cohort": {"pool_areas": True}})
        assert pooled.filter(pooled["unit_uid"] == "pag0")["pass_quiet"][0] is False

    def test_transformer_or_is_the_intersection_of_corrected_passes(self):
        """A unit is a Transformer OR when its quiet and nested tests each pass their own correction; no
        combined p-value is formed, and the transfer is not consulted."""
        cohort = [_record(f"u{i}") for i in range(10)]
        artifacts = {f"u{i}": _artifact(p=0.9) for i in range(10)}
        candidate = _artifact(p=1e-3)
        candidate["nested_vocal_decoding_manifold"]["p"] = 0.03
        candidate["nested_vocal_decoding_onset"]["p"] = 0.9
        artifacts["u0"] = candidate
        table, _ = consolidate(cohort, artifacts, SETTINGS)
        row = table.filter(table["unit_uid"] == "u0").row(0, named=True)
        # 0.03 fails BH at rank 1 of 10 (threshold 0.005): quiet passes, nested does not, so a Buffer POSE.
        assert row["pass_quiet"] is True
        assert row["pass_nested"] is False
        assert row["category"] == "Buffer POSE"
        assert "p_conjunction_content" not in table.columns
        candidate["nested_vocal_decoding_manifold"]["p"] = 1e-3
        candidate["kinematic_encoding"]["transfer_p"] = 0.9
        table, _ = consolidate(cohort, artifacts, SETTINGS)
        row = table.filter(table["unit_uid"] == "u0").row(0, named=True)
        assert row["category"] == "Transformer OR"
        assert row["subclasses"] == "content"
        assert row["transfer_state"] == "not_detected"

    def test_switching_the_target_needs_only_the_consolidation(self):
        """The same result files classify differently under the other target: here the categorical
        nested test fails, so the unit loses its content branch."""
        artifact = _artifact(p=1e-3)
        manifold, _ = consolidate([_record("u")], {"u": artifact}, SETTINGS)
        multinomial, _ = consolidate([_record("u")], {"u": artifact},
                                     {**SETTINGS, "vocalizations": {"vocal_target": "multinomial"}})
        assert manifold["category"][0] == "Transformer OR"
        assert manifold["subclasses"][0] == "content+onset"
        # The categorical nested test added -0.001: a non-positive effect fails it, so only the onset
        # branch is left.
        assert multinomial["pass_nested"][0] is False
        assert multinomial["subclasses"][0] == "onset"

    def test_a_decoding_with_a_non_positive_effect_never_passes(self):
        """A floored p with a gain at or below zero is a fail for identity, nested and nested onset alike,
        so the onset branch is not met; occurrence follows the same rule."""
        artifact = _artifact(p=1e-3)
        artifact["vocalization_identity_manifold"]["gain"] = -0.02
        artifact["nested_vocal_decoding_onset"]["added"] = 0.0
        table, _ = consolidate([_record("u")], {"u": artifact}, SETTINGS)
        assert table["pass_identity"][0] is False
        assert table["pass_nested_onset"][0] is False
        assert table["pass_nested"][0] is True
        assert table["subclasses"][0] == "content"

    def test_a_best_screened_only_unit_enters_quiet_as_a_fail_and_transfer_as_untested(self):
        """Whatever descriptive p-values a no-model section carries, the corrections read quiet 1.0 and
        transfer NaN, so a maximum over the screened features never enters a correction."""
        artifact = _artifact(p=1e-3)
        artifact["kinematic_encoding"].update({"no_model": True, "best_screened_only": True})
        table, _ = consolidate([_record("u")], {"u": artifact}, SETTINGS)
        assert table["p_quiet"][0] == 1.0
        assert np.isnan(table["p_transfer"][0])
        assert table["reason_transfer"][0] == "no_model"

    def test_a_group_without_any_nested_result_still_reports(self):
        """When no unit in a group carries a nested result the modifier column is Null-typed; the report
        must still be built rather than fail on the comparison."""
        artifact = _artifact(p=1e-3)
        for name in ("nested_vocal_decoding_manifold", "nested_vocal_decoding_multinomial",
                     "nested_vocal_decoding_onset"):
            artifact[name] = {"ran": False, "reason": "not_vocal_testable"}
        _, report = consolidate([_record("u")], {"u": artifact}, SETTINGS)
        assert report["PAG"]["transformation_where_behavior_uninformative"] == 0

    def test_single_session_units_are_listed_but_not_corrected_by_default(self):
        """Excluded by default, admitted by the switch; listed either way."""
        cohort = [_record("multi"), _record("block", single=True)]
        artifacts = {"multi": _artifact(), "block": _artifact()}
        table, report = consolidate(cohort, artifacts, SETTINGS)
        assert report["excluded_single_session"] == ["block"]
        assert table.filter(table["unit_uid"] == "block")["category"][0] is None
        admitted = {**SETTINGS, "inference": {**SETTINGS["inference"], "include_single_session_units": True}}
        table, report = consolidate(cohort, artifacts, admitted)
        assert report["excluded_single_session"] == []
        assert table.filter(table["unit_uid"] == "block")["category"][0] == "Transformer OR"

    def test_excluded_recording_days_leave_before_the_correction(self):
        """Five PAG units at p = 0.004 pass among themselves; 200 null units of another day would sink them
        under one correction, and leaving that day out restores the pass. The day's units are listed
        nowhere but in the report, which also names a requested day the cohort does not hold."""
        cohort = [_record(f"u{i}") for i in range(5)] + [_record(f"d{i}", rec_date=20250909) for i in range(200)]
        artifacts = {f"u{i}": _artifact(p=0.004) for i in range(5)}
        artifacts.update({f"d{i}": _artifact(p=0.9) for i in range(200)})
        table, _ = consolidate(cohort, artifacts, SETTINGS)
        assert table.filter(table["unit_uid"] == "u0")["pass_quiet"][0] is False
        table, report = consolidate(cohort, artifacts, SETTINGS, excluded_recording_days=["20250909", 20240101])
        assert table.filter(table["unit_uid"] == "u0")["pass_quiet"][0] is True
        assert table.height == 5
        assert report["excluded_recording_days"] == {"20250909": [f"d{i}" for i in range(200)], "20240101": []}
        assert report["PAG"]["n_units"] == 5
        kept, left_out = split_excluded_days(cohort, [20250909])
        assert [record["unit_uid"] for record in kept] == [f"u{i}" for i in range(5)]
        assert list(left_out) == ["20250909"]

    def test_the_report_carries_the_floor_and_the_exclusions(self):
        """Each test reports its floor requirement at the draws behind it, and why units were excluded."""
        cohort = [_record(f"u{i}") for i in range(4)]
        artifacts = {f"u{i}": _artifact() for i in range(3)}
        _table, report = consolidate(cohort, artifacts, SETTINGS)
        quiet = report["PAG"]["tests"]["quiet"]
        assert quiet["n_tested"] == 3
        assert quiet["excluded"] == {"not_run": 1}
        assert quiet["floor_requirement"] == pytest.approx(3 / (0.05 * 1001))
        for family in ("gating", "gating_pose"):
            assert report["PAG"]["tests"][family]["excluded"] == {"no_vocal_tuning": 3, "not_run": 1}
            assert report["PAG"]["tests"][family]["floor_requirement"] is None
        assert sum(report["PAG"]["categories"].values()) == 4

    def test_the_transformer_or_count_and_its_transfer_states_are_reported(self):
        """The Transformer OR count is the number of units meeting either branch, whatever their transfer;
        the report gives each branch's tested and met counts and the transfer states of the category."""
        cohort = [_record(f"u{i}") for i in range(4)]
        artifacts = {f"u{i}": _artifact() for i in range(3)}
        artifacts["u3"] = _artifact(slope=-0.4)
        _table, report = consolidate(cohort, artifacts, SETTINGS)
        transformation = report["PAG"]["transformation"]
        for branch in ("content", "onset"):
            assert transformation["branches"][branch] == {"n_tested": 4, "n_transformation": 4}
        assert transformation["n_meeting_any_branch"] == 4
        assert transformation["n_units"] == 4
        assert transformation["transfer"] == {"transferring": 3, "reversed": 1, "not_detected": 0,
                                              "untested": 0}
        assert report["PAG"]["categories"]["Transformer OR"] == 4
        assert "conjunction_content" not in report["PAG"]["tests"]

    def test_a_requirement_removes_only_units_it_tested(self):
        """The share each nested test removes is taken over the quiet-encoding units on which it ran: an
        untested nested onset test removes no one. The transfer is no requirement; its states among the
        same units are counted instead."""
        cohort = [_record(f"u{i}") for i in range(4)]
        artifacts = {f"u{i}": _artifact() for i in range(4)}
        artifacts["u2"]["nested_vocal_decoding_onset"] = {"ran": False, "reason": "not_vocal_testable"}
        artifacts["u3"] = _artifact(slope=-0.4)
        _table, report = consolidate(cohort, artifacts, SETTINGS)
        removed = report["PAG"]["removed_by_requirement"]
        assert set(removed) == {"n_quiet_encoding", "nested", "nested_onset"}
        assert removed["n_quiet_encoding"] == 4
        assert removed["nested_onset"] == {"n_tested": 3, "share_removed": pytest.approx(0.0)}
        assert removed["nested"] == {"n_tested": 4, "share_removed": pytest.approx(0.0)}
        assert report["PAG"]["transfer_among_quiet_encoding"] == {"transferring": 3, "reversed": 1,
                                                                   "not_detected": 0, "untested": 0}

    def test_the_z_correlation_covers_both_nested_tests(self):
        """Both conjunctions' components and both marginal decodings enter the z-score correlation."""
        cohort = [_record(f"u{i}") for i in range(4)]
        artifacts = {f"u{i}": _artifact() for i in range(4)}
        _table, report = consolidate(cohort, artifacts, SETTINGS)
        assert report["PAG"]["z_correlation"]["tests"] == ["quiet", "transfer", "occurrence", "identity",
                                                           "nested", "nested_onset"]


class TestCorrelationMatrix:
    """The cross-test correlation of z-scores."""

    def test_matches_numpy_and_leaves_a_constant_column_undefined(self):
        """Varying columns match ``np.corrcoef``; a column with no spread gives NaN rather than a warning."""
        generator = np.random.default_rng(0)
        values = generator.normal(size=(50, 3))
        np.testing.assert_allclose(correlation_matrix(values), np.corrcoef(values, rowvar=False), atol=1e-12)
        values[:, 1] = 2.0
        result = correlation_matrix(values)
        assert np.isnan(result[1]).all()
        assert result[0, 2] == pytest.approx(np.corrcoef(values[:, 0], values[:, 2])[0, 1])


    def test_the_gating_floor_is_the_bonferroni_adjusted_one(self):
        """Both gating families' p-values floor at F / (N + 1), so each floor requirement is m * that
        floor / q, read off the floor its own units reach."""
        cohort = [_record(f"u{i}") for i in range(4)]
        gating = {"ran": True, "p_unit": 19 / 2001, "p_unit_at_floor": True, "p_unit_feature": "head-head",
                  "p_unit_pose": 19 / 20001, "p_unit_pose_at_floor": True, "p_unit_pose_feature": "head-head",
                  "n_draws": 2000}
        artifacts = {f"u{i}": _artifact(gating=dict(gating)) for i in range(4)}
        _table, report = consolidate(cohort, artifacts, SETTINGS)
        entry = report["PAG"]["tests"]["gating"]
        assert entry["floor_p"] == pytest.approx(19 / 2001)
        assert entry["floor_requirement"] == pytest.approx(4 * (19 / 2001) / 0.05)
        pose = report["PAG"]["tests"]["gating_pose"]
        assert pose["floor_p"] == pytest.approx(19 / 20001)
        assert pose["floor_requirement"] == pytest.approx(4 * (19 / 20001) / 0.05)

    def test_the_two_gating_families_are_corrected_on_their_own(self):
        """A unit whose first family floors and whose second does not passes ``gating`` and fails
        ``gating_pose``; with quiet tuning and no nested pass it is then a gated Buffer POSE, and once the
        second family passes too it is a Transformer AND by the pose route. A section without the second
        family leaves that test missing for its unit."""
        cohort = [_record(f"u{i}") for i in range(10)]
        artifacts = {f"u{i}": _artifact(p=0.9) for i in range(10)}
        gating = {"ran": True, "p_unit": 1e-3, "p_unit_at_floor": False, "p_unit_feature": "head-head",
                  "p_unit_pose": 0.5, "p_unit_pose_at_floor": False, "p_unit_pose_feature": "head-head",
                  "n_draws": 2000, "per_feature": {"head-head": {"sigma_margin": 30.0}}}
        candidate = _artifact(p=0.9, gating=dict(gating))
        candidate["kinematic_encoding"]["quiet_p"] = 1e-3
        artifacts["u0"] = candidate
        artifacts["u1"] = _artifact(p=0.9, gating={"ran": True, "p_unit": 0.4, "p_unit_feature": "self.speed",
                                                   "p_unit_at_floor": False, "n_draws": 2000,
                                                   "per_feature": {"self.speed": {"sigma_margin": 1.0}}})
        table, report = consolidate(cohort, artifacts, SETTINGS)
        row = table.filter(table["unit_uid"] == "u0").row(0, named=True)
        assert row["pass_gating"] is True
        assert row["pass_gating_pose"] is False
        assert row["category"] == "Buffer POSE"
        assert row["gated"] is True
        assert row["gated_pose"] is False
        older = table.filter(table["unit_uid"] == "u1").row(0, named=True)
        assert older["pass_gating"] is False
        assert older["pass_gating_pose"] is None
        assert report["PAG"]["tests"]["gating_pose"] == {
            "n_tested": 1, "n_rejected": 0, "excluded": {"no_p_value": 1, "no_vocal_tuning": 8},
            # no unit of the family sits at its floor, so no floor requirement can be read off
            "n_draws": 2000, "floor_requirement": None, "floor_p": None}
        candidate["vocal_gating"]["p_unit_pose"] = 1e-3
        table, report = consolidate(cohort, artifacts, SETTINGS)
        row = table.filter(table["unit_uid"] == "u0").row(0, named=True)
        assert row["pass_gating_pose"] is True
        assert row["category"] == "Transformer AND"
        assert row["subclasses"] == "pose"
        assert report["PAG"]["categories"]["Transformer AND"] == 1
        assert report["PAG"]["subclasses"]["Transformer AND"] == {"pose": 1}


class TestBehaviorModifier:
    """Units whose day the behavior control does not help are kept, flagged and counted."""

    def test_an_uninformative_control_is_flagged_not_dropped(self):
        """A transformation unit with a non-positive behavior gain stays a Transformer OR, is flagged, and is
        counted in the report."""
        informative, uninformative = _artifact(), _artifact()
        uninformative["nested_vocal_decoding_manifold"]["behavior_over_no_behavior"] = -0.002
        table, report = consolidate([_record("a"), _record("b")], {"a": informative, "b": uninformative},
                                    SETTINGS)
        assert table["category"].to_list() == ["Transformer OR", "Transformer OR"]
        assert table["behavior_informative"].to_list() == [True, False]
        assert report["PAG"]["transformation_where_behavior_uninformative"] == 1


class TestGapsAndCommandLine:
    """The less common paths of the consolidation and its command line."""

    def test_a_section_that_ran_without_a_p_value_names_why(self):
        """A test that ran but stored no p-value is missing with the reason ``no_p_value``, never failed."""
        artifact = _artifact()
        artifact["vocal_occurrence"]["p"] = None
        artifact["vocal_gating"] = {"p_unit": None}
        row = unit_row(_record("u0"), artifact, "manifold")
        assert np.isnan(row["p_occurrence"])
        assert row["reason_occurrence"] == "no_p_value"
        assert row["reason_gating"] == "no_p_value"
        assert row["gating_feature"] is None

    def test_an_encoding_without_stored_nulls_still_consolidates(self):
        """Missing encoding nulls leave the floor requirement without a draw count, not a crash."""
        artifact = _artifact()
        artifact["kinematic_encoding"]["quiet_null"] = None
        artifact["kinematic_encoding"]["transfer_null"] = np.zeros(0)
        table, _report = consolidate([_record("u0")], {"u0": artifact}, SETTINGS)
        assert table.height == 1

    def test_a_group_left_with_nothing_to_correct_is_not_reported(self):
        """An area whose only units are excluded single-session units has no correction to report."""
        cohort = [_record("s0", single=True), _record("s1", single=True)]
        _table, report = consolidate(cohort, {"s0": _artifact(), "s1": _artifact()}, SETTINGS)
        assert "PAG" not in report

    def test_the_command_line_writes_the_table_and_report(self, tmp_path, monkeypatch, capsys):
        """The command reads every unit's file, writes the table and the report, and warns when the unit
        files were written under different settings."""
        # u2 sits on an excluded day: its file is never read (the reader has no entry for it), it is in
        # no table row, and the report names it. The catalog places u1 in MRN while the manifest says PAG:
        # the table carries the catalog's area and the manifest's label, the correction groups follow the
        # catalog, and the report records the re-key.
        u0, u1, u2 = "m_20250919_u0", "m_20250919_u1", "m_20250909_u2"
        cohort = [_record(u0), _record(u1), _record(u2, rec_date=20250909)]
        catalog = _catalog(tmp_path, cohort, moved={u1: "MRN"})
        artifacts = {u0: {**_artifact(), "provenance": {"settings_sha256": "a" * 64}},
                     u1: {**_artifact(p=0.5), "provenance": {"settings_sha256": "b" * 64}}}
        monkeypatch.setattr(consolidation, "build_cohort_manifest", lambda _settings: cohort)
        monkeypatch.setattr(consolidation, "read_unit_artifact", lambda _directory, uid: artifacts[uid])
        monkeypatch.setattr(consolidation, "load_settings",
                            lambda _path: {**SETTINGS, "nested_vocal_decoding": {}, "x": 1})
        monkeypatch.setattr(consolidation, "build_provenance", lambda _settings: {"settings_sha256": "c" * 64})
        monkeypatch.setattr(sys, "argv", ["consolidate", "--results-directory", str(tmp_path),
                                          "--output-directory", str(tmp_path / "out"),
                                          "--exclude-recording-days", "20250909", "--catalog-path", catalog])
        assert consolidation.main() == 0
        table = pls.read_csv(tmp_path / "out" / "neural_cohort_table.csv")
        # rows come out group by group (MRN before PAG), so read the columns per unit
        assert sorted(table["unit_uid"].to_list()) == [u0, u1]
        assert dict(zip(table["unit_uid"], table["brain_area"], strict=True)) == {u0: "PAG", u1: "MRN"}
        assert dict(zip(table["unit_uid"], table["brain_area_manifest"], strict=True)) == {u0: "PAG", u1: "PAG"}
        with (tmp_path / "out" / "neural_cohort_report.pkl").open("rb") as handle:
            stored = pickle.load(handle)
        assert stored["unit_settings_sha256"] == ["a" * 64, "b" * 64]
        assert stored["excluded_recording_days"] == ["20250909"]
        assert stored["report"]["excluded_recording_days"] == {"20250909": [u2]}
        assert set(stored["report"]) >= {"PAG", "MRN"}
        assert stored["brain_areas"] == {"catalog_path": catalog, "n_units": 3, "n_rekeyed": 1,
                                         "changes": [{"from": "PAG", "to": "MRN", "n": 1}]}
        printed = capsys.readouterr().out
        assert "different settings" in printed
        assert "recording day 20250909 left out: 1 units" in printed
        assert f"brain areas from {catalog}: 1 of 3 units differ from the manifest's label (PAG -> MRN 1)" in printed

    def test_the_catalog_defaults_to_the_settings_path_and_a_unit_it_lacks_stops_the_step(self, tmp_path, monkeypatch):
        """Without ``--catalog-path`` the settings' ``paths.catalog_path`` gives the areas; a cohort unit the
        catalog does not list is refused before anything is written."""
        cohort = [_record("m_20250919_u0"), _record("m_20250919_u1", area="VTA")]
        catalog = _catalog(tmp_path, cohort)
        monkeypatch.setattr(consolidation, "build_cohort_manifest", lambda _settings: cohort)
        monkeypatch.setattr(consolidation, "read_unit_artifact", lambda _directory, _uid: _artifact())
        monkeypatch.setattr(consolidation, "load_settings",
                            lambda _path: {**SETTINGS, "nested_vocal_decoding": {}, "paths": {"catalog_path": catalog}})
        monkeypatch.setattr(consolidation, "build_provenance", lambda _settings: {"settings_sha256": "c" * 64})
        monkeypatch.setattr(sys, "argv", ["consolidate", "--results-directory", str(tmp_path),
                                          "--output-directory", str(tmp_path / "out")])
        assert consolidation.main() == 0
        table = pls.read_csv(tmp_path / "out" / "neural_cohort_table.csv")
        assert table["brain_area"].to_list() == ["PAG", "VTA"]
        with (tmp_path / "out" / "neural_cohort_report.pkl").open("rb") as handle:
            assert pickle.load(handle)["brain_areas"]["n_rekeyed"] == 0
        cohort.append(_record("m_20250919_u9"))
        monkeypatch.setattr(sys, "argv", ["consolidate", "--results-directory", str(tmp_path),
                                          "--output-directory", str(tmp_path / "out2")])
        with pytest.raises(ValueError, match="not in the catalog"):
            consolidation.main()
        assert not (tmp_path / "out2").exists()


class TestNestedOnset:
    """The nested onset test is read, corrected and reported, and makes the onset conjunction."""

    def test_the_onset_section_feeds_its_own_test(self):
        """``p_nested_onset`` and its effect come from ``nested_vocal_decoding_onset``; a missing section
        is ``not_run``."""
        row = unit_row(_record("u"), _artifact(p=2e-3), "manifold")
        assert row["p_nested_onset"] == pytest.approx(2e-3)
        assert row["z_nested_onset"] == 6.0
        assert row["nested_onset_effect"] == 0.015
        artifact = _artifact()
        del artifact["nested_vocal_decoding_onset"]
        row = unit_row(_record("u"), artifact, "manifold")
        assert np.isnan(row["p_nested_onset"])
        assert row["reason_nested_onset"] == "not_run"

    def test_failing_it_removes_only_the_onset_branch(self):
        """A unit failing only the onset nested test is still a content Transformer OR; the test's pass
        state is corrected per group and carried as the ``nested_onset`` modifier."""
        strong = _artifact(p=1e-3)
        strong["nested_vocal_decoding_onset"]["p"] = 0.9
        table, report = consolidate([_record("u")], {"u": strong}, SETTINGS)
        row = table.row(0, named=True)
        assert row["category"] == "Transformer OR"
        assert row["subclasses"] == "content"
        assert row["pass_nested_onset"] is False
        assert row["nested_onset"] is False
        assert report["PAG"]["tests"]["nested_onset"]["n_tested"] == 1
        assert report["PAG"]["tests"]["nested_onset"]["n_draws"] == 1000
        assert "nested_onset" in TESTS


class TestStaleSections:
    """Sections written under other settings than the consolidation's are refused, not silently mixed."""

    def test_a_section_under_another_hash_is_listed(self):
        """A section whose provenance hash differs, or a section without provenance in a file that records
        per-section provenance, is stale; a file without per-section provenance is not judged."""
        settings = {"x": 1}
        current = consolidation.compute_settings_sha256(settings)
        artifacts = {"u0": {"identity": {}, "vocal_occurrence": {}, "vocal_gating": {},
                            "section_provenance": {"vocal_occurrence": {"settings_sha256": current},
                                                   "vocal_gating": {"settings_sha256": "0" * 64}}},
                     "u1": {"identity": {}, "vocal_occurrence": {}},
                     "u2": {}}
        assert consolidation.stale_sections(artifacts, settings) == {"u0": ["vocal_gating"]}


class TestDescriptors:
    """The cohort table carries the descriptors the figures read beside the p-values."""

    def test_identity_draws_and_model_descriptors_are_columns(self):
        """Probe and date come from the record; draw counts from the stored nulls and sections; the
        gating z is the winning feature's sigma margin."""
        artifact = _artifact(p=1e-3, gating={"ran": True, "p_unit": 1e-3, "p_unit_feature": "f0",
                                             "p_unit_at_floor": False, "n_features_tested": 3,
                                             "per_feature": {"f0": {"sigma_margin": 7.5}}})
        artifact["kinematic_encoding"].update({"selected": ["head-head", "self.speed"],
                                               "spike_counts_per_session": {"s0": {"spikes": 100,
                                                                                    "quiet_spikes": 60}}})
        record = {**_record("u"), "unit_id": "imec1_cl0401_ch220_good", "mouse_id": "m1", "rec_date": 20250919}
        table, _ = consolidate([record], {"u": artifact}, SETTINGS)
        assert table["probe"][0] == "imec1"
        assert table["rec_date"][0] == 20250919
        assert table["n_selected"][0] == 2
        assert table["selected_features"][0] == "head-head+self.speed"
        assert table["n_draws_quiet"][0] == 1000
        assert table["n_draws_occurrence"][0] == 1000
        assert table["n_spikes_total"][0] == 100
        assert table["z_gating"][0] == 7.5
        assert table["gating_n_features_tested"][0] == 3


class TestStaleSectionsOnTheCommandLine:
    """The command refuses stale sections by default and excludes them only when told to."""

    def _run(self, tmp_path, monkeypatch, extra: list) -> int:
        """
        Description
        -----------
        Run the command on one unit whose gating section was written under other settings.

        Parameters
        ----------
        tmp_path (pathlib.Path)
            Results and output directory.
        monkeypatch (pytest.MonkeyPatch)
            Installs the stubs.
        extra (list)
            Extra command-line arguments.

        Returns
        -------
        status (int)
            The command's exit status.
        """
        settings = {**SETTINGS, "nested_vocal_decoding": {}}
        current = consolidation.compute_settings_sha256(settings)
        artifact = _artifact(p=1e-3, gating={"ran": True, "p_unit": 1e-3, "p_unit_feature": "f0",
                                             "p_unit_at_floor": False})
        artifact["section_provenance"] = {name: {"settings_sha256": current} for name in artifact}
        artifact["section_provenance"]["vocal_gating"] = {"settings_sha256": "0" * 64}
        self.artifact = artifact
        cohort = [_record("m_20250919_u")]
        monkeypatch.setattr(consolidation, "build_cohort_manifest", lambda _settings: cohort)
        monkeypatch.setattr(consolidation, "read_unit_artifact", lambda _directory, _uid: artifact)
        monkeypatch.setattr(consolidation, "load_settings", lambda _path: settings)
        monkeypatch.setattr(consolidation, "build_provenance", lambda _settings: {"settings_sha256": current})
        monkeypatch.setattr(sys, "argv", ["consolidate", "--results-directory", str(tmp_path),
                                          "--output-directory", str(tmp_path / "out"),
                                          "--catalog-path", _catalog(tmp_path, cohort), *extra])
        return consolidation.main()

    def test_a_stale_section_stops_the_step(self, tmp_path, monkeypatch, capsys):
        """Without the flag the command returns 1 and writes nothing."""
        assert self._run(tmp_path, monkeypatch, []) == 1
        assert not (tmp_path / "out" / "neural_cohort_table.csv").exists()
        assert "--allow-stale-sections" in capsys.readouterr().out

    def test_the_flag_excludes_the_stale_section_with_its_reason(self, tmp_path, monkeypatch):
        """With the flag the stale section is excluded as not run, reason ``stale_settings``."""
        assert self._run(tmp_path, monkeypatch, ["--allow-stale-sections"]) == 0
        assert self.artifact["vocal_gating"] == {"ran": False, "reason": "stale_settings"}
        table = pls.read_csv(tmp_path / "out" / "neural_cohort_table.csv")
        assert table["reason_gating"][0] == "stale_settings"
