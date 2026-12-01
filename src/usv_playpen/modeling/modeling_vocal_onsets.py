"""
@author: bartulem
Module for modeling vocal event boundaries from behavioural history.

This module provides the core pipeline for classifying a binary vocal event
from the 3D-extracted kinematic history that precedes it. Which event is the
target is set by ``model_params.model_target_vocal_type``: the onset of a USV
bout (``'bout_onset'``), the onset of a single USV (``'individual'``), whether the
animal is vocalizing at a grid time (``'state'``), or the END of a bout against
an interior vocalization of a bout that continued (``'bout_offset'``, configured by the
``bout_offset`` settings block). The module name predates the offset target and
is kept for continuity; the class name likewise. It handles the orchestration of
data preparation, feature engineering (egocentric/dyadic), and statistical
classification using both Linear (sklearn) and Non-linear (PyGAM) engines.
"""

from __future__ import annotations

import json
import pickle
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from pygam import LogisticGAM, te
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import (
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    log_loss,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import ShuffleSplit, StratifiedShuffleSplit
from tqdm import tqdm

from ..analyses.compute_behavioral_features import FeatureZoo
from ..os_utils import atomic_output_path
from .jax_multinomial_logistic_regression import (
    BINARY_LOGISTIC_BLOCK,
    binary_logistic_basis,
    binary_logistic_coefficients,
    binary_logistic_design,
    binary_logistic_filter_shapes,
    binary_logistic_probability,
    fit_binary_logistic,
)
from .load_input_files import (
    epoch_class_labels,
    find_onset_epochs,
    is_vocal_signal,
    load_behavioral_feature_data,
    mixture_component_count,
    mixture_ibi_threshold,
    onset_target_tag,
    require_labels_for_vocal_predictors,
    require_usv_category_column,
    validate_vocal_class_settings,
)
from .modeling_metadata import (
    build_input_metadata,
    derive_camera_fps_field,
    derive_experimental_condition,
    derive_feature_zoo_full,
    inject_metadata,
)
from .modeling_utils import (
    balance_two_class_arrays,
    bounded_test_proportion,
    build_vocal_signal_columns,
    classification_inner_cv_splits,
    concat_two_class_with_labels,
    cut_history_windows,
    expected_calibration_error,
    format_split_line,
    harmonize_session_columns,
    identify_empty_event_sessions,
    null_target_permutation,
    pool_session_arrays,
    prepare_modeling_sessions,
    resolve_mouse_roles,
    run_predictor_audits,
    safe_confusion_matrix,
    safe_matthews_corrcoef,
    seeded_session_holdout,
    select_kinematic_columns,
    shift_test_inputs_block,
    shuffle_train_test_arrays,
    unroll_history_matrix,
    valid_window_starts,
    zscore_features_across_sessions,
)


class VocalOnsetModelingPipeline(FeatureZoo):
    """
    End-to-end pipeline for modeling a vocal event boundary from behavioural kinematics.

    The event is a bout onset, a single-USV onset, the vocal state at a grid time,
    or a bout offset, per ``model_params.model_target_vocal_type``; the class is
    named for the first of these, which it modelled before the others existed.
    The pipeline has three responsibilities:

    1. **Data preparation**: ingests raw behavioural time-series (polars DataFrames
       produced by the upstream extraction), detects vocal bouts via mixture-model-driven
       inter-bout-interval thresholds, assembles per-session history windows
       around the positive and negative event timestamps (onset vs silent tile,
       or last vocalization vs interior vocalization in ``'bout_offset'`` mode), applies cross-session z-scoring,
       and serializes the resulting `{feature: {session: {usv_feature_arr,
       no_usv_feature_arr}}}` dictionary to disk.
    2. **Cross-validation splitting**: the `create_data_splits` generator
       implements two strategies ('mixed', 'session') with the canonical
       "balanced train / natural-rate
       test" invariant — the training fold is always down-sampled to 50/50 so
       gradient updates see both classes, while the test fold preserves the
       natural base rate so reported metrics reflect real imbalance.
    3. **Univariate model fitting**: `_run_model_for_feature_sklearn` fits a
       basis-projected `LogisticRegressionCV` per feature; `_run_model_for_feature_pygam`
       fits a tensor-product-spline `LogisticGAM`. Both return a
       `{'actual', 'null'}` results dict with calibration (Brier, ECE),
       chance-corrected (MCC), and optimizer diagnostic fields per split.

    Subclasses (e.g. `BoutParameterPipeline`) reuse the extraction / splitting
    infrastructure and override the per-feature modelling methods to handle
    continuous regression targets instead of classification.
    """

    def __init__(self, modeling_settings_dict, **kwargs):
        """
        Initializes the VocalOnsetModelingPipeline class.

        Loads modeling settings from a dictionary or JSON file and initializes
        the parent FeatureZoo class. Calculates and stores `history_frames`.

        Parameters
        ----------
        modeling_settings_dict : dict or None
            Dictionary containing modeling settings. If None, settings are loaded
            from '_parameter_settings/modeling_settings.json'.
        **kwargs : dict
            Additional keyword arguments to set as attributes.

        Returns
        -------
        None
        """

        if modeling_settings_dict is None:
            settings_path = Path(__file__).resolve().parent.parent / '_parameter_settings/modeling_settings.json'
            try:
                with Path(settings_path).open() as settings_json_file:
                    self.modeling_settings = json.load(settings_json_file)

            except FileNotFoundError as err:
                msg = f"Settings file not found at {settings_path}"
                raise FileNotFoundError(msg) from err
        else:
            self.modeling_settings = modeling_settings_dict

        # Strict membership-then-index access (matches the other pipelines)
        # rather than `.get()`. `feature_boundaries` is an optional top-level
        # JSON key; when absent the downstream `getattr` fallback kicks in.
        if 'feature_boundaries' in self.modeling_settings:
            self.feature_boundaries = self.modeling_settings['feature_boundaries']

        try:
            camera_rate = self.modeling_settings['io']['camera_sampling_rate']
            # The history window is `model_params.filter_history` for every target
            # except bout offsets, whose window is that block's own `filter_history`:
            # the shared value is coupled to the silent-tile width, the clean-history
            # criterion and the 'state' grid, none of which the offset target uses.
            model_params = self.modeling_settings['model_params']
            target_mode = model_params['model_target_vocal_type']
            if target_mode == 'bout_offset':
                filter_history_sec = self.modeling_settings['bout_offset']['filter_history']
            else:
                filter_history_sec = model_params['filter_history']
            self.history_seconds = float(filter_history_sec)
            self.history_frames = int(np.floor(camera_rate * filter_history_sec))
            print(f"History frames calculated: {self.history_frames} (for {filter_history_sec}s at {camera_rate}fps)")
        except KeyError as e:
            msg = f"Setting missing for history_frames calculation: {e}"
            raise KeyError(msg) from e

        # Fail fast on a sub-frame history window: a `filter_history` shorter
        # than one camera frame floors to 0 here, which would silently yield
        # (0, 0)-shaped window arrays and degenerate empty downstream results
        # instead of a clear configuration error.
        if self.history_frames < 1:
            msg = (
                f"history_frames computed as {self.history_frames} (< 1) from "
                f"filter_history={filter_history_sec}s at camera_rate={camera_rate}fps; "
                f"the history window must span at least one frame."
            )
            raise ValueError(msg)

        FeatureZoo.__init__(self)

        for kw_arg, kw_val in kwargs.items():
            self.__dict__[kw_arg] = kw_val

    def extract_and_save_modeling_input_data(self) -> None:
        """
        Extracts, processes, and saves behavioral and vocalization data PER SESSION for modeling analysis.

        This method orchestrates the data preparation pipeline for each session, specifically designed
        for classification tasks (USV vs. No-USV epochs). It incorporates advanced bout detection
        using mixture models to define dynamic inter-bout intervals (IBI).

        Pipeline Steps:
        1.  Calls `find_onset_epochs` to detect vocal bouts.
            - Uses `mixture_model_component_index` and `mixture_model_z_score` to calculate a dynamic IBI threshold per mouse.
            - Filters out the segments holding no vocalization via `exclude_noise_usvs`.
            - Enforces `min_usv_per_bout` constraints.
            - Returns positive (`positive_events`) and negative (`negative_events`) event times.
        2. Removes sessions where the target mouse has 0 valid bouts.
        3. Selects relevant behavioral features per session via the three-bucket
            kinematic schema in `modeling_settings['kinematic_features']`:
            - `egocentric`: per-mouse scalar features kept for both target
              (self) and predictor (other) mice.
            - `dyadic_pose`: directional two-mouse pose features; when
              `dyadic_pose_symmetric` is False, a directional
              allo_yaw/allo_pitch/TTI rule drops one symmetric half based on
              the predictor-mouse convention.
            - `dyadic_engagement`: interaction features such as Social
              Engagement Index (SEI); the directional rule is never applied here.
            - Adds 1st/2nd derivatives if configured.
        4.  Ingests pre-generated vocal signals (proportion/categories)
            from `find_onset_epochs`.
            - Partner (other) mouse: Ingests all biological vocal signals.
            - Subject (self) mouse: Ingests ONLY categories (syntax), never proportion/event,
              to prevent self-autocorrelation from drowning out behavioral predictors.
            - Controlled by `vocal_output_partner_only` toggle.
        5.  Normalizes all features (including vocal signals) across all sessions
            using global statistics to ensure comparability.
        6.  Slices the behavioral history (defined by `filter_history`)
            preceding every valid USV and No-USV event.
        7.  Renames features to generic 'self.*' / 'other.*' prefixes
            and organizes data into a nested dictionary: `Feature -> Session -> {usv_arr, no_usv_arr}`.
        8.  Serializes the final dictionary to a .pkl file for downstream modeling.

        Settings are controlled via the `self.modeling_settings` attribute.

        Outputs
        -------
        .pkl file
            A pickle file containing a nested dictionary. Structure:
            `{'generic_feature_name': {'session_id1': {'usv_feature_arr': ..., 'no_usv_feature_arr': ...},
                                      'session_id2': {...}, ...},
             'another_feature': {...}, ...}`

        Returns
        -------
        None
            Writes the modeling input pickle described under Outputs.
        """

        # Label-dependent vocal predictors and malformed vocal-class lists fail here,
        # before any session is loaded.
        require_labels_for_vocal_predictors(self.modeling_settings['vocal_features'])
        validate_vocal_class_settings(self.modeling_settings['model_params']['onset_target_classes'], None,
                                      self.modeling_settings['model_params']['model_target_vocal_type'])
        # A single-category onset target ('individual' mode) needs a label column too.
        if (self.modeling_settings['model_params']['onset_target_category'] is not None
                and self.modeling_settings['model_params']['model_target_vocal_type'] == 'individual'):
            require_usv_category_column(
                self.modeling_settings['vocal_features']['usv_category_column_name'],
                f"model_params.onset_target_category {self.modeling_settings['model_params']['onset_target_category']}",
            )

        txt_modeling_sessions = prepare_modeling_sessions(self.modeling_settings)

        print("Loading behavioral feature data...")
        beh_feature_data_dict, camera_fr_dict, mouse_track_names_dict = load_behavioral_feature_data(
            behavior_file_paths=txt_modeling_sessions,
            csv_sep=self.modeling_settings['io']['csv_separator']
        )
        print("Loading USV data and selecting epochs...")

        # The offset target's four knobs are read only in that mode, so settings
        # written before the block existed keep working for the other targets.
        if self.modeling_settings['model_params']['model_target_vocal_type'] == 'bout_offset':
            offset_block = self.modeling_settings['bout_offset']
            bout_offset_kwargs = {
                'negative_scheme': offset_block['negative_scheme'],
                'min_singing_after_negative': offset_block['min_singing_after_negative_seconds'],
                'time_since_bout_onset_tolerance': offset_block['time_since_bout_onset_tolerance_seconds'],
                'max_negatives_per_bout': offset_block['max_negatives_per_bout'],
            }
        else:
            bout_offset_kwargs = {}

        usv_data_dict = find_onset_epochs(
            root_directories=txt_modeling_sessions,
            mouse_ids_dict=mouse_track_names_dict,
            camera_fps_dict=camera_fr_dict,
            features_dict=beh_feature_data_dict,
            csv_sep=self.modeling_settings['io']['csv_separator'],
            mixture_model_component_index=self.modeling_settings['model_params']['mixture_model_component_index'],
            mixture_model_z_score=self.modeling_settings['model_params']['mixture_model_z_score'],
            mixture_model_params=self.modeling_settings['mixture_model_params'],
            exclude_noise_usvs=self.modeling_settings['vocal_features']['exclude_noise_usvs'],
            proportion_smoothing_sd=self.modeling_settings['vocal_features']['vocal_predictor_smoothing_sd'],
            vocal_output_type=self.modeling_settings['vocal_features']['vocal_predictor_type'],
            filter_history=self.history_seconds,
            prediction_mode=self.modeling_settings['model_params']['model_target_vocal_type'],
            usv_bout_time=self.modeling_settings['model_params']['usv_bout_time'],
            min_usv_per_bout=self.modeling_settings['model_params']['usv_per_bout_floor'],
            category_column=self.modeling_settings['vocal_features']['usv_category_column_name'],
            target_category=self.modeling_settings['model_params']['onset_target_category'],
            target_classes=self.modeling_settings['model_params']['onset_target_classes'],
            predictor_classes=self.modeling_settings['vocal_features']['vocal_predictor_classes'],
            **bout_offset_kwargs,
        )

        predictor_mouse_idx = self.modeling_settings['model_params']['model_predictor_mouse_index']
        target_mouse_idx = abs(predictor_mouse_idx - 1)

        sessions_to_remove = identify_empty_event_sessions(
            usv_data_dict=usv_data_dict,
            mouse_names_dict=mouse_track_names_dict,
            target_idx=target_mouse_idx,
            event_key='positive_events',
            warn_label='session'
        )
        for sess in sessions_to_remove:
            if sess in beh_feature_data_dict:
                del beh_feature_data_dict[sess]

        print(f"Proceeding with {len(beh_feature_data_dict)} sessions after filtering empty ones.")

        processed_beh_feature_data_dict = {}
        kin_settings = self.modeling_settings['kinematic_features']
        voc_settings = self.modeling_settings['vocal_features']

        for behavioral_session in list(beh_feature_data_dict.keys()):
            (predictor_mouse_idx,
             target_mouse_idx,
             predictor_mouse_name,
             target_mouse_name) = resolve_mouse_roles(
                modeling_settings=self.modeling_settings,
                mouse_names_dict=mouse_track_names_dict,
                session_id=behavioral_session
            )

            session_df_columns = beh_feature_data_dict[behavioral_session].columns

            columns_to_keep_session = select_kinematic_columns(
                session_df_columns=session_df_columns,
                target_name=target_mouse_name,
                predictor_name=predictor_mouse_name,
                kin_settings=kin_settings,
                predictor_idx=predictor_mouse_idx
            )

            new_voc_cols, new_voc_col_names = build_vocal_signal_columns(
                usv_data_dict=usv_data_dict,
                session_id=behavioral_session,
                target_name=target_mouse_name,
                predictor_name=predictor_mouse_name,
                voc_settings=voc_settings
            )

            columns_to_keep_session = sorted(set(columns_to_keep_session) | set(new_voc_col_names))
            existing_cols_to_select = [c for c in columns_to_keep_session if c in session_df_columns]
            current_df = beh_feature_data_dict[behavioral_session].select(existing_cols_to_select)

            if new_voc_cols:
                current_df = current_df.with_columns(new_voc_cols)

            processed_beh_feature_data_dict[behavioral_session] = current_df

        del beh_feature_data_dict
        print("Feature filtering complete.")

        if not processed_beh_feature_data_dict:
            print("Error: No sessions remaining after filtering.")
            return

        print("Standardizing columns across sessions...")
        # `harmonize_session_columns` performs the dyad-rename
        # (`{m1-m2}.{suffix}` -> `{suffix}`) in addition to zero-filling
        # missing ego/dyadic/USV columns with a project-wide existence
        # gate. The dyad-rename is required *before* the audit so that
        # dyadic columns share a stable cross-session key — otherwise
        # every dyadic feature looks unique-to-one-session and gets
        # dropped by the audit's "feature must contribute a block in
        # every contributing session" filter.
        processed_beh_feature_data_dict, revised_behavioral_predictors = harmonize_session_columns(
            processed_beh_dict=processed_beh_feature_data_dict,
            mouse_names_dict=mouse_track_names_dict,
            target_idx=target_mouse_idx,
            predictor_idx=predictor_mouse_idx,
        )
        if not revised_behavioral_predictors:
            msg = "No features selected."
            raise ValueError(msg)
        print(f"Final feature suffixes selected: {revised_behavioral_predictors}")

        print("Z-scoring features across sessions...")
        # `abs_features` (plain `|x|` fold) is for features whose
        # signed distribution is spread out across the range — the
        # kink at zero introduced by `|x|` carries little data mass
        # and pygam's penalised B-spline fits cleanly. The
        # `smooth_abs_features` dict (settings-driven) is for
        # features whose signed distribution is sharply peaked at
        # zero (e.g. `ego_yaw`, `back_yaw`); those need
        # `sqrt(x² + ε²)` instead, otherwise the bulk of mass sits
        # on the kink and IRLS conditioning collapses. See
        # `zscore_different_sessions_together` for the full story.
        abs_features = self.modeling_settings['kinematic_features']['abs_features']
        smooth_abs_features = self.modeling_settings['kinematic_features']['smooth_abs_features']
        # The held-out sessions are drawn before z-scoring, from the same session list,
        # so the pooled z-score statistics come from the DEVELOPMENT sessions only and the
        # reserved sessions never shape the scale the models are fit and scored on.
        _sorted_session_ids = sorted(processed_beh_feature_data_dict.keys())
        held_out_session_ids = seeded_session_holdout(
            session_ids=_sorted_session_ids,
            held_out_test_proportion=self.modeling_settings['model_validation']['held_out_test_proportion'],
            random_seed=self.modeling_settings['model_validation']['random_seed'],
        )
        processed_beh_feature_data_dict = zscore_features_across_sessions(
            processed_beh_dict=processed_beh_feature_data_dict,
            suffixes=revised_behavioral_predictors,
            feature_bounds=getattr(self, 'feature_boundaries', {}),
            abs_features=abs_features,
            smooth_abs_features=smooth_abs_features,
            reference_sessions=[session_id for session_id in _sorted_session_ids if session_id not in set(held_out_session_ids)],
        )
        print("Z-scoring complete.")

        max_hist_sec = self.history_seconds
        target_vocal_type = self.modeling_settings['model_params']['model_target_vocal_type']
        mixture_model_idx = self.modeling_settings['model_params']['mixture_model_component_index']

        # Optional single-category onset target (e.g. qlvm_category 3;
        # squeaks are targeted with onset_target_classes instead). The category COLUMN is the existing
        # `usv_category_column_name`; only the integer index lives in
        # `onset_target_category`. Category filtering is honoured in
        # 'individual' mode only (see `find_onset_epochs`): in 'bout_onset'/'state'
        # mode the setting is ignored and the run pools all USVs as before, so
        # warn the user that their category choice has no effect there.
        onset_cat = self.modeling_settings['model_params']['onset_target_category']
        cat_col = self.modeling_settings['vocal_features']['usv_category_column_name']
        onset_category_active = onset_cat is not None and target_vocal_type == 'individual'
        if onset_cat is not None and target_vocal_type != 'individual':
            print(f"Warning: 'onset_target_category' ({cat_col} == {onset_cat}) is applied only in "
                  f"'individual' mode; 'model_target_vocal_type' is '{target_vocal_type}', so all USV "
                  f"categories will be pooled (category filter ignored).")

        # Build the unified Level-1 filename — the analysis_tag identifies
        # the pipeline, the experimental_condition identifies the cohort,
        # and the rest of the historical fields (n_sessions, hist, mixture-model
        # idx, target_vocal_type) live in `_input_metadata` rather than
        # in the filename.
        cohort_condition = derive_experimental_condition(self.modeling_settings)
        # analysis_tag is the short canonical name that propagates
        # through every level of the file-naming chain (modeling input
        # pickle → univariate per-feature → univariate consolidated →
        # model-selection consolidated). Keep it tight. When a single onset
        # target category is active, embed BOTH the category column name and
        # the index (mirrors the binomial category pipeline's
        # `category_<col>_<idx>` convention), so the QLVM category column
        # is unambiguous in every downstream
        # artifact name and provenance block.
        # The onset target classes join the tag whenever they are not the default
        # ["usv"] (`onset_target_tag`, e.g. '_usv+overlap'), so a squeak-onset run and
        # a USV-onset run of the same cohort never share an artifact name.
        onset_target_classes = self.modeling_settings['model_params']['onset_target_classes']
        target_type_seg = onset_target_tag(onset_target_classes)
        if onset_category_active:
            analysis_tag = f"{target_vocal_type}{target_type_seg}_cat_{cat_col}_{onset_cat}"
        else:
            analysis_tag = f"{target_vocal_type}{target_type_seg}"
        ts = datetime.now().strftime('%Y%m%d_%H%M%S')
        file_name_ = f"modeling_{analysis_tag}_{cohort_condition}_{ts}.pkl"

        # Build the `_input_metadata` block once. The collinearity /
        # timescale audits embed it verbatim into their artifacts, the
        # input pickle embeds it under the reserved key `_input_metadata`,
        # and the dispatcher copies it through into every per-feature
        # univariate pickle so each downstream artifact is independently
        # provenance-complete.
        ibi_thresholds_md = {}
        mixture_model_params = self.modeling_settings['mixture_model_params']
        for sex in ('male', 'female'):
            params = mixture_model_params[sex]
            # Require a non-negative in-range index: a negative `mixture_model_idx` passes a
            # bare `< len(...)` guard and then indexes from the array end, silently selecting
            # the wrong mixture component (matches the guard in `modeling_utils`).
            if 0 <= mixture_model_idx < mixture_component_count(params):
                ibi_thresholds_md[sex] = mixture_ibi_threshold(
                    params, mixture_model_idx, self.modeling_settings['model_params']['mixture_model_z_score'])
            else:
                ibi_thresholds_md[sex] = float('nan')

        # Pool the kept generic feature suffixes that survived
        # `harmonize_session_columns` from one representative session;
        # `revised_behavioral_predictors` only knows the bare suffix list
        # (per-mouse expansion happens column-by-column at pool time).
        first_sess_id = next(iter(processed_beh_feature_data_dict))
        kept_columns_first_sess = list(processed_beh_feature_data_dict[first_sess_id].columns)
        feature_zoo_kept_md = sorted({
            c.split('.', 1)[-1] if '.' in c and not c.split('.')[-1].isdigit() else c
            for c in kept_columns_first_sess
        })


        input_metadata = build_input_metadata(
            modeling_settings=self.modeling_settings,
            analysis_type='onset',
            analysis_tag=analysis_tag,
            pipeline_class=type(self).__name__,
            target_idx=target_mouse_idx,
            predictor_idx=predictor_mouse_idx,
            n_sessions_used=len(processed_beh_feature_data_dict),
            session_ids=_sorted_session_ids,
            n_events_per_session={},  # populated below after epoch slicing
            sessions_without_events=sorted(sessions_to_remove),
            held_out_session_ids=held_out_session_ids,
            feature_zoo_full=derive_feature_zoo_full(self.modeling_settings),
            feature_zoo_kept=feature_zoo_kept_md,
            dyadic_engagement_features_used=list(kin_settings['dyadic_engagement']),
            dyadic_pose_symmetric_features_used=kin_settings['dyadic_pose_symmetric'],
            noise_usvs_excluded=voc_settings['exclude_noise_usvs'],
            # `build_vocal_signal_columns` emits the per-mouse vocal traces of
            # `continuous_vocal_signals` ('<name>_event' / '<name>_rate' /
            # '<name>_cat_<int>', `load_input_files.is_vocal_signal`); match on the
            # column suffix, not on the `vocal_predictor_type` mode string (e.g.
            # 'categories_rate'), which is a configuration label, not a column suffix.
            vocal_signal_columns_added=sorted({c for c in kept_columns_first_sess if is_vocal_signal(c)}),
            filter_history_seconds=float(max_hist_sec),
            filter_history_frames=int(self.history_frames),
            camera_sampling_rate_hz=derive_camera_fps_field(camera_fr_dict),
            ibi_thresholds=ibi_thresholds_md,
            analysis_specific={
                'model_target_vocal_type': target_vocal_type,
                'onset_target_classes': list(onset_target_classes),
                'usv_bout_time': self.modeling_settings['model_params']['usv_bout_time'],
                'usv_per_bout_floor': self.modeling_settings['model_params']['usv_per_bout_floor'],
                **({'onset_target_category': int(onset_cat),
                    'usv_category_column_name': cat_col} if onset_category_active else {}),
                **({'bout_offset': dict(self.modeling_settings['bout_offset'])}
                   if target_vocal_type == 'bout_offset' else {}),
            },
        )

        # Predictor diagnostics audit (collinearity + timescales). Runs on
        # the harmonized, z-scored, but not-yet-sliced feature dict so the
        # ACF traces and the per-event summary statistics are computed on
        # the same processed signal the model will see. Diagnostic-only:
        # any failure inside the wrapper warns and continues.
        run_predictor_audits(
            processed_beh_dict=processed_beh_feature_data_dict,
            usv_data_dict=usv_data_dict,
            mouse_names_dict=mouse_track_names_dict,
            camera_fps_dict=camera_fr_dict,
            target_idx=target_mouse_idx,
            predictor_idx=predictor_mouse_idx,
            history_frames=self.history_frames,
            event_keys=['positive_events', 'negative_events'],
            settings=self.modeling_settings,
            save_dir=self.modeling_settings['io']['save_directory'],
            pickle_basename=file_name_,
            input_metadata=input_metadata,
            balance_event_keys=False,
        )

        print("Extracting epochs per session and renaming features...")
        modeling_final_data_dict = {}
        # The per-step shift test re-cuts a feature's windows from its processed
        # trace after a circular shift: every session's kept window start frames
        # (per class) and every feature's processed trace are recorded alongside
        # the windows (under the pickle's `_feature_traces` and `_window_starts`).
        session_window_starts = {}
        feature_traces = {}

        for beh_session_id in tqdm(processed_beh_feature_data_dict.keys(), desc='Extracting Epochs'):
            session_df = processed_beh_feature_data_dict[beh_session_id]
            # `predictor_mouse_idx`/`target_mouse_idx` carry the value left by
            # the per-session `resolve_mouse_roles` loop above; they are
            # session-invariant by contract (driven by the fixed
            # `model_predictor_mouse_index` setting), so reusing them here, in
            # the audit, and in `harmonize_session_columns` is safe.
            predictor_mouse_name = mouse_track_names_dict[beh_session_id][predictor_mouse_idx]
            target_mouse_name = mouse_track_names_dict[beh_session_id][target_mouse_idx]

            try:
                usv_event_times = usv_data_dict[beh_session_id][target_mouse_name]['positive_events']
                no_usv_event_times = usv_data_dict[beh_session_id][target_mouse_name]['negative_events']
            except KeyError:
                continue

            history_frames = self.history_frames
            session_sampling_rate = camera_fr_dict[beh_session_id]
            session_n_frames = int(session_df.height)
            # Window starts are the same for every column of the session (one
            # recording length, one set of event times): cut them once.
            usv_starts, _ = valid_window_starts(
                np.floor(np.asarray(usv_event_times, dtype=float) * session_sampling_rate).astype(int),
                history_frames, session_n_frames,
            )
            no_usv_starts, _ = valid_window_starts(
                np.floor(np.asarray(no_usv_event_times, dtype=float) * session_sampling_rate).astype(int),
                history_frames, session_n_frames,
            )
            session_window_starts[beh_session_id] = {
                'usv': usv_starts, 'no_usv': no_usv_starts,
                'n_frames': session_n_frames, 'fps': float(session_sampling_rate),
            }

            for full_column_name in session_df.columns:

                base_feature = full_column_name.split('.')[-1]
                if base_feature.isdigit():
                    continue

                # Determine generic key based on prefix
                if full_column_name.startswith(f"{target_mouse_name}."):
                    generic_key = f"self.{base_feature}"
                elif full_column_name.startswith(f"{predictor_mouse_name}."):
                    generic_key = f"other.{base_feature}"
                else:
                    generic_key = base_feature

                if generic_key not in modeling_final_data_dict:
                    modeling_final_data_dict[generic_key] = {}
                if beh_session_id not in modeling_final_data_dict[generic_key]:
                    modeling_final_data_dict[generic_key][beh_session_id] = {}

                # Extract epochs. Events whose full history window does not fit
                # inside the session recording were dropped by `valid_window_starts`
                # above rather than carried forward as NaN rows: leaving them in
                # would silently produce NaN-valued basis projections downstream
                # (np.dot propagates NaN), which the splitting / balancing helpers do
                # not filter out. `cut_history_windows` is the one window cutter the
                # extraction and the shift test share (NaN -> 0 inside the window).
                column_data_np = session_df[full_column_name].to_numpy()
                usv_feature_arr = cut_history_windows(column_data_np, usv_starts, history_frames)
                no_usv_feature_arr = cut_history_windows(column_data_np, no_usv_starts, history_frames)
                if generic_key not in feature_traces:
                    feature_traces[generic_key] = {}
                feature_traces[generic_key][beh_session_id] = column_data_np

                modeling_final_data_dict[generic_key][beh_session_id]['usv_feature_arr'] = usv_feature_arr
                modeling_final_data_dict[generic_key][beh_session_id]['no_usv_feature_arr'] = no_usv_feature_arr
        print("Epoch extraction and renaming complete.")

        if not modeling_final_data_dict:
            print("Warning: Final data dictionary is empty.")
            return

        final_covariate_names = sorted(modeling_final_data_dict.keys())
        total_covariates = len(final_covariate_names)
        first_feat = final_covariate_names[0]
        all_sessions = sorted(modeling_final_data_dict[first_feat].keys())

        alignment_passed = True
        mismatched_sessions = []

        for sess_id in all_sessions:
            # Reference counts for this specific session
            ref_usv_n = modeling_final_data_dict[first_feat][sess_id]['usv_feature_arr'].shape[0]
            ref_none_n = modeling_final_data_dict[first_feat][sess_id]['no_usv_feature_arr'].shape[0]

            for feat in final_covariate_names[1:]:
                feat_usv_n = modeling_final_data_dict[feat][sess_id]['usv_feature_arr'].shape[0]
                feat_none_n = modeling_final_data_dict[feat][sess_id]['no_usv_feature_arr'].shape[0]

                if feat_usv_n != ref_usv_n or feat_none_n != ref_none_n:
                    alignment_passed = False
                    mismatched_sessions.append(sess_id)
                    break

        grand_total_sessions = len(all_sessions)
        grand_total_usv = sum(modeling_final_data_dict[first_feat][s]['usv_feature_arr'].shape[0] for s in all_sessions)
        grand_total_none = sum(modeling_final_data_dict[first_feat][s]['no_usv_feature_arr'].shape[0] for s in all_sessions)

        # The two groups are named for what this run models (bout onsets, single
        # onsets, state samples or bout offsets of the target classes).
        positive_label, negative_label = epoch_class_labels(
            self.modeling_settings['model_params']['model_target_vocal_type'],
            self.modeling_settings['model_params']['onset_target_classes'],
        )
        col_w = max(len(positive_label), len(negative_label), 12)
        tally_w = max(len(positive_label), len(negative_label), len("Unique Features")) + 10
        line_w = max(105, 70 + 2 * col_w)

        print("\n" + "=" * line_w)
        print("MODELING INPUT: GLOBAL AGGREGATE SUMMARY")
        print("=" * line_w)
        print(f"{'#':<4} {'Feature Name':<40} | {'Sess':<6} | {positive_label:<{col_w}} | {negative_label:<{col_w}} | {'Total N'}")
        print("-" * line_w)

        for i, feat in enumerate(final_covariate_names, 1):
            feat_usv_bouts = sum(modeling_final_data_dict[feat][s]['usv_feature_arr'].shape[0] for s in modeling_final_data_dict[feat])
            feat_none_bouts = sum(modeling_final_data_dict[feat][s]['no_usv_feature_arr'].shape[0] for s in modeling_final_data_dict[feat])

            print(f"{i:3}. {feat:<40} | {len(modeling_final_data_dict[feat]):<6} | {feat_usv_bouts:<{col_w}} | {feat_none_bouts:<{col_w}} | {feat_usv_bouts + feat_none_bouts:<8}")

        print("-" * line_w)
        print("PROJECT-WIDE TOTAL TALLY:")
        print(f"  > {'Total Unique Features:':<{tally_w}} {total_covariates}")
        print(f"  > {'Total Sessions:':<{tally_w}} {grand_total_sessions}")
        print(f"  > {'Total ' + positive_label + ':':<{tally_w}} {grand_total_usv}")
        print(f"  > {'Total ' + negative_label + ':':<{tally_w}} {grand_total_none}")
        print(f"  > {'Grand Total Epochs (N):':<{tally_w}} {grand_total_usv + grand_total_none}")
        print(f"  > {'INTRA-SESSION ALIGNMENT:':<{tally_w}} {'PASSED (True)' if alignment_passed else 'FAILED (False)'}")

        if not alignment_passed:
            print(f"  [!] ALERT: Dimensional mismatch in sessions: {set(mismatched_sessions)}")
        print("=" * line_w + "\n")

        save_dir = Path(self.modeling_settings['io']['save_directory'])
        save_path = save_dir / file_name_

        # Backfill the per-session event counts that the audit could not
        # see (it ran on the un-sliced feature dict). For each session we
        # report `{'usv': n_usv, 'no_usv': n_no_usv}` for the anchor
        # feature, which is invariant across features by the alignment
        # check above.
        n_events_per_session = {}
        if final_covariate_names:
            anchor_feat = final_covariate_names[0]
            for sess_id in modeling_final_data_dict[anchor_feat]:
                n_events_per_session[sess_id] = {
                    'usv': int(modeling_final_data_dict[anchor_feat][sess_id]['usv_feature_arr'].shape[0]),
                    'no_usv': int(modeling_final_data_dict[anchor_feat][sess_id]['no_usv_feature_arr'].shape[0]),
                }
        input_metadata['n_events_per_session'] = n_events_per_session
        input_metadata['feature_zoo_kept'] = sorted(modeling_final_data_dict.keys())

        save_dir.mkdir(parents=True, exist_ok=True)

        # Wrap the final data dict in the metadata-injecting helper so
        # the on-disk artifact carries `_input_metadata` alongside the
        # feature data without colliding with any feature key. The per-step shift
        # test's inputs (the processed per-session traces the windows were cut from
        # and the kept window start frames) go in under two more reserved keys.
        artifact = inject_metadata(modeling_final_data_dict, _input_metadata=input_metadata,
                                   **shift_test_inputs_block(feature_traces, session_window_starts))

        # A failed save propagates: the run must not finish with no (or a stale)
        # input artifact on disk while reporting success.
        with atomic_output_path(save_path) as temporary_path, temporary_path.open('wb') as f:
            pickle.dump(artifact, f)
        print(f"\n[+] Successfully saved PER-SESSION renamed modeling input data to:\n    {save_path}"
              f"\n    with the processed traces of {len(feature_traces)} feature(s) inside it.")

    def create_data_splits(self, feature_data: dict, strategy_override: str | None = None):
        """
        A generator that yields train/test splits based on the 'split_strategy'.

        This function reads 'self.modeling_settings' for 'split_strategy',
        'num_splits', and 'test_proportion'. Across all strategies, the training
        fold is down-sampled to a 50/50 class balance (Bout vs. No-Bout), while
        the test fold is kept at the natural class prior. This keeps gradient
        updates informative for both classes during training, while evaluation
        reflects the true imbalance of the task. Metrics should therefore be
        imbalance-robust (e.g., balanced_accuracy, AUC, log-loss).

        Strategies:
        - 'mixed': Pools all sessions into a single sample-level dataset. Uses
          `StratifiedShuffleSplit` on the *unbalanced* pool so each split
          preserves the natural class ratio in both halves. The training fold
          is then down-sampled to 50/50 via `balance_two_class_arrays`; the
          test fold is left at the natural base rate.
        - 'session': Splits the *list* of sessions into train/test sets
          `n_splits` times using `ShuffleSplit`. The training data (pooled from
          training sessions) is balanced per split to 50/50; the test data
          (pooled from test sessions) retains the natural class prior.

        Parameters
        ----------
        feature_data : dict
            The data dictionary for a *single feature* (e.g.,
            `modeling_feature_arr_dict['self.speed']`), where keys are session IDs and
            values contain 'usv_feature_arr' and 'no_usv_feature_arr'.
        strategy_override : str, optional
            If provided, this strategy will be used instead of the one in settings.

        Returns
        -------
        generator
            A generator over the splits; each item is described under Yields.

        Yields
        ------
        tuple
            A tuple of (X_train, y_train, X_test, y_test, groups_train) for each
            split. X_train/y_train are class-balanced; X_test/y_test preserve the
            natural class prior of the source data; groups_train is the session of
            every training row (for the session-grouped inner cross-validation).
        """

        split_strategy = self.modeling_settings['model_validation']['split_strategy']
        if strategy_override:
            split_strategy = strategy_override

        n_splits = self.modeling_settings['model_validation']['n_cv_folds']
        test_proportion = self.modeling_settings['model_validation']['cv_validation_proportion']
        random_state = self.modeling_settings['model_validation']['random_seed']
        # The 50/50 balance and train/test shuffle below draw from one generator seeded
        # with `random_seed`, so the splits reproduce from it alone.
        split_rng = np.random.default_rng(random_state)

        all_sessions = list(feature_data.keys())

        ### Strategy 1: 'mixed' (all sessions together)
        if split_strategy == 'mixed':
            # Pool the feature's entire positive/negative data across all sessions.
            # Only the 'mixed' branch consumes this; the 'session' branch re-pools per
            # train/test subset below and never references it, so this full concatenate
            # is moved inside here to avoid running (and discarding) it when
            # split_strategy == 'session'. pool_session_arrays is a pure concatenate
            # (no RNG), so this is byte-identical.
            X_pos_all, X_neg_all, g_pos_all, g_neg_all = pool_session_arrays(
                feature_data, all_sessions, pos_key="usv_feature_arr", neg_key="no_usv_feature_arr",
                n_frames=self.history_frames, return_groups=True)
            n_pos_total = X_pos_all.shape[0]
            n_neg_total = X_neg_all.shape[0]

            if n_pos_total == 0 or n_neg_total == 0:
                print(f"Warning: No data for one of the classes (pos={n_pos_total}, neg={n_neg_total}). Skipping splits.")
                return

            # Pool all epochs at the natural class prior, then stratified-split.
            X, y = concat_two_class_with_labels(X_pos_all, X_neg_all)
            groups = np.concatenate((g_pos_all, g_neg_all))

            print(f"--- 'mixed' strategy: pooled {X.shape[0]} samples "
                  f"(pos={n_pos_total}, neg={n_neg_total}); splitting at natural rate, balancing train only.")

            sss = StratifiedShuffleSplit(n_splits=n_splits, test_size=test_proportion, random_state=random_state)

            for train_idx, test_idx in sss.split(X, y):
                X_train_all, y_train_all, g_train_all = X[train_idx], y[train_idx], groups[train_idx]
                X_test, y_test = X[test_idx], y[test_idx]

                # Split the training fold back into classes and balance 50/50.
                X_pos_train_bal, X_neg_train_bal, g_pos_bal, g_neg_bal = balance_two_class_arrays(
                    X_train_all[y_train_all == 1], X_train_all[y_train_all == 0], split_rng,
                    groups_pos=g_train_all[y_train_all == 1], groups_neg=g_train_all[y_train_all == 0])

                if X_pos_train_bal.shape[0] == 0:
                    print("Warning: No balanced training data for a 'mixed' split. Skipping.")
                    continue

                X_train, y_train = concat_two_class_with_labels(X_pos_train_bal, X_neg_train_bal)
                yield shuffle_train_test_arrays(X_train, y_train, X_test, y_test, split_rng,
                                                groups_train=np.concatenate((g_pos_bal, g_neg_bal)))

        ### Strategy 2: 'session' (some sessions go to train, some to test)
        elif split_strategy == 'session':
            all_sessions_array = np.array(all_sessions)
            n_sessions = len(all_sessions_array)

            actual_test_proportion = bounded_test_proportion(test_proportion, n_sessions)
            if n_sessions * (1 - actual_test_proportion) < 1:
                print(f"Warning: test_proportion ({test_proportion}) too high for {n_sessions} sessions. Skipping.")
                return

            ss = ShuffleSplit(n_splits=n_splits, test_size=actual_test_proportion, random_state=random_state)

            split_num = 0
            for train_session_idx, test_session_idx in ss.split(all_sessions_array):
                split_num += 1
                train_session_list = all_sessions_array[train_session_idx]
                test_session_list = all_sessions_array[test_session_idx]

                X_pos_train, X_neg_train, g_pos_train, g_neg_train = pool_session_arrays(
                    feature_data, train_session_list, pos_key="usv_feature_arr", neg_key="no_usv_feature_arr",
                    n_frames=self.history_frames, return_groups=True)
                X_pos_test, X_neg_test = pool_session_arrays(feature_data, test_session_list, pos_key="usv_feature_arr", neg_key="no_usv_feature_arr", n_frames=self.history_frames)

                # Balance the TRAINING set ONLY (test fold keeps the natural class prior).
                X_pos_train_bal, X_neg_train_bal, g_pos_bal, g_neg_bal = balance_two_class_arrays(
                    X_pos_train, X_neg_train, split_rng, groups_pos=g_pos_train, groups_neg=g_neg_train)

                if X_pos_train_bal.shape[0] == 0:
                    print(f"Warning: No balanced training data for split {split_num}. Skipping.")
                    continue

                # Create final train arrays (balanced)
                X_train, y_train = concat_two_class_with_labels(X_pos_train_bal, X_neg_train_bal)

                # Create final test arrays (NB: unbalanced!)
                X_test, y_test = concat_two_class_with_labels(X_pos_test, X_neg_test)

                yield shuffle_train_test_arrays(X_train, y_train, X_test, y_test, split_rng,
                                                groups_train=np.concatenate((g_pos_bal, g_neg_bal)))

        else:
            msg = f"Unknown split_strategy: {split_strategy}. Must be 'mixed' or 'session'."
            raise ValueError(msg)

    def _run_model_for_feature_sklearn(self,
                                     feature_name: str,
                                     feature_data: dict,
                                     basis_matrix: np.ndarray,
                                     held_out_session_ids: list | None = None
                                     ) -> tuple[str, dict]:
        """
        Executes a univariate Logistic Regression analysis for a single behavioral or vocal feature.

        This method serves as the core computational engine for the modeling pipeline. It processes
        high-dimensional temporal history data by projecting it onto a reduced basis set to
        extract smooth kernels (filters). It supports parallel execution and implements
        rigorous statistical validation through balanced training and shuffled-label
        null-hypothesis testing.

        The computational workflow includes:
        1.  Projects raw temporal history ([N_events x N_lags])
            onto the provided basis matrix ([N_lags x N_bases]) to obtain compressed feature
            representations ([N_events x N_bases]).
        2.  Utilizes a generator-based splitting strategy (mixed
            sample-pooling or session-exclusive splits) to create independent training
            and testing sets.
        3.  Fits a `LogisticRegressionCV` model with
            integrated Cross-Validation to determine the optimal L1/L2 regularization
            strength (C) for the projected feature set.
        4.  Maps the resulting coefficients back into the
            temporal domain ([coefs x basis.T]) to recover the underlying linear
            filter shape.
        5.  Re-fits the same estimator on a reproducibly label-shuffled copy
            of the training target (seeded per split from `random_seed`) to
            establish a null performance distribution (AUC / log-loss / Brier
            / ECE) for significance testing against the `actual` branch.

        Parameters
        ----------
        feature_name : str
            The identifier for the feature being modeled (e.g., 'self.speed', 'other.usv_cat_1').
        feature_data : dict
            A nested dictionary containing session-specific NumPy arrays for positive
            ('usv_feature_arr') and negative ('no_usv_feature_arr') class samples.
        basis_matrix : np.ndarray
            The projection matrix [frames, bases] used to constrain the temporal
            filter complexity.
        held_out_session_ids : list or None, optional
            Session IDs reserved at extraction time as the held-out test set
            (passed by the dispatcher). They are excluded from every CV split; the
            model is refit once on all development sessions and scored on these
            sessions, the result stored under a top-level ``'heldout'`` key of the
            results dictionary. None or an empty list disables the held-out
            evaluation (no ``'heldout'`` key is written).

        Returns
        -------
        tuple[str, dict]
            A tuple containing the feature name and a results' dictionary. The dictionary
            contains 'actual' and 'null' sub-structures (the 'null' branch holds
            the label-shuffled control — same estimator fit to a permuted target)
            with arrays for:
            - `filter_shapes` : reconstructed temporal filters across splits.
            - `coefs_projected` : raw weights in the basis space.
            - `optimal_C` : regularisation strength selected by `LogisticRegressionCV`.
            - `auc` : threshold-free ranking quality (binary ROC-AUC);
              imbalance-robust but blind to calibration.
            - `score` : balanced accuracy (mean per-class recall).
            - `recall` : positive-class recall (sensitivity); retained alongside
              binary F1 because it isolates the false-negative rate that F1
              blends together with precision.
            - `f1` : binary F1 (harmonic mean of precision and recall).
            - `ll` : log-loss; strictly proper probabilistic score that punishes
              confident wrong predictions.
            - `deviance_explained` : McFadden-style effect size `1 - LL / ln(2)`,
              where the balanced-trained 0.5-intercept null gives `LL_chance = ln(2)`.
              This is the proper-scoring-rule effect size the univariate plots and
              downstream model selection rank / threshold on (balanced accuracy and
              AUC are improper rank/threshold statistics and are NOT a valid
              significance basis).
            - `brier` : Brier score (mean squared error of the positive-class
              probability). Quadratic counterpart to log-loss, more robust to
              occasional overconfidence.
            - `ece` : top-label Expected Calibration Error (10 bins). Measures
              whether "N%-confident" predictions are right N% of the time.
            - `mcc` : Matthews correlation coefficient; chance-corrected,
              imbalance-robust summary in [-1, +1].
            - `confusion_matrix` : (2, 2) per-split matrix with `[0, 1]` label
              ordering. Cheap to persist, lets downstream code derive precision
              and sensitivity / specificity on demand.
            - `n_iter`, `converged`, `fit_time` : optimizer diagnostics exposing
              folds that terminated at `max_iter` without converging.
            - `split_sizes` : metadata tracking the N for each training/test fold.
            When ``held_out_session_ids`` is non-empty (and the pooled data is not
            degenerate) the dictionary also carries a top-level ``'heldout'`` key
            with ``'actual'`` and ``'null'`` records: the same metrics as scalars
            for the development-refit model scored once on the held-out sessions,
            plus ``n_held_out_sessions``, ``n_held_out_events``,
            ``heldout_fit_failed`` (True when the held-out refit raised, leaving
            the metrics NaN) and ``heldout_fit_error`` (the exception type and
            message, or None).
        """

        # Initialize results structure with 'actual' and 'null' keys
        n_splits = self.modeling_settings['model_validation']['n_cv_folds']
        n_bases = basis_matrix.shape[1]
        # The basis is built with `width=self.history_frames`, so its row
        # count is the temporal-filter span; assert they agree so the
        # `filter_shapes` array width and the projected dot products cannot
        # silently diverge from the canonical `__init__` value.
        history_frames = basis_matrix.shape[0]
        assert history_frames == self.history_frames, (
            f"basis_matrix row count ({history_frames}) != self.history_frames "
            f"({self.history_frames}); the basis width and the configured "
            f"filter-history span have diverged."
        )

        # Scalar per-split metrics. `precision` is dropped (recoverable from
        # the saved confusion matrix), Brier/ECE/MCC are added as calibration
        # and chance-corrected summary scores, and `n_iter`/`converged`/
        # `fit_time` expose silent-failure modes of the underlying solver.
        def _scalar():
            """
            Allocate one per-split scalar metric array.

            Parameters
            ----------
            None

            Returns
            -------
            np.ndarray
                Float array of shape (n_splits,) filled with NaN.
            """
            return np.full(n_splits, np.nan)

        def _make_branch():
            """
            Allocate the NaN-filled per-split results container of one branch
            ('actual' or 'null') of the logistic-regression run.

            Parameters
            ----------
            None

            Returns
            -------
            dict
                Keys `filter_shapes` (n_splits, history_frames), `coefs_projected`
                (n_splits, n_bases), `confusion_matrix` (n_splits, 2, 2) and the
                per-split scalar metrics `optimal_C`, `score`, `recall`, `f1`,
                `auc`, `ll`, `deviance_explained`, `brier`, `ece`, `mcc`,
                `n_iter`, `converged`, `fit_time` (each (n_splits,)), all NaN.
            """
            return {
                'filter_shapes': np.full((n_splits, history_frames), np.nan),
                'coefs_projected': np.full((n_splits, n_bases), np.nan),
                'optimal_C': _scalar(),
                'score': _scalar(), 'recall': _scalar(),
                'f1': _scalar(), 'auc': _scalar(),
                'll': _scalar(), 'deviance_explained': _scalar(),
                'brier': _scalar(), 'ece': _scalar(), 'mcc': _scalar(),
                'confusion_matrix': np.full((n_splits, 2, 2), np.nan),
                'n_iter': _scalar(), 'converged': _scalar(), 'fit_time': _scalar()
            }

        # Renamed "shuffled" -> "null" to match the modeling vocabulary used
        # by the multinomial / manifold pipelines (all three mean "same
        # training procedure, label-destroyed control").
        results = {
            'actual': _make_branch(),
            'null': _make_branch(),
            'split_sizes': {'train': [], 'test': []}
        }

        # Held-out reserve carved at extraction time (passed explicitly by the
        # dispatcher). `feature_data` is a per-session dict, so exclusion is a key
        # filter: fold only the DEVELOPMENT sessions (no held-out session enters
        # any CV split) and keep the held-out sessions aside to score the
        # development-refit model once, after the loop. Empty list -- holdout
        # disabled or a legacy pickle -- leaves `dev_feature_data == feature_data`
        # and `held_sessions` empty, an exact no-op.
        held_out_session_ids = held_out_session_ids if held_out_session_ids is not None else []
        _held_set = set(held_out_session_ids)
        dev_sessions = [s for s in feature_data if s not in _held_set]
        held_sessions = [s for s in feature_data if s in _held_set]
        dev_feature_data = {s: feature_data[s] for s in dev_sessions}
        if held_sessions:
            print(
                f"Held-out reserve: {len(held_sessions)} session(s) excluded from "
                f"CV; scored once after the fold loop."
            )

        data_splitter = self.create_data_splits(dev_feature_data)
        split_has_data = False

        lr_settings = self.modeling_settings['hyperparameters']['classical']['logistic_regression']
        for split_idx, (X_train, y_train, X_test, y_test, groups_train) in enumerate(data_splitter):

            if X_train.shape[0] == 0 or X_test.shape[0] == 0:
                continue
            split_has_data = True

            results['split_sizes']['train'].append(X_train.shape[0])
            results['split_sizes']['test'].append(X_test.shape[0])

            X_train_proj = np.dot(X_train, basis_matrix)
            X_test_proj = np.dot(X_test, basis_matrix)

            try:
                lr_max_iter = self.modeling_settings['hyperparameters']['classical']['logistic_regression']['max_iter']
                fit_start = time.perf_counter()
                # Inner folds hold out whole training sessions, as the outer folds do.
                lr_actual = LogisticRegressionCV(
                    penalty=self.modeling_settings['hyperparameters']['classical']['logistic_regression']['penalty'],
                    Cs=self.modeling_settings['hyperparameters']['classical']['logistic_regression']['cs'],
                    cv=classification_inner_cv_splits(y_train, groups_train, lr_settings['cv'],
                                                      self.modeling_settings['model_validation']['random_seed']),
                    class_weight='balanced',
                    solver=self.modeling_settings['hyperparameters']['classical']['logistic_regression']['solver'],
                    max_iter=lr_max_iter,
                    random_state=self.modeling_settings['model_validation']['random_seed']
                ).fit(X_train_proj, y_train)
                fit_time = float(time.perf_counter() - fit_start)

                y_pred_actual = lr_actual.predict(X_test_proj)
                y_proba_actual = lr_actual.predict_proba(X_test_proj)[:, 1]

                results['actual']['coefs_projected'][split_idx, :] = lr_actual.coef_.flatten()
                results['actual']['optimal_C'][split_idx] = lr_actual.C_[0]
                filter_shape_actual = np.dot(lr_actual.coef_, basis_matrix.T).ravel()
                results['actual']['filter_shapes'][split_idx, :] = filter_shape_actual
                results['actual']['score'][split_idx] = balanced_accuracy_score(y_test, y_pred_actual)
                results['actual']['recall'][split_idx] = recall_score(y_test, y_pred_actual, zero_division=0.0)
                results['actual']['f1'][split_idx] = f1_score(y_test, y_pred_actual, average='binary', zero_division=0.0)
                results['actual']['mcc'][split_idx] = safe_matthews_corrcoef(y_test, y_pred_actual)
                results['actual']['confusion_matrix'][split_idx] = safe_confusion_matrix(
                    y_test, y_pred_actual, labels=np.array([0, 1])
                )
                try:
                    results['actual']['n_iter'][split_idx] = float(np.max(lr_actual.n_iter_))
                    results['actual']['converged'][split_idx] = float(results['actual']['n_iter'][split_idx] < lr_max_iter)
                except Exception as e:
                    print(f"[warn] fold diagnostic metric could not be recorded: {e}")
                results['actual']['fit_time'][split_idx] = fit_time

                if len(np.unique(y_test)) > 1:
                    results['actual']['auc'][split_idx] = roc_auc_score(y_test, y_proba_actual)
                    epsilon = 1e-15
                    y_proba_actual_clipped = np.clip(y_proba_actual, epsilon, 1 - epsilon)
                    results['actual']['ll'][split_idx] = log_loss(y_test, y_proba_actual_clipped)
                    # McFadden-style deviance explained: 1 - LL / LL_chance, where the
                    # balanced-trained intercept model predicts 0.5 -> LL_chance = ln(2).
                    # This is the proper-scoring-rule effect size the univariate plots
                    # should rank / threshold on (balanced accuracy and AUC are improper
                    # rank/threshold statistics and are NOT a valid significance basis).
                    results['actual']['deviance_explained'][split_idx] = 1.0 - results['actual']['ll'][split_idx] / np.log(2)
                    results['actual']['brier'][split_idx] = float(brier_score_loss(y_test, y_proba_actual))
                    try:
                        y_proba_2d = np.column_stack([1.0 - y_proba_actual, y_proba_actual])
                        results['actual']['ece'][split_idx] = expected_calibration_error(y_test, y_pred_actual, y_proba_2d, n_bins=self.modeling_settings['diagnostics']['ece_n_bins'])
                    except Exception as e:
                        print(f"[warn] fold diagnostic metric could not be recorded: {e}")

            except Exception as e:
                print(f"  ERROR during ACTUAL model fit/predict for {feature_name}, split {split_idx}: {e}")

            try:
                # Seeded per-split Generator so the label shuffle is reproducible
                # and independent of any ambient global RNG state. Coalesce a None
                # `random_seed` to 0 so the null branch does not crash on `None + split_idx`
                # (matches `run_predictor_audits`).
                shuffle_rng = np.random.default_rng(
                    (self.modeling_settings['model_validation']['random_seed'] or 0) + split_idx + 1
                )
                # Labels shuffled across the whole training set (null_target_permutation).
                y_train_shuffled = y_train[null_target_permutation(y_train.shape[0], shuffle_rng)]

                fit_start = time.perf_counter()
                lr_shuffled = LogisticRegressionCV(
                    penalty=self.modeling_settings['hyperparameters']['classical']['logistic_regression']['penalty'],
                    Cs=self.modeling_settings['hyperparameters']['classical']['logistic_regression']['cs'],
                    cv=classification_inner_cv_splits(y_train_shuffled, groups_train, lr_settings['cv'],
                                                      self.modeling_settings['model_validation']['random_seed']),
                    class_weight='balanced',
                    solver=self.modeling_settings['hyperparameters']['classical']['logistic_regression']['solver'],
                    max_iter=lr_max_iter,
                    random_state=self.modeling_settings['model_validation']['random_seed']
                ).fit(X_train_proj, y_train_shuffled)
                fit_time = float(time.perf_counter() - fit_start)

                y_pred_shuffled = lr_shuffled.predict(X_test_proj)
                y_proba_shuffled = lr_shuffled.predict_proba(X_test_proj)[:, 1]

                results['null']['coefs_projected'][split_idx, :] = lr_shuffled.coef_.flatten()
                results['null']['optimal_C'][split_idx] = lr_shuffled.C_[0]
                filter_shape_shuffled = np.dot(lr_shuffled.coef_, basis_matrix.T).ravel()
                results['null']['filter_shapes'][split_idx, :] = filter_shape_shuffled
                results['null']['score'][split_idx] = balanced_accuracy_score(y_test, y_pred_shuffled)
                results['null']['recall'][split_idx] = recall_score(y_test, y_pred_shuffled, zero_division=0.0)
                results['null']['f1'][split_idx] = f1_score(y_test, y_pred_shuffled, average='binary', zero_division=0.0)
                results['null']['mcc'][split_idx] = safe_matthews_corrcoef(y_test, y_pred_shuffled)
                results['null']['confusion_matrix'][split_idx] = safe_confusion_matrix(
                    y_test, y_pred_shuffled, labels=np.array([0, 1])
                )
                try:
                    results['null']['n_iter'][split_idx] = float(np.max(lr_shuffled.n_iter_))
                    results['null']['converged'][split_idx] = float(results['null']['n_iter'][split_idx] < lr_max_iter)
                except Exception as e:
                    print(f"[warn] fold diagnostic metric could not be recorded: {e}")
                results['null']['fit_time'][split_idx] = fit_time

                if len(np.unique(y_test)) > 1:
                    results['null']['auc'][split_idx] = roc_auc_score(y_test, y_proba_shuffled)
                    epsilon = 1e-15
                    y_proba_shuffled_clipped = np.clip(y_proba_shuffled, epsilon, 1 - epsilon)
                    results['null']['ll'][split_idx] = log_loss(y_test, y_proba_shuffled_clipped)
                    results['null']['deviance_explained'][split_idx] = 1.0 - results['null']['ll'][split_idx] / np.log(2)
                    results['null']['brier'][split_idx] = float(brier_score_loss(y_test, y_proba_shuffled))
                    try:
                        y_proba_2d = np.column_stack([1.0 - y_proba_shuffled, y_proba_shuffled])
                        results['null']['ece'][split_idx] = expected_calibration_error(y_test, y_pred_shuffled, y_proba_2d, n_bins=self.modeling_settings['diagnostics']['ece_n_bins'])
                    except Exception as e:
                        print(f"[warn] fold diagnostic metric could not be recorded: {e}")

            except Exception as e:
                print(f"  ERROR during NULL model fit/predict for {feature_name}, split {split_idx}: {e}")

            # Standardized per-split line: ACTUAL vs NULL headline metrics for
            # this split (NaN where a fold errored or had a single-class test fold).
            print(format_split_line(split_idx + 1, n_splits, {
                'ACTUAL': {'AUC': results['actual']['auc'][split_idx],
                           'LL': results['actual']['ll'][split_idx],
                           'Brier': results['actual']['brier'][split_idx]},
                'NULL': {'AUC': results['null']['auc'][split_idx],
                         'LL': results['null']['ll'][split_idx],
                         'Brier': results['null']['brier'][split_idx]},
            }))

        results['split_sizes']['train'] = np.array(results['split_sizes']['train'])
        results['split_sizes']['test'] = np.array(results['split_sizes']['test'])

        # Honest held-out score (LogisticRegressionCV). Refit on ALL development
        # sessions (balanced training, mirroring the 'session' fold) and score once
        # on the reserved held-out sessions at their natural class prior, for both
        # the real-label model and a shuffled-label null control (the held-out
        # chance floor). The only number untouched by CV selection. Stored as a
        # top-level `results['heldout']`. Skipped when holdout is disabled or the
        # pooled data is degenerate, leaving no `heldout` key -- the pre-holdout
        # schema.
        if held_sessions:
            hist = self.history_frames
            X_pos_dev, X_neg_dev, g_pos_dev, g_neg_dev = pool_session_arrays(
                feature_data, dev_sessions, pos_key="usv_feature_arr",
                neg_key="no_usv_feature_arr", n_frames=hist, return_groups=True
            )
            X_pos_held, X_neg_held = pool_session_arrays(
                feature_data, held_sessions, pos_key="usv_feature_arr",
                neg_key="no_usv_feature_arr", n_frames=hist
            )
            X_pos_dev_bal, X_neg_dev_bal, g_pos_dev_bal, g_neg_dev_bal = balance_two_class_arrays(
                X_pos_dev, X_neg_dev,
                np.random.default_rng((self.modeling_settings['model_validation']['random_seed'] or 0) + n_splits + 2),
                groups_pos=g_pos_dev, groups_neg=g_neg_dev)
            groups_dev = np.concatenate((g_pos_dev_bal, g_neg_dev_bal))
            n_held_events = int(X_pos_held.shape[0] + X_neg_held.shape[0])

            def _empty_heldout_rec():
                """
                Build one NaN-filled held-out record ('actual' or 'null') that the
                held-out refit fills in when the data allow it.

                Parameters
                ----------
                None

                Returns
                -------
                dict
                    The per-split metric keys as scalars (`filter_shapes` a
                    length-history_frames NaN array, `confusion_matrix` a (2, 2)
                    NaN array, the rest NaN) plus `n_held_out_sessions`,
                    `n_held_out_events`, `heldout_fit_failed` (False until the
                    held-out refit raises) and `heldout_fit_error` (None, or the
                    exception type and message of the failed refit).
                """
                return {
                    'filter_shapes': np.full(history_frames, np.nan),
                    'coefs_projected': np.full(n_bases, np.nan),
                    'optimal_C': np.nan,
                    'score': np.nan, 'recall': np.nan, 'f1': np.nan, 'auc': np.nan,
                    'll': np.nan, 'deviance_explained': np.nan,
                    'brier': np.nan, 'ece': np.nan, 'mcc': np.nan,
                    'confusion_matrix': np.full((2, 2), np.nan),
                    'n_iter': np.nan, 'converged': np.nan, 'fit_time': np.nan,
                    'n_held_out_sessions': len(held_sessions),
                    'n_held_out_events': n_held_events,
                    'heldout_fit_failed': False,
                    'heldout_fit_error': None,
                }

            heldout = {'actual': _empty_heldout_rec(), 'null': _empty_heldout_rec()}
            if (X_pos_dev_bal.shape[0] > 0 and X_pos_held.shape[0] > 0
                    and X_neg_held.shape[0] > 0):
                X_train_dev, y_train_dev = concat_two_class_with_labels(X_pos_dev_bal, X_neg_dev_bal)
                X_test_held, y_test_held = concat_two_class_with_labels(X_pos_held, X_neg_held)
                X_train_proj = np.dot(X_train_dev, basis_matrix)
                X_test_proj = np.dot(X_test_held, basis_matrix)
                lr_max_iter = self.modeling_settings['hyperparameters']['classical']['logistic_regression']['max_iter']
                # Distinct-but-deterministic seed for the held-out null permutation;
                # offset the fold seeds by `n_splits` so it never collides with a fold.
                held_rng = np.random.default_rng(
                    (self.modeling_settings['model_validation']['random_seed'] or 0) + n_splits + 1
                )
                for branch in ('actual', 'null'):
                    # The held-out null shuffles labels across the development set.
                    y_train_use = (y_train_dev if branch == 'actual'
                                   else y_train_dev[null_target_permutation(y_train_dev.shape[0], held_rng)])
                    rec = heldout[branch]
                    try:
                        fit_start = time.perf_counter()
                        lr = LogisticRegressionCV(
                            penalty=self.modeling_settings['hyperparameters']['classical']['logistic_regression']['penalty'],
                            Cs=self.modeling_settings['hyperparameters']['classical']['logistic_regression']['cs'],
                            cv=classification_inner_cv_splits(
                                y_train_use, groups_dev,
                                self.modeling_settings['hyperparameters']['classical']['logistic_regression']['cv'],
                                self.modeling_settings['model_validation']['random_seed']),
                            class_weight='balanced',
                            solver=self.modeling_settings['hyperparameters']['classical']['logistic_regression']['solver'],
                            max_iter=lr_max_iter,
                            random_state=self.modeling_settings['model_validation']['random_seed']
                        ).fit(X_train_proj, y_train_use)
                        rec['fit_time'] = float(time.perf_counter() - fit_start)

                        y_pred = lr.predict(X_test_proj)
                        y_proba = lr.predict_proba(X_test_proj)[:, 1]
                        rec['coefs_projected'] = lr.coef_.flatten()
                        rec['optimal_C'] = float(lr.C_[0])
                        rec['filter_shapes'] = np.dot(lr.coef_, basis_matrix.T).ravel()
                        rec['score'] = balanced_accuracy_score(y_test_held, y_pred)
                        rec['recall'] = recall_score(y_test_held, y_pred, zero_division=0.0)
                        rec['f1'] = f1_score(y_test_held, y_pred, average='binary', zero_division=0.0)
                        rec['mcc'] = safe_matthews_corrcoef(y_test_held, y_pred)
                        rec['confusion_matrix'] = safe_confusion_matrix(
                            y_test_held, y_pred, labels=np.array([0, 1])
                        )
                        try:
                            rec['n_iter'] = float(np.max(lr.n_iter_))
                            rec['converged'] = float(rec['n_iter'] < lr_max_iter)
                        except Exception as e:
                            print(f"[warn] held-out diagnostic metric could not be recorded: {e}")
                        if len(np.unique(y_test_held)) > 1:
                            rec['auc'] = roc_auc_score(y_test_held, y_proba)
                            epsilon = 1e-15
                            y_proba_clipped = np.clip(y_proba, epsilon, 1 - epsilon)
                            rec['ll'] = log_loss(y_test_held, y_proba_clipped)
                            rec['deviance_explained'] = 1.0 - rec['ll'] / np.log(2)
                            rec['brier'] = float(brier_score_loss(y_test_held, y_proba))
                            try:
                                y_proba_2d = np.column_stack([1.0 - y_proba, y_proba])
                                rec['ece'] = expected_calibration_error(y_test_held, y_pred, y_proba_2d, n_bins=self.modeling_settings['diagnostics']['ece_n_bins'])
                            except Exception as e:
                                print(f"[warn] held-out diagnostic metric could not be recorded: {e}")
                    except Exception as e:
                        print(f"  ERROR during held-out {branch} fit/predict for {feature_name}: {e}")
                        # Record the failure explicitly so a NaN held-out score is never
                        # mistaken for a fitted one.
                        rec['heldout_fit_failed'] = True
                        rec['heldout_fit_error'] = f"{type(e).__name__}: {e}"
            results['heldout'] = heldout

        if not split_has_data:
            print(f"  --- No valid splits processed for feature: {feature_name} ---")

        return feature_name, results

    def _run_model_for_feature_jax(self,
                                   feature_name: str,
                                   feature_data: dict,
                                   held_out_session_ids: list | None = None
                                   ) -> tuple[str, dict]:
        """
        Executes a univariate two-class analysis for a single feature with the JAX engine.

        The engine is the multinomial category model with two classes
        (``SmoothMultinomialLogisticRegression``): a smooth logistic regression on the B-spline
        lag basis, penalties and optimizer of ``hyperparameters.linear_models.binary_logistic``.
        The experimental design is the onset task's, shared with the sklearn and pygam engines:
        ``create_data_splits`` balances every training fold to 50/50 and keeps the test fold at
        its natural class prior, the null refits the same model on a reproducibly label-shuffled
        copy of the training target, and the metrics are those of the other engines, so the
        selection's screen reads this engine's ``actual`` / ``null`` log-losses unchanged.

        The computational workflow includes:
        1.  Resolves the basis and the effective penalties from the ``binary_logistic`` block
            (``binary_logistic_basis``; tuning is refused).
        2.  Projects every training and test window onto the basis (``binary_logistic_design``).
        3.  Fits the two-class model on the balanced training rows (``fit_binary_logistic``) and
            scores the natural-prior test rows at ``diagnostics.binary_decision_threshold``.
        4.  Stores the log-odds coefficients (positive-class row minus negative-class row) in the
            basis space and mapped back to the frame axis as the filter shape.
        5.  Refits on the label-shuffled target for the ``null`` branch, seeded per split.

        Parameters
        ----------
        feature_name : str
            The identifier for the feature being modeled (e.g., 'self.speed', 'other.usv_cat_1').
        feature_data : dict
            A nested dictionary containing session-specific NumPy arrays for positive
            ('usv_feature_arr') and negative ('no_usv_feature_arr') class samples.
        held_out_session_ids : list or None, optional
            Session IDs reserved at extraction time as the held-out test set
            (passed by the dispatcher). They are excluded from every CV split; the
            model is refit once on all development sessions and scored on these
            sessions, the result stored under a top-level ``'heldout'`` key of the
            results dictionary. None or an empty list disables the held-out
            evaluation (no ``'heldout'`` key is written).

        Returns
        -------
        tuple[str, dict]
            The feature name and a results dictionary with the ``'actual'`` and ``'null'``
            branches of the sklearn engine (``filter_shapes``, ``coefs_projected``, ``score``,
            ``recall``, ``f1``, ``auc``, ``ll``, ``deviance_explained``, ``brier``, ``ece``,
            ``mcc``, ``confusion_matrix``, ``n_iter``, ``converged``, ``fit_time`` per split;
            ``optimal_C`` is kept for schema parity and stays NaN, the engine has no C grid),
            ``split_sizes``, and, when ``held_out_session_ids`` is non-empty and the pooled data
            is not degenerate, a top-level ``'heldout'`` record of the same shape as the sklearn
            engine's (``n_held_out_sessions``, ``n_held_out_events``, ``heldout_fit_failed``,
            ``heldout_fit_error`` included).
        """

        block = self.modeling_settings['hyperparameters']['linear_models'][BINARY_LOGISTIC_BLOCK]
        basis, hp = binary_logistic_basis(block, self.history_frames)
        n_splits = self.modeling_settings['model_validation']['n_cv_folds']
        history_frames = self.history_frames
        n_bases = basis.shape[1] if basis is not None else history_frames
        base_seed = self.modeling_settings['model_validation']['random_seed'] or 0
        ece_n_bins = self.modeling_settings['diagnostics']['ece_n_bins']
        decision_threshold = self.modeling_settings['diagnostics']['binary_decision_threshold']

        def _scalar():
            """
            Allocate one per-split scalar metric array.

            Parameters
            ----------
            None

            Returns
            -------
            np.ndarray
                Float array of shape (n_splits,) filled with NaN.
            """
            return np.full(n_splits, np.nan)

        def _make_branch():
            """
            Allocate the NaN-filled per-split results container of one branch
            ('actual' or 'null') of the two-class run, with the sklearn engine's keys.

            Parameters
            ----------
            None

            Returns
            -------
            dict
                Keys `filter_shapes` (n_splits, history_frames), `coefs_projected`
                (n_splits, n_bases), `confusion_matrix` (n_splits, 2, 2) and the
                per-split scalar metrics `optimal_C`, `score`, `recall`, `f1`,
                `auc`, `ll`, `deviance_explained`, `brier`, `ece`, `mcc`,
                `n_iter`, `converged`, `fit_time` (each (n_splits,)), all NaN.
            """
            return {
                'filter_shapes': np.full((n_splits, history_frames), np.nan),
                'coefs_projected': np.full((n_splits, n_bases), np.nan),
                'optimal_C': _scalar(),
                'score': _scalar(), 'recall': _scalar(),
                'f1': _scalar(), 'auc': _scalar(),
                'll': _scalar(), 'deviance_explained': _scalar(),
                'brier': _scalar(), 'ece': _scalar(), 'mcc': _scalar(),
                'confusion_matrix': np.full((n_splits, 2, 2), np.nan),
                'n_iter': _scalar(), 'converged': _scalar(), 'fit_time': _scalar()
            }

        def _score(record: dict, y_true: np.ndarray, proba: np.ndarray, pred: np.ndarray) -> None:
            """
            Fill one record (a per-split slot or the held-out record) with the two-class
            metrics of the sklearn engine: balanced accuracy, recall, F1, MCC, the confusion
            matrix, and, when both classes are present, AUC, log-loss, deviance explained
            against the ln 2 balanced-coin floor, Brier and ECE.

            Parameters
            ----------
            record (dict)
                A mapping from metric key to a writable slot (``_Slot``).
            y_true (np.ndarray)
                Test labels.
            proba (np.ndarray)
                Predicted probability of the positive class.
            pred (np.ndarray)
                Predicted labels at the decision threshold.

            Returns
            -------
            None
            """
            y_int = y_true.astype(int)
            record['score'] = balanced_accuracy_score(y_int, pred)
            record['recall'] = recall_score(y_int, pred, zero_division=0.0)
            record['f1'] = f1_score(y_int, pred, average='binary', zero_division=0.0)
            record['mcc'] = safe_matthews_corrcoef(y_int, pred)
            record['confusion_matrix'] = safe_confusion_matrix(y_int, pred, labels=np.array([0, 1]))
            if len(np.unique(y_int)) > 1:
                record['auc'] = roc_auc_score(y_int, proba)
                clipped = np.clip(proba, 1e-15, 1 - 1e-15)
                record['ll'] = log_loss(y_int, clipped)
                record['deviance_explained'] = 1.0 - record['ll'] / np.log(2)
                record['brier'] = float(brier_score_loss(y_int, proba))
                try:
                    proba_2d = np.column_stack([1.0 - proba, proba])
                    record['ece'] = expected_calibration_error(y_int, pred, proba_2d, n_bins=ece_n_bins)
                except Exception as e:
                    print(f"[warn] fold diagnostic metric could not be recorded: {e}")

        class _Slot(dict):
            """
            A view of one split's slot in a branch: ``slot[key] = value`` writes
            ``branch[key][split_idx]``, so ``_score`` fills per-split arrays and the
            scalar held-out record through the same code.

            Parameters
            ----------
            branch (dict)
                The per-split arrays of one branch.
            split_idx (int)
                The split written.
            """

            def __init__(self, branch: dict, split_idx: int) -> None:
                super().__init__()
                self.branch = branch
                self.split_idx = split_idx

            def __setitem__(self, key, value) -> None:
                self.branch[key][self.split_idx] = value

            def __getitem__(self, key):
                return self.branch[key][self.split_idx]

        results = {
            'actual': _make_branch(),
            'null': _make_branch(),
            'split_sizes': {'train': [], 'test': []}
        }

        held_out_session_ids = held_out_session_ids if held_out_session_ids is not None else []
        _held_set = set(held_out_session_ids)
        dev_sessions = [s for s in feature_data if s not in _held_set]
        held_sessions = [s for s in feature_data if s in _held_set]
        dev_feature_data = {s: feature_data[s] for s in dev_sessions}
        if held_sessions:
            print(
                f"Held-out reserve: {len(held_sessions)} session(s) excluded from "
                f"CV; scored once after the fold loop."
            )

        split_has_data = False
        for split_idx, (X_train, y_train, X_test, y_test, _groups_train) in enumerate(
                self.create_data_splits(dev_feature_data)):
            if split_idx >= n_splits:
                break
            if X_train.shape[0] == 0 or X_test.shape[0] == 0:
                continue
            split_has_data = True
            results['split_sizes']['train'].append(X_train.shape[0])
            results['split_sizes']['test'].append(X_test.shape[0])

            design_train = binary_logistic_design([X_train], basis)
            design_test = binary_logistic_design([X_test], basis)
            # Seeded per-split Generator so the label shuffle is reproducible and independent
            # of any ambient global RNG state (the same seeding as the sklearn engine).
            shuffle_rng = np.random.default_rng(base_seed + split_idx + 1)
            y_train_null = y_train[null_target_permutation(y_train.shape[0], shuffle_rng)]
            for branch, y_fit in (('actual', y_train), ('null', y_train_null)):
                try:
                    fit_start = time.perf_counter()
                    model = fit_binary_logistic(design_train, y_fit, 1, hp, base_seed + split_idx)
                    fit_time = float(time.perf_counter() - fit_start)
                    proba = binary_logistic_probability(model, design_test)
                    pred = (proba >= decision_threshold).astype(int)
                    record = results[branch]
                    record['coefs_projected'][split_idx, :] = binary_logistic_coefficients(model)
                    record['filter_shapes'][split_idx, :] = binary_logistic_filter_shapes(
                        model, basis, 1, history_frames)[0]
                    record['n_iter'][split_idx] = float(model.n_iter_)
                    record['converged'][split_idx] = float(bool(model.converged_))
                    record['fit_time'][split_idx] = fit_time
                    _score(_Slot(record, split_idx), y_test, proba, pred)
                except Exception as e:
                    print(f"  ERROR during {branch.upper()} model fit/predict for {feature_name}, split {split_idx}: {e}")

            print(format_split_line(split_idx + 1, n_splits, {
                'ACTUAL': {'AUC': results['actual']['auc'][split_idx],
                           'LL': results['actual']['ll'][split_idx],
                           'Brier': results['actual']['brier'][split_idx]},
                'NULL': {'AUC': results['null']['auc'][split_idx],
                         'LL': results['null']['ll'][split_idx],
                         'Brier': results['null']['brier'][split_idx]},
            }))

        results['split_sizes']['train'] = np.array(results['split_sizes']['train'])
        results['split_sizes']['test'] = np.array(results['split_sizes']['test'])

        # Honest held-out score. Refit on ALL development sessions (balanced training,
        # mirroring the 'session' fold) and score once on the reserved held-out sessions at
        # their natural class prior, for both the real-label model and a shuffled-label null.
        if held_sessions:
            X_pos_dev, X_neg_dev, g_pos_dev, g_neg_dev = pool_session_arrays(
                feature_data, dev_sessions, pos_key="usv_feature_arr",
                neg_key="no_usv_feature_arr", n_frames=history_frames, return_groups=True
            )
            X_pos_held, X_neg_held = pool_session_arrays(
                feature_data, held_sessions, pos_key="usv_feature_arr",
                neg_key="no_usv_feature_arr", n_frames=history_frames
            )
            X_pos_dev_bal, X_neg_dev_bal, _g_pos_bal, _g_neg_bal = balance_two_class_arrays(
                X_pos_dev, X_neg_dev,
                np.random.default_rng(base_seed + n_splits + 2),
                groups_pos=g_pos_dev, groups_neg=g_neg_dev)
            n_held_events = int(X_pos_held.shape[0] + X_neg_held.shape[0])

            def _empty_heldout_rec():
                """
                Build one NaN-filled held-out record ('actual' or 'null') that the
                held-out refit fills in when the data allow it.

                Parameters
                ----------
                None

                Returns
                -------
                dict
                    The per-split metric keys as scalars (`filter_shapes` a
                    length-history_frames NaN array, `confusion_matrix` a (2, 2)
                    NaN array, the rest NaN) plus `n_held_out_sessions`,
                    `n_held_out_events`, `heldout_fit_failed` (False until the
                    held-out refit raises) and `heldout_fit_error` (None, or the
                    exception type and message of the failed refit).
                """
                return {
                    'filter_shapes': np.full(history_frames, np.nan),
                    'coefs_projected': np.full(n_bases, np.nan),
                    'optimal_C': np.nan,
                    'score': np.nan, 'recall': np.nan, 'f1': np.nan, 'auc': np.nan,
                    'll': np.nan, 'deviance_explained': np.nan,
                    'brier': np.nan, 'ece': np.nan, 'mcc': np.nan,
                    'confusion_matrix': np.full((2, 2), np.nan),
                    'n_iter': np.nan, 'converged': np.nan, 'fit_time': np.nan,
                    'n_held_out_sessions': len(held_sessions),
                    'n_held_out_events': n_held_events,
                    'heldout_fit_failed': False,
                    'heldout_fit_error': None,
                }

            heldout = {'actual': _empty_heldout_rec(), 'null': _empty_heldout_rec()}
            if (X_pos_dev_bal.shape[0] > 0 and X_pos_held.shape[0] > 0
                    and X_neg_held.shape[0] > 0):
                X_train_dev, y_train_dev = concat_two_class_with_labels(X_pos_dev_bal, X_neg_dev_bal)
                X_test_held, y_test_held = concat_two_class_with_labels(X_pos_held, X_neg_held)
                design_dev = binary_logistic_design([X_train_dev], basis)
                design_held = binary_logistic_design([X_test_held], basis)
                # Distinct-but-deterministic seed for the held-out null permutation;
                # offset the fold seeds by `n_splits` so it never collides with a fold.
                held_rng = np.random.default_rng(base_seed + n_splits + 1)
                for branch in ('actual', 'null'):
                    y_train_use = (y_train_dev if branch == 'actual'
                                   else y_train_dev[null_target_permutation(y_train_dev.shape[0], held_rng)])
                    rec = heldout[branch]
                    try:
                        fit_start = time.perf_counter()
                        model = fit_binary_logistic(design_dev, y_train_use, 1, hp, base_seed + n_splits)
                        rec['fit_time'] = float(time.perf_counter() - fit_start)
                        proba = binary_logistic_probability(model, design_held)
                        pred = (proba >= decision_threshold).astype(int)
                        rec['coefs_projected'] = binary_logistic_coefficients(model)
                        rec['filter_shapes'] = binary_logistic_filter_shapes(model, basis, 1, history_frames)[0]
                        rec['n_iter'] = float(model.n_iter_)
                        rec['converged'] = float(bool(model.converged_))
                        _score(rec, y_test_held, proba, pred)
                    except Exception as e:
                        print(f"  ERROR during held-out {branch} fit/predict for {feature_name}: {e}")
                        rec['heldout_fit_failed'] = True
                        rec['heldout_fit_error'] = f"{type(e).__name__}: {e}"
            results['heldout'] = heldout

        if not split_has_data:
            print(f"  --- No valid splits processed for feature: {feature_name} ---")

        return feature_name, results

    def _run_model_for_feature_pygam(self,
                                   feature_name: str,
                                   feature_data: dict,
                                   basis_matrix: np.ndarray,  # noqa: ARG002  NOT USED; shared engine interface, tests pass basis_matrix= by keyword
                                   held_out_session_ids: list | None = None
                                   ) -> tuple[str, dict]:
        """
        Runs modeling analysis for a single feature using pygam's LogisticGAM
        with a 2D tensor product spline (te) to find a smooth filter.

        This function runs two models in parallel within a single loop for each split:
        1.  Fits a model using the `split_strategy` from settings
            (e.g., 'session') on the real "Bout vs. No-Bout" data.
        2.  Fits a *null* model on the SAME training epochs with the
            training labels permuted (a label-shuffle permutation test),
            evaluated against the real test labels.

        The code covers the following steps:
        1.  It fits a `pygam.LogisticGAM` model. The core of
            this model is a `te(0, 1, ...)` term (tensor product spline). This
            fits a single, smooth 2D *surface* that represents the log-odds
            contribution based on the *interaction* between the feature's value
            (axis 0) and the time lag (axis 1). This is a non-linear filter.
        2.  The surface is fitted under pyGAM's smoothness penalty (penalizing
            the "wiggliness" of the 2D surface) at a FIXED strength: the
            `lam` of the settings' `hyperparameters.classical.pygam.lam_penalty`
            (0.6), or, when that is null, pyGAM's own per-term default (also
            0.6). The strength is never tuned: pyGAM selects it (by GCV/UBRE)
            only in `gridsearch()`, which this pipeline does not call.
        3.  It calculates metrics for both the 'actual' data
            and a 'null' (label-shuffled) model. Note: For evaluation, the tiled
            probabilities from the test set are averaged per-epoch before
            calculating scores like AUC, F1, etc., against the original y_test labels.
        4.  It extracts the 1D *linear filter shape* by
            calculating the partial dependence (the difference in the predicted
            per-frame probability, `predict_mu`, not in log-odds) for a one-unit
            change in the feature value (from 0 to 1, so from the feature's mean
            to one standard deviation above it, the features being z-scored) at
            each time point.
        5.  The function returns the feature name and a nested dictionary
            containing all results.

        Parameters
        ----------
        feature_name : str
            The name of the behavioral feature (e.g., 'self.speed').
        feature_data : dict
            The data dictionary for this single feature, containing session IDs as
            keys, which in turn contain 'usv_feature_arr' and 'no_usv_feature_arr'.
        basis_matrix : np.ndarray
            This argument is **ignored** by the `pygam` method but is included
            for API compatibility with the `run_model_analysis_parallel` caller.
        held_out_session_ids : list or None, optional
            Session IDs reserved at extraction time as the held-out test set
            (passed by the dispatcher). They are excluded from every CV split; the
            model is refit once on all development sessions and scored on these
            sessions, the result stored under a top-level ``'heldout'`` key of the
            results dictionary. None or an empty list disables the held-out
            evaluation (no ``'heldout'`` key is written).

        Returns
        -------
        tuple[str, dict]
            A tuple containing:
            1. feature_name (str): The name of the feature analyzed.
            2. results (dict): A nested dictionary containing 'actual' and 'null'
               keys (the 'null' branch holds the label-shuffled control), each
               holding arrays of metrics:
               - `filter_shapes` : 1D partial-dependence filter per split.
               - `auc` : binary ROC-AUC (threshold-free ranking).
               - `score` : balanced accuracy.
               - `recall`, `f1` : standard imbalance-robust summaries.
               - `ll` : log-loss (strictly proper probabilistic score).
               - `deviance_explained` : McFadden-style effect size `1 - LL / ln(2)`
                 (balanced-trained 0.5-intercept null), matching the sklearn branch;
                 the proper-scoring significance basis used downstream.
               - `brier` : mean squared error on predicted probabilities.
               - `ece` : top-label calibration error (10 equal-width bins).
               - `mcc` : Matthews correlation coefficient.
               - `confusion_matrix` : (2, 2) per-split confusion matrix.
               - `n_iter`, `converged`, `fit_time` : optimizer diagnostics.
               Also contains a 'split_sizes' key. 'null' metrics are NaN if not
               calculated.
            When ``held_out_session_ids`` is non-empty (and the pooled data is not
            degenerate) the dictionary also carries a top-level ``'heldout'`` key
            with ``'actual'`` and ``'null'`` records: the same metrics as scalars
            for the development-refit model scored once on the held-out sessions,
            plus ``n_held_out_sessions``, ``n_held_out_events``,
            ``heldout_fit_failed`` (True when the held-out refit raised, leaving
            the metrics NaN) and ``heldout_fit_error`` (the exception type and
            message, or None).
        """

        print(f"--- Running [pygam] analysis for feature: {feature_name} ---")

        n_splits = self.modeling_settings['model_validation']['n_cv_folds']
        history_frames = self.history_frames

        pygam_params = self.modeling_settings['hyperparameters']['classical']['pygam']
        n_splines_time = pygam_params['n_splines_time']
        n_splines_value = pygam_params['n_splines_value']
        lam_penalty = pygam_params['lam_penalty']
        max_iterations = pygam_params['max_iterations']
        tol_val = pygam_params['tol_val']

        gam_kwargs_actual = {
            'max_iter': max_iterations,
            'tol': tol_val
        }

        if lam_penalty is not None:
            gam_kwargs_actual['lam'] = lam_penalty
            print(f"  Using FIXED smoothness penalty: lam={lam_penalty}")
        else:
            print("  Using pyGAM's default smoothness penalty (lam_penalty is null; not tuned)")

        gam_kwargs_shuffled = {
            'max_iter': max_iterations,
            'tol': tol_val
        }

        if lam_penalty is not None:
            gam_kwargs_shuffled['lam'] = lam_penalty

        def _scalar():
            """
            Allocate one per-split scalar metric array.

            Parameters
            ----------
            None

            Returns
            -------
            np.ndarray
                Float array of shape (n_splits,) filled with NaN.
            """
            return np.full(n_splits, np.nan)

        def _make_pygam_branch():
            """
            Allocate the per-split results container of one branch ('actual' or
            'null') of the pyGAM run.

            Parameters
            ----------
            None

            Returns
            -------
            dict
                Same keys as the logistic-regression branch: `filter_shapes`
                (n_splits, history_frames) and the per-split scalar metrics filled
                with NaN, `confusion_matrix` (n_splits, 2, 2) NaN, and
                `coefs_projected` / `optimal_C` as empty (n_splits, 0) arrays
                because the GAM has no basis coefficients or C.
            """
            return {
                'filter_shapes': np.full((n_splits, history_frames), np.nan),
                'coefs_projected': np.empty((n_splits, 0)),
                'optimal_C': np.empty((n_splits, 0)),
                'score': _scalar(), 'recall': _scalar(),
                'f1': _scalar(), 'auc': _scalar(), 'll': _scalar(), 'deviance_explained': _scalar(),
                'brier': _scalar(), 'ece': _scalar(), 'mcc': _scalar(),
                'confusion_matrix': np.full((n_splits, 2, 2), np.nan),
                'n_iter': _scalar(), 'converged': _scalar(), 'fit_time': _scalar()
            }

        results = {
            'actual': _make_pygam_branch(),
            'null': _make_pygam_branch(),
            'split_sizes': {'train': [], 'test': []}
        }

        time_indices = np.arange(history_frames, dtype=np.float32)

        # Partial-dependence grids depend only on history_frames and
        # time_indices, so they are identical across every split and both
        # the actual and null branches; build them once here.
        grid_X_0 = np.stack([np.zeros(history_frames, dtype=np.float32), time_indices], axis=1)
        grid_X_1 = np.stack([np.ones(history_frames, dtype=np.float32), time_indices], axis=1)

        def unroll_data_for_gam(X):
            """
            Unroll a feature-history matrix into the (value, lag) two-column
            layout of the tensor-product spline, with the float32 lag indices
            of the enclosing scope (see `unroll_history_matrix`).

            Parameters
            ----------
            X : np.ndarray
                Feature-history matrix of shape (n_samples, history_frames).

            Returns
            -------
            np.ndarray
                float32 array of shape (n_samples * history_frames, 2).
            """
            return unroll_history_matrix(X, time_indices=time_indices)

        # Held-out reserve carved at extraction time (passed explicitly by the
        # dispatcher). `feature_data` is a per-session dict, so exclusion is a key
        # filter: fold only the DEVELOPMENT sessions and keep the held-out sessions
        # aside to score the development-refit model once, after the loop. Empty
        # list -- holdout disabled or a legacy pickle -- leaves
        # `dev_feature_data == feature_data` and `held_sessions` empty, a no-op.
        held_out_session_ids = held_out_session_ids if held_out_session_ids is not None else []
        _held_set = set(held_out_session_ids)
        dev_sessions = [s for s in feature_data if s not in _held_set]
        held_sessions = [s for s in feature_data if s in _held_set]
        dev_feature_data = {s: feature_data[s] for s in dev_sessions}
        if held_sessions:
            print(
                f"Held-out reserve: {len(held_sessions)} session(s) excluded from "
                f"CV; scored once after the fold loop."
            )

        actual_data_splitter = self.create_data_splits(dev_feature_data, strategy_override=None)

        split_has_data_actual = False

        for split_idx, actual_split in enumerate(actual_data_splitter):

            if split_idx >= n_splits:
                break

            if actual_split and actual_split[0].shape[0] > 0 and actual_split[2].shape[0] > 0:
                (X_train, y_train, X_test, y_test, _groups_train) = actual_split
                split_has_data_actual = True

                results['split_sizes']['train'].append(X_train.shape[0])
                results['split_sizes']['test'].append(X_test.shape[0])

                y_train_tiled = np.repeat(y_train.astype(np.float32), history_frames)
                y_test_int = y_test.astype(int)
                X_train_gam = unroll_data_for_gam(X_train.astype(np.float32))
                X_test_gam = unroll_data_for_gam(X_test.astype(np.float32))

                try:
                    fit_start = time.perf_counter()
                    gam_actual = LogisticGAM(
                        te(0, 1, n_splines=[n_splines_value, n_splines_time]), **gam_kwargs_actual
                    ).fit(X_train_gam, y_train_tiled)
                    fit_time = float(time.perf_counter() - fit_start)

                    diffs = gam_actual.logs_['diffs']
                    # `gam.logs_` is a `defaultdict(list)` initialized
                    # by pygam in `fit()`, so direct subscript access
                    # returns `[]` for missing keys without `KeyError`.

                    y_proba_tiled = gam_actual.predict_proba(X_test_gam)
                    y_proba_mean_epoch = np.mean(y_proba_tiled.reshape(X_test.shape), axis=1)
                    y_pred_mean_epoch = (y_proba_mean_epoch >= self.modeling_settings['diagnostics']['binary_decision_threshold']).astype(int)

                    # predict_mu returns the Bernoulli mean (probability), not log-odds.
                    prob_0 = gam_actual.predict_mu(grid_X_0).astype(np.float32)
                    prob_1 = gam_actual.predict_mu(grid_X_1).astype(np.float32)

                    results['actual']['filter_shapes'][split_idx, :] = (prob_1 - prob_0).flatten()
                    results['actual']['score'][split_idx] = balanced_accuracy_score(y_test_int, y_pred_mean_epoch)
                    results['actual']['recall'][split_idx] = recall_score(y_test_int, y_pred_mean_epoch, zero_division=0.0)
                    results['actual']['f1'][split_idx] = f1_score(y_test_int, y_pred_mean_epoch, average='binary', zero_division=0.0)
                    results['actual']['mcc'][split_idx] = safe_matthews_corrcoef(y_test_int, y_pred_mean_epoch)
                    results['actual']['confusion_matrix'][split_idx] = safe_confusion_matrix(
                        y_test_int, y_pred_mean_epoch, labels=np.array([0, 1])
                    )
                    results['actual']['n_iter'][split_idx] = float(len(diffs))
                    results['actual']['converged'][split_idx] = float(bool(diffs and diffs[-1] < tol_val))
                    results['actual']['fit_time'][split_idx] = fit_time

                    if len(np.unique(y_test_int)) > 1:
                        results['actual']['auc'][split_idx] = roc_auc_score(y_test_int, y_proba_mean_epoch)
                        results['actual']['ll'][split_idx] = log_loss(y_test_int, np.clip(y_proba_mean_epoch, 1e-15, 1 - 1e-15))
                        results['actual']['deviance_explained'][split_idx] = 1.0 - results['actual']['ll'][split_idx] / np.log(2)
                        results['actual']['brier'][split_idx] = float(brier_score_loss(y_test_int, y_proba_mean_epoch))
                        try:
                            y_proba_2d = np.column_stack([1.0 - y_proba_mean_epoch, y_proba_mean_epoch])
                            results['actual']['ece'][split_idx] = expected_calibration_error(y_test_int, y_pred_mean_epoch, y_proba_2d, n_bins=self.modeling_settings['diagnostics']['ece_n_bins'])
                        except Exception as e:
                            print(f"[warn] fold diagnostic metric could not be recorded: {e}")

                except Exception as e:
                    print(f"  ERROR during ACTUAL [pygam] fit/predict for {feature_name}, split {split_idx}: {e}")

            if actual_split and actual_split[0].shape[0] > 0 and actual_split[2].shape[0] > 0:
                # Null model: refit on a LABEL-PERMUTED copy of the same training
                # epochs (reusing the actual split's `X_train_gam` / `X_test_gam`),
                # evaluated against the real `y_test`. This is the canonical
                # permutation test — "does this feature's history carry genuine
                # bout-onset information beyond the marginal rate" — and mirrors
                # the sklearn engine's `y_train_shuffled` null. Seeded per split so
                # the permutation is reproducible and independent of global RNG.
                #
                # IMPORTANT — only LOG-LOSS (`ll`) is a valid actual-vs-null
                # comparison for this null, and `vocal_onset_model_selection`
                # screens on `ll` for exactly that reason. The null's reported
                # `auc` / `score` (balanced accuracy) are NOT interpretable: the
                # GAM on shuffled labels predicts probabilities tightly clustered
                # around 0.5, and a tiny finite-sample residual correlation with
                # the feature makes those near-0.5 probabilities monotone in it,
                # which rank-based AUC and the 0.5-threshold balanced accuracy
                # blow up to ~0 or ~1 (sign set by the residual). Log-loss is a
                # proper scoring rule and correctly reads the ~0.5 null as chance.
                # Coalesce a None `random_seed` to 0 so the null branch does not crash
                # on `None + split_idx` (matches `run_predictor_audits`).
                shuffle_rng = np.random.default_rng(
                    (self.modeling_settings['model_validation']['random_seed'] or 0) + split_idx + 1
                )
                # Labels shuffled across the whole training set (null_target_permutation).
                y_train_tiled_null = np.repeat(
                    y_train[null_target_permutation(y_train.shape[0], shuffle_rng)].astype(np.float32), history_frames
                )

                try:
                    fit_start = time.perf_counter()
                    gam_shuffled = LogisticGAM(
                        te(0, 1, n_splines=[n_splines_value, n_splines_time]), **gam_kwargs_shuffled
                    ).fit(X_train_gam, y_train_tiled_null)
                    fit_time = float(time.perf_counter() - fit_start)

                    y_proba_shuffled_tiled = gam_shuffled.predict_proba(X_test_gam)
                    y_proba_shuffled_mean = np.mean(y_proba_shuffled_tiled.reshape(X_test.shape), axis=1)
                    y_pred_shuffled_mean = (y_proba_shuffled_mean >= self.modeling_settings['diagnostics']['binary_decision_threshold']).astype(int)

                    # predict_mu returns the Bernoulli mean (probability), not log-odds.
                    # grid_X_0/grid_X_1 are loop-invariant and identical to the
                    # actual branch, so they are reused here.
                    prob_0_null = gam_shuffled.predict_mu(grid_X_0).astype(np.float32)
                    prob_1_null = gam_shuffled.predict_mu(grid_X_1).astype(np.float32)
                    filter_shape_null = (prob_1_null - prob_0_null).flatten()
                    results['null']['filter_shapes'][split_idx, :] = filter_shape_null

                    results['null']['score'][split_idx] = balanced_accuracy_score(y_test_int, y_pred_shuffled_mean)
                    results['null']['recall'][split_idx] = recall_score(y_test_int, y_pred_shuffled_mean, zero_division=0.0)
                    results['null']['f1'][split_idx] = f1_score(y_test_int, y_pred_shuffled_mean, average='binary', zero_division=0.0)
                    results['null']['mcc'][split_idx] = safe_matthews_corrcoef(y_test_int, y_pred_shuffled_mean)
                    results['null']['confusion_matrix'][split_idx] = safe_confusion_matrix(
                        y_test_int, y_pred_shuffled_mean, labels=np.array([0, 1])
                    )
                    null_diffs = gam_shuffled.logs_['diffs']
                    results['null']['n_iter'][split_idx] = float(len(null_diffs))
                    results['null']['converged'][split_idx] = float(bool(null_diffs and null_diffs[-1] < tol_val))
                    results['null']['fit_time'][split_idx] = fit_time

                    if len(np.unique(y_test_int)) > 1:
                        results['null']['auc'][split_idx] = roc_auc_score(y_test_int, y_proba_shuffled_mean)
                        results['null']['ll'][split_idx] = log_loss(y_test_int, np.clip(y_proba_shuffled_mean, 1e-15, 1 - 1e-15))
                        results['null']['deviance_explained'][split_idx] = 1.0 - results['null']['ll'][split_idx] / np.log(2)
                        results['null']['brier'][split_idx] = float(brier_score_loss(y_test_int, y_proba_shuffled_mean))
                        try:
                            y_proba_2d = np.column_stack([1.0 - y_proba_shuffled_mean, y_proba_shuffled_mean])
                            results['null']['ece'][split_idx] = expected_calibration_error(y_test_int, y_pred_shuffled_mean, y_proba_2d, n_bins=self.modeling_settings['diagnostics']['ece_n_bins'])
                        except Exception as e:
                            print(f"[warn] fold diagnostic metric could not be recorded: {e}")

                except Exception as e:
                    print(f"  ERROR during NULL [pygam] fit/predict for {feature_name}, split {split_idx}: {e}")

            # Standardized per-split line: ACTUAL vs NULL headline metrics for
            # this split (values stay NaN where a fold errored or had a single-
            # class test fold, and render as `nan`).
            if actual_split and actual_split[0].shape[0] > 0 and actual_split[2].shape[0] > 0:
                print(format_split_line(split_idx + 1, n_splits, {
                    'ACTUAL': {'AUC': results['actual']['auc'][split_idx],
                               'LL': results['actual']['ll'][split_idx],
                               'Brier': results['actual']['brier'][split_idx]},
                    'NULL': {'AUC': results['null']['auc'][split_idx],
                             'LL': results['null']['ll'][split_idx],
                             'Brier': results['null']['brier'][split_idx]},
                }))

        results['split_sizes']['train'] = np.array(results['split_sizes']['train'])
        results['split_sizes']['test'] = np.array(results['split_sizes']['test'])

        # Honest held-out score (LogisticGAM). Refit on ALL development sessions
        # (balanced training, mirroring the fold) and score once on the reserved
        # held-out sessions at their natural class prior, for both the real-label
        # model and a shuffled-label null control. The only number untouched by CV
        # selection. Stored as a top-level `results['heldout']`. Skipped when
        # holdout is disabled or the pooled data is degenerate -- no `heldout` key.
        if held_sessions:
            X_pos_dev, X_neg_dev = pool_session_arrays(
                feature_data, dev_sessions, pos_key="usv_feature_arr",
                neg_key="no_usv_feature_arr", n_frames=history_frames
            )
            X_pos_held, X_neg_held = pool_session_arrays(
                feature_data, held_sessions, pos_key="usv_feature_arr",
                neg_key="no_usv_feature_arr", n_frames=history_frames
            )
            X_pos_dev_bal, X_neg_dev_bal = balance_two_class_arrays(
                X_pos_dev, X_neg_dev,
                np.random.default_rng((self.modeling_settings['model_validation']['random_seed'] or 0) + n_splits + 2))
            n_held_events = int(X_pos_held.shape[0] + X_neg_held.shape[0])

            def _empty_heldout_rec():
                """
                Build one NaN-filled held-out record ('actual' or 'null') that the
                held-out refit fills in when the data allow it.

                Parameters
                ----------
                None

                Returns
                -------
                dict
                    The per-split metric keys as scalars (`filter_shapes` a
                    length-history_frames NaN array, `confusion_matrix` a (2, 2)
                    NaN array, `coefs_projected` / `optimal_C` empty arrays
                    because the GAM has neither, the rest NaN) plus
                    `n_held_out_sessions`, `n_held_out_events`,
                    `heldout_fit_failed` (False until the held-out refit raises)
                    and `heldout_fit_error` (None, or the exception type and
                    message of the failed refit).
                """
                return {
                    'filter_shapes': np.full(history_frames, np.nan),
                    'coefs_projected': np.empty((0,)),
                    'optimal_C': np.empty((0,)),
                    'score': np.nan, 'recall': np.nan, 'f1': np.nan, 'auc': np.nan,
                    'll': np.nan, 'deviance_explained': np.nan,
                    'brier': np.nan, 'ece': np.nan, 'mcc': np.nan,
                    'confusion_matrix': np.full((2, 2), np.nan),
                    'n_iter': np.nan, 'converged': np.nan, 'fit_time': np.nan,
                    'n_held_out_sessions': len(held_sessions),
                    'n_held_out_events': n_held_events,
                    'heldout_fit_failed': False,
                    'heldout_fit_error': None,
                }

            heldout = {'actual': _empty_heldout_rec(), 'null': _empty_heldout_rec()}
            if (X_pos_dev_bal.shape[0] > 0 and X_pos_held.shape[0] > 0
                    and X_neg_held.shape[0] > 0):
                X_train_dev, y_train_dev = concat_two_class_with_labels(X_pos_dev_bal, X_neg_dev_bal)
                X_test_held, y_test_held = concat_two_class_with_labels(X_pos_held, X_neg_held)
                y_test_int = y_test_held.astype(int)
                X_train_gam = unroll_data_for_gam(X_train_dev.astype(np.float32))
                X_test_gam = unroll_data_for_gam(X_test_held.astype(np.float32))
                # Distinct-but-deterministic seed for the held-out null permutation;
                # offset the fold seeds by `n_splits` so it never collides with a fold.
                held_rng = np.random.default_rng(
                    (self.modeling_settings['model_validation']['random_seed'] or 0) + n_splits + 1
                )
                for branch in ('actual', 'null'):
                    if branch == 'actual':
                        y_train_use = y_train_dev.astype(np.float32)
                        gam_kwargs_branch = gam_kwargs_actual
                    else:
                        y_train_use = y_train_dev[null_target_permutation(y_train_dev.shape[0], held_rng)].astype(np.float32)
                        gam_kwargs_branch = gam_kwargs_shuffled
                    y_train_tiled = np.repeat(y_train_use, history_frames)
                    rec = heldout[branch]
                    try:
                        fit_start = time.perf_counter()
                        gam = LogisticGAM(
                            te(0, 1, n_splines=[n_splines_value, n_splines_time]), **gam_kwargs_branch
                        ).fit(X_train_gam, y_train_tiled)
                        rec['fit_time'] = float(time.perf_counter() - fit_start)

                        y_proba_tiled = gam.predict_proba(X_test_gam)
                        y_proba_mean = np.mean(y_proba_tiled.reshape(X_test_held.shape), axis=1)
                        y_pred_mean = (y_proba_mean >= self.modeling_settings['diagnostics']['binary_decision_threshold']).astype(int)

                        prob_0 = gam.predict_mu(grid_X_0).astype(np.float32)
                        prob_1 = gam.predict_mu(grid_X_1).astype(np.float32)
                        rec['filter_shapes'] = (prob_1 - prob_0).flatten()
                        rec['score'] = balanced_accuracy_score(y_test_int, y_pred_mean)
                        rec['recall'] = recall_score(y_test_int, y_pred_mean, zero_division=0.0)
                        rec['f1'] = f1_score(y_test_int, y_pred_mean, average='binary', zero_division=0.0)
                        rec['mcc'] = safe_matthews_corrcoef(y_test_int, y_pred_mean)
                        rec['confusion_matrix'] = safe_confusion_matrix(
                            y_test_int, y_pred_mean, labels=np.array([0, 1])
                        )
                        diffs = gam.logs_['diffs']
                        rec['n_iter'] = float(len(diffs))
                        rec['converged'] = float(bool(diffs and diffs[-1] < tol_val))
                        if len(np.unique(y_test_int)) > 1:
                            rec['auc'] = roc_auc_score(y_test_int, y_proba_mean)
                            rec['ll'] = log_loss(y_test_int, np.clip(y_proba_mean, 1e-15, 1 - 1e-15))
                            rec['deviance_explained'] = 1.0 - rec['ll'] / np.log(2)
                            rec['brier'] = float(brier_score_loss(y_test_int, y_proba_mean))
                            try:
                                y_proba_2d = np.column_stack([1.0 - y_proba_mean, y_proba_mean])
                                rec['ece'] = expected_calibration_error(y_test_int, y_pred_mean, y_proba_2d, n_bins=self.modeling_settings['diagnostics']['ece_n_bins'])
                            except Exception as e:
                                print(f"[warn] held-out diagnostic metric could not be recorded: {e}")
                    except Exception as e:
                        print(f"  ERROR during held-out {branch} [pygam] fit/predict for {feature_name}: {e}")
                        # Record the failure explicitly so a NaN held-out score is never
                        # mistaken for a fitted one.
                        rec['heldout_fit_failed'] = True
                        rec['heldout_fit_error'] = f"{type(e).__name__}: {e}"
            results['heldout'] = heldout

        if not split_has_data_actual:
            print(f"  --- No valid splits processed for feature: {feature_name} [pygam] ---")

        return feature_name, results
