"""
@author: bartulem
Test CLI: the click entry points of analyze_data, preprocess_data and
visualize_data parse their arguments and hand them, with the settings dict
rewritten by modify_settings_json_for_cli, to the right backend class.

Coverage: generate-beh-features, generate-usv-playback,
generate-naturalistic-usv-playback, generate-usv-interval-distributions, generate-rm-files,
visualize-3D-data (including shared keys landing in the video block),
generate-rm-figures, concatenate-video-files, rectify-video-fps (flag form),
crop-wav-files-to-video, av-sync-check, and the usage error raised when a
required directory option is missing.
"""

from __future__ import annotations

import pytest
from click.testing import CliRunner

from usv_playpen.analyses.analyze_data import (
    generate_beh_features_cli,
    generate_naturalistic_usv_playback_cli,
    generate_rm_files_cli,
    generate_usv_interval_distributions_cli,
    generate_usv_playback_cli,
)
from usv_playpen.processing.preprocess_data import (
    av_sync_check_cli,
    concatenate_video_files_cli,
    crop_wav_files_to_video_cli,
    rectify_video_fps_cli,
)
from usv_playpen.visualizations.visualize_data import (
    generate_rm_figures_cli,
    visualize_3D_data_cli,
)


@pytest.fixture
def runner():
    """Provides a CliRunner instance for invoking commands."""
    return CliRunner()

def test_generate_beh_features_cli_success(runner, mocker, tmp_path):
    """
    Tests the 'generate-beh-features' command successfully calls the
    FeatureZoo backend with correctly parsed arguments.
    """

    mock_feature_zoo = mocker.patch('usv_playpen.analyses.analyze_data.FeatureZoo')
    mocker.patch(
        'usv_playpen.cli_utils.modify_settings_json_for_cli',
        return_value={'compute_behavioral_features': {'head_points': ['Nose', 'Ear_L', 'Ear_R', 'Head']}}
    )

    result = runner.invoke(generate_beh_features_cli, [
        '--root-directory', str(tmp_path),
        '--head-points', 'Nose', 'Ear_L', 'Ear_R', 'Head'
    ])

    assert result.exit_code == 0, f"CLI failed: {result.output}"
    assert result.exception is None, f"Exception occurred: {result.output}"
    mock_feature_zoo.assert_called_once()
    mock_feature_zoo.return_value.save_behavioral_features_to_file.assert_called_once()


def test_generate_usv_playback_cli_success(runner, mocker):
    """
    Tests the 'generate-usv-playback' command with a required option.
    """

    mock_audio_generator = mocker.patch('usv_playpen.analyses.analyze_data.AudioGenerator')
    mocker.patch(
        'usv_playpen.cli_utils.modify_settings_json_for_cli',
        return_value={'create_usv_playback_wav': {'some_setting': 'default'}}
    )

    result = runner.invoke(generate_usv_playback_cli, ['--exp-id', 'TestExp'])

    assert result.exit_code == 0, f"CLI failed: {result.output}"
    assert result.exception is None, f"Exception occurred: {result.output}"
    mock_audio_generator.assert_called_once()
    init_kwargs = mock_audio_generator.call_args.kwargs
    assert init_kwargs['exp_id'] == 'TestExp'
    mock_audio_generator.return_value.create_usv_playback_wav.assert_called_once()


def test_generate_naturalistic_usv_playback_cli_success(runner, mocker):
    """
    Tests the 'generate-naturalistic-usv-playback' command: the experimenter ID reaches the generator, the
    generator receives the `create_naturalistic_usv_playback_wav` block of the rewritten settings, only the
    options given on the command line are reported as provided, and the naturalistic method (not the
    plain playback one) is run.
    """

    mock_audio_generator = mocker.patch('usv_playpen.analyses.analyze_data.AudioGenerator')
    mock_modify = mocker.patch(
        'usv_playpen.analyses.analyze_data.modify_settings_json_for_cli',
        return_value={'create_naturalistic_usv_playback_wav': {'context_label': 'courtship_male'}}
    )

    result = runner.invoke(generate_naturalistic_usv_playback_cli, [
        '--exp-id', 'TestExp',
        '--context-label', 'courtship_male',
        '--max-isi-seconds', '2.5'
    ])

    assert result.exit_code == 0, f"CLI failed: {result.output}"
    assert result.exception is None, f"Exception occurred: {result.output}"
    assert sorted(mock_modify.call_args.kwargs['provided_params']) == ['context_label', 'max_isi_seconds']
    assert mock_modify.call_args.kwargs['settings_dict'] == 'analyses_settings'
    mock_audio_generator.assert_called_once()
    init_kwargs = mock_audio_generator.call_args.kwargs
    assert init_kwargs['exp_id'] == 'TestExp'
    assert init_kwargs['create_playback_settings_dict'] == {'context_label': 'courtship_male'}
    mock_audio_generator.return_value.create_naturalistic_usv_playback_wav.assert_called_once()
    mock_audio_generator.return_value.create_usv_playback_wav.assert_not_called()


def test_generate_naturalistic_usv_playback_cli_requires_the_experimenter(runner):
    """
    Tests that 'generate-naturalistic-usv-playback' refuses to run without '--exp-id'.
    """

    result = runner.invoke(generate_naturalistic_usv_playback_cli, [])

    assert result.exit_code != 0, f"CLI should fail but succeeded: {result.output}"
    assert "Missing option '--exp-id'" in result.output, f"Expected error not found: {result.output}"


def test_generate_usv_interval_distributions_cli_success(runner, mocker):
    """
    Tests the 'generate-usv-interval-distributions' command: the whole rewritten settings dict reaches the
    calculator, `session_lists` is declared as a list-valued parameter, only the options given on the
    command line are reported as provided, and the archive is written.
    """

    mock_calculator = mocker.patch('usv_playpen.analyses.analyze_data.InterUSVIntervalCalculator')
    rewritten = {'compute_inter_usv_interval_distributions': {'model_class': 't'}}
    mock_modify = mocker.patch('usv_playpen.analyses.analyze_data.modify_settings_json_for_cli',
                               return_value=rewritten)

    result = runner.invoke(generate_usv_interval_distributions_cli, [
        '--model-class', 't',
        '--bootstrap-lrt-B', '100'
    ])

    assert result.exit_code == 0, f"CLI failed: {result.output}"
    assert result.exception is None, f"Exception occurred: {result.output}"
    assert sorted(mock_modify.call_args.kwargs['provided_params']) == ['bootstrap_lrt_B', 'model_class']
    assert mock_modify.call_args.kwargs['parameters_lists'] == ['session_lists']
    assert mock_modify.call_args.kwargs['settings_dict'] == 'analyses_settings'
    mock_calculator.assert_called_once()
    assert mock_calculator.call_args.kwargs['input_parameter_dict'] is rewritten
    mock_calculator.return_value.save_inter_usv_interval_distributions_to_file.assert_called_once()


def test_generate_rm_files_cli_success(runner, mocker, tmp_path):
    """
    Tests the 'generate-rm' (rate map) command.
    """

    mock_tuning = mocker.patch('usv_playpen.analyses.analyze_data.NeuronalTuning')
    mocker.patch(
        'usv_playpen.cli_utils.modify_settings_json_for_cli',
        return_value={'calculate_neuronal_tuning_curves': {}}
    )

    result = runner.invoke(generate_rm_files_cli, [
        '--root-directory', str(tmp_path),
        '--n-shuffles', '500'
    ])

    assert result.exit_code == 0, f"CLI failed: {result.output}"
    assert result.exception is None, f"Exception occurred: {result.output}"
    mock_tuning.assert_called_once()
    mock_tuning.return_value.calculate_neuronal_tuning_curves.assert_called_once()

def test_visualize_3d_data_cli_success(runner, mocker, tmp_path):
    """
    Tests that the 'generate-viz' command successfully calls the
    Create3DVideo backend with correctly parsed arguments.
    """

    mock_create_3d_video = mocker.patch('usv_playpen.visualizations.visualize_data.Create3DVideo')
    mocker.patch(
        'usv_playpen.visualizations.visualize_data.modify_settings_json_for_cli',
        return_value={'make_behavioral_videos': {'animate_bool': True}}
    )

    result = runner.invoke(visualize_3D_data_cli, [
        '--root-directory', str(tmp_path),
        '--arena-directory', str(tmp_path),
        '--exp-id', 'TestExp',
        '--animate'
    ])

    assert result.exit_code == 0, f"CLI failed: {result.output}"
    assert result.exception is None, f"Exception occurred: {result.output}"
    mock_create_3d_video.assert_called_once()
    init_kwargs = mock_create_3d_video.call_args.kwargs
    assert init_kwargs['root_directory'] == str(tmp_path)
    assert init_kwargs['arena_directory'] == str(tmp_path)
    assert init_kwargs['exp_id'] == 'TestExp'
    assert init_kwargs['visualizations_parameter_dict']['make_behavioral_videos']['animate_bool'] is True
    mock_create_3d_video.return_value.visualize_in_video.assert_called_once()


def test_visualize_3d_data_cli_writes_shared_keys_into_the_video_block(runner, mocker, tmp_path):
    """
    The video flags whose keys other blocks share (save_fig, fig_format, other) land in the
    make_behavioral_videos block, not in the first block that has the key, and leave those
    blocks as shipped.
    """

    mock_create_3d_video = mocker.patch('usv_playpen.visualizations.visualize_data.Create3DVideo')
    result = runner.invoke(visualize_3D_data_cli, [
        '--root-directory', str(tmp_path),
        '--arena-directory', str(tmp_path),
        '--exp-id', 'TestExp',
        '--save-fig', '--fig-format', 'mp4test', '--other', 'good',
    ])

    assert result.exit_code == 0, f"CLI failed: {result.output}"
    settings = mock_create_3d_video.call_args.kwargs['visualizations_parameter_dict']
    video = settings['make_behavioral_videos']
    assert video['save_fig'] is True
    assert video['general_figure_specs']['fig_format'] == 'mp4test'
    assert video['raster_selection_criteria']['other'] == ['good']
    assert settings['make_usv_spectrograms']['fig_format'] != 'mp4test'
    assert settings['figures']['fig_format'] != 'mp4test'
    assert settings['brain_area_colors']['other'] != ['good']


def test_generate_rm_figures_cli_success(runner, mocker, tmp_path):
    """
    Tests the 'generate-rm-figs' (rate map figures) command.
    """

    mock_maker = mocker.patch('usv_playpen.visualizations.visualize_data.NeuronalTuningFigureMaker')
    mocker.patch(
        'usv_playpen.visualizations.visualize_data.modify_settings_json_for_cli',
        return_value={}
    )

    result = runner.invoke(generate_rm_figures_cli, [
        '--root-directory', str(tmp_path),
    ])

    assert result.exit_code == 0, f"CLI failed: {result.output}"
    assert result.exception is None, f"Exception occurred: {result.output}"
    mock_maker.assert_called_once()
    mock_maker.return_value.make_neuronal_tuning_figures.assert_called_once()

def test_concatenate_video_cli_success(runner, mocker, tmp_path):
    """
    Tests the 'concatenate-video-files' command with required and multiple options.
    """

    mock_operator = mocker.patch('usv_playpen.processing.preprocess_data.Operator')
    mocker.patch(
        'usv_playpen.processing.preprocess_data.modify_settings_json_for_cli',
        return_value={'modify_files': {'Operator': {}}}
    )

    result = runner.invoke(concatenate_video_files_cli, [
        '--root-directory', str(tmp_path),
        '--camera-serial', 'SN123',
        '--camera-serial', 'SN456',
        '--output-name', 'test_video'
    ])

    assert result.exit_code == 0, f"CLI failed: {result.output}"
    assert result.exception is None, f"Exception occurred: {result.output}"
    mock_operator.assert_called_once_with(
        root_directory=str(tmp_path),
        input_parameter_dict={'modify_files': {'Operator': {}}}
    )
    mock_operator.return_value.concatenate_video_files.assert_called_once()


def test_rectify_video_cli_with_flag(runner, mocker, tmp_path):
    """
    Tests the 'rectify-video-fps' command with a boolean flag.
    """

    mock_operator = mocker.patch('usv_playpen.processing.preprocess_data.Operator')
    mocker.patch(
        'usv_playpen.processing.preprocess_data.modify_settings_json_for_cli',
        return_value={'modify_files': {'Operator': {'rectify_video_fps': {}}}}
    )

    result = runner.invoke(rectify_video_fps_cli, [
        '--root-directory', str(tmp_path),
        '--delete-old-file'
    ])

    assert result.exit_code == 0, f"CLI failed: {result.output}"
    assert result.exception is None, f"Exception occurred: {result.output}"
    mock_operator.return_value.rectify_video_fps.assert_called_once()


def test_crop_wav_cli_success(runner, mocker, tmp_path):
    """
    Tests the 'crop-wav-files' command.
    """

    mock_synchronizer = mocker.patch('usv_playpen.processing.preprocess_data.Synchronizer')
    mocker.patch(
        'usv_playpen.processing.preprocess_data.modify_settings_json_for_cli',
        return_value={'synchronize_files': {'Synchronizer': {}}}
    )

    result = runner.invoke(crop_wav_files_to_video_cli, [
        '--root-directory', str(tmp_path),
        '--trigger-device', 'both'
    ])

    assert result.exit_code == 0, f"CLI failed: {result.output}"
    assert result.exception is None, f"Exception occurred: {result.output}"
    mock_synchronizer.assert_called_once()
    mock_synchronizer.return_value.crop_wav_files_to_video.assert_called_once()

def test_av_sync_check_cli_success(runner, mocker, tmp_path):
    """
    Tests the 'av-sync-check' command which calls multiple backend classes.
    """

    mock_gatherer = mocker.patch('usv_playpen.processing.preprocess_data.Gatherer')
    mock_synchronizer = mocker.patch('usv_playpen.processing.preprocess_data.Synchronizer')
    mock_plotter = mocker.patch('usv_playpen.processing.preprocess_data.SummaryPlotter')
    mocker.patch('usv_playpen.processing.preprocess_data.modify_settings_json_for_cli', return_value={})

    result = runner.invoke(av_sync_check_cli, ['--root-directory', str(tmp_path)])

    assert result.exit_code == 0, f"CLI failed: {result.output}"
    assert result.exception is None, f"Exception occurred: {result.output}"

    # check that all three backend classes were called in order
    mock_gatherer.return_value.prepare_data_for_analyses.assert_called_once()
    mock_synchronizer.return_value.find_audio_sync_trains.assert_called_once()
    mock_plotter.return_value.preprocessing_summary.assert_called_once()

def test_cli_fails_with_missing_required_directory(runner):
    """
    Tests that a command fails correctly if a required directory path is missing.
    """

    result = runner.invoke(concatenate_video_files_cli, [])

    assert result.exit_code != 0, f"CLI should fail but succeeded: {result.output}"
    assert "Missing option '--root-directory'" in result.output, f"Expected error not found: {result.output}"
