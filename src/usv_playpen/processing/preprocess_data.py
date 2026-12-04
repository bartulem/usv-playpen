"""
@author: bartulem
Preprocess data after running experiments.
"""

from __future__ import annotations

import json
import pathlib
import traceback
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from importlib import metadata

import click
import yaml
from click.core import ParameterSource

from ..cli_utils import StringTuple, modify_settings_json_for_cli
from ..os_utils import atomic_output_path
from ..send_email import Messenger
from ..yaml_utils import SmartDumper
from .anipose_operations import ConvertTo3D
from .assign_vocalizations import Vocalocator
from .compute_usv_acoustic_features import USVAcousticFeatureExtractor
from .das_inference import FindMouseVocalizations
from .detect_usv_noise import USVNoiseDetector
from .detect_usv_squeaks import USVSqueakDetector, USVSqueakQLVMEmbedder
from .extract_phidget_data import Gatherer
from .generate_masks import MaskGenerator
from .generate_spectrograms import SpectrogramGenerator
from .modify_files import (
    Operator,
    add_broadband_low_band_variance,
    broadband_filter_sessions,
    read_broadband_session_list,
)
from .prepare_cluster_job import PrepareClusterJob
from .preprocessing_plot import SummaryPlotter
from .qlvm_categories import QLVMCategoryAssigner
from .qlvm_latents import QLVMLatentInference
from .synchronize_files import Synchronizer


def _stamp_processing_version(root_directory: str | pathlib.Path) -> None:
    """
    Description
    -----------
    Locates the session metadata YAML file in root_directory and, if the
    'usv_playpen_processing_version' key is present inside the 'Session'
    section, updates it to the currently installed usv-playpen package
    version. If no metadata file is found, or if the key is absent (i.e.
    the session was recorded with an older version of the template), the
    function returns silently without raising any errors.

    Parameters
    ----------
    root_directory (str | pathlib.Path)
        Path to the session root directory that may contain a
        '{session_id}_metadata.yaml' file.

    Returns
    -------
    None
    """

    root = pathlib.Path(root_directory)
    matches = sorted(root.glob('*_metadata.yaml'))
    if not matches:
        return
    if len(matches) > 1:
        msg = (f"{len(matches)} '*_metadata.yaml' files in '{root}', expected at most one: "
               f"{', '.join(match.name for match in matches)}; the processing version was not stamped.")
        raise ValueError(msg)
    metadata_path = matches[0]
    with pathlib.Path(metadata_path).open() as yaml_in:
        session_metadata = yaml.safe_load(yaml_in)
    if not isinstance(session_metadata, dict):
        return
    if 'Session' not in session_metadata or 'usv_playpen_processing_version' not in session_metadata['Session']:
        return
    session_metadata['Session']['usv_playpen_processing_version'] = f"v{metadata.version('usv-playpen').split('.dev')[0]}"
    with atomic_output_path(metadata_path) as tmp_path, pathlib.Path(tmp_path).open('w') as yaml_out:
        yaml.dump(session_metadata, yaml_out, Dumper=SmartDumper, default_flow_style=False, sort_keys=False, indent=2)


class Stylist:
    """
    Description
    -----------
    Runs the processing (preprocessing) steps of the pipeline over a list of
    session root directories: :meth:`prepare_data_for_analyses` walks the
    processing booleans in the settings and dispatches each enabled step in
    pipeline order. Constructor parameters are documented in ``__init__``.
    """

    def __init__(self,
                 exp_settings_dict: dict | None = None,
                 input_parameter_dict: dict | None = None,
                 root_directories: list | None = None,
                 message_output: Callable | None = None) -> None:

        """
        Description
        -----------
        Initializes the Stylist class.

        Parameters
        ----------
        exp_settings_dict (dict)
            Experimental settings; defaults to None.
        input_parameter_dict (dict)
            Processing parameters carrying the processing booleans and
            module-specific settings used to drive preprocessing; defaults to None.
        root_directories (list)
            Root directories for data; defaults to None.
        message_output (function)
            Defines output messages; defaults to None.

        Returns
        -------
        None
        """

        if input_parameter_dict is None or root_directories is None:
            with (pathlib.Path(__file__).parent.parent / '_parameter_settings/processing_settings.json').open() as json_file:
                _settings = json.load(json_file)

        self.root_directories = root_directories if root_directories is not None else _settings['preprocess_data']['root_directories']
        self.input_parameter_dict = input_parameter_dict if input_parameter_dict is not None else _settings
        self.exp_settings_dict = exp_settings_dict
        self.message_output = message_output if message_output is not None else print

    def prepare_data_for_analyses(self) -> None:
        """
        Description
        -----------
        This method performs the following data preprocessing steps,
        organized into the two execution branches the method body uses.

        Branch A (run once across ALL root directories at the same time;
        gated on conduct_ephys_file_chaining / split_cluster_spikes /
        prepare_sleap_cluster):
        (1) concatenates e-phys binary files
        (2) splits e-phys clusters to individual sessions
        (3) prepares SLEAP inference cluster job for videos

        Branch B (run separately for EACH root directory, in the order
        below; taken only when none of the Branch A booleans are set):
        (1) concatenates video files (necessary for sessions >15 min)
        (2) re-encodes videos (compresses and adjusts sampling rate)
        (3) splits multichannel to single-channel audio files
        (4) crops audio files to match video length
        (5) checks audio-video sync using Arduino-controlled IR light pulses
            and plots the summary of AV sync and phidget measurements
        (6) conducts ephys-video sync validation
        (6b) places the played USVs on the session timeline (playback
             sessions only, i.e. experimental code with P)
        (7) cleans audio background with harmonic-percussive source separation
        (8) band-pass filters audio files
        (9) vertically stacks all audio files in one memmap file
        (9b) removes line-noise tones and high-passes the HPSS audio at 2 kHz
             into the broadband memmap (audio/broadband_filtered)
        (10) converts SLP to H5 files after proofreading
        (11) conducts SLEAP-Anipose calibration
        (12) conducts SLEAP-Anipose triangulation
        (13) conducts SLEAP-Anipose coordinate transformation
        (14) conducts DAS inference on audio data
        (15) summarizes DAS findings across different audio channels
        (16) prepares data for vocal assignment (Vocalocator)
        (17) assigns vocalizations to mice (Vocalocator / Vocalocator-SSL)
        (17b) flags the USV segments that hold no vocalization (noise labels)
        (17c) classifies the remaining segments as USV / squeak / overlap
              (squeak labels)
        (18) generates USV spectrograms
        (19) generates USV masks
        (20) computes USV acoustic features
        (21) infers QLVM latents (the regular map qlvm1 / qlvm2 and the
             qlvm_duration / qlvm_entropy / qlvm_bandwidth / qlvm_loudness
             conditional maps), then labels the regular map's USVs with
             the QLVM category bundle (qlvm_category) and embeds the
             squeaks in the squeak QLVM (qlvm_squeak1 / qlvm_squeak2)

        Note: extraction of phidget-measured data during the experiment is
        performed as part of the audio-video sync step (step 5 above).


        Parameters
        ----------

        Returns
        -------
        preprocessing_plot (.svg)
            Figure summarizing the preprocessing of experimental data;
            the figure is saved in /mnt/LAB/CUP-subdirectory/root_directory/sync/root_directory_summary.svg.
        """

        Messenger(message_output=self.message_output,
                  receivers=self.input_parameter_dict['send_email']['Messenger']['send_message']['receivers'],
                  credentials_file=pathlib.Path(self.input_parameter_dict['credentials_directory']) / 'email_config.ini',
                  exp_settings_dict=self.exp_settings_dict).send_message(subject=f"{self.input_parameter_dict['send_email']['Messenger']['processing_pc_choice']} PC is busy, do NOT attempt to remote in!",
                                                                         message=f"Data preprocessing in progress, started at "
                                                                                 f"{datetime.now().hour:02d}:{datetime.now().minute:02d}:{datetime.now().second:02d} "
                                                                                 f"and run by @{self.input_parameter_dict['send_email']['Messenger']['experimenter']}. "
                                                                                 f"You will be notified upon completion. \n \n ***This is an automatic e-mail, please do NOT respond.***")

        failed_preprocessing = []

        # analyze data in all root directories at once
        if self.input_parameter_dict['processing_booleans']['conduct_ephys_file_chaining'] or self.input_parameter_dict['processing_booleans']['split_cluster_spikes'] or self.input_parameter_dict['processing_booleans']['prepare_sleap_cluster']:
            try:
                self.message_output(f"Preprocessing data started at: "
                                    f"{datetime.now().hour:02d}:{datetime.now().minute:02d}:{datetime.now().second:02d}")

                for _dir in (self.root_directories if isinstance(self.root_directories, list) else [self.root_directories]):
                    _stamp_processing_version(_dir)

                # # # concatenate e-phys files
                if self.input_parameter_dict['processing_booleans']['conduct_ephys_file_chaining']:
                    Operator(root_directory=self.root_directories,
                             input_parameter_dict=self.input_parameter_dict,
                             message_output=self.message_output).concatenate_binary_files()

                # # # split clusters to individual sessions
                if self.input_parameter_dict['processing_booleans']['split_cluster_spikes']:
                    Operator(root_directory=self.root_directories,
                             input_parameter_dict=self.input_parameter_dict,
                             message_output=self.message_output).split_clusters_to_sessions()

                # # # prepare SLEAP cluster job
                if self.input_parameter_dict['processing_booleans']['prepare_sleap_cluster']:
                    PrepareClusterJob(root_directory=self.root_directories,
                                      input_parameter_dict=self.input_parameter_dict,
                                      message_output=self.message_output).video_list_to_txt()

                self.message_output(f"Preprocessing data finished at: "
                                    f"{datetime.now().hour:02d}:{datetime.now().minute:02d}:{datetime.now().second:02d}")

            except (OSError, RuntimeError, TypeError, IndexError, EOFError, TimeoutError, NameError, KeyError, ValueError, AttributeError) as exc:
                self.message_output(traceback.format_exc())
                failed_preprocessing.append(("ephys/cluster preprocessing (all root directories)", f"{type(exc).__name__}: {exc}"))

        # analyze data in each root directory separately
        else:
            for one_directory_idx, one_directory in enumerate(self.root_directories):
                try:
                    self.message_output(f"Preprocessing data in {one_directory} started at: "
                                        f"{datetime.now().hour:02d}:{datetime.now().minute:02d}:{datetime.now().second:02d}.")

                    _stamp_processing_version(one_directory)

                    # # # concatenate video files
                    if self.input_parameter_dict['processing_booleans']['conduct_video_concatenation']:
                        Operator(root_directory=one_directory,
                                 input_parameter_dict=self.input_parameter_dict,
                                 message_output=self.message_output).concatenate_video_files()

                    # # # rectify video fps (re-encode)
                    if self.input_parameter_dict['processing_booleans']['conduct_video_fps_change']:
                        Operator(root_directory=one_directory,
                                 input_parameter_dict=self.input_parameter_dict,
                                 message_output=self.message_output).rectify_video_fps()

                    # # # convert multichannel to single channel files
                    if self.input_parameter_dict['processing_booleans']['conduct_audio_multichannel_to_single_ch'] and len(list((pathlib.Path(one_directory) / 'audio' / 'original').iterdir())) == 0:
                        Operator(root_directory=one_directory,
                                 input_parameter_dict=self.input_parameter_dict,
                                 message_output=self.message_output).multichannel_to_channel_audio()

                    # # # crop audio files to match video
                    if self.input_parameter_dict['processing_booleans']['conduct_audio_cropping']:
                        Synchronizer(root_directory=one_directory,
                                     input_parameter_dict=self.input_parameter_dict,
                                     message_output=self.message_output).crop_wav_files_to_video()

                    # # # check audio-video sync
                    if self.input_parameter_dict['processing_booleans']['conduct_audio_video_sync']:
                        phidget_data_dictionary = Gatherer(root_directory=one_directory,
                                                           input_parameter_dict=self.input_parameter_dict).prepare_data_for_analyses()

                        ipi_discrepancy_dict = Synchronizer(root_directory=one_directory,
                                                            input_parameter_dict=self.input_parameter_dict,
                                                            message_output=self.message_output).find_audio_sync_trains()

                        SummaryPlotter(root_directory=one_directory,
                                       input_parameter_dict=self.input_parameter_dict,
                                       message_output=self.message_output).preprocessing_summary(ipi_discrepancy_dict=ipi_discrepancy_dict,
                                                                                                 phidget_data_dictionary=phidget_data_dictionary)

                    # # # check e-phys-video sync
                    if self.input_parameter_dict['processing_booleans']['conduct_ephys_video_sync']:
                        Synchronizer(root_directory=one_directory,
                                     input_parameter_dict=self.input_parameter_dict,
                                     message_output=self.message_output).validate_ephys_video_sync()

                    # # # place the played USVs on the session timeline (playback sessions only)
                    if self.input_parameter_dict['processing_booleans']['conduct_usv_playback_alignment']:
                        Synchronizer(root_directory=one_directory,
                                     input_parameter_dict=self.input_parameter_dict,
                                     message_output=self.message_output).align_usv_playback()

                    # # # harmonic-percussive source separation
                    if self.input_parameter_dict['processing_booleans']['conduct_hpss']:
                        Operator(root_directory=one_directory,
                                 input_parameter_dict=self.input_parameter_dict,
                                 message_output=self.message_output).hpss_audio()

                    # # # band-pass filter audio files in memmap
                    if self.input_parameter_dict['processing_booleans']['conduct_audio_filtering']:
                        Operator(root_directory=one_directory,
                                 input_parameter_dict=self.input_parameter_dict,
                                 message_output=self.message_output).filter_audio_files()

                    # # # stack audio files in memmap
                    if self.input_parameter_dict['processing_booleans']['conduct_audio_to_mmap']:
                        Operator(root_directory=one_directory,
                                 input_parameter_dict=self.input_parameter_dict,
                                 message_output=self.message_output).concatenate_audio_files()

                    # # # line-noise removal + 2 kHz high-pass into the broadband memmap
                    if self.input_parameter_dict['processing_booleans']['conduct_broadband_filtering']:
                        Operator(root_directory=one_directory,
                                 input_parameter_dict=self.input_parameter_dict,
                                 message_output=self.message_output).broadband_filter_audio()

                    # # # convert .slp to .h5 files
                    if self.input_parameter_dict['processing_booleans']['sleap_h5_conversion']:
                        ConvertTo3D(root_directory=one_directory,
                                    input_parameter_dict=self.input_parameter_dict,
                                    message_output=self.message_output).sleap_file_conversion()

                    # # # conduct Anipose calibration
                    if self.input_parameter_dict['processing_booleans']['anipose_calibration']:
                        ConvertTo3D(root_directory=one_directory,
                                    input_parameter_dict=self.input_parameter_dict,
                                    message_output=self.message_output).conduct_anipose_calibration()

                    # # # conduct Anipose triangulation
                    if self.input_parameter_dict['processing_booleans']['anipose_triangulation']:
                        ConvertTo3D(root_directory=one_directory,
                                    input_parameter_dict=self.input_parameter_dict,
                                    message_output=self.message_output).conduct_anipose_triangulation()

                    # # # conduct coordinate transformation of Anipose data
                    if self.input_parameter_dict['processing_booleans']['anipose_trm']:
                        if (self.input_parameter_dict['anipose_operations']['ConvertTo3D']['conduct_anipose_triangulation']['triangulate_arena_points_bool'] or
                                len(self.input_parameter_dict['anipose_operations']['ConvertTo3D']['translate_rotate_metric']['experimental_codes']) == len(self.root_directories)):
                            ConvertTo3D(root_directory=one_directory,
                                        input_parameter_dict=self.input_parameter_dict,
                                        message_output=self.message_output).translate_rotate_metric(session_idx=one_directory_idx)
                        else:
                            self.message_output("Please provide the experimental code for each session in the root directory, their number does not match.")
                            # The requested anipose translate/rotate/metric step
                            # was skipped (experimental-code count mismatch), so
                            # record it as a failure instead of silently dropping
                            # it -- otherwise the run reports success despite the
                            # 3D transform never running for this session.
                            failed_preprocessing.append((one_directory, "anipose_trm skipped: experimental-code count does not match the number of root directories"))

                    # # # conduct DAS inference on audio data
                    if self.input_parameter_dict['processing_booleans']['das_infer']:
                        FindMouseVocalizations(root_directory=one_directory,
                                               input_parameter_dict=self.input_parameter_dict,
                                               message_output=self.message_output).das_command_line_inference()

                    # # # conduct DAS summary
                    if self.input_parameter_dict['processing_booleans']['das_summarize']:
                        FindMouseVocalizations(root_directory=one_directory,
                                               input_parameter_dict=self.input_parameter_dict,
                                               message_output=self.message_output).summarize_das_findings()

                    # # # prepare data for vocal assignment
                    if self.input_parameter_dict['processing_booleans']['prepare_assign_vocalizations']:
                        Vocalocator(root_directory=one_directory,
                                    input_parameter_dict=self.input_parameter_dict,
                                    message_output=self.message_output).prepare_for_vocalocator()

                    # # # assign vocalizations to mice
                    if self.input_parameter_dict['processing_booleans']['assign_vocalizations']:
                        if self.input_parameter_dict['vocalocator']['vcl_version'] == 'vcl':
                            Vocalocator(root_directory=one_directory,
                                        input_parameter_dict=self.input_parameter_dict,
                                        message_output=self.message_output).run_vocalocator()
                        else:
                            Vocalocator(root_directory=one_directory,
                                        input_parameter_dict=self.input_parameter_dict,
                                        message_output=self.message_output).run_vocalocator_ssl()

                    # # # flag the USV segments that hold no vocalization (after das_summarize, which rewrites the summary; assignment neither reads nor drops these columns)
                    if self.input_parameter_dict['processing_booleans']['detect_usv_noise']:
                        USVNoiseDetector(root_directory=one_directory,
                                         input_parameter_dict=self.input_parameter_dict,
                                         message_output=self.message_output).detect_and_merge()

                    # # # detect squeaks among the curated USV segments (after das_summarize, which rewrites the summary)
                    if self.input_parameter_dict['processing_booleans']['detect_usv_squeaks']:
                        USVSqueakDetector(root_directory=one_directory,
                                          input_parameter_dict=self.input_parameter_dict,
                                          message_output=self.message_output).detect_and_merge()

                    # # # generate USV spectrograms
                    if self.input_parameter_dict['processing_booleans']['generate_usv_spectrograms']:
                        SpectrogramGenerator(root_directory=one_directory,
                                             input_parameter_dict=self.input_parameter_dict,
                                             message_output=self.message_output).generate_session_spectrograms()

                    # # # generate USV masks
                    if self.input_parameter_dict['processing_booleans']['generate_usv_masks']:
                        MaskGenerator(root_directory=one_directory,
                                      input_parameter_dict=self.input_parameter_dict,
                                      message_output=self.message_output).generate_session_masks()

                    # # # compute USV acoustic features
                    if self.input_parameter_dict['processing_booleans']['compute_usv_acoustic_features']:
                        USVAcousticFeatureExtractor(root_directory=one_directory,
                                                    input_parameter_dict=self.input_parameter_dict,
                                                    message_output=self.message_output).merge_features_into_summary()

                    # # # infer QLVM latents, label the regular map's USVs with the QLVM categories
                    # (re-inferring drops qlvm_category, so the two always run together) and embed the
                    # squeaks with the squeak QLVM (qlvm_squeak1 / qlvm_squeak2)
                    if self.input_parameter_dict['processing_booleans']['infer_qlvm_latents']:
                        QLVMLatentInference(root_directory=one_directory,
                                            input_parameter_dict=self.input_parameter_dict,
                                            message_output=self.message_output).infer_and_merge()
                        QLVMCategoryAssigner(root_directory=one_directory,
                                             input_parameter_dict=self.input_parameter_dict,
                                             message_output=self.message_output).assign_and_merge()
                        USVSqueakQLVMEmbedder(root_directory=one_directory,
                                              input_parameter_dict=self.input_parameter_dict,
                                              message_output=self.message_output).embed_and_merge()

                    self.message_output(f"Preprocessing data in {one_directory} finished at: "
                                        f"{datetime.now().hour:02d}:{datetime.now().minute:02d}:{datetime.now().second:02d}.")

                except (OSError, RuntimeError, TypeError, IndexError, EOFError, TimeoutError, NameError, KeyError, ValueError, AttributeError) as exc:
                    self.message_output(traceback.format_exc())
                    failed_preprocessing.append((one_directory, f"{type(exc).__name__}: {exc}"))

        # Report every failure in the completion e-mail: it used to announce
        # success even when steps/directories had errored and been caught by the
        # excepts above.
        if failed_preprocessing:
            failure_summary = "\n".join(f"  - {label}: {reason}"
                                        for label, reason in failed_preprocessing)
            completion_subject = (f"{self.input_parameter_dict['send_email']['Messenger']['processing_pc_choice']} PC is available again, "
                                  f"processing completed with {len(failed_preprocessing)} failure(s)")
            completion_message = (f"Data preprocessing finished at "
                                  f"{datetime.now().hour:02d}:{datetime.now().minute:02d}:{datetime.now().second:02d} "
                                  f"by @{self.input_parameter_dict['send_email']['Messenger']['experimenter']}, but the following failed:\n"
                                  f"{failure_summary}\n\n"
                                  f"See the run log / traceback for details. \n \n "
                                  f"***This is an automatic e-mail, please do NOT respond.***")
        else:
            completion_subject = (f"{self.input_parameter_dict['send_email']['Messenger']['processing_pc_choice']} PC is available again, "
                                  f"processing has been completed")
            completion_message = (f"Data preprocessing has been completed at "
                                  f"{datetime.now().hour:02d}:{datetime.now().minute:02d}:{datetime.now().second:02d} "
                                  f"by @{self.input_parameter_dict['send_email']['Messenger']['experimenter']}. "
                                  f"You will be notified about further PC usage "
                                  f"should it occur. \n \n ***This is an automatic e-mail, please do NOT respond.***")

        Messenger(message_output=self.message_output,
                  no_receivers_notification=False,
                  receivers=self.input_parameter_dict['send_email']['Messenger']['send_message']['receivers'],
                  credentials_file=pathlib.Path(self.input_parameter_dict['credentials_directory']) / 'email_config.ini',
                  exp_settings_dict=self.exp_settings_dict).send_message(subject=completion_subject, message=completion_message)

@click.command(name="concatenate-video-files")
@click.option('--root-directory', type=click.Path(exists=True, file_okay=False, dir_okay=True), required=True, help='Session root directory path.')
@click.option('--camera-serial', 'concatenate_camera_serial_num', multiple=True, type=str, default=None, required=False, help='Camera serial number(s).')
@click.option('--extension', 'concatenate_video_extension', type=str, default=None, required=False, help='Video file extension.')
@click.option('--output-name', 'concatenated_video_name', type=str, default=None, required=False, help='Name of the concatenated file.')
@click.pass_context
def concatenate_video_files_cli(ctx, root_directory, **kwargs) -> None:
    """
    Description
    -----------
    A command-line tool to concatenate video files from multiple cameras.

    Parameters
    ----------
    ctx (click.Context)
        The click context; its parameter sources tell which options were given on the command line.
    root_directory (str)
        Session root directory path.
    **kwargs (dict)
        The remaining command-line options; each one given on the command line overrides its settings key for this run.

    Returns
    -------
    None
    """

    parameters_lists = ['concatenate_camera_serial_num']

    provided_params = [key for key in kwargs if ctx.get_parameter_source(key) == ParameterSource.COMMANDLINE]

    processing_settings_dict = modify_settings_json_for_cli(
        ctx=ctx,
        parameters_lists=parameters_lists,
        provided_params=provided_params,
        settings_dict='processing_settings',
        block='modify_files.Operator.concatenate_video_files'
    )

    _stamp_processing_version(root_directory)

    Operator(
        root_directory=root_directory,
        input_parameter_dict=processing_settings_dict
    ).concatenate_video_files()

@click.command(name="rectify-video-fps")
@click.option('--root-directory', type=click.Path(exists=True, file_okay=False, dir_okay=True), required=True, help='Session root directory path.')
@click.option('--camera-serial', 'encode_camera_serial_num', multiple=True, type=str, default=None, required=False, help='Camera serial number(s).')
@click.option('--extension', 'encode_video_extension', type=str, default=None, required=False, help='Video file extension.')
@click.option('--crf', 'constant_rate_factor', type=int, default=None, required=False, help='FFMPEG -crf (e.g., 16).')
@click.option('--preset', 'encoding_preset', type=click.Choice(['ultrafast', 'superfast', 'veryfast', 'faster', 'fast', 'medium', 'slow', 'slower', 'veryslow'], case_sensitive=False), default=None, required=False, help='FFMPEG encoding speed preset.')
@click.option('--delete-old-file/--no-delete-old-file', 'delete_old_file', default=None, help='Delete the original file after encoding.')
@click.pass_context
def rectify_video_fps_cli(ctx, root_directory, **kwargs) -> None:
    """
    Description
    -----------
    A command-line tool to re-encode videos to an appropriate frame rate.
    Each camera's input (a concatenated video, or the single video in its
    camera folder) is found on disk, see Operator.rectify_video_fps.

    Parameters
    ----------
    ctx (click.Context)
        The click context; its parameter sources tell which options were given on the command line.
    root_directory (str)
        Session root directory path.
    **kwargs (dict)
        The remaining command-line options; each one given on the command line overrides its settings key for this run.

    Returns
    -------
    None
    """

    parameters_lists = ['encode_camera_serial_num']

    provided_params = [key for key in kwargs if ctx.get_parameter_source(key) == ParameterSource.COMMANDLINE]

    processing_settings_dict = modify_settings_json_for_cli(
        ctx=ctx,
        parameters_lists=parameters_lists,
        provided_params=provided_params,
        settings_dict='processing_settings',
        block='modify_files.Operator.rectify_video_fps'
    )

    _stamp_processing_version(root_directory)

    Operator(
        root_directory=root_directory,
        input_parameter_dict=processing_settings_dict
    ).rectify_video_fps()

@click.command(name="multichannel-to-single-ch")
@click.option('--root-directory', type=click.Path(exists=True, file_okay=False, dir_okay=True), required=True, help='Session root directory path.')
def multichannel_to_channel_audio_cli(root_directory) -> None:
    """
    Description
    -----------
    A command-line tool to split multichannel audio files into single-channel files.

    Parameters
    ----------
    root_directory (str)
        Session root directory path.

    Returns
    -------
    None
    """

    _stamp_processing_version(root_directory)

    Operator(root_directory=root_directory).multichannel_to_channel_audio()

@click.command(name="crop-wav-files")
@click.option('--root-directory', type=click.Path(exists=True, file_okay=False, dir_okay=True), required=True, help='Session root directory path.')
@click.option('--trigger-device', 'device_receiving_input', type=click.Choice(['both', 'm', 's'], case_sensitive=False), default=None, required=False, help='USGH device(s) receiving triggerbox input.')
@click.option('--trigger-channel', 'triggerbox_ch_receiving_input', type=int, default=None, required=False, help='USGH channel receiving triggerbox input.')
@click.pass_context
def crop_wav_files_to_video_cli(ctx, root_directory, **kwargs) -> None:
    """
    Description
    -----------
    A command-line tool to crop audio WAV files to match video length.

    Parameters
    ----------
    ctx (click.Context)
        The click context; its parameter sources tell which options were given on the command line.
    root_directory (str)
        Session root directory path.
    **kwargs (dict)
        The remaining command-line options; each one given on the command line overrides its settings key for this run.

    Returns
    -------
    None
    """

    provided_params = [key for key in kwargs if ctx.get_parameter_source(key) == ParameterSource.COMMANDLINE]

    processing_settings_dict = modify_settings_json_for_cli(
        ctx=ctx,
        provided_params=provided_params,
        settings_dict='processing_settings',
        block='synchronize_files.Synchronizer.crop_wav_files_to_video'
    )

    _stamp_processing_version(root_directory)

    Synchronizer(
        root_directory=root_directory,
        input_parameter_dict=processing_settings_dict
    ).crop_wav_files_to_video()

@click.command(name="av-sync-check")
@click.option('--root-directory', type=click.Path(exists=True, file_okay=False, dir_okay=True), required=True, help='Session root directory path.')
@click.option('--extra-camera', 'extra_data_camera', type=str, default=None, required=False, help='Camera serial number for extra data.')
@click.option('--audio-sync-ch', 'sync_ch_receiving_input', type=int, default=None, required=False, help='Audio channel receiving sync input.')
@click.option('--exact-frame-times/--no-exact-frame-times', 'extract_exact_video_frame_times_bool', default=None, help='Extract exact video frame times.')
@click.option('--nidq-sr', type=float, default=None, required=False, help='NI-DAQ sampling rate (Hz).')
@click.option('--nidq-channels', 'nidq_num_channels', type=int, default=None, required=False, help='Number of NI-DAQ channels.')
@click.option('--nidq-trigger-bit', 'nidq_triggerbox_input_bit_position', type=int, default=None, required=False, help='NI-DAQ triggerbox input bit position.')
@click.option('--nidq-sync-bit', 'nidq_sync_input_bit_position', type=int, default=None, required=False, help='NI-DAQ sync input bit position.')
@click.option('--video-sync-camera', 'sync_camera_serial_num', multiple=True, type=str, default=None, required=False, help='Camera serial number for video sync.')
@click.option('--led-version', 'led_px_version', type=str, default=None, required=False, help='Version of the LED pixel used for sync.')
@click.option('--led-dev', 'led_px_dev', type=int, default=None, required=False, help='LED pixel deviation value.')
@click.option('--video-extension', 'sync_video_extension', type=str, default=None, required=False, help='Video extension for sync files.')
@click.option('--intensity-thresh', 'relative_intensity_threshold', type=float, default=None, required=False, help='Relative intensity threshold for LED detection.')
@click.option('--intensity-thresh-floor', 'relative_intensity_threshold_floor', type=float, default=None, required=False, help='Lowest relative intensity threshold the LED detection sweep tries.')
@click.option('--intensity-thresh-step', 'relative_intensity_threshold_step', type=float, default=None, required=False, help='Step of the relative intensity threshold sweep.')
@click.option('--min-led-event-frames', 'min_led_event_frames', type=int, default=None, required=False, help='Shortest LED on/off event (in frames) kept; shorter ones are glitches.')
@click.option('--ms-tolerance', 'millisecond_divergence_tolerance', type=int, default=None, required=False, help='Divergence tolerance (in ms).')
@click.option('--unpaired-off-event-threshold-ceiling', 'unpaired_off_event_threshold_ceiling', type=float, default=None, required=False, help='Sweep thresholds below this also accept one more LED OFF than ON event (the first OFF is then dropped).')
@click.pass_context
def av_sync_check_cli(ctx, root_directory, **kwargs) -> None:
    """
    Description
    -----------
    A tool to check audio-video sync and generate a summary plot.

    Parameters
    ----------
    ctx (click.Context)
        The click context; its parameter sources tell which options were given on the command line.
    root_directory (str)
        Session root directory path.
    **kwargs (dict)
        The remaining command-line options; each one given on the command line overrides its settings key for this run.

    Returns
    -------
    None
    """

    parameters_lists=['sync_camera_serial_num']

    provided_params = [key for key in kwargs if ctx.get_parameter_source(key) == ParameterSource.COMMANDLINE]

    # Every option but --extra-camera belongs to the Synchronizer block; that one
    # is the Gatherer's (extract_phidget_data) and is applied there explicitly.
    processing_settings_dict = modify_settings_json_for_cli(
        ctx=ctx,
        parameters_lists=parameters_lists,
        provided_params=[key for key in provided_params if key != 'extra_data_camera'],
        settings_dict='processing_settings',
        block='synchronize_files.Synchronizer'
    )
    if 'extra_data_camera' in provided_params:
        processing_settings_dict['extract_phidget_data']['Gatherer']['prepare_data_for_analyses']['extra_data_camera'] = ctx.params['extra_data_camera']

    _stamp_processing_version(root_directory)

    phidget_data_dictionary = Gatherer(
        root_directory=root_directory,
        input_parameter_dict=processing_settings_dict
    ).prepare_data_for_analyses()

    ipi_discrepancy_dict = Synchronizer(
        root_directory=root_directory,
        input_parameter_dict=processing_settings_dict
    ).find_audio_sync_trains()

    SummaryPlotter(
        root_directory=root_directory,
        input_parameter_dict=processing_settings_dict,
    ).preprocessing_summary(
        ipi_discrepancy_dict=ipi_discrepancy_dict,
        phidget_data_dictionary=phidget_data_dictionary
    )

@click.command(name="ev-sync-check")
@click.option('--root-directory', type=click.Path(exists=True, file_okay=False, dir_okay=True), required=True, help='Session root directory path.')
@click.option('--file-type', 'npx_file_type', type=click.Choice(['ap', 'lf'], case_sensitive=False), default=None, required=False, help='Neuropixels file type (ap or lf).')
@click.option('--tolerance', 'npx_ms_divergence_tolerance', type=float, default=None, required=False, help='Divergence tolerance (in ms).')
@click.option('--apply-phase-shift/--no-apply-phase-shift', 'apply_phase_shift', default=None, help='De-skew each AP binary for the Neuropixels ADC sample-time offset (in place).')
@click.pass_context
def ev_sync_check_cli(ctx, root_directory, **kwargs) -> None:
    """
    Description
    -----------
    A command-line tool to validate ephys-video synchronization.

    Parameters
    ----------
    ctx (click.Context)
        The click context; its parameter sources tell which options were given on the command line.
    root_directory (str)
        Session root directory path.
    **kwargs (dict)
        The remaining command-line options; each one given on the command line overrides its settings key for this run.

    Returns
    -------
    None
    """

    provided_params = [key for key in kwargs if ctx.get_parameter_source(key) == ParameterSource.COMMANDLINE]

    processing_settings_dict = modify_settings_json_for_cli(
        ctx=ctx,
        provided_params=provided_params,
        settings_dict='processing_settings',
        block='synchronize_files.Synchronizer.validate_ephys_video_sync'
    )

    _stamp_processing_version(root_directory)

    Synchronizer(
        root_directory=root_directory,
        input_parameter_dict=processing_settings_dict
    ).validate_ephys_video_sync()

@click.command(name="align-usv-playback")
@click.option('--root-directory', type=click.Path(exists=True, file_okay=False, dir_okay=True), required=True, help='Session root directory path.')
@click.option('--playback-directory', 'playback_files_directory', type=click.Path(exists=True, file_okay=False, dir_okay=True), default=None, required=False, help='Directory holding the playback WAVs and their _spacing.txt / _usvids.txt side-cars.')
@click.option('--ttl-device', 'ttl_device', type=click.Choice(['m', 's'], case_sensitive=False), default=None, required=False, help='USGH device recording the playback TTL.')
@click.option('--ttl-channel', 'ttl_channel', type=int, default=None, required=False, help='USGH channel recording the playback TTL (1-based).')
@click.pass_context
def align_usv_playback_cli(ctx, root_directory, **kwargs) -> None:
    """
    Description
    -----------
    A command-line tool to place the played USVs of a playback session on the
    session timeline; any session whose experimental code is not a playback
    code (P) is skipped.

    Parameters
    ----------
    ctx (click.Context)
        The click context; its parameter sources tell which options were given on the command line.
    root_directory (str)
        Session root directory path.
    **kwargs (dict)
        The remaining command-line options; each one given on the command line overrides its settings key for this run.

    Returns
    -------
    None
    """

    provided_params = [key for key in kwargs if ctx.get_parameter_source(key) == ParameterSource.COMMANDLINE]

    processing_settings_dict = modify_settings_json_for_cli(
        ctx=ctx,
        provided_params=provided_params,
        settings_dict='processing_settings',
        block='synchronize_files.Synchronizer.align_usv_playback'
    )

    _stamp_processing_version(root_directory)

    Synchronizer(
        root_directory=root_directory,
        input_parameter_dict=processing_settings_dict
    ).align_usv_playback()

@click.command(name="hpss-audio")
@click.option('--root-directory', type=click.Path(exists=True, file_okay=False, dir_okay=True), required=True, help='Session root directory path.')
@click.option('--stft-params', 'stft_window_length_hop_size', nargs=2, type=int, default=None, required=False, help='STFT window length and hop size.')
@click.option('--kernel-size', 'kernel_size', nargs=2, type=int, default=None, required=False, help='Median filter kernel size (harmonic, percussive).')
@click.option('--power', 'hpss_power', type=float, default=None, required=False, help='HPSS power parameter.')
@click.option('--margin', 'margin', nargs=2, type=int, default=None, required=False, help='HPSS margin (harmonic, percussive).')
@click.pass_context
def hpss_audio_cli(ctx, root_directory, **kwargs) -> None:
    """
    Description
    -----------
    A command-line tool to perform HPSS on audio files.

    Parameters
    ----------
    ctx (click.Context)
        The click context; its parameter sources tell which options were given on the command line.
    root_directory (str)
        Session root directory path.
    **kwargs (dict)
        The remaining command-line options; each one given on the command line overrides its settings key for this run.

    Returns
    -------
    None
    """

    parameters_lists = ['stft_window_length_hop_size', 'kernel_size', 'margin']

    provided_params = [key for key in kwargs if ctx.get_parameter_source(key) == ParameterSource.COMMANDLINE]

    processing_settings_dict = modify_settings_json_for_cli(
        ctx=ctx,
        parameters_lists=parameters_lists,
        provided_params=provided_params,
        settings_dict='processing_settings',
        block='modify_files.Operator.hpss_audio'
    )

    _stamp_processing_version(root_directory)

    Operator(
        root_directory=root_directory,
        input_parameter_dict=processing_settings_dict
    ).hpss_audio()

@click.command(name="bp-filter-audio")
@click.option('--root-directory', type=click.Path(exists=True, file_okay=False, dir_okay=True), required=True, help='Session root directory path.')
@click.option('--format', 'filter_audio_format', type=str, default=None, required=False, help='Audio file format.')
@click.option('--dirs', 'filter_dirs', multiple=True, type=str, default=None, required=False, help='Directory/ies containing files to filter.')
@click.option('--freq-bounds', 'filter_freq_bounds', nargs=2, type=int, default=None, required=False, help='Frequency bounds for the band-pass filter (Hz).')
@click.pass_context
def bp_filter_audio_files_cli(ctx, root_directory, **kwargs) -> None:
    """
    Description
    -----------
    A command-line tool to band-pass filter audio files.

    Parameters
    ----------
    ctx (click.Context)
        The click context; its parameter sources tell which options were given on the command line.
    root_directory (str)
        Session root directory path.
    **kwargs (dict)
        The remaining command-line options; each one given on the command line overrides its settings key for this run.

    Returns
    -------
    None
    """

    parameters_lists = ['filter_dirs', 'filter_freq_bounds']

    provided_params = [key for key in kwargs if ctx.get_parameter_source(key) == ParameterSource.COMMANDLINE]

    # filter_freq_bounds also names the broadband block's removed band, so the flags are scoped to this block
    processing_settings_dict = modify_settings_json_for_cli(
        ctx=ctx,
        parameters_lists=parameters_lists,
        provided_params=provided_params,
        settings_dict='processing_settings',
        block='modify_files.Operator.filter_audio_files'
    )

    _stamp_processing_version(root_directory)

    Operator(
        root_directory=root_directory,
        input_parameter_dict=processing_settings_dict
    ).filter_audio_files()

@click.command(name="concatenate-audio-files")
@click.option('--root-directory', type=click.Path(exists=True, file_okay=False, dir_okay=True), required=True, help='Session root directory path.')
@click.option('--format', 'concatenate_audio_format', type=str, default=None, required=False, help='Audio file format.')
@click.option('--dirs', 'concat_dirs', multiple=True, type=str, default=None, required=False, help='Directory/ies to search for files to concatenate.')
@click.pass_context
def concatenate_audio_files_cli(ctx, root_directory, **kwargs) -> None:
    """
    Description
    -----------
    A command-line tool to vertically stack audio files into a single memmap file.

    Parameters
    ----------
    ctx (click.Context)
        The click context; its parameter sources tell which options were given on the command line.
    root_directory (str)
        Session root directory path.
    **kwargs (dict)
        The remaining command-line options; each one given on the command line overrides its settings key for this run.

    Returns
    -------
    None
    """

    parameters_lists = ['concat_dirs']

    provided_params = [key for key in kwargs if ctx.get_parameter_source(key) == ParameterSource.COMMANDLINE]

    processing_settings_dict = modify_settings_json_for_cli(
        ctx=ctx,
        parameters_lists=parameters_lists,
        provided_params=provided_params,
        settings_dict='processing_settings',
        block='modify_files.Operator.concatenate_audio_files'
    )

    _stamp_processing_version(root_directory)

    Operator(
        root_directory=root_directory,
        input_parameter_dict=processing_settings_dict
    ).concatenate_audio_files()

@click.command(name="broadband-filter-audio")
@click.option('--root-directory', type=click.Path(exists=True, file_okay=False, dir_okay=True), required=True, help='Session root directory path.')
@click.option('--source-dir', 'source_dir', type=str, default=None, required=False, help='Folder under audio/ holding the full-band single-channel wavs.')
@click.option('--freq-bounds', 'filter_freq_bounds', nargs=2, type=int, default=None, required=False, help='Band removed by the high-pass, as LOW HIGH (Hz); LOW must be 0 and HIGH is the -6 dB point (e.g. 0 2000).')
@click.option('--transition-width', 'transition_width_hz', type=float, default=None, required=False, help='Width of the high-pass transition band (Hz).')
@click.option('--min-tone-height', 'line_noise_min_height_db', type=float, default=None, required=False, help='Minimum line-noise tone height above the local floor (dB) to subtract it.')
@click.option('--chunk-s', 'chunk_s', type=float, default=None, required=False, help='Length of the processing chunks (s).')
@click.option('--threads', 'n_threads', type=int, default=None, required=False, help='Threads the channels of a chunk are spread over.')
@click.pass_context
def broadband_filter_audio_cli(ctx, root_directory, **kwargs) -> None:
    """
    Description
    -----------
    A command-line tool to write the broadband memmap of one session: removes
    the line-noise tones of every full-band HPSS channel, high-passes it at
    2 kHz and writes the channels into
    audio/broadband_filtered/<id>_concatenated_audio_broadband_filtered_<sr>_<n>_<ch>_int16.mmap
    (plus line_noise.json). Skips the session if a valid output already exists.

    Parameters
    ----------
    ctx (click.Context)
        The click context; its parameter sources tell which options were given on the command line.
    root_directory (str)
        Session root directory path.
    **kwargs (dict)
        The remaining command-line options; each one given on the command line overrides its settings key for this run.

    Returns
    -------
    None
    """

    provided_params = [key for key in kwargs if ctx.get_parameter_source(key) == ParameterSource.COMMANDLINE]

    processing_settings_dict = modify_settings_json_for_cli(
        ctx=ctx,
        parameters_lists=['filter_freq_bounds'],
        provided_params=provided_params,
        settings_dict='processing_settings',
        block='modify_files.Operator.broadband_filter_audio'
    )

    _stamp_processing_version(root_directory)

    Operator(
        root_directory=root_directory,
        input_parameter_dict=processing_settings_dict
    ).broadband_filter_audio()

@click.command(name="add-broadband-low-band-variance")
@click.option('--root-directories', 'root_directories', type=str, default=None, required=False, help='Comma-separated string of session root directory paths.')
@click.option('--sessions-file', 'sessions_file', type=click.Path(exists=True, file_okay=True, dir_okay=False), default=None, required=False, help='Text file with one session root per line.')
@click.option('--usv-counts-csv', 'usv_counts_csv', type=click.Path(exists=True, file_okay=True, dir_okay=False), default=None, required=False, help="Session table with 'dir' and 'tag' columns (e.g. session_usv_counts.csv).")
@click.option('--tag', 'tag', type=str, default='ok', show_default=True, required=False, help="Tag of the --usv-counts-csv rows to process.")
@click.option('--workers', 'n_workers', type=int, default=4, show_default=True, required=False, help='Sessions processed in parallel (threads).')
@click.option('--force', 'force', is_flag=True, default=False, help='Recompute a field that is already present.')
@click.pass_context
def add_broadband_low_band_variance_cli(ctx, root_directories, sessions_file, usv_counts_csv, tag, n_workers, force, **kwargs) -> None:
    """
    Description
    -----------
    A command-line tool to add the per-column low-band variance to the
    broadband report (audio/broadband_filtered/line_noise.json) of sessions
    whose broadband memmap was written before the field existed; the audio
    classifiers need it to weight the channels as their models were trained.
    Sessions come from --root-directories, --sessions-file or --usv-counts-csv;
    a session whose report already holds the field is skipped unless --force.

    Parameters
    ----------
    ctx (click.Context)
        The click context; its parameter sources tell which options were given on the command line.
    root_directories (str)
        Comma-separated string of session root directory paths.
    sessions_file (str)
        Text file with one session root per line.
    usv_counts_csv (str)
        Session table with 'dir' and 'tag' columns (e.g. session_usv_counts.csv).
    tag (str)
        Tag of the --usv-counts-csv rows to process.
    n_workers (int)
        Sessions processed in parallel (threads).
    force (bool)
        Recompute a field that is already present.
    **kwargs (dict)
        The remaining command-line options; each one given on the command line overrides its settings key for this run.

    Returns
    -------
    None
    """

    provided_params = [key for key in kwargs if ctx.get_parameter_source(key) == ParameterSource.COMMANDLINE]
    processing_settings_dict = modify_settings_json_for_cli(
        ctx=ctx,
        provided_params=provided_params,
        settings_dict='processing_settings',
        block='modify_files.Operator.broadband_filter_audio'
    )
    settings = processing_settings_dict['modify_files']['Operator']['broadband_filter_audio']
    session_roots = [one_dir.strip() for one_dir in (root_directories or '').split(',') if one_dir.strip()]
    if sessions_file is not None or usv_counts_csv is not None:
        session_roots += read_broadband_session_list(sessions_file=sessions_file, usv_counts_csv=usv_counts_csv, tag=tag)
    session_roots = list(dict.fromkeys(session_roots))
    if not session_roots:
        msg = "Give --root-directories, --sessions-file or --usv-counts-csv."
        raise click.UsageError(msg)

    def one(root: str) -> str:
        """
        Description
        -----------
        Runs :func:`add_broadband_low_band_variance` on one session root
        (with its messages silenced) and renders the outcome as one line.
        Any exception is caught and reported in the line, so one failing
        session does not stop the batch.

        Parameters
        ----------
        root (str)
            Session root directory.

        Returns
        -------
        line (str)
            ``"<root>: <status> (<reason>)"`` on success, or
            ``"<root>: FAILED (<error type>: <error>)"`` when the session raised.
        """
        try:
            result = add_broadband_low_band_variance(root, settings, message_output=lambda *_args, **_kwargs: None, force=force)
            return f"{root}: {result['status']} ({result['reason']})"
        except Exception as error:  # batch robustness: one broken session must not stop the others; it is listed at the end
            return f"{root}: FAILED ({type(error).__name__}: {error})"

    failed_roots = []
    with ThreadPoolExecutor(max_workers=max(1, int(n_workers))) as pool:
        for root, line in zip(session_roots, pool.map(one, session_roots), strict=True):
            click.echo(line)
            if line.startswith(f"{root}: FAILED ("):
                failed_roots.append(root)
    if failed_roots:
        click.echo(f"{len(failed_roots)} of {len(session_roots)} session(s) FAILED and were skipped: {', '.join(failed_roots)}")


@click.command(name="broadband-filter-audio-batch")
@click.option('--sessions-file', 'sessions_file', type=click.Path(exists=True, file_okay=True, dir_okay=False), default=None, required=False, help='Text file with one session root per line.')
@click.option('--usv-counts-csv', 'usv_counts_csv', type=click.Path(exists=True, file_okay=True, dir_okay=False), default=None, required=False, help="Session table with 'dir' and 'tag' columns (e.g. session_usv_counts.csv).")
@click.option('--tag', 'tag', type=str, default='ok', show_default=True, required=False, help="Tag of the --usv-counts-csv rows to process.")
@click.option('--workers', 'n_workers', type=int, default=2, show_default=True, required=False, help='Sessions processed in parallel (separate processes).')
@click.option('--threads', 'n_threads', type=int, default=None, required=False, help='Threads per session (default: the settings value).')
@click.option('--log-file', 'log_file', type=click.Path(file_okay=True, dir_okay=False), required=True, help='Batch log file (appended to).')
@click.option('--report-csv', 'report_csv', type=click.Path(file_okay=True, dir_okay=False), required=True, help='Per-session report CSV (appended to).')
@click.pass_context
def broadband_filter_audio_batch_cli(ctx, sessions_file, usv_counts_csv, tag, n_workers, log_file, report_csv, **kwargs) -> None:
    """
    Description
    -----------
    A command-line tool to backfill the broadband memmap over many sessions
    (from --sessions-file or the --tag rows of --usv-counts-csv), --workers
    sessions at a time. Resumable: sessions with a valid broadband memmap are
    skipped, every finished session appends a row to --report-csv, and all
    messages go to --log-file.

    Parameters
    ----------
    ctx (click.Context)
        The click context; its parameter sources tell which options were given on the command line.
    sessions_file (str)
        Text file with one session root per line.
    usv_counts_csv (str)
        Session table with 'dir' and 'tag' columns (e.g. session_usv_counts.csv).
    tag (str)
        Tag of the --usv-counts-csv rows to process.
    n_workers (int)
        Sessions processed in parallel (separate processes).
    log_file (str)
        Batch log file (appended to).
    report_csv (str)
        Per-session report CSV (appended to).
    **kwargs (dict)
        The remaining command-line options; each one given on the command line overrides its settings key for this run.

    Returns
    -------
    None
    """

    provided_params = [key for key in kwargs if ctx.get_parameter_source(key) == ParameterSource.COMMANDLINE]

    processing_settings_dict = modify_settings_json_for_cli(
        ctx=ctx,
        parameters_lists=[],
        provided_params=provided_params,
        settings_dict='processing_settings',
        block='modify_files.Operator.broadband_filter_audio'
    )

    session_roots = read_broadband_session_list(sessions_file=sessions_file, usv_counts_csv=usv_counts_csv, tag=tag)
    broadband_filter_sessions(session_roots=session_roots,
                              processing_settings=processing_settings_dict,
                              n_workers=n_workers,
                              log_path=log_file,
                              report_csv_path=report_csv)

@click.command(name="sleap-to-h5")
@click.option('--root-directory', type=click.Path(exists=True, file_okay=False, dir_okay=True), required=True, help='Session root directory path.')
@click.pass_context
def sleap_file_conversion_cli(ctx, root_directory, **kwargs) -> None:
    """
    Description
    -----------
    A command-line tool to convert SLEAP (.slp) files to HDF5 (.h5) files.

    Parameters
    ----------
    ctx (click.Context)
        The click context; its parameter sources tell which options were given on the command line.
    root_directory (str)
        Session root directory path.
    **kwargs (dict)
        The remaining command-line options; each one given on the command line overrides its settings key for this run.

    Returns
    -------
    None
    """

    provided_params = [key for key in kwargs if ctx.get_parameter_source(key) == ParameterSource.COMMANDLINE]

    processing_settings_dict = modify_settings_json_for_cli(
        ctx=ctx,
        provided_params=provided_params,
        settings_dict='processing_settings',
        block='anipose_operations.ConvertTo3D'
    )

    _stamp_processing_version(root_directory)

    ConvertTo3D(
        root_directory=root_directory,
        input_parameter_dict=processing_settings_dict
    ).sleap_file_conversion()

@click.command(name="anipose-calibrate")
@click.option('--root-directory', type=click.Path(exists=True, file_okay=False, dir_okay=True), required=True, help='Session root directory path.')
@click.option('--board-provided', 'board_provided_bool', is_flag=True, help='Indicate that the calibration board is provided.')
@click.option('--board-dims', 'board_xy', nargs=2, type=int, default=None, required=False, help='Checkerboard dimensions (squares_x, squares_y).')
@click.option('--square-len', type=int, default=None, required=False, help='Length of a checkerboard square (mm).')
@click.option('--marker-params', 'marker_len_bits', nargs=2, type=float, default=None, required=False, help='ArUco marker length (mm) and dictionary bits.')
@click.option('--dict-size', type=int, default=None, required=False, help='Size of the ArUco dictionary.')
@click.option('--img-dims', 'img_width_height', nargs=2, type=int, default=None, required=False, help='Image dimensions (width, height) in pixels.')
@click.pass_context
def conduct_anipose_calibration_cli(ctx, root_directory, **kwargs) -> None:
    """
    Description
    -----------
    A command-line tool to conduct Anipose camera calibration.

    Parameters
    ----------
    ctx (click.Context)
        The click context; its parameter sources tell which options were given on the command line.
    root_directory (str)
        Session root directory path.
    **kwargs (dict)
        The remaining command-line options; each one given on the command line overrides its settings key for this run.

    Returns
    -------
    None
    """

    parameters_lists = ['board_xy', 'marker_len_bits', 'img_width_height']

    provided_params = [key for key in kwargs if ctx.get_parameter_source(key) == ParameterSource.COMMANDLINE]

    processing_settings_dict = modify_settings_json_for_cli(
        ctx=ctx,
        parameters_lists=parameters_lists,
        provided_params=provided_params,
        settings_dict='processing_settings',
        block='anipose_operations.ConvertTo3D.conduct_anipose_calibration'
    )

    _stamp_processing_version(root_directory)

    ConvertTo3D(
        root_directory=root_directory,
        input_parameter_dict=processing_settings_dict
    ).conduct_anipose_calibration()

@click.command(name="anipose-triangulate")
@click.option('--root-directory', type=click.Path(exists=True, file_okay=False, dir_okay=True), required=True, help='Session root directory path.')
@click.option('--cal-directory', 'calibration_file_loc', type=click.Path(exists=True, file_okay=False, dir_okay=True), default=None, required=True, help='Path to the Anipose calibration session.')
@click.option('--arena-points/--no-arena-points', 'triangulate_arena_points_bool', default=None, help='Triangulate arena points instead of animal points.')
@click.option('--frame-restriction', 'frame_restriction', type=int, nargs=2, default=None, required=False, help='First and last frame to triangulate, two integers (e.g. --frame-restriction 0 5000); by default every frame up to the least frame count across cameras is triangulated.')
@click.option('--exclude-views', 'excluded_views', multiple=True, type=str, default=None, required=False, help='Camera views to exclude from triangulation.')
@click.option('--display-progress/--no-display-progress', 'display_progress_bool', default=None, help='Display the progress bar during triangulation.')
@click.option('--use-ransac/--no-use-ransac', 'ransac_bool', default=None, help='Use RANSAC for robust triangulation.')
@click.option('--rigid-constraint', 'rigid_body_constraints', type=StringTuple(), multiple=True, default=None, required=False, help='Pair(s) of nodes for a rigid constraint.')
@click.option('--weak-constraint', 'weak_body_constraints', type=StringTuple(), multiple=True, default=None, required=False, help='Pair(s) of nodes for a weak constraint.')
@click.option('--smooth-scale', type=float, default=None, required=False, help='Scaling factor for smoothing.')
@click.option('--weight-weak', type=int, default=None, required=False, help='Weight for weak constraints.')
@click.option('--weight-rigid', type=int, default=None, required=False, help='Weight for rigid constraints.')
@click.option('--reprojection-threshold', 'reprojection_error_threshold', type=int, default=None, required=False, help='Reprojection error threshold.')
@click.option('--regularization', 'regularization_function', type=click.Choice(['l1', 'l2'], case_sensitive=False), default=None, required=False, help='Regularization function to use.')
@click.option('--n-deriv-smooth', type=int, default=None, required=False, help='Number of derivatives to use for smoothing.')
@click.pass_context
def conduct_anipose_triangulation_cli(ctx, root_directory, **kwargs) -> None:
    """
    Description
    -----------
    A command-line tool to conduct Anipose 3D triangulation.

    Parameters
    ----------
    ctx (click.Context)
        The click context; its parameter sources tell which options were given on the command line.
    root_directory (str)
        Session root directory path.
    **kwargs (dict)
        The remaining command-line options; each one given on the command line overrides its settings key for this run.

    Returns
    -------
    None
    """

    parameters_lists = ['frame_restriction', 'excluded_views', 'rigid_body_constraints', 'weak_body_constraints']

    provided_params = [key for key in kwargs if ctx.get_parameter_source(key) == ParameterSource.COMMANDLINE]

    processing_settings_dict = modify_settings_json_for_cli(
        ctx=ctx,
        parameters_lists=parameters_lists,
        provided_params=provided_params,
        settings_dict='processing_settings',
        block='anipose_operations.ConvertTo3D.conduct_anipose_triangulation'
    )

    _stamp_processing_version(root_directory)

    ConvertTo3D(
        root_directory=root_directory,
        input_parameter_dict=processing_settings_dict
    ).conduct_anipose_triangulation()

@click.command(name="anipose-trm")
@click.option('--root-directory', type=click.Path(exists=True, file_okay=False, dir_okay=True), required=True, help='Session root directory path.')
@click.option('--exp-code', 'experimental_codes', type=str, default=None, required=True, help='Experimental code.')
@click.option('--arena-directory', 'original_arena_file_loc', type=click.Path(exists=True, file_okay=False, dir_okay=True), default=None, required=True, help='Path to the original arena session.')
@click.option('--save-data-for', 'save_transformed_data', type=click.Choice(['animal', 'arena'], case_sensitive=False), default=None, required=False, help='Data to save after transformation.')
@click.option('--delete-original/--no-delete-original', 'delete_original_h5', help='If set, deletes the original HDF5 file.')
@click.option('--ref-len', 'static_reference_len', type=float, default=None, required=False, help='Length of the static reference object (e.g., arena side).')
@click.pass_context
def translate_rotate_metric_cli(ctx, root_directory, **kwargs) -> None:
    """
    Description
    -----------
    A command-line tool to translate, rotate, and scale 3D point data.

    Parameters
    ----------
    ctx (click.Context)
        The click context; its parameter sources tell which options were given on the command line.
    root_directory (str)
        Session root directory path.
    **kwargs (dict)
        The remaining command-line options; each one given on the command line overrides its settings key for this run.

    Returns
    -------
    None
    """

    parameters_lists = ['experimental_codes']

    provided_params = [key for key in kwargs if ctx.get_parameter_source(key) == ParameterSource.COMMANDLINE]

    processing_settings_dict = modify_settings_json_for_cli(
        ctx=ctx,
        parameters_lists=parameters_lists,
        provided_params=provided_params,
        settings_dict='processing_settings',
        block='anipose_operations.ConvertTo3D.translate_rotate_metric'
    )

    _stamp_processing_version(root_directory)

    ConvertTo3D(
        root_directory=root_directory,
        input_parameter_dict=processing_settings_dict
    ).translate_rotate_metric(session_idx=0)

@click.command(name="das-infer")
@click.option('--root-directory', type=click.Path(exists=True, file_okay=False, dir_okay=True), required=True, help='Session root directory path.')
@click.option('--env-name', 'das_conda_env_name', type=str, default=None, required=False, help='Name of the DAS conda environment.')
@click.option('--model-dir', 'das_model_directory', type=click.Path(exists=True, file_okay=False, dir_okay=True), default=None, required=False, help='Directory of the DAS model.')
@click.option('--model-name', 'model_name_base', type=str, default=None, required=False, help='Base name of the DAS model.')
@click.option('--output-type', 'output_file_type', type=click.Choice(['csv', 'h5'], case_sensitive=False), default=None, required=False, help='Output file type for DAS predictions.')
@click.option('--confidence-thresh', 'segment_confidence_threshold', type=float, default=None, required=False, help='Confidence threshold for segment detection.')
@click.option('--min-len', 'segment_minlen', type=float, default=None, required=False, help='Minimum length for a detected segment (s).')
@click.option('--fill-gap', 'segment_fillgap', type=float, default=None, required=False, help='Gap duration to fill between segments (s).')
@click.option('--subprocess-timeout-hours', 'subprocess_timeout_hours', type=float, default=None, required=False, help='Hours one per-file DAS inference subprocess may run before it is killed as hung.')
@click.pass_context
def das_command_line_inference_cli(ctx, root_directory, **kwargs):
    """
    Description
    -----------
    A command-line tool to run DAS inference on audio data.

    Parameters
    ----------
    ctx (click.Context)
        The click context; its parameter sources tell which options were given on the command line.
    root_directory (str)
        Session root directory path.
    **kwargs (dict)
        The remaining command-line options; each one given on the command line overrides its settings key for this run.

    Returns
    -------
    None
    """

    provided_params = [key for key in kwargs if ctx.get_parameter_source(key) == ParameterSource.COMMANDLINE]

    processing_settings_dict = modify_settings_json_for_cli(
        ctx=ctx,
        provided_params=provided_params,
        settings_dict='processing_settings',
        block='usv_inference.FindMouseVocalizations.das_command_line_inference'
    )

    _stamp_processing_version(root_directory)

    FindMouseVocalizations(
        root_directory=root_directory,
        input_parameter_dict=processing_settings_dict
    ).das_command_line_inference()

@click.command(name="das-summarize")
@click.option('--root-directory', type=click.Path(exists=True, file_okay=False, dir_okay=True), required=True, help='Session root directory path.')
@click.option('--win-len', 'len_win_signal', type=int, default=None, required=False, help='Window length of the signal.')
@click.option('--freq-cutoff', 'low_freq_cutoff', type=int, default=None, required=False, help='Low frequency cutoff (Hz).')
@click.option('--corr-cutoff', 'noise_corr_cutoff_min', type=float, default=None, required=False, help='Absolute detected-channel correlation cutoff (drop below).')
@click.option('--coherence-cutoff', 'coherence_cutoff_min', type=float, default=None, required=False, help='Absolute top-K spatial-coherence cutoff (drop below).')
@click.option('--coherence-channel-count', 'coherence_channel_count', type=int, default=None, required=False, help='Number of loudest in-band channels the spatial coherence is computed over.')
@click.option('--filter-putative-noise/--no-filter-putative-noise', 'filter_putative_noise_bool', default=None, required=False, help='Run the Phase-4 amplitude/spectrogram noise rejection (default: enabled). Pass --no-filter-putative-noise to keep every merged detection and write the summary CSV as-is.')
@click.option('--max-usv-duration/--no-max-usv-duration', 'max_usv_duration_bool', default=None, required=False, help='Reject merged intervals longer than --max-usv-duration-s before the noise checks run (default: enabled).')
@click.option('--max-usv-duration-s', 'max_usv_duration_s', type=float, default=None, required=False, help='Longest a merged interval may be (s) before it is rejected as noise; no mouse USV lasts this long.')
@click.option('--consensus-remerge/--no-consensus-remerge', 'consensus_remerge_bool', default=None, required=False, help='Re-merge intervals whose extent is set by one channel contradicting the majority (default: enabled). Pass --no-consensus-remerge to take the union exactly as detected.')
@click.option('--consensus-remerge-min-duration-s', 'consensus_remerge_min_duration_s', type=float, default=None, required=False, help='Consensus re-merge: only intervals longer than this (s) are examined.')
@click.option('--consensus-remerge-span-factor', 'consensus_remerge_span_factor', type=float, default=None, required=False, help='Consensus re-merge: a channel dominates when its longest segment exceeds this multiple of the median longest-segment across contributing channels.')
@click.option('--consensus-remerge-max-dissenting-channels', 'consensus_remerge_max_dissenting_channels', type=int, default=None, required=False, help='Consensus re-merge: fire only when at most this many channels dominate.')
@click.option('--consensus-remerge-min-agreeing-channels', 'consensus_remerge_min_agreeing_channels', type=int, default=None, required=False, help='Consensus re-merge: fire only when at least this many channels remain once dissenting channels are set aside.')
@click.option('--consensus-remerge-min-gap-s', 'consensus_remerge_min_gap_s', type=float, default=None, required=False, help="Consensus re-merge: narrowest gap (s) a cut may sit in; below the segmenter's own --segment-fillgap the gap was manufactured by the union rather than found in the audio.")
@click.option('--consensus-remerge-rescue-dissenting-channels', 'consensus_remerge_rescue_dissenting_channels', type=int, default=None, required=False, help='Consensus re-merge: dissent limit used only for an interval about to be rejected for exceeding --max-usv-duration-s.')
@click.option('--consensus-remerge-max-depth', 'consensus_remerge_max_depth', type=int, default=None, required=False, help='Consensus re-merge: how many times a corrected interval may itself be re-examined; 0 reproduces the single-pass behaviour.')
@click.option('--seam-repair/--no-seam-repair', 'seam_repair_bool', default=None, required=False, help='Run the post-summary seam check-and-repair (default: disabled). Only meaningful for annotations from the legacy non-overlapping model (stride 8128); pass --seam-repair to enable.')
@click.option('--seam-repair-legacy-stride-samples', 'seam_repair_legacy_stride_samples', type=int, default=None, required=False, help='Seam repair: window-stitching stride (samples) of the legacy DAS model whose seam artifact is checked for.')
@click.option('--seam-repair-max-rung', 'seam_repair_max_rung', type=int, default=None, required=False, help='Seam repair: highest stride multiple tested for the seam-ladder fingerprint.')
@click.option('--seam-repair-ladder-tolerance-samples', 'seam_repair_ladder_tolerance_samples', type=int, default=None, required=False, help='Seam repair: maximum deviation (samples) from the exact ladder fingerprint in raw annotations.')
@click.option('--seam-repair-width-tolerance-below-ms', 'seam_repair_width_tolerance_below_ms', type=float, default=None, required=False, help='Seam repair: merged-gap width gate reach below each stride multiple (ms).')
@click.option('--seam-repair-width-tolerance-above-ms', 'seam_repair_width_tolerance_above_ms', type=float, default=None, required=False, help='Seam repair: merged-gap width gate reach above each stride multiple (ms).')
@click.option('--seam-repair-raw-stop-tolerance-s', 'seam_repair_raw_stop_tolerance_s', type=float, default=None, required=False, help='Seam repair: maximum distance (s) between a merged stop and a raw ladder-gap stop for corroboration.')
@click.option('--seam-repair-snippet-margin-s', 'seam_repair_snippet_margin_s', type=float, default=None, required=False, help='Seam repair: audio margin (s) excised around each flagged pair for re-detection.')
@click.option('--seam-repair-max-boundary-shift-s', 'seam_repair_max_boundary_shift_s', type=float, default=None, required=False, help='Seam repair: maximum outward correction (s) permitted per USV edge.')
@click.option('--seam-repair-subprocess-timeout-hours', 'seam_repair_subprocess_timeout_hours', type=float, default=None, required=False, help='Seam repair: hours the snippet re-detection subprocess may run before it is killed as hung.')
@click.option('--noise-histogram-bins', 'noise_histogram_bins', type=int, default=None, required=False, help='Bins over [-1, 1] of the correlation / coherence histograms in the noise-rejection figure.')
@click.option('--noise-histogram-figure-size', 'noise_histogram_figure_size', nargs=2, type=float, default=None, required=False, help='Width and height (in) of the noise-rejection figure, e.g. --noise-histogram-figure-size 24 4.')
@click.option('--noise-histogram-face-color', 'noise_histogram_face_color', type=str, default=None, required=False, help='Hex fill colour of the noise-rejection histograms.')
@click.option('--noise-histogram-edge-color', 'noise_histogram_edge_color', type=str, default=None, required=False, help='Hex edge colour of the noise-rejection histograms.')
@click.option('--noise-histogram-cutoff-line-color', 'noise_histogram_cutoff_line_color', type=str, default=None, required=False, help='Hex colour of the cutoff lines in the noise-rejection figure.')
@click.pass_context
def summarize_das_findings_cli(ctx, root_directory, **kwargs):
    """
    Description
    -----------
    A command-line tool to summarize DAS inference findings.

    Parameters
    ----------
    ctx (click.Context)
        The click context; its parameter sources tell which options were given on the command line.
    root_directory (str)
        Session root directory path.
    **kwargs (dict)
        The remaining command-line options; each one given on the command line overrides its settings key for this run.

    Returns
    -------
    None
    """

    provided_params = [key for key in kwargs if ctx.get_parameter_source(key) == ParameterSource.COMMANDLINE]

    processing_settings_dict = modify_settings_json_for_cli(
        ctx=ctx,
        parameters_lists=['noise_histogram_figure_size'],
        provided_params=provided_params,
        settings_dict='processing_settings',
        block='usv_inference.FindMouseVocalizations.summarize_das_findings'
    )

    _stamp_processing_version(root_directory)

    FindMouseVocalizations(
        root_directory=root_directory,
        input_parameter_dict=processing_settings_dict
    ).summarize_das_findings()

@click.command(name="concatenate-ephys-files")
@click.option('--root-directories', type=str, required=True, help='Comma-separated string of session root directory paths.')
def concatenate_binary_files_cli(root_directories):
    """
    Description
    -----------
    A command-line tool to concatenate ephys binary files across multiple sessions.

    Parameters
    ----------
    root_directories (str)
        Comma-separated string of session root directory paths.

    Returns
    -------
    None
    """

    all_paths = [d.strip() for d in root_directories.split(',')]
    valid_dirs = [path for path in all_paths if pathlib.Path(path).is_dir()]

    if len(valid_dirs) > 0:
        for _dir in valid_dirs:
            _stamp_processing_version(_dir)

        Operator(
            root_directory=valid_dirs
        ).concatenate_binary_files()


@click.command(name="split-clusters")
@click.option('--root-directories', type=str, required=True, help='A comma-separated string of session root directory paths.')
@click.option('--min-spikes', 'min_spike_num', type=int, default=None, required=False, help='Minimum number of spikes for a cluster to be saved.')
@click.option('--kilosort-version', type=str, default=None, required=False, help='Version of Kilosort used for spike sorting.')
@click.option('--remove-duplicate-spikes/--no-remove-duplicate-spikes', 'remove_duplicate_spikes', default=None, help='Drop near-coincident duplicate spikes (e.g. from Phy merges) per unit.')
@click.option('--censored-period-ms', 'duplicate_censored_period_ms', type=float, default=None, required=False, help='Censored period (in ms) for duplicate-spike removal.')
@click.option('--exclude-artifact-clusters/--no-exclude-artifact-clusters', 'exclude_artifact_clusters', default=None, help='Do not export clusters made mostly of camera-pulse artifacts.')
@click.pass_context
def split_clusters_to_sessions_cli(ctx, root_directories, **kwargs):
    """
    Description
    -----------
    A command-line tool to split curated ephys clusters into individual session files.

    Parameters
    ----------
    ctx (click.Context)
        The click context; its parameter sources tell which options were given on the command line.
    root_directories (str)
        A comma-separated string of session root directory paths.
    **kwargs (dict)
        The remaining command-line options; each one given on the command line overrides its settings key for this run.

    Returns
    -------
    None
    """

    all_paths = [d.strip() for d in root_directories.split(',')]
    valid_dirs = [path for path in all_paths if pathlib.Path(path).is_dir()]

    provided_params = [key for key in kwargs if ctx.get_parameter_source(key) == ParameterSource.COMMANDLINE]

    processing_settings_dict = modify_settings_json_for_cli(
        ctx=ctx,
        provided_params=provided_params,
        settings_dict='processing_settings',
        block='modify_files.Operator.get_spike_times'
    )

    if len(valid_dirs) > 0:
        for _dir in valid_dirs:
            _stamp_processing_version(_dir)

        Operator(
            root_directory=valid_dirs,
            input_parameter_dict=processing_settings_dict
        ).split_clusters_to_sessions()

@click.command(name="prepare-vcl-assign")
@click.option('--root-directory', type=click.Path(exists=True, file_okay=False, dir_okay=True), required=True, help='Session root directory path.')
@click.option('--arena-directory', type=click.Path(exists=True, file_okay=False, dir_okay=True), required=True, help='Arena session root directory path.')
def prepare_vcl_assign_cli(root_directory, arena_directory) -> None:
    """
    Description
    -----------
    A command-line tool to prepare data for vocalization assignment.

    Parameters
    ----------
    root_directory (str)
        Session root directory path.
    arena_directory (str)
        Arena session root directory path.

    Returns
    -------
    None
    """

    with (pathlib.Path(__file__).parent.parent / '_parameter_settings/processing_settings.json').open() as json_file:
        processing_settings_dict = json.load(json_file)

    processing_settings_dict['anipose_operations']['ConvertTo3D']['conduct_anipose_triangulation']['calibration_file_loc'] = arena_directory

    _stamp_processing_version(root_directory)

    Vocalocator(
        root_directory=root_directory,
        input_parameter_dict=processing_settings_dict,
        message_output=print
    ).prepare_for_vocalocator()


@click.command(name="vcl-assign")
@click.option('--root-directory', type=click.Path(exists=True, file_okay=False, dir_okay=True), required=True, help='Session root directory path.')
@click.option('--vcl-version', type=click.Choice(['vcl', 'vcl-ssl'], case_sensitive=False), default=None, required=False, help="Version of Vocalocator to use ('vcl' or 'vcl-ssl').")
@click.option('--env-name', 'vcl_conda_env_name', type=str, default=None, required=False, help='Name of the Vocalocator conda environment.')
@click.option('--model-dir', 'vcl_model_directory', type=click.Path(exists=True, file_okay=False, dir_okay=True), default=None, required=False, help='Directory of the Vocalocator model.')
@click.option('--temperature', 'temperature', type=float, default=None, required=False, help='Covariance temperature scaling for the 6D confidence sets (assign_vocalizations block).')
@click.option('--grid-resolution', 'grid_resolution', nargs=2, type=int, default=None, required=False, help='Spatial (x_res, y_res) grid the confidence-set PDF is sampled on, e.g. --grid-resolution 100 100.')
@click.option('--n-angle-bins', 'n_angle_bins', type=int, default=None, required=False, help='Number of angular histogram bin edges (-pi..pi) for the confidence-set PDF.')
@click.option('--n-samples', 'n_samples', type=int, default=None, required=False, help='Monte-Carlo sample count for the per-vocalization angle PDF.')
@click.option('--confidence-level', 'confidence_level', type=float, default=None, required=False, help='Confidence level (0..1) for the extracted confidence sets.')
@click.option('--angle-pdf-seed', 'angle_pdf_seed', type=int, default=None, required=False, help='RNG seed for the reproducible angle-PDF sampling.')
@click.pass_context
def vcl_assign_cli(ctx, root_directory, **kwargs) -> None:
    """
    Description
    -----------
    A command-line tool to assign vocalizations to specific mice.

    Parameters
    ----------
    ctx (click.Context)
        The click context; its parameter sources tell which options were given on the command line.
    root_directory (str)
        Session root directory path.
    **kwargs (dict)
        The remaining command-line options; each one given on the command line overrides its settings key for this run.

    Returns
    -------
    None
    """
    provided_params = [key for key in kwargs if ctx.get_parameter_source(key) == ParameterSource.COMMANDLINE]

    # The confidence-set options belong to the assign_vocalizations block (scoped, so
    # --grid-resolution never lands on build_qlvm_categories.grid_resolution); the
    # three model options are the vocalocator block's and are applied there.
    vocalocator_keys = ('vcl_version', 'vcl_conda_env_name', 'vcl_model_directory')
    processing_settings_dict = modify_settings_json_for_cli(
        ctx=ctx,
        provided_params=[key for key in provided_params if key not in vocalocator_keys],
        parameters_lists=['grid_resolution'],
        settings_dict='processing_settings',
        block='assign_vocalizations'
    )
    for key in vocalocator_keys:
        if key in provided_params:
            processing_settings_dict['vocalocator'][key] = ctx.params[key]

    vcl_version = processing_settings_dict['vocalocator']['vcl_version']

    _stamp_processing_version(root_directory)

    if vcl_version == 'vcl':
        Vocalocator(
            root_directory=root_directory,
            input_parameter_dict=processing_settings_dict,
            message_output=print
        ).run_vocalocator()
    else:
        Vocalocator(
            root_directory=root_directory,
            input_parameter_dict=processing_settings_dict,
            message_output=print
        ).run_vocalocator_ssl()
