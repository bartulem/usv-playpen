.. _Neuropixels:

Neuropixels
===========
This page explains how to use the **Neuropixels histology and
unit-quality pipelines** in ``usv_playpen.neuropixels``. Where the
:ref:`Process` section ends with spike-sorted, session-split clusters,
this subsystem brackets the two manual steps you run outside the GUI —
probe-track registration in *napari* (with the *brainreg* and
*brainglobe-segmentation* plugins) and channel alignment in the International Brain Laboratory (IBL)
ephys-alignment GUI. It assembles raw light-sheet microscopy into registrable
volumes, bridges *Kilosort* output and the traced probe tracks into the format
that GUI expects, and finally distils every unit into a single quality-metrics
catalog anchored to the Allen Common Coordinate Framework (CCF, the Allen atlas).

Step 0 is done at acquisition time — it builds the probe geometry, spike-sorts
the recording with *kilosort4*, and manually curates the result in *Phy2* (each in
its own conda environment). The histology and unit-quality workflow itself then
runs in seven steps (1–7) — five automated (run from the notebook) and two manual
(run outside it, steps 2 and 4), interleaved in order:

.. list-table::
   :header-rows: 1
   :widths: 5 32 34 29

   * - #
     - Step
     - Produces
     - Driver
   * - 0
     - Probe geometry + spike sorting *(at acquisition)*
     - curated ``kilosort4/`` clusters (via the chanMap)
     - ``sglx_meta_to_coords`` → *kilosort4* → *Phy2*
   * - 1
     - Light-sheet volume assembly
     - one BigTIFF volume per channel
     - ``stack_lightsheet_volume`` / ``stitch_smartspim_tiles``
   * - 2
     - Register probe tracks *(manual)*
     - registered volume + per-shank track ``.npy`` files
     - *napari*: ``brainreg`` (registration), ``brainglobe-segmentation`` (tracing)
   * - 3
     - IBL ephys pre-alignment export
     - ``xyz_picks_shank{n}.json`` + ALF layout
     - ``IBLAlignmentExporter``
   * - 4
     - IBL ephys channel alignment *(manual)*
     - one ``channel_locations_shank{n}.json`` per shank
     - IBL ephys-alignment GUI (``iblapps``)
   * - 5
     - IBL ephys post-alignment export
     - unified ``channel_locations.json``
     - ``IBLAlignmentExporter``
   * - 6
     - Channel-brain area converter
     - recording-channel-keyed regions merged into ``…anatomy_converter.json``
     - ``anatomy_converter`` (notebook + CLI)
   * - 7
     - Spike quality metrics
     - ``unit_catalog.csv`` + per-shank channel order
     - ``SpikeQualityMetricsExtractor``

Only **Neuropixels 2.0** probes are supported; anything else raises
``NotImplementedError``. Both one- and two-probe setups work — ``imec0``
alone, or ``imec0`` and ``imec1`` — as every step runs once per probe listed in
``probe_to_hemisphere``. The same 384 electrodes are referred to by two
different indexing conventions across the files this pipeline produces and
consumes — see the :ref:`channel-numbering conventions <channel-indexing>` section below for the full landscape,
which is essential when joining IBL anatomy to *Kilosort* spike data.

.. note::

   These pipelines are **not** exposed as a GUI tab. Run them from the
   :ref:`npx_histology_unit_quality_processing.ipynb <histology-notebook>`
   (interactive, single node, linked at the bottom of this page) or by
   importing the classes directly. The
   :ref:`SpikeGLX meta to geometry converter <histology-meta-to-coords>`
   (Step 0) is the one piece with a console-script GUI launcher
   (``npx-meta-to-coords``).

Settings and inputs
--------------------
The stable per-step tunables live in
``_parameter_settings/analyses_settings.json`` and are read once at the
top of the notebook; each section's acquisition paths and session
identifiers are passed in explicitly. Each step's block — its keys, an example
JSON, and where the step writes its outputs — is documented in that step's own
section below: ``npx_histology_stack_lightsheet_volume`` /
``npx_histology_stitch_smartspim_tiles`` (step 1),
``npx_histology_ibl_alignment_export`` (steps 3 and 5), and
``npx_spike_quality_metrics`` (step 7).

All filesystem paths in the notebook are written in Linux form (``/mnt/...``)
and wrapped in ``configure_path``, which rewrites the leading mount root for the
host OS — so the same path also resolves on macOS (``/Volumes/...``) and Windows
(a mapped drive, e.g. ``F:\...``).

.. _histology-meta-to-coords:

0. Probe geometry and spike sorting
-----------------------------------
Run this **prior to spike sorting**, whenever you are at that stage: the geometry
file it produces (a *Kilosort* ``chanMap.mat``) is what *Kilosort* needs to
spike-sort the recording — the step you typically run while the animal is still
alive, long before the brain is extracted for light-sheet imaging.

``sglx_meta_to_coords`` converts a SpikeGLX ``.ap.meta`` file into a
per-channel geometry artifact for a downstream sorter — a *Kilosort*
``chanMap.mat``, a JRClust ``.prm`` string set, a ``(n_channels, 2)``
``.npy``, a plain tab-delimited file, or an in-place upgrade of a legacy
(pre-SpikeGLX 032623) meta. Run it headlessly
(``npx-meta-to-coords --meta-file <meta>``) or as an interactive GUI (with no
arguments) via the ``npx-meta-to-coords`` console script (see :ref:`CLI`), or
programmatically:

.. code-block:: python

    from pathlib import Path
    from usv_playpen.neuropixels.sglx_meta_to_coords import (
        OutputFormat,
        parse_spikeglx_meta,
        coords_from_meta,
        write_coords_file,
    )

    meta = parse_spikeglx_meta(Path("/path/to/run.imec0.ap.meta"))
    coords = coords_from_meta(meta)  # auto-picks snsGeomMap vs snsShankMap
    write_coords_file(
        meta=meta,
        coords=coords,
        output_format=OutputFormat.KILOSORT_MAT,
        save_dir=Path("/some/dir"),
        base_name="run.imec0.ap",
    )

With the chanMap in hand, spike-sort the recording with `kilosort4
<https://github.com/MouseLand/kilosort>`_ and manually curate the output in `Phy2
<https://github.com/cortex-lab/phy>`_ — both at acquisition time, each in its
**own dedicated conda environment** (kilosort4 needs a CUDA PyTorch build, Phy2 its
own PyQt stack; separate from *usv-playpen* and from each other). *usv-playpen* runs
neither — it only consumes the resulting curated ``kilosort4/`` clusters. A
ready-to-edit runner for the sorting step is at
``src/usv_playpen/other/kilosort/run_kilosort.py``.

.. _histology-lightsheet:

1. Light-sheet volume assembly
-------------------------------
Two acquisition modalities are supported. **LaVision UltraMicroscope**
acquisitions are a flat directory of Open Microscopy Environment TIFF (OME-TIFF) Z-planes per channel
(single tile); ``stack_lightsheet_volume`` glues the planes into one
BigTIFF (the BigTIFF large-image format) per channel, optionally mirroring each plane and reversing the Z
order. **LifeCanvas SmartSPIM** light-sheet microscope acquisitions are a tiled XY grid of Z-stacks
per channel under ``Ex_{wavelength}_Ch{n}/{X}/{X}_{Y}/``, where the ``X`` / ``Y``
tokens are each tile's **stage position** (in 0.1 µm units). To assemble the tiles
into one image, ``stitch_smartspim_tiles`` needs to know where each lands in
pixels: it reads the pixel size (µm per pixel) from the acquisition's own
``metadata.txt``, converts every tile's stage position to a **pixel offset** on a
common canvas (stage µm ÷ pixel size), and streams a plane-by-plane stitch with a
bevel-shaped linear feather over the tile seams. That ``metadata.txt`` ships with
the SmartSPIM acquisition and is required — the run fails if the pixel size cannot
be read from it.

Both functions default to ``wavelength_nm=(488, 561)`` — the two acquired
channels: ``488`` nm (autofluorescence, ``C00``, used to register the brain to
the atlas in Step 2) and ``561`` nm (excitation, ``C01``, the CM-DiI dye channel
that carries the probe tracks) — and process both in one call. The ``output_path`` must contain a
``{wavelength_nm}`` placeholder whenever more than one wavelength is
requested; it is formatted per channel.

.. code-block:: python

    from usv_playpen.neuropixels.histology_stack_lightsheet_volume import (
        stack_lightsheet_volume,
    )
    from usv_playpen.neuropixels.histology_stitch_smartspim_tiles import (
        stitch_smartspim_tiles,
    )

    # LaVision: stack a flat directory of OME-TIFF Z-planes
    stack_lightsheet_volume(
        raw_dir="/mnt/lightsheet/.../251015_bmimica_178621-dv-lv-1_09-44-40",
        output_path="/mnt/falkner/.../178621_{wavelength_nm}nm_fullsize.tif",
        xy_flip="none",
        z_flip=False,
        skip_first=True,
    )

    # SmartSPIM: stitch a tiled acquisition
    stitch_smartspim_tiles(
        raw_dir="/mnt/lightsheet/.../20251118_..._181321_1x_vd_ss_1",
        output_path="/mnt/falkner/.../181321_{wavelength_nm}nm_stitched.tif",
        z_flip=True,
        feather_pixels=64,
    )

Two independent orientation knobs are set by trial-and-error per dataset.
``xy_flip`` mirrors each Z-plane image — ``'vertical'``, ``'horizontal'`` or
``'both'`` (``'none'`` leaves it as acquired) — and affects the **axial** view in
*napari*; ``z_flip`` reverses the Z iteration order and affects the **coronal**
and **sagittal** views. If the brain renders flipped in *napari*: wrong in the
axial view → try the other ``xy_flip`` orientations (``'vertical'`` /
``'horizontal'`` / ``'both'``); right in axial but upside-down in coronal and
sagittal → toggle ``z_flip``.

Each function writes one BigTIFF per wavelength, expanding the ``{wavelength_nm}``
placeholder in ``output_path`` (defaults 488 + 561 nm) — so one call produces two
files at the chosen ``output_path``:

.. parsed-literal::

    /mnt/falkner/.../
    ├── **178621_488nm_fullsize.tif**    (LaVision, via ``stack_lightsheet_volume``)
    └── **178621_561nm_fullsize.tif**

    /mnt/falkner/.../
    ├── **181321_488nm_stitched.tif**    (SmartSPIM, via ``stitch_smartspim_tiles``)
    └── **181321_561nm_stitched.tif**

The tunables live in ``analyses_settings.json`` (read at the top of the notebook and
passed to the calls above).

.. code-block:: json

    "npx_histology_stack_lightsheet_volume": {
        "xy_flip": "none",
        "z_flip": false,
        "skip_first": true
    },
    "npx_histology_stitch_smartspim_tiles": {
        "z_flip": true,
        "feather_pixels": 64
    }

.. list-table::
   :header-rows: 1
   :widths: 44 16 40
   :class: settings-glance

   * - Setting
     - Default
     - Options
   * - :ref:`npx_histology_stack_lightsheet_volume.xy_flip <npx-stack-lightsheet-volume-xy-flip>`
     - ``'none'``
     - ``'none'``, ``'vertical'``, ``'horizontal'``, ``'both'``
   * - :ref:`npx_histology_stack_lightsheet_volume.z_flip <npx-stack-lightsheet-volume-z-flip>`
     - ``false``
     - ``true``, ``false``
   * - :ref:`npx_histology_stack_lightsheet_volume.skip_first <npx-stack-lightsheet-volume-skip-first>`
     - ``true``
     - ``true``, ``false``
   * - :ref:`npx_histology_stitch_smartspim_tiles.z_flip <npx-stitch-smartspim-tiles-z-flip>`
     - ``true``
     - ``true``, ``false``
   * - :ref:`npx_histology_stitch_smartspim_tiles.feather_pixels <npx-stitch-smartspim-tiles-feather-pixels>`
     - ``64``
     - pixels, integer >= 1

``npx_histology_stack_lightsheet_volume``:

.. _npx-stack-lightsheet-volume-xy-flip:

``xy_flip``
   Mirror each Z-plane image.

   :Options:
      * ``'none'`` — leave each plane as acquired
      * ``'vertical'`` — mirror each plane vertically
      * ``'horizontal'`` — mirror each plane horizontally
      * ``'both'`` — mirror each plane both ways
   :Default: ``'none'``
   :Notes: affects the axial view in *napari*.

.. _npx-stack-lightsheet-volume-z-flip:

``z_flip``
   Reverse the Z iteration order.

   :Options:
      * ``true`` — reverse the Z order
      * ``false`` — keep the acquired Z order
   :Default: ``false``
   :Notes: affects the coronal / sagittal views.

.. _npx-stack-lightsheet-volume-skip-first:

``skip_first``
   Drop the LaVision ``Z0000`` plane, which alone carries the OME-XML header.

   :Options:
      * ``true`` — drop the ``Z0000`` plane
      * ``false`` — keep it
   :Default: ``true``

``npx_histology_stitch_smartspim_tiles``:

.. _npx-stitch-smartspim-tiles-z-flip:

``z_flip``
   Reverse the Z iteration order (as above, for the SmartSPIM path).

   :Options:
      * ``true`` — reverse the Z order
      * ``false`` — keep the acquired Z order
   :Default: ``true``
   :Notes: affects the coronal / sagittal views.

.. _npx-stitch-smartspim-tiles-feather-pixels:

``feather_pixels``
   Width (px) of the linear feather ramp blended over the tile seams.

   :Options: a positive integer number of pixels (a value below ``1`` raises)
   :Default: ``64``

.. _histology-registration:

2. Register probe tracks to anatomy
------------------------------------
This **manual, GUI-driven** step runs outside *usv-playpen*, between the automated
volume assembly (Step 1) and the IBL export (Step 3). It takes the light-sheet BigTIFFs
from Step 1 and produces, per shank, a probe-track point cloud (``.npy``) in Allen CCF
space — the input the exporter converts to ``xyz_picks`` in Step 3. Neuropixels 2.0
geometry is assumed: one track per shank (eight for a dual-probe implant).

**Install napari and the BrainGlobe plugins.** `napari
<https://github.com/napari/napari>`_ (`napari.org <https://napari.org>`_) is the image
viewer; registration and track tracing are BrainGlobe plugins that run inside it:

.. code-block:: bash

    conda create -y -n napari-env -c conda-forge python=3.11
    conda activate napari-env
    conda install -c conda-forge napari pyqt pytables
    # conda install -c conda-forge hdf5     # Apple-silicon macOS only
    conda update napari
    napari

In napari, open **Plugins → Install/Uninstall Plugins** and install `brainreg
<https://github.com/brainglobe/brainreg-napari>`_ (registration), `brainglobe-segmentation
<https://github.com/brainglobe/brainglobe-segmentation>`_ (track tracing), and
``brainglobe-napari-io`` (I/O); restart napari afterwards. `brainrender
<https://github.com/brainglobe/brainrender>`_ is optional (only the "To brainrender"
preview uses it), and the shared `brainglobe-utils
<https://github.com/brainglobe/brainglobe-utils>`_ library is pulled in automatically as a
dependency — no separate install.

**Load the volumes.** Drag the Step-1 ``C00`` (488 nm autofluorescence) and ``C01``
(561 nm excitation) BigTIFFs into napari, choosing the **default napari loader** (not the
BrainGlobe one). The lower-left axis widget switches between CORONAL / SAGITTAL / AXIAL
views ("change order of the visible axes"; "transpose the last two" tilts the image and is
less useful).

**Register with brainreg.** Open **Atlas Registration (brainreg)** (`plugin user guide
<https://brainglobe.info/documentation/brainreg/user-guide/brainreg-napari.html>`_) and
first run **Check
orientation** to find the data orientation (``sar`` for our LaVision acquisitions).
Register the ``C00`` layer with only ``C01`` selected on the right, so the transform is
applied to ``C01`` as well, and set an **output directory**. As an example, the parameters
we use ("damaged brain" variants in parentheses):

* data orientation ``sar``; brain geometry: full brain
* voxel size z / x / y — ``10.00`` / ``5.91`` / ``5.91`` µm
* affine downsampling steps, calculate / use — ``6`` / ``5``  (``4`` / ``3``)
* freeform downsampling steps, calculate / use — ``6`` / ``4``  (``4`` / ``2``)
* bending-energy weight — ``0.95``  (``0.9``)
* grid spacing — ``-15``  (``-10``)

Everything else is left at default (the atlas is also selectable).

**Trace shank tracks with brainglobe-segmentation.** Open **brainglobe-segmentation → Load
project (ATLAS space)** (`track-tracing tutorial
<https://brainglobe.info/tutorials/segmenting-1d-tracks.html>`_), then **Track tracing**: drop the registered-image opacity to
~0.75, enable continuous auto-contrast on the CM-DiI channel, and reduce the spline points
to under 100 (this sets how many times along each track the region is sampled). Add one
track per shank (**Add track** — eight for a dual 2.0 implant), select a track, and place
points from top to bottom along that shank (a ruler helps if the tissue is distorted).
**Trace tracks**, then **To brainrender** when satisfied; screenshot each tracked probe.

.. note::

   **Which hemisphere is which** — the brain can render mirrored, and if the implant
   strategy is identical across hemispheres it is hard to tell by eye which hemisphere is
   left and which one is right. The best strategy to avoid confusion is to leave a small
   mark or cut on one of the hemispheres post-perfusion and note it down for reference.
   Because the 2.0 probes are inserted in a way where contacts face each other, the anterior → posterior shank order is
   ``L_track_3, L_track_2, L_track_1, L_track_0`` for the left hemisphere and
   ``R_track_0, R_track_1, R_track_2, R_track_3`` for the right (per the Neuropixels 2.0
   user manual).

The traced per-shank ``.npy`` point clouds (Allen CCF apdvml, the anterior-posterior/dorsal-ventral/medial-lateral axis order, voxel-origin µm) are exactly
what Step 3's ``write_xyz_picks`` converts into the ``xyz_picks_shank{n}.json`` files the
IBL alignment GUI loads.

.. _histology-ibl-export:

3. IBL ephys pre-alignment export
---------------------------------
Once the volumes are registered with *brainreg* and per-shank tracks traced
with *brainglobe-segmentation* (Step 2), the IBL ephys-alignment GUI anchors every recording
channel to an Allen CCF region. It needs two inputs per session / probe /
hemisphere: the per-shank **track points** in IBL mlapdv (the medial-lateral/anterior-posterior/dorsal-ventral axis order) space, and an
**ALF dataset** (the IBL's standardized ALF data layout) of ``spikes.*`` / ``clusters.*`` / ``templates.*`` /
``channels.*`` arrays.

``IBLAlignmentExporter`` replicates these from the *Kilosort* directory plus
the SpikeGLX ``.ap.meta`` alone — with no raw-binary streaming and no
``iblatlas`` / ``ibllib`` / ``phylib`` / ``spikeglx`` dependency. The
exporter caches the parsed ``.ap.meta`` and
resolved paths at construction time, so its step methods can be called
independently.

.. code-block:: python

    from usv_playpen.neuropixels.histology_ibl_alignment_export import (
        IBLAlignmentExporter,
    )

    probe_to_hemisphere = {"imec0": "R", "imec1": "L"}  # from settings
    for probe_id, hemisphere in probe_to_hemisphere.items():
        exporter = IBLAlignmentExporter(
            os_cup_loc="/mnt/falkner/Bartul",
            mouse_id="164335_0",
            session_date="20250912",
            probe_id=probe_id,
            hemisphere=hemisphere,
            kilosort_version="4",
        )
        exporter.write_xyz_picks()  # xyz_picks_shank{n}.json per shank
        exporter.write_alf_outputs()  # full ALF layout in ibl_{H}H/

``write_xyz_picks`` converts each shank's *brainglobe-segmentation* track point cloud
(Allen CCF apdvml voxel-origin µm) into the IBL mlapdv (bregma-origin)
space the GUI loads — a pure affine that needs no NRRD volumes, hence no
``iblatlas`` download. ``write_alf_outputs`` copies the required *Kilosort*
files, then computes the spike-, template-, and cluster-level ALF arrays
(amplitude scaling, template unwhitening, peak-channel and
nearest-channel restriction), faithfully mirroring phylib's logic for the
dense case — including *phy*-curated sessions where ``spike_clusters`` differ
from ``spike_templates``.

The pre-alignment steps populate one ``ibl_{hemisphere}H`` directory per probe with
the GUI's two inputs — the per-shank track points and the ALF dataset:

.. parsed-literal::

    <histology>/164335_0/20250912/
    └── **ibl_RH**/                          (one per probe + hemisphere)
        ├── **xyz_picks_shank1.json**, …     (one per shank — ``write_xyz_picks``)
        ├── **the ALF dataset**              (spikes / clusters / templates / channels arrays — ``write_alf_outputs``)
        └── channel_locations_shank1.json    (written *later* by the IBL GUI, one per shank)

The probe → hemisphere map is read from the ``npx_histology_ibl_alignment_export``
block of ``analyses_settings.json`` (and reused by the post-alignment and
quality-metrics steps):

.. code-block:: json

    "npx_histology_ibl_alignment_export": {
        "probe_to_hemisphere": {
            "imec0": "R",
            "imec1": "L"
        }
    }

.. list-table::
   :header-rows: 1
   :widths: 44 16 40
   :class: settings-glance

   * - Setting
     - Default
     - Options
   * - :ref:`probe_to_hemisphere <npx-ibl-alignment-export-probe-to-hemisphere>`
     - ``imec0`` → ``R``, ``imec1`` → ``L``
     - mapping of ``imecN`` probe id to ``'R'`` / ``'L'``

.. _npx-ibl-alignment-export-probe-to-hemisphere:

``probe_to_hemisphere``
   Per-lab convention mapping each ``imecN`` probe to the hemisphere it was inserted into.

   :Options: a mapping with one entry per probe, from its ``imecN`` id to its hemisphere, ``'R'`` (right) or ``'L'`` (left)
   :Default: ``imec0`` → ``R``, ``imec1`` → ``L``
   :Notes: every step runs once per probe listed here; the post-alignment and quality-metrics steps reuse the same map.

.. _histology-ibl-gui:

4. IBL ephys channel alignment
------------------------------
This is the second **manual** step, run outside *usv-playpen*. With each
``ibl_{hemisphere}H/`` directory populated by Step 3, you walk every shank's track
through the IBL ephys-alignment GUI; it writes one ``channel_locations_shank{n}.json``
per shank back into that directory. Continue to Step 5 once those JSONs exist for every
probe.

**Install iblapps** in its own environment (its dependencies conflict with the main
project):

.. code-block:: bash

    conda update -n base -c defaults conda
    conda create --name iblenv python=3.10 --yes
    conda activate iblenv
    git clone https://github.com/int-brain-lab/iblapps
    pip install --editable iblapps

The `iblapps <https://github.com/int-brain-lab/iblapps>`_ environment can be brittle (a
colormap call may need a small in-place edit). For **Neuropixels 2.0** the GUI auto-detects
the shank count from ``channels.localCoordinates`` and offers a shank dropdown; the only
extra requirement over NP1 is one ``xyz_picks_shank{n}.json`` per shank — which Step 3
already wrote.

**Launch the GUI** and load the data (see the `usage instructions
<https://github.com/int-brain-lab/iblapps/wiki/2.-Usage-instructions>`_):

.. code-block:: bash

    conda activate iblenv
    cd <path-to>/iblapps/atlaselectrophysiology
    python ephys_atlas_gui.py -o True

In the GUI, click the **"..."** button (top-right, in place of the subject dropdown),
navigate to the probe's ``ibl_{hemisphere}H/`` folder, choose the shank (``1/4`` etc.), and
click **Get Data**. Align each shank's electrophysiology features to the anatomy — you can
**scale** regions where there is a tissue void, otherwise leave as-is — then click
**Upload** to write ``channel_locations_shank{n}.json``.

.. note::

   **Atlas-id sign convention** — the GUI writes regions in the left hemisphere with
   *negative* atlas ids and those in the right hemisphere with *positive* atlas ids; Step 5
   preserves this when it merges the per-shank JSONs.

.. _histology-ibl-postalign:

5. IBL ephys post-alignment export
----------------------------------
Two pure-JSON steps consume the GUI's per-shank output:

.. code-block:: python

    for probe_id, hemisphere in probe_to_hemisphere.items():
        exporter = IBLAlignmentExporter(
            os_cup_loc="/mnt/falkner/Bartul",
            mouse_id="181322_2",
            session_date="20251012",
            probe_id=probe_id,
            hemisphere=hemisphere,
        )
        exporter.remap_channel_ids_to_raw()  # per-shank 0..m-1 -> raw ids
        exporter.write_unified_channel_locations()  # one channel_locations.json

``remap_channel_ids_to_raw`` re-keys each per-shank JSON from the GUI's
per-shank channel indices (``channel_0`` .. ``channel_{m-1}``) back to raw
recording channel ids, using the probe's IMEC readout (IMRO) table cached at construction (a
no-op on single-shank probes). ``write_unified_channel_locations`` then
merges the per-shank JSONs into a single ``channel_locations.json`` keyed
by raw channel id and sorted by integer index — the layout *SpikeInterface*
expects downstream.

The post-alignment steps write one unified ``channel_locations.json`` per probe
alongside the GUI's per-shank inputs; they reuse the same ``probe_to_hemisphere``
map as the pre-alignment step (no separate settings):

.. parsed-literal::

    <histology>/181322_2/20251012/ibl_LH/
    ├── channel_locations_shank1.json, …    (input — from the IBL GUI, one per shank)
    └── **channel_locations.json**          (output — unified, raw-channel-id keyed for *SpikeInterface*)

.. _histology-utilities:

6. Channel-brain area converter
-------------------------------
This step folds the session's per-probe brain-region map into the global
channel-brain area converter (``usv_playpen.neuropixels.anatomy_converter``),
which maps *Kilosort*-row index ranges to brain regions. It is keyed by the
*Kilosort*-row index (see :ref:`channel-numbering conventions <channel-indexing>`)
so that downstream consumers passing *Kilosort* row numbers into membership checks
return the right region.

Run per session from the notebook via ``add_session_to_anatomy_converter`` — it is
**add-if-missing**: a ``(mouse, session, probe)`` already in the converter is left
untouched, and setting ``ANATOMY_FORCE = True`` re-regenerates an existing block.
The same work is also available as a batch ``python -m`` CLI (below) that rewrites
every triple already in the file.

For each ``(mouse, session, probe)``:

1. Load the IBL ``channel_locations.json`` for the appropriate hemisphere
   (``imec0`` → right, ``imec1`` → left in this dataset), and build a
   ``(lateral, axial) -> brain_region`` lookup.
2. Load the electrode positions from the *Kilosort* directory, re-ordered into
   recording channel order through ``channel_map.npy``
   (``spikeinterface_helpers.load_kilosort_geometry_by_recording_channel``).
3. For every recording channel ``c``, the channel's region is the IBL region at
   that channel's physical position.
4. Compress contiguous runs of identical regions into ``[lo, hi]`` half-open
   ranges of recording channel numbers per region.

The block is merged back into ``neuropixels_sites_to_anatomy_converter.json`` in
the same nested ``{mouse: {session: {probe: {region: [[lo, hi], ...]}}}}`` layout
— **every other mouse / session / probe is preserved**, and the compact
one-line-per-region formatting is kept. The ranges are in **recording channel
numbers**, the numbering of *phy*'s ``ch`` column and of the unit file names that
consumers look a unit up by. Along the recording channel numbers the shanks and
the axial positions are not ordered, so a single anatomical band may appear as
several non-contiguous ``[lo, hi]`` intervals — set membership still resolves
the right region regardless. One probe's entry looks like:

.. code-block:: json

    {
        "158112_0": {
            "20241107_114630": {
                "imec0": {
                    "PAG": [[0, 40], [72, 136], [174, 192], [246, 288], [346, 384]],
                    "MRN": [[40, 72], [136, 174], [192, 246], [288, 346]]
                }
            }
        }
    }

Here periaqueductal gray (PAG) and midbrain reticular nucleus (MRN) interleave — each is several non-contiguous ranges of
recording channel numbers — yet a membership test on any recording channel number still returns the
right region.

For bulk maintenance — rebuilding **every** existing entry at once after a change
to the region-joining logic, which the per-session notebook step cannot do — the
same module is also a batch CLI. Run with **no action** it just prints usage and
writes nothing; the destructive whole-file rebuild is gated behind an explicit
``--regenerate-all`` (add ``--dry-run`` to preview the counts and which triples
would skip). Its path flags default to the ``data_roots`` block of
``analyses_settings.json`` (host-OS translated via ``configure_path``), so you
normally pass none:

.. code-block:: bash

    # Preview a full rebuild — reports counts + skips, writes nothing:
    $ python -m usv_playpen.neuropixels.anatomy_converter --regenerate-all --dry-run

    # Actually rewrite every triple, keyed by Kilosort-row index:
    $ python -m usv_playpen.neuropixels.anatomy_converter --regenerate-all

    # Add or refresh a single triple instead (--force to overwrite an existing one):
    $ python -m usv_playpen.neuropixels.anatomy_converter \
        --mouse 158112_0 --session 20241107_114630 --probe imec0

.. _histology-spike-quality:

7. Spike quality metrics
-------------------------
With the unified ``channel_locations.json`` in place for every probe,
``SpikeQualityMetricsExtractor`` computes the per-unit quality-metrics
catalog on pinned stock ``spikeinterface==0.106.2``. The raw recording is
high-pass filtered (``highpass_cutoff_hz``, 300 Hz) as it is read, so every
waveform-based metric is computed on the spike band, and each unit's main
channel is the peak channel recorded in *Phy*. It reads the
hundreds-of-GB recording **once**, in two passes: a recording-free *core
pass* for the spike-train metrics, and a single sequential *recording-
dependent pass* that extracts windowed waveforms for a uniform per-unit
random subsample and derives the template, amplitude, principal component analysis (PCA) and ``sd_ratio``
metrics from them; the amplitude metrics come from those windowed waveforms, so
``spike_amplitudes`` (which would re-stream the whole recording per spike) is not
computed.

.. code-block:: python

    from usv_playpen.neuropixels.spike_quality_metrics import (
        SpikeQualityMetricsExtractor,
    )

    for probe_id, hemisphere in probe_to_hemisphere.items():
        extractor = SpikeQualityMetricsExtractor(
            os_cup_loc="/mnt/falkner/Bartul",
            mouse_id="158112_0",
            session_date="20241107",
            probe_id=probe_id,
            hemisphere=hemisphere,
            num_channels_sparsity=7,
            shank_width_microns=70,
            shank_spacing_microns=250,
            job_kwargs={"n_jobs": 16, "chunk_duration": "1s", "progress_bar": True},
        )
        catalog = extractor.run()

``run`` orchestrates the whole per-session pipeline (*Kilosort* geometry check →
load → core pass → recording-dependent pass → unit locations → unit-location
check → per-shank channel order → catalog). The geometry check compares the electrode positions in
*Kilosort*'s output with the ones the recording's SpikeGLX metadata reports and
stops when they differ on any channel, which happens when *Kilosort* was run with
a probe file made for another electrode selection. After the unit locations are
computed, they are compared with the electrodes where *Kilosort*'s own templates
peak; the run stops when any unit is assigned to an electrode on a different
shank, or when the median distance between the units' triangulated brain
locations and the brain coordinates of those electrodes exceeds 100 µm, and
otherwise prints that median and how many units are assigned to an electrode
farther than 50 µm from it. ``run`` is **idempotent**: rows already present for this
``mouse_id`` + ``rec_date`` + probe are dropped before the fresh rows are
appended, so re-processing a session updates it in place rather than
duplicating rows. Unit locations are estimated by 3D monopolar source
triangulation (``monopolar_triangulation``) restricted to the unit's
template-peak shank, with IBL anatomy looked up by physical electrode
position rather than by any channel index. Pass ``overwrite=True`` to
recompute a session already in the catalog.

The *phy*-peak-centered channel sparsity is implemented in
``spikeinterface_helpers``,
alongside the somatic / non-somatic single-channel classifier — a waveform
peak/trough shape rule (after Deligkaris et al. 2016) that flags a unit
non-somatic when a large, narrow positive peak precedes the main trough, and
records the peak/trough sizes, widths and ratios it rests on as catalog
columns. The classifier is run on each unit's Kilosort-derived cluster waveform
(``clusters.waveforms.npy``, written by the alignment export next to
``channel_locations.json``), not on the average of the raw recording: a
channel's baseline differs between the concatenated sessions by an amount
comparable to a spike trough, so the raw average does not rest at zero, whereas
the Kilosort waveforms come from high-pass-filtered data. The alignment export
therefore has to be run on the curated sorting before the quality metrics, and
again after any re-curation; a cluster-waveform file that does not match the
current sorting is refused. ``run`` writes the global ``EPHYS/unit_catalog.csv``
and a per-probe ``channel_order_per_shank.json``.

.. parsed-literal::

    <EPHYS>/
    ├── **unit_catalog.csv**                 (global — every session's units; idempotent)
    └── 20241107_imec0/
        └── **channel_order_per_shank.json** (per probe)

The metrics tunables live in the ``npx_spike_quality_metrics`` block of
``analyses_settings.json``:

.. code-block:: json

    "npx_spike_quality_metrics": {
        "kilosort_version": 4,
        "phy_curated": true,
        "num_channels_sparsity": 7,
        "shank_width_microns": 70,
        "shank_spacing_microns": 250,
        "highpass_cutoff_hz": 300.0,
        "somatic_classifier": {
            "min_trough_to_peak2_ratio": 5.0,
            "min_width_first_peak": 4,
            "min_width_main_trough": 5,
            "max_peak1_to_peak2_ratio": 3.0,
            "max_main_peak_to_trough_ratio": 0.8,
            "standard_spike_width": 61
        },
        "probe_to_hemisphere": {
            "imec0": "R",
            "imec1": "L"
        },
        "job_kwargs": {
            "n_jobs": 16,
            "chunk_duration": "1s",
            "progress_bar": true
        },
        "extension_params": {
            "random_spikes": {"max_spikes_per_unit": 1000, "seed": 0},
            "waveforms": {"ms_before": 0.7, "ms_after": 2.1},
            "noise_levels": {"random_slices_kwargs": {"seed": 0}}
        },
        "quality_metric_params": {
            "isi_violation": {"isi_threshold_ms": 1.5, "min_isi_ms": 0},
            "rp_violation": {"refractory_period_ms": 1.0, "censored_period_ms": 0.0}
        },
        "template_metric_params": {
            "min_r2_exp_decay": 0.5,
            "spread_threshold": 0.2
        },
        "triangulation_max_distance_um": 1000
    }

.. list-table::
   :header-rows: 1
   :widths: 44 16 40
   :class: settings-glance

   * - Setting
     - Default
     - Options
   * - :ref:`kilosort_version <npx-spike-quality-metrics-kilosort-version>`
     - ``4``
     - Kilosort version, names the ``kilosort{N}`` subdirectory
   * - :ref:`phy_curated <npx-spike-quality-metrics-phy-curated>`
     - ``true``
     - ``true``, ``false``
   * - :ref:`num_channels_sparsity <npx-spike-quality-metrics-num-channels-sparsity>`
     - ``7``
     - number of channels per unit
   * - :ref:`shank_width_microns <npx-spike-quality-metrics-shank-geometry>`
     - ``70``
     - µm
   * - :ref:`shank_spacing_microns <npx-spike-quality-metrics-shank-geometry>`
     - ``250``
     - µm
   * - :ref:`highpass_cutoff_hz <npx-spike-quality-metrics-highpass-cutoff-hz>`
     - ``300.0``
     - Hz
   * - :ref:`probe_to_hemisphere <npx-spike-quality-metrics-probe-to-hemisphere>`
     - ``imec0`` → ``R``, ``imec1`` → ``L``
     - mapping of ``imecN`` probe id to ``'R'`` / ``'L'``
   * - :ref:`job_kwargs.n_jobs <npx-spike-quality-metrics-job-kwargs>`
     - ``16``
     - number of parallel jobs
   * - :ref:`job_kwargs.chunk_duration <npx-spike-quality-metrics-job-kwargs>`
     - ``"1s"``
     - *SpikeInterface* chunk duration string
   * - :ref:`job_kwargs.progress_bar <npx-spike-quality-metrics-job-kwargs>`
     - ``true``
     - ``true``, ``false``
   * - :ref:`extension_params.random_spikes <npx-spike-quality-metrics-extension-params>`
     - ``{"max_spikes_per_unit": 1000, "seed": 0}``
     - subsample size / seed
   * - :ref:`extension_params.waveforms <npx-spike-quality-metrics-extension-params>`
     - ``{"ms_before": 0.7, "ms_after": 2.1}``
     - waveform window, ms
   * - :ref:`extension_params.noise_levels <npx-spike-quality-metrics-extension-params>`
     - ``{"random_slices_kwargs": {"seed": 0}}``
     - chunk-sample seed
   * - :ref:`quality_metric_params.isi_violation <npx-spike-quality-metrics-quality-metric-params>`
     - ``{"isi_threshold_ms": 1.5, "min_isi_ms": 0}``
     - thresholds, ms
   * - :ref:`quality_metric_params.rp_violation <npx-spike-quality-metrics-quality-metric-params>`
     - ``{"refractory_period_ms": 1.0, "censored_period_ms": 0.0}``
     - thresholds, ms
   * - :ref:`template_metric_params.min_r2_exp_decay <npx-spike-quality-metrics-template-metric-params>`
     - ``0.5``
     - goodness-of-fit floor
   * - :ref:`template_metric_params.spread_threshold <npx-spike-quality-metrics-template-metric-params>`
     - ``0.2``
     - spread threshold
   * - :ref:`triangulation_max_distance_um <npx-spike-quality-metrics-triangulation-max-distance-um>`
     - ``1000``
     - µm
   * - :ref:`somatic_classifier.min_trough_to_peak2_ratio <npx-spike-quality-metrics-somatic-classifier-min-trough-to-peak2-ratio>`
     - ``5.0``
     - amplitude ratio
   * - :ref:`somatic_classifier.min_width_first_peak <npx-spike-quality-metrics-somatic-classifier-widths>`
     - ``4``
     - samples
   * - :ref:`somatic_classifier.min_width_main_trough <npx-spike-quality-metrics-somatic-classifier-widths>`
     - ``5``
     - samples
   * - :ref:`somatic_classifier.max_peak1_to_peak2_ratio <npx-spike-quality-metrics-somatic-classifier-max-peak1-to-peak2-ratio>`
     - ``3.0``
     - amplitude ratio
   * - :ref:`somatic_classifier.max_main_peak_to_trough_ratio <npx-spike-quality-metrics-somatic-classifier-max-main-peak-to-trough-ratio>`
     - ``0.8``
     - fraction of the trough amplitude
   * - :ref:`somatic_classifier.standard_spike_width <npx-spike-quality-metrics-somatic-classifier-standard-spike-width>`
     - ``61``
     - samples

.. _npx-spike-quality-metrics-kilosort-version:

``kilosort_version``
   Which ``kilosort{N}`` subdirectory to read.

   :Options: a Kilosort version number ``N``
   :Default: ``4`` (reads ``kilosort4``)

.. _npx-spike-quality-metrics-phy-curated:

``phy_curated``
   Whether the session was curated in *phy* (``spike_clusters`` differ from ``spike_templates``).

   :Options:
      * ``true`` — the session was curated in *phy*
      * ``false`` — it was not
   :Default: ``true``

.. _npx-spike-quality-metrics-num-channels-sparsity:

``num_channels_sparsity``
   Channels per unit in the *phy*-peak-centered sparsity.

   :Options: a positive integer number of channels
   :Default: ``7``

.. _npx-spike-quality-metrics-shank-geometry:

``shank_width_microns`` / ``shank_spacing_microns``
   Geometry used to fold the within-shank lateral offset into the anatomical AP axis.

   :Options: a length in µm for each
   :Default: ``70`` and ``250``

.. _npx-spike-quality-metrics-highpass-cutoff-hz:

``highpass_cutoff_hz``
   Cutoff of the high-pass filter applied to the raw recording before any waveform is read. The raw binary is unfiltered, so without the filter each channel carries an offset that wanders over the recording and its noise level is dominated by slow field potential; templates, amplitudes, ``snr``, ``sd_ratio`` and the PCA metrics are all computed on the filtered signal.

   :Options: a frequency in Hz
   :Default: ``300.0``

.. _npx-spike-quality-metrics-probe-to-hemisphere:

``probe_to_hemisphere``
   The same probe → hemisphere map as the alignment step.

   :Options: a mapping from each ``imecN`` probe id to ``'R'`` or ``'L'``, as in ``npx_histology_ibl_alignment_export``
   :Default: ``imec0`` → ``R``, ``imec1`` → ``L``

.. _npx-spike-quality-metrics-job-kwargs:

``job_kwargs``
   *SpikeInterface* job settings.

   :Options:
      * ``n_jobs`` — the number of parallel jobs; the main throughput knob for the single recording read
      * ``chunk_duration`` — the *SpikeInterface* chunk duration
      * ``progress_bar`` — whether to show a progress bar (``true`` / ``false``)
   :Default: ``n_jobs`` ``16``, ``chunk_duration`` ``"1s"``, ``progress_bar`` ``true``

.. _npx-spike-quality-metrics-extension-params:

``extension_params``
   Per-session overrides for the *SpikeInterface* extension parameters.

   :Options:
      * ``waveforms`` — the waveform window (``ms_before`` / ``ms_after``)
      * ``random_spikes`` — the random-spike subsample size / seed (``max_spikes_per_unit`` / ``seed``)
      * ``noise_levels`` — the chunk-sample seed (``random_slices_kwargs.seed``)
   :Default: ``waveforms`` ``ms_before`` ``0.7`` / ``ms_after`` ``2.1``; ``random_spikes`` ``max_spikes_per_unit`` ``1000`` / ``seed`` ``0``; ``noise_levels`` seed ``0``
   :Notes: only the keys given are overridden; unnamed keys keep their module defaults.

.. _npx-spike-quality-metrics-quality-metric-params:

``quality_metric_params``
   Per-session overrides for the per-metric quality parameters.

   :Options:
      * ``isi_violation`` — the inter-spike-interval violation thresholds (``isi_threshold_ms`` / ``min_isi_ms``)
      * ``rp_violation`` — the refractory-period violation thresholds (``refractory_period_ms`` / ``censored_period_ms``)
   :Default: ``isi_violation`` ``isi_threshold_ms`` ``1.5`` / ``min_isi_ms`` ``0``; ``rp_violation`` ``refractory_period_ms`` ``1.0`` / ``censored_period_ms`` ``0.0``
   :Notes: layered onto the module defaults key-by-key.

.. _npx-spike-quality-metrics-template-metric-params:

``template_metric_params``
   Per-session overrides for the template-metric parameters.

   :Options:
      * ``min_r2_exp_decay`` — the exp-decay goodness-of-fit floor
      * ``spread_threshold`` — the spread threshold
   :Default: ``min_r2_exp_decay`` ``0.5``, ``spread_threshold`` ``0.2``

.. _npx-spike-quality-metrics-triangulation-max-distance-um:

``triangulation_max_distance_um``
   Maximum distance (µm) the monopolar-triangulation solver may place a source from the reference channel.

   :Options: a distance in µm
   :Default: ``1000``

The ``somatic_classifier`` sub-block holds the waveform peak/trough shape thresholds
for the somatic / non-somatic decision (after Deligkaris et al. 2016 — a unit reads as
non-somatic when a large, narrow positive peak precedes the main trough):

.. _npx-spike-quality-metrics-somatic-classifier-min-trough-to-peak2-ratio:

``min_trough_to_peak2_ratio``
   Non-somatic requires the main-trough-to-pre-trough-peak amplitude ratio *below* this.

   :Options: an amplitude ratio
   :Default: ``5.0``

.. _npx-spike-quality-metrics-somatic-classifier-widths:

``min_width_first_peak`` / ``min_width_main_trough``
   Non-somatic requires the pre-trough peak and main-trough half-prominence widths (in samples) *below* these.

   :Options: a width in samples for each
   :Default: ``4`` and ``5``
   :Notes: both scale against ``standard_spike_width``.

.. _npx-spike-quality-metrics-somatic-classifier-max-peak1-to-peak2-ratio:

``max_peak1_to_peak2_ratio``
   Non-somatic requires the pre-trough-to-post-trough peak amplitude ratio *above* this.

   :Options: an amplitude ratio
   :Default: ``3.0``

.. _npx-spike-quality-metrics-somatic-classifier-max-main-peak-to-trough-ratio:

``max_main_peak_to_trough_ratio``
   A unit is non-somatic outright when its largest positive peak exceeds this fraction of the trough amplitude.

   :Options: a fraction of the trough amplitude
   :Default: ``0.8``

.. _npx-spike-quality-metrics-somatic-classifier-standard-spike-width:

``standard_spike_width``
   Reference template length (samples) the two width thresholds scale against.

   :Options: a template length in samples
   :Default: ``61``

Every unit becomes one row of ``unit_catalog.csv``. Its columns, by group:

*Identity & provenance*

* **rec_date** — recording date (``YYYYMMDD``).
* **mouse_id** — animal id.
* **rec_sessions** — the session(s) concatenated for joint sorting.
* **probe_sn** / **hs_sn** — Neuropixels probe and headstage serial numbers.
* **kilosort_version** — the ``kilosort{N}`` version the unit came from.
* **phy_curated** — whether the session was manually curated in *Phy2*.
* **unit_id** — the unit label (``imecN_cl{cluster}_ch{ch}_{group}``).
* **cluster_group** — the sorter / *Phy* label (``good`` / ``mua`` / ``noise``).

*Classification & anatomy*

* **somatic** — the somatic / non-somatic call (``True`` = somatic; the rule described above).
* **spiking_profile** — reserved placeholder (``NaN`` here; filled by a downstream step).
* **loc_ap** / **loc_ml** / **loc_dv** — the unit's 3-D location (Allen CCF AP / ML / DV — anterior-posterior / medial-lateral / dorsal-ventral, µm) from monopolar triangulation.
* **closest_ch** — the recording channel nearest that triangulated location.
* **brain_area** — the Allen CCF region acronym at the unit's location.

*Rate & noise*

* **firing_rate** — the unit's median firing rate across the concatenated sessions (Hz).
* **firing_rate_si** — *SpikeInterface*'s single-pass firing rate (Hz).
* **firing_range** — 5–95th-percentile spread of the per-bin firing rate (Hz).
* **num_spikes** — total spike count.
* **noise_level** — root-mean-square (RMS) noise on the unit's peak channel.

*Waveform (template) shape*

* **waveform_duration** — peak-to-trough (peak-to-valley) duration.
* **peak_trough_ratio** — post-trough-peak amplitude / trough amplitude.
* **fwhm** — full width at half-maximum of the trough.
* **repolarization_slope** — rising slope out of the trough.
* **recovery_slope** — slope after the post-trough peak.
* **exp_decay** — spatial exponential-decay constant of the template amplitude across channels (µm).
* **spread** — spatial extent of the template over channels (µm).

*Somatic-classifier features* (the peak/trough measurements the ``somatic`` rule rests on)

* **main_trough_size** / **main_peak_before_size** / **main_peak_after_size** — absolute amplitudes of the main trough and the largest positive peaks before / after it.
* **main_peak_before_width** / **main_trough_width** — half-prominence widths (samples) of the pre-trough peak and the trough.
* **peak1_to_peak2_ratio** / **trough_to_peak2_ratio** / **main_peak_to_trough_ratio** — the amplitude ratios the non-somatic rule thresholds.

*Amplitude*

* **amplitude_median** — median spike amplitude.
* **amplitude_cutoff** — estimated fraction of spikes missed below the detection threshold.
* **amplitude_cv_median** / **amplitude_cv_range** — median and 5–95th-percentile range of the spike-amplitude coefficient of variation.

*Refractory, presence & contamination*

* **isi_violations_ratio** / **isi_violations_count** — inter-spike-interval refractory violations (contamination proxy).
* **rp_contamination** — refractory-period contamination estimate.
* **presence_ratio** — fraction of the recording (60-s bins) in which the unit fires.
* **snr** — signal-to-noise ratio (template peak amplitude vs noise).
* **sd_ratio** — spike-amplitude standard deviation (SD) relative to noise SD.
* **sync_spike_2** / **sync_spike_4** / **sync_spike_8** — fraction of spikes coincident with ≥ 2 / 4 / 8 other units (synchrony / cross-unit contamination).

*Isolation (PC-space)*

* **isolation_distance** — Mahalanobis isolation distance of the unit's cluster.
* **l_ratio** — L-ratio (cluster contamination).
* **d_prime** — linear-discriminant separation from neighboring units.
* **silhouette** — silhouette score (cluster separation).
* **nn_hit_rate** / **nn_miss_rate** — nearest-neighbor hit / miss rates.

The rate/refractory/presence/contamination, amplitude and isolation metrics come from
*SpikeInterface* (``compute_quality_metrics`` and the template metrics); the ``somatic``
call and its peak/trough features are the owned addition in ``spikeinterface_helpers``.

.. _channel-indexing:

Reconciling channel numbering conventions
-----------------------------------------

Understanding which of the **two channel numberings** each file uses is
essential when joining IBL anatomy to *Kilosort* spike data, building the
channel-to-region converter, or interpreting unit names.

Mapping conventions
~~~~~~~~~~~~~~~~~~~

The same 384 electrodes are numbered two ways across the files this pipeline
produces and consumes:

**Recording channel number** — the electrode's place in the SpikeGLX binary,
which is the hardware channel id SpikeGLX assigned via the IMRO table. For the
*k*-th electrode it is the first field of that electrode's IMRO row
(``imro_rows[k+1][0]``; ``imro_rows[0]`` is the table header, so electrode *k*
is row ``k+1``), and it is the numeric suffix ``id`` in the unified
``channel_locations.json``'s ``channel_{id}`` keys. The *SpikeInterface*
recording, every waveform cut from it, *phy*'s ``ch`` column
(``cluster_info.tsv``) and unit file names like ``imec0_cl0017_ch042_good.npy``
all use this number. For NP 2.0 4-shank (probe type 2013) consecutive recording
channels can sit on different shanks.

***Kilosort* row number** — the electrode's place in the probe file
(``*_kilosortChanMap.mat`` / ``.prb``) that was handed to *Kilosort*. It is the
row of ``channel_positions.npy`` and ``channel_shanks.npy`` and the last axis of
``templates.npy``. *Kilosort* does not choose this order; it takes it from the
probe file and writes the recording channel number of every row to
``channel_map.npy``.

**The two numbers are equal only when the probe file lists the electrodes in
recording order.** A probe file that lists them grouped by shank (all of one
shank's channels, then the next) gives every electrode a *Kilosort* row number
different from its recording channel number. Both kinds of probe file exist in
this dataset, so no code may assume the two numbers coincide: indexing a
*Kilosort*-row file with a recording channel number returns the position and
shank of a different electrode, without any error.

Both numbers point at the same electrode, whose actual ``(lateral, axial)``
**physical position** in microns is the common anchor used to bridge them
(below) — not a numbering in its own right. Within each shank the lateral is
one of two values 32 µm apart; across shanks the absolute lateral is offset by
``shank * 250 µm`` (4-shank center-to-center spacing).

Conversion principles
~~~~~~~~~~~~~~~~~~~~~

The translation between the two numbers is stored explicitly in
``channel_map.npy`` under each *Kilosort* directory (``cm`` is the loaded map)::

    cm = np.load(ks_dir / "channel_map.npy").flatten()
    recording_channel = int(cm[kilosort_row])           # Kilosort row -> recording channel
    kilosort_row      = int(np.argsort(cm)[recording_channel])  # recording channel -> Kilosort row

Code that works with recording channel numbers never does this by hand. It
obtains electrode position and shank through
``spikeinterface_helpers.load_kilosort_geometry_by_recording_channel``, which
re-orders ``channel_positions.npy`` and ``channel_shanks.npy`` into recording
channel order and refuses a channel map that is not a complete re-ordering. A
test in ``tests/neuropixels/test_npx_spikeinterface_helpers.py`` fails when any
other module loads those two files directly; the only exceptions are modules
that pair them with other *Kilosort*-row data (*Kilosort*'s own templates, or
the alignment export, which applies ``channel_map.npy`` itself).

Physical position is the universal bridge — for every electrode, row
``kilosort_row`` of ``channel_positions.npy`` agrees with the ``lateral`` /
``axial`` fields of the matching entry in the unified IBL
``channel_locations.json`` (Step 5) — the ``channel_{c}`` entry, where
``c = channel_map.npy[kilosort_row]``. So (``IBL`` = the loaded
``channel_locations.json``, ``cp`` = ``channel_positions.npy``, ``cm`` as above)::

    cp[i]  ==  (IBL[f"channel_{cm[i]}"]["lateral"],
                IBL[f"channel_{cm[i]}"]["axial"])

So **any join between electrode geometry and an IBL artifact can be done by
position** — match an electrode's ``(lateral, axial)`` against the IBL entry's
``lateral`` / ``axial`` fields and skip the index translation entirely.

That bridge holds only if the positions in *Kilosort*'s output are the positions
of the electrodes that were recorded. They are whatever the probe file said, so a
probe file made for another electrode selection (for example the one of another
recording day) shifts every position derived from *Kilosort*'s output while every
join above still succeeds. The spike-quality-metrics extractor therefore compares
*Kilosort*'s positions with the recording's SpikeGLX metadata before anything
else and stops on a mismatch (``check_kilosort_geometry``). At the same point it
compares *sample_rate* in the *Kilosort* folder's *params.py*, which the phy reader
takes the sorting's sampling rate from, with the recording's *imSampRate*, and stops
if they are not the same number. The spike export (*split_clusters_to_sessions*) runs
both comparisons too, before it reads any spike.

Convention used by file
~~~~~~~~~~~~~~~~~~~~~~~

Recording channel number:

- SpikeGLX ``~imroTbl`` rows (``concatenated_<date>_imec<i>.ap.meta``).
- SpikeGLX ``~snsGeomMap`` rows (same meta file).
- IBL ``channel_locations.json`` and the per-shank
  ``channel_locations_shank{1..4}.json`` files.
- *phy*'s ``ch`` column in ``cluster_info.tsv``.
- Unit file names like ``imec0_cl0017_ch042_good.npy``.
- ``unit_catalog.csv`` ``closest_ch`` column, as written by the
  spike-quality-metrics extractor.
- ``channel_order_per_shank.json``.
- ``neuropixels_sites_to_anatomy_converter.json`` (see below).

*Kilosort* row number:

- ``channel_positions.npy``
- ``channel_shanks.npy``
- ``templates.npy`` (the last axis)
- ``channel_map.npy`` (indexed by *Kilosort* row; its values are recording
  channel numbers)

Physical coordinates (not a channel numbering):

- The brain-coord columns of ``unit_catalog.csv`` (``loc_ap``,
  ``loc_ml``, ``loc_dv``) and the Allen Bregma µm of every histology
  output — these are not channel-indexed at all.

Chosen canonical convention
~~~~~~~~~~~~~~~~~~~~~~~~~~~

Every channel number this pipeline stores or passes between functions is a
**recording channel number** — the catalog, unit file names, the per-shank
channel order JSON and the channel-to-region converter. Consumers (e.g.
``make_behavioral_videos.find_region_by_channel``) read the channel from a unit
name and look it up in the converter, so both sides use the same number.
*Kilosort* row numbers stay inside the code that reads *Kilosort*'s own
row-ordered files.

.. _histology-notebook:

Notebook
--------
The ``npx_histology_unit_quality_processing.ipynb`` notebook is the
recommended entry point — it runs the whole workflow above in order from a
single **Parameters** cell. Its detailed walkthrough, knobs, and rendered
source live in :doc:`Notebooks`.
