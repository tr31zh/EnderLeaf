# AGENTS.md

Guidance for AI coding agents working in the **EnderLeaf** repository.

> **This is a single-repo system now.** `EnderLeaf` (the leaf-disc acquisition
> robot) and `EnderLeafMl` (the segmentation / resistance-prediction ML pipeline)
> have been **merged into one repository**. `EnderLeafMl`'s `src/` became
> **`src/enderprocess/`**, its `data_in/` became **`datasets/`**, and the units
> that existed in **both** projects were merged into a shared **`src/common/`**
> layer (some were split). See [Recent changes & WIP state](#recent-changes--wip-state).

## Project overview

EnderLeaf is a fork of [Enderscope](https://github.com/mutterer/enderscope). It
turns an **Ender 3 v3 SE 3D printer** into a **leaf-disc phenotyping robot** and
extends it with an in-repo ML pipeline that turns the acquired images into
disease-resistance scores:

- The printer's **extruder kit** is removed and replaced by a 3D-printed **anchor**
  that mounts a **camera** and an **LED ring** (the anchor attaches to the printer
  in place of the extruder, never to it).
- A **Raspberry Pi** (Picamera2 / libcamera) drives the camera and the LED ring,
  and talks to the printer over **serial** (the stage).
- **Leaf discs** sit in a grid (default 9×9) on a plate placed on top of the print
  bed.
- The robot moves the camera over each disc and **acquires 4 images per disc, each
  under a different lighting configuration** (the four cardinal quarters N/E/S/W of
  the LED ring).
- **`src/enderleaf/` — acquisition (the robot).** Its job **stops at acquisition**:
  it captures and saves those 4 raw images (with metadata) per disc and does **not**
  merge them.
- **`src/enderprocess/` — processing (formerly `EnderLeafMl`).** Given a
  photograph of an infected grapevine leaf disc, it (1) **segments** the disc out
  of the background (SAM + a trainable `DiscSegmenterNet`), then (2) **predicts**
  the disc's **OIV** resistance index (1–9) plus related disease-severity variables
  via regression / classification / ordinal models. The end-to-end prototype
  (segment → predict → embed) lives in
  [`notebooks/ep_data_handler.ipynb`](notebooks/ep_data_handler.ipynb).

![EnderLeaf](./addons/resources/hardware_setup.png)

## Architecture

The **acquisition side is distributed / client-server**:

- **Node** (one per Raspberry Pi + printer): runs `apps/enderleaf_node.py`, a
  websocket **server** (default port **8765**) that owns an `EnderLeafController`
  and handles remote commands.
- **Main node / UI** (a dedicated host computer **or one of the worker nodes**):
  runs `apps/enderleaf_main.py` (Flet desktop/web UI, the production UI). The
  legacy Panel UI (`src/enderleaf/enderleaf_ui.py`) is used **only to test new
  features — never in production**. It is the **coordinating node** that connects
  to all worker nodes. Each **worker node saves its own images and metadata in its
  local `data/node_output/` folder**. The main node then **imports them over SFTP
  into `data/received/`** (raw download target); once a file's content is verified
  (CSV parsed / image decoded) it is **atomically moved to `data/validated/` and
  removed from the source node's `data/node_output/`**. The
  **`src/enderprocess/`** pipeline then consumes `data/validated/`. When a worker
  node also acts as the main node it must have a large hard drive attached
  (at least 2 TB); a dedicated host computer is optional.
- The **legacy Panel UI has no websocket capability**: it can only control the
  printer / camera / LED ring of the **single EnderLeaf it is launched on**, so it
  cannot coordinate other nodes. That is why it is for testing new features only —
  any multi-node run must use the Flet UI (`apps/enderleaf_main.py`).
- **Configuration**: node addresses live in `addons/conf/addresses.json`
  (`{"nodes": [...]}`) — a **per-installation file that is git-ignored** (it holds
  real, private node IPs); copy `addons/conf/addresses.sample.json` for a new
  deployment. The `"main_node"` flag selects the **coordinating main node**
  (`MAIN_NODE = addresses.get("main_node", False)`; `True` in local `LOCAL_CLIENTS`
  mode); it does **not** use the OS or a fixed IP, so the main node can be any host
  even on a VPN. When the file is absent/unreadable, the UI falls back to
  `LOCAL_CLIENTS` mode (local test nodes on sequential ports `8760..8763`, UI
  acting as the main node).

The **control message protocol** is defined in `src/enderleaf/socket_message.py`
(`SocketMessage`, `SocketData`) and enumerated in the shared
`src/common/enums.py` (`MsgType`, `ControllerCommands`, `LogLevel`, `LightsCycle`,
`ELStatus`, `CameraState`, `CropMode`, `ImageMergeMode`, `ImageMergeMethod`, and —
from the ML side — `PredictionMode`, `PredictedVariable`, `ModelBackbone`,
`TrainMode`, `AugKind`, `LossFn`, `VarMode`, …). The `CardinalPoint` enum (the four
LED-ring quarters N/E/S/W) now lives in **`src/common/enums.py`** and is imported
into both `src/enderscope/enderlights_pi.py` and `src/enderleaf/enderleaf_ctrl.py`.

## Source layout & imports (`src/` + `apps/`)

The repo is split into a layered `src/` package tree and an `apps/` entry-point
tree. **`src/common/` is the shared foundation; everything else imports from it.**

- **`src/common/`** — **shared units merged from both projects** (see
  [Recent changes & WIP state](#recent-changes--wip-state)). Currently: `consts.py`
  (paths, colors, time formats, focus methods, ML scalars), `enums.py` (the whole
  domain vocabulary for **both** sides), and the image/draw split —
  `image_proc.py` (IO/masks/Hough/merging/morphology/crop/embed + acquisition crop
  helpers), `draw_primitives.py` (color helpers, `draw_mask`, circle/seed drawing,
  image tiling), `plotting.py` (matplotlib/plotly/seaborn figures). Plus the split
  `utils_file.py` (was `tools.py` + `file_utils.py`), `utils_shape.py` (`Circle`/
  `Rectangle`), `utils_time.py`, `utils_train.py`.
- **`src/enderleaf/`** — the **acquisition** layer (the fork's product logic): the
  controller, the QR reader, focus metrics, the off-Pi `dummy_camera`, the socket
  message types, and the legacy Panel UI.
- **`src/enderprocess/`** — the **processing** layer (formerly `EnderLeafMl`):
  segmentation + resistance/MAE models and their ignite+MLflow trainers, the
  metadata/ingestion helpers, and the Flet GUI shell (see
  [Key `src/enderprocess/` modules](#key-srcenderprocess-modules)).
- **`src/enderscope/`** — the inherited **Enderscope base layer**: serial/async
  stage control, bed geometry, scan patterns, LED-ring drivers, Panel UI.
- **`apps/`** — runnable entry points: `enderleaf_node.py` (node server, was
  `ws_node.py`), `enderleaf_main.py` (Flet UI, was `ws_ui.py`),
  `launch_demo_nodes.py`, and the launch `.sh` scripts.

**All first-party imports are absolute, rooted at the repo root** — e.g.
`from src.common.consts import PT_NODE_OUTPUT`, `from src.enderscope.bed import
bed`, `from src.enderprocess.utils_ml import get_device`. The **repo root must be
on `sys.path`** for these to resolve. The `apps/*.py` entry points achieve this by
`sys.path.append(<repo root>)` + `os.chdir(<repo root>)` at the top of the file
(they compute the root as `Path(__file__).parent.parent`); notebooks do `%cd ..`.
When launching any module **directly** (`python apps/enderleaf_node.py`), that
self-fixup is what makes imports work; when running from a different cwd or as an
imported module, the repo root must already be on the path.

**Import layering (foundation → consumers):**
```
src/common/            (foundation — imports only stdlib/3rd-party + itself)
   ↑
src/enderscope/        (base: stage/bed/lights; now imports CardinalPoint from common)
   ↑
src/enderleaf/         (acquisition: robot/controller/UI; imports common + enderscope)
   ↑
src/enderprocess/      (ML processing: models/trainers; imports common only)
apps/                  (entry points; import enderleaf + common)
```
Keep this one-way: **`src/common/` must never import from `enderscope`,
`enderleaf`, or `enderprocess`** (it is the shared base). `enderscope` now depends
on `common` (it imports `CardinalPoint` from `src.common.enums`); the old
`enderscope → enderleaf` back-edge that `CardinalPoint` used to create has been
resolved by moving the enum **down into `common`**. `enderprocess` is a
**separate consumer of `common`** — it does **not** import from `enderleaf`/
`enderscope` (the two pipelines share only `common`).

## 4-image acquisition pipeline (core logic — `src/enderleaf/`)

All in `src/enderleaf/enderleaf_ctrl.py`:

1. `launch_acquisition()` — top-level job: validates printer + free disk
   (`MIN_HD_SPACE`), iterates the plate grid (`parse_positions()`), moves the
   stage over each disc, and runs the light cycles.
2. For each disc it iterates `self.light_cycles` (default
   `[LightsCycle.ONE_FOURTH]`). A `LightsCycle` expands to a list of lighting
   configurations (`LIGHTS_CONF` in `src/common/enums.py`); `ONE_FOURTH` = 4
   configs lighting N, E, S, W quarters separately.
3. `acquire_leaf_disc()` — for each lighting config: set lights, `capture_array()`,
   build a per-image metadata dict (experiment/inoculum/plate/row/col/timestamp +
   cardinal flags + camera metadata), and return the list of images + metadata +
   CSV DataFrame.
4. Images are written to `data/node_output/images/<exp>/<inoc>/` (PNG, RGB→BGR via
   OpenCV) and metadata to `data/node_output/job_data/<exp>/<inoc>/` (CSV via
   `common.utils_file.write_dataframe`). The node-output root is `PT_NODE_OUTPUT`
   (`data/node_output`), defined in `src/common/consts.py`.
5. Acquisition **does not merge or process the 4 images** — that downstream work
   (reflection removal via per-channel `MIN` merging, segmentation, and resistance
   scoring) is done by **`src/enderprocess/`**. Note that merge helpers live in
   `src/common/image_proc.py` (`merge_images` / `merge_images_channels`) with
   `ImageMergeMode`/`ImageMergeMethod` in `src/common/enums.py`, but they are
   **not part of the acquisition pipeline** — keep that in mind when editing.

Key state on `EnderLeafController`: crop margins, `plate_x/y/row_count/col_count`,
`focus_start_z`/`focus_delta_z`, `led_ring` (an `Enderlights` instance), and
`light_cycles`.

## Processing pipeline — `src/enderprocess/` (formerly `EnderLeafMl`)

The end-to-end **segment → predict → embed** flow (prototyped in
`notebooks/ep_data_handler.ipynb`, and the behaviour reference for the Flet GUI in
`src/enderprocess/data_handler_ui.py`):

1. **Ingest** images + metadata from acquisition (`data/validated/`); load the
   segmentation and OIV models via `get_model(get_runs(...))` (best MLflow run).
2. **Per-disc segmentation** — `merge_images_channels` a cycle's 4 images,
   `get_circles` (Hough) → one accepted disc, `crop_image` (512), then
   `DiscSegmenterNet.predict` (or SAM `predict` → `filter_contours`) → `Morphologer`
   → `draw_mask` → **segmented** image. A valid cycle yields **exactly one**
   accepted disc.
3. **OIV prediction** — feed **segmented** images into `OivModel`
   (`predict`/`predict_data`) to get the OIV index + severity variables; optional
   `embed`/`embed_data` for latent features.
4. **Embedding** — `extract_plate_image_features` (image features) and
   `embed_plate_model_data` (OIV `predict_data` + optional `embed_data`).
5. **Review** — `draw_plate`, `review_leaf_disc` (debug tile); `Process All` loops
   every CSV reporting errors.

**Invariants:** segment **before** predict (OIV reads segmented images, never raw/
cropped); OIV reads through a mask-augmented transform. See
[Domain experts](#domain-experts) for the segmentation / resistance / ML-infra /
data-pipeline / UI briefs.

## Layout

| Path | Purpose |
| --- | --- |
| `src/common/` | **Shared foundation (merged from both projects).** `consts.py` (paths/colors/time/focus/ML scalars), `enums.py` (whole domain vocabulary, both sides), `image_proc.py` (IO/masks/Hough/merging/morphology/crop/embed), `draw_primitives.py` (color helpers, `draw_mask`, circle/seed drawing, tiling), `plotting.py` (matplotlib/plotly/seaborn figures), `utils_file.py` (was `tools.py`+`file_utils.py`), `utils_shape.py` (`Circle`/`Rectangle`), `utils_time.py`, `utils_train.py`. |
| `src/enderleaf/` | **Acquisition layer** — controller (`enderleaf_ctrl.py`), QR (`qr_reader.py`), focus metrics (`focus_metrics.py`), off-Pi `dummy_camera.py`, socket protocol (`socket_message.py`), and the legacy Panel UI (`enderleaf_ui.py`). |
| `src/enderprocess/` | **Processing layer (formerly `EnderLeafMl`).** See [Key `src/enderprocess/` modules](#key-srcenderprocess-modules). |
| `src/enderscope/` | **Inherited Enderscope base** — serial/async stage control (`serial.py`, `async_serial.py`), bed geometry (`bed.py`), scan patterns (`scan_patterns.py`), LED-ring drivers, Panel UI (`ui.py`). EnderLeaf uses **`enderlights_pi.py`** (NeoPixel ring driven from the Pi GPIO); `enderlights.py` (Arduino) is base-only and **not used**. It imports `CardinalPoint` from `src/common/enums` — keep the base depending on `common`, never on `enderleaf`. Treated mostly as a stable base; prefer fixing the fork/processing layers before changing this. |
| `apps/` | **Runnable entry points** — `enderleaf_node.py` (node websocket server, was `ws_node.py`), `enderleaf_main.py` (Flet UI, was `ws_ui.py`), `launch_demo_nodes.py`, and the launch `.sh` scripts (`launch_node.sh`, `launch_ui.sh`, `launch_web_ui.sh`). Each entry point appends the repo root to `sys.path` and `chdir`s to it, so the absolute `src.*` imports resolve. |
| `datasets/` | **ML training data (was `data_in/` in `EnderLeafMl`).** `csv/` (per-exp datasets), `excels/`, `images/` (`cropped/`, `masks/`, `sam_masks/`, `segmented/`, `inaturalist/`). Path constants are `PT_DATASETS`/`PT_DS_*`/`PT_DS_CSVS`/`PT_DS_EXCELS` in `src/common/consts.py`. |
| `data/` | **Acquisition handoff + per-node output, not a source tree.** `node_output/` is where each node writes acquired images/metadata (`data/node_output/images/<exp>/<inoc>/`, `data/node_output/job_data/<exp>/<inoc>/`); `received/` holds the raw SFTP download; once content-verified a file is atomically moved to `validated/` (and deleted from the source node's `node_output/`). `validated/` is what `src/enderprocess/` reads. Paths come from `PT_EXP_DATA`/`PT_NODE_OUTPUT`/`PT_NODE_RECEIVED`/`PT_NODE_VALIDATED`. |
| `checkpoints/` | Pretrained weights (`sam_vit_h_4b8939.pth`, `mae_pretrain_vit_{base,large,huge}.pth`). Large, git-ignored. |
| `addons/` | Non-Python assets: `conf/addresses.json` (node config, **per-installation, git-ignored** — copy `addresses.sample.json`), `diagrams/` (drawio), `freecad/` (`.FCStd`, `.step`, `.gcode`), `enderlights/enderlights.ino` (Arduino firmware, **no longer used** — the LED ring is driven from the Pi GPIO via `enderlights_pi.py`), `tests/path2.gcode` (G-code sample; no automated test suite). |
| `demos/` | Low-level Jupyter demos (some inherited from the original Enderscope project). They illustrate low-level functionality and remain useful for understanding the code. |
| `notebooks/` | **Active dev/test area** for new features, incl. `ep_data_handler.ipynb` (the end-to-end segment→predict→embed prototype). For prototyping, not source of truth. |
| `logs/` | Generated logs (the `apps/` UI writes under `apps/logs/` at runtime; git-ignored). |
| `scripts/` | **Vestigial / currently empty.** The old `EnderLeafMl` training entry points (e.g. `train_oiv_model.py`) were reference/throwaway and are not present; treat `scripts/` as a place for throwaway entry points, not the supported API. |

> **Note:** the empty top-level `scripts/` is vestigial (launch helpers live in
> `apps/`); the old `data_in/` now lives as `datasets/`. `temp/` and `mlruns/`
> (MLflow tracking store + run scratch) are generated/git-ignored and created on
> first ML run; do not hand-edit `mlruns/`.

### Key `src/enderleaf/` modules

- `enderleaf_ctrl.py` — `EnderLeafController`: camera/lights/stage orchestration + the acquisition pipeline.
- `qr_reader.py` — QR decoding (disc/plate identification); tries OpenCV, falls back to QReader.
- `focus_metrics.py` — focus measure-of-merit functions (Brenner, GLVA, …) adapted from `hoogenboom-group/focus-metrics`.
- `socket_message.py` — `SocketMessage`/`SocketData` control-protocol types (imports `MsgType`/`LogLevel` from `src/common/enums`).
- `enderleaf_ui.py` — Panel-based UI (legacy/dev).
- `dummy_camera.py` — **off-Pi simulation**: stubs `Picamera2`/`JpegEncoder`/`FileOutput` so the controller runs without hardware.

### Key `src/enderprocess/` modules

- `utils_exp.py` — metadata handling: `fix_indexing` (swaps `row`/`col` — call
  first), `add_leaf_id`, `merge_data`, consistency checks, `ExperiemntData`/
  `ImageExpData`.
- `exp_image_tools.py` — plate/exp image tooling, `draw_circles` (module scope),
  SAM-based disc extraction; interim **Panel** reviewers `get_leaf_disc_reviewer` /
  `get_plate_reviewer` (behaviour reference for the Flet GUI).
- `data_handler_ui.py` — **Flet 1.1.4 GUI** shell (`ft.run(main=main)`,
  `main(page)`): an `ft.NavigationRail` of destinations (Import/Annotate/Train/
  Predict/Visualize/Send/Clean/Log/Settings, each with an `icon` + `selected_icon`)
  whose `on_change` swaps a stable `ft.Container`'s content in place via
  `page.update()` (no routing/slide). Views are stubs for now. See the
  `flet-expert` / `ui-domain-expert` briefs.
- `seg_models.py` / `seg_trainer.py` — segmentation model (`DiscSegmenterNet`,
  `DiscSegmentationDataset`, `SegmentationEvaluator`) + its ignite+MLflow trainer
  (`train_model`, `get_model`).
- `oiv_models.py` / `oiv_trainer.py` — resistance model (`OivModel`,
  `OivDataset`, `.predict`/`.predict_data`/`.embed`/`.embed_data`) + its
  ignite+MLflow trainer; `oiv_mono_reg_trainer.py` is a monotonic-regression
  variant.
- `mae_models.py` / `mae_trainer.py` — Masked Autoencoder (ViT) for image
  embeddings (weights in `checkpoints/`).
- `segment_leaf_disc.py` — SAM (`sam_vit_h`) predictor + `filter_contours`
  (keep the largest disc contour closest to image centre).
- `utils_ml.py` — `get_device` (`mps → cuda → cpu`), `get_augmentations`, `RMSE`,
  shared datasets.
- `utils_mlflow.py` — `get_runs` / `get_experiment` / `get_dataset` / `get_model`
  over the MLflow store (experiments named e.g. `LD_SEGMENT`, `OIV_REGRESSION`).
- `crop_raw.py` — raw-image cropping into `datasets/images/cropped`.
- `pos_embed.py` — positional-embedding helper for the ViT/MAE models.

### Key `src/common/` modules

- `consts.py` — path constants (`PT_ROOT`, `PT_ADDONS`/`PT_CONF`/`PT_ADDRESSES`,
  `PT_EXP_DATA`/`PT_NODE_OUTPUT`/`PT_NODE_RECEIVED`/`PT_NODE_VALIDATED`,
  `PT_DATASETS`/`PT_DS_*`/`PT_DS_CSVS`/`PT_DS_EXCELS`, `PT_CHECKPOINTS`,
  `PT_TMP`/`PT_TMP_CHK_IGNITE`), `IMAGENET_MEAN`/`IMAGENET_STD`, time formats
  (`TIME_FORMAT` = `%Y%m%d%H%M%S`, …), the focus-method constants, the **standard
  RGB color palette** (`C_RED`/`C_BLUE`/… as BGR tuples, e.g. `C_RED =
  (0,0,255)`; the `[::-1]` reverses RGB→BGR), colorblind-safe colors
  (`C_CBF_*`), `ODD_NUMBERS` (`[1,3,5,7,9]`), `NEEDED_COLUMNS`,
  `RENAMED_COLUMNS`, `METABOLITES_*`, and `MIN_HD_SPACE`.
- `enums.py` — the whole domain vocabulary for **both** sides:
  `CardinalPoint`, `FocusMode`, `CropMode`, `CameraState`, `ELStatus`,
  `ImageMergeMode`/`ImageMergeMethod`, `LightsCycle`, `MsgType`, `LogLevel`,
  `ControllerCommands`, `NodeViewOption`, `FileTransferStatus`, `ExpStatus`,
  `MonotonicDirection`, `MorphOp`, `LossFn`, `PredictionMode`, `PredictedVariable`
  (OIV/SPORULATION/NECROSE/… with `possible_values`, scaling and
  `transform`/`_compress`/`_expand`), `VarMode`, `AugKind`, `TrainMode`,
  `ModelBackbone`, `ExpDataPath`, plus `get_dst_mode(...)`.
- `image_proc.py` — the **core image-processing module** (was `image.py`), grouped
  under `# MARK:` sections. IO/convert (`load_image`, `load_row`, `encode_image`,
  `to_pil`/`to_cv`, `get_channels`/`get_channel`), color/merge
  (`merge_images`/`merge_images_channels`, `get_masked_color_data`,
  `get_masked_glcm_data`), edge/Hough (`canny`, `find_circles`, `filter_circles`,
  `get_circles`, `crop_best_circle`), crop/rotate helpers, feature extraction
  (`get_image_features`, `extract_image_features`), and the serializable `Morphologer` /
  `Thresholder` classes (each with `to_json`/`from_json` and a `# MARK:` anchor)
  plus `clean_mask`.
- `draw_primitives.py` — **drawing** helpers (was part of `draw.py`): color mapping
  (`scaled_rgb`, `build_color_steps`, `replace_color`), `to_mask`,
  `draw_circles`/`draw_marker`/`draw_seeds`/`draw_mask`, and the resize/concat tile
  helpers (`resize_with_padding`, `hconcat_resize_min`, `vconcat_resize_min`,
  `concat_tile_resize`).
- `plotting.py` — **matplotlib / plotly / seaborn figures** (was `draw.py`):
  `plot_image_to_ax`, `image_grid`, `plot_focus_plotly`/`plot_focus_plt`,
  `plot_images_with_histograms`, `show_torch_image`, `mae_demo_one_image`,
  `plot_rejected_hist`, and `draw_plate`.
- `utils_file.py` — `read_dataframe`/`write_dataframe` (CSV **separator is `;`**,
  not comma), `row_to_path`, `ensure_folder`, `get_available_hd`, SFTP/SFTP
  helpers.
- `utils_shape.py` — `Circle`/`Rectangle` dataclasses; `utils_time.py` —
  `format_time`/`format_datetime`; `utils_train.py` — `lcl_print`.

## Hardware / platform notes

- **On Raspberry Pi**: `picamera2` / `libcamera` are imported; the real camera and
  the `Enderlights` ring (`enderlights_pi.py`, NeoPixel LEDs driven from the Pi
  GPIO via `neopixel`/`board`) are used. EnderLeaf does **not** use an Arduino —
  the base project's `enderlights.py` + `enderlights.ino` Arduino path is
  **no longer used**. The LED-ring model/size is configured via `led_count` in
  `default_leds` and the `Enderlights` default in `enderscope/enderlights_pi.py`;
  a different ring requires changing those counts.
- **Main node**: the UI/main node can be a dedicated host computer **or one of the
  worker nodes**; a host computer is optional. When a worker node also acts as the
  main node it must have a large hard drive attached (at least 2 TB).
- **Off Pi (dev/desktop)**: those imports fail and the code transparently falls
  back to `dummy_camera` (`simulate_camera = True`); use this to run/develop
  without hardware.
- `enderleaf_ui.py` and others `try: from libcamera import controls except: pass`
  — do not assume `libcamera`/`picamera2` are importable on the dev host.
- Stage (printer) talks over **serial** at **115200** baud; default port via
  `enderscope.serial.default_printer_port()`.
- **ML target device is Apple Silicon (`mps`)**: `src/enderprocess/utils_ml.get_device()`
  falls back `mps → cuda → cpu`. Training code has explicit MPS memory fixes
  (`torch.mps.empty_cache()` / `torch.clear_autocast_cache()`, and DataLoaders use
  `pin_memory=(device != "mps")`); **preserve them** in new trainers.

## Environment

- **Python ≥ 3.15** (per `.python-version` and `requires-python` in
  `pyproject.toml`) — the **new** environment created for the merge.
- Managed with **uv** — a [`uv.lock`](uv.lock) is present. Run commands with
  `uv run ...` / `python ...` from the repository root so the locked environment is
  used.
- `segment-anything` is installed from git (see `[tool.uv.sources]` in
  `pyproject.toml`); do not replace it with a PyPI pin. `flet` (1.1.4),
  `flet-datatable2`, `flet-spinkit`, `panel`, `mlflow`, `pytorch-ignite`,
  `timm`, `segmentation-models-pytorch`, `coral-pytorch` are all declared
  dependencies — **do not re-add them** and do not hand-edit `uv.lock`.
## Installation

Clone first, then create the venv and install dependencies. There are two cases:

**On the Raspberry Pi** — the Pi provides `picamera2` / `libcamera` in the *system*
Python, so the venv must be built with `--system-site-packages` to reach them
(`python3 -m venv`, *not* uv — uv does not accept `--system-site-packages` that way):
```
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
pip install -r requirements.txt
```
Development is never done on the Pi, so there is no need to sync anything back
from pip into uv.

**On any other system (development)** — install
[uv](https://docs.astral.sh/uv/getting-started/installation/), then:
```
uv venv
uv sync
```
After installing any new package with uv, always regenerate `requirements.txt`
so it stays in sync:
```
uv export --no-hashes --format requirements-txt > requirements.txt
```

## Running

```
git clone -b enderleaf https://github.com/tr31zh/EnderLeaf.git
cd EnderLeaf
# run the node (default port 8765) — entry points live in apps/ and add the repo root to sys.path
python apps/enderleaf_node.py            # or: apps/launch_node.sh
```

**Autostart (nodes):** a node has no inputs to start itself, so on first
installation add the following line to cron (`crontab -e`) to launch the node
automatically on reboot:
```
@reboot /home/ender/apps/launch_node.sh
```

UI / main node (a host computer or one of the worker nodes):
```
flet run apps/enderleaf_main.py          # Flet desktop   — or: apps/launch_ui.sh
flet run --web apps/enderleaf_main.py    # Flet web       — or: apps/launch_web_ui.sh

# Panel UI — used only to test new features, never in production. It has no websocket
# capability, so it can only control the printer/camera/LED ring of the single EnderLeaf
# it is launched on (legacy Panel entry point — see src/enderleaf/enderleaf_ui.py).
```

Processing pipeline (ML) — run from the repo root:
```
uv run jupyter notebooks/ep_data_handler.ipynb        # end-to-end segment→predict→embed
uv run flet run src/enderprocess/data_handler_ui.py   # Flet GUI shell (stubbed views)
```

> **Import path note:** the `apps/*.py` entry points `sys.path.append(<repo root>)`
> + `os.chdir(<repo root>)` at import time, so the absolute `from src.* import ...`
> statements resolve regardless of cwd; notebooks do `%cd ..`. **After `uv sync`,
> the editable-install finder (`.venv/.../__editable__.enderleaf-0.1.0.pth`) may
> still map the package to the old `enderleaf/`/`EnderLeafMl` location** — re-run
> `uv sync`/reinstall after the `src/` move so the finder points at the new
> layout.

## Conventions for agents

- **Docstrings follow the Google convention**: every function and method docstring
  uses the Google style — a one-line imperative summary, then an optional extended
  description, followed by `Args:`, `Returns:`, and (where relevant)
  `Raises:`/`Attributes:`/`Yields:` sections (`name (type): description`, with
  optional params marked `optional`). Add an extended description paragraph only when
  the one-line summary is not enough to explain the behavior; otherwise omit it.
  Model the basic shape on `find_circles` in `src/common/image_proc.py` and the
  extended-description case on the `MemoryFilter` class in
  `apps/enderleaf_main.py`.
- **Shared code lives in `src/common/`.** When a helper is needed by both the
  acquisition and processing layers, put it (or a shared part of it) in
  `src/common/`; keep `src/common/` free of `enderscope`/`enderleaf`/`enderprocess`
  imports so it stays a foundation.
- **Edit the layers, not the base**: put new/changed behaviour in
  `src/enderleaf/` (acquisition), `src/enderprocess/` (processing), or
  `src/common/` (shared); keep `src/enderscope/` changes minimal and only when
  strictly necessary.
- **Prefer simulation for dev**: validate acquisition logic off-Pi using
  `dummy_camera`; never require real hardware to make a change testable.
- **Async everywhere in the controller**: controller methods are `async`; respect
  the existing callback/socket-send pattern (`socket_send_*`, `maybe_method`
  decorator for error propagation).
- **Don't treat the `notebooks/*.ipynb` Panel UI as authoritative** — it reflects
  the old Enderscope project and is for testing new features only (never
  production). `demos/` illustrates low-level functionality and is still useful;
  `notebooks/` is for prototyping new features.
- **Config, don't hardcode**: node addresses belong in `addons/conf/addresses.json`
  (git-ignored, per-installation — start from `addresses.sample.json`); paths come
  from `src/common/consts.py` (`PT_ADDONS`, `PT_CONF`, `PT_EXP_DATA`,
  `PT_NODE_OUTPUT`, `PT_NODE_RECEIVED`, `PT_NODE_VALIDATED`, `PT_DATASETS`,
  `PT_DS_*`, `PT_CHECKPOINTS`, …). All path constants are relative to `PT_ROOT`
  (`Path(__file__).parents[2]`, the repo root), so **updating `PT_ROOT` is
  mandatory if the package tree depth ever changes**.
- **No automated test suite** currently exists — when adding tests, extend
  `addons/tests/`.

### Domain-expert gotchas (from `src/enderprocess/`)

These came from the former `EnderLeafMl` `AGENTS.md`; read the
[Domain experts](#domain-experts) briefs before working in these areas.

- **CSV separator is `;`** everywhere via `read_dataframe`/`write_dataframe`.
- **`fix_indexing` swaps `row`/`col`** on raw EnderLeaf metadata; many pipelines
  call it first. Understand it before trusting `row`/`col` semantics.
- **Plate/row edge cells** `(A|B|C, col 1)` are dropped as invalid in the
  data-handling prototype.
- **`leaf_id`** is built as
  `exp + "I" + inoc + "P" + plate + "R" + row + "C" + col` (lower-cased). Reuse
  the helper in `src/enderprocess/utils_exp.add_leaf_id`.
- **Segmentation first, then OIV.** OIV models read *segmented* images through a
  mask-augmented transform; do not feed raw/cropped images to them.
- **Resilience of training runs:** trainers wrap the run in try/except, log
  `failure_class`/`failure_message` to MLflow and end the run `FAILED`, and clean
  MPS memory in `finally`. Keep that contract when editing `*_trainer.py`.
- **MLflow model loading:** prefer `get_model(run_id)` (MLflow
  `runs:/{run_id}/model`) rather than reading checkpoint files directly; the MLflow
  store is `mlruns/` (+ `mlflow.db`), both git-ignored — do not hand-edit.
- **Pretrained weights** (`checkpoints/sam_vit_h_4b8939.pth`,
  `mae_pretrain_vit_{base,large,huge}.pth`) are git-ignored; best ignite
  checkpoint lives at `temp/checkpoints/ignite/best_ignite_chkpt.pt`
  (`PT_TMP_CHK_IGNITE`, `TMP_IGNITE_CHKPT_NAME`) and is regenerated each run.
- **Both `flet` and `panel` are dependencies now**; `src/enderprocess/data_handler_ui.py`
  is the Flet shell and `src/enderprocess/exp_image_tools.py` holds the interim
  Panel reviewers it mirrors.

## Domain experts

Reusable domain-expert briefs live in [`.github/agents/`](.github/agents/).
Read the relevant one before working in that area:

- [segmentation-expert.md](.github/agents/segmentation-expert.md) — leaf-disc
  extraction (SAM, Hough circles, morphology, segmentation models).
- [resistance-modeling-expert.md](.github/agents/resistance-modeling-expert.md) —
  OIV/resistance model training, prediction modes, variable transforms.
- [data-pipeline-expert.md](.github/agents/data-pipeline-expert.md) — EnderLeaf
  ingestion, metadata, consistency checks, the end-to-end `data_handler` flow.
- [ml-infra-expert.md](.github/agents/ml-infra-expert.md) — ignite/MLflow runs,
  device handling, checkpoints, the OIV training entry points.
- [flet-expert.md](.github/agents/flet-expert.md) — the Flet GUI framework
  (widgets, state, async, deployment; `src/enderprocess/data_handler_ui.py`,
  Flet 1.1.4) and the interim Panel reviewers.
- [ui-domain-expert.md](.github/agents/ui-domain-expert.md) — the domain UI/UX
  screens (disc/plate review, pipeline, model picker, results) wrapping the
  pipeline.
- [network-expert.md](.github/agents/network-expert.md) — the distributed
  control network: the `websockets.py` client/server between the main node
  (Flet UI) and the Raspberry-Pi nodes, the JSON `SocketMessage`/
  `SocketData` command/result protocol, node addressing/discovery, and the
  SSH/SFTP file transfer.
- [mdns-zeroconf-expert.md](.github/agents/mdns-zeroconf-expert.md) — design
  reference for the **future** automatic node discovery via mDNS/zeroconf:
  service/TXT record design, node-side advertising, main-node browsing,
  main-node selection, and how the discovered records feed the existing
  `ws://<ip>:8765` pipeline (supersedes the static `addresses.json`).

## Recent changes & WIP state

The two projects were **merged into this single repo** (see git history, the
commits that moved `EnderLeafMl`'s `src/` → `src/enderprocess/`, `data_in/` →
`datasets/`, and merged the shared units into `src/common/`). **As of that merge
the tree is explicitly WIP and may not import/run cleanly** — treat these as
known-broken until the environment/import work is finished:

- **The `image`/`draw` split is done (commit `9329d31`):** the old
  `src/common/image.py` is now **`image_proc.py`** (core IO/merge/morphology/
  Hough/crop/embed + the serializable `Morphologer`/`Thresholder` classes), the
  old `src/common/draw.py` is split into **`draw_primitives.py`** (color helpers,
  `draw_mask`, circle/seed drawing, tiling) and **`plotting.py`** (matplotlib/
  plotly/seaborn figures). Every consumer's import was updated to the new
  modules; the three modules import and parse cleanly and are organized with
  `# MARK:` section anchors. All function/method docstrings now follow the
  [Google-convention rule](#conventions-for-agents) (summary + extended description
  + `Args:`/`Returns:`, with optional params marked `optional`).
- **`scripts/` is empty.** The old `EnderLeafMl` reference entry points
  (`train_oiv_model.py`, …) were not carried over; notebooks are the current
  reference for training/processing runs.
- **`notebooks/ep_data_handler.ipynb` still points at a sibling repo** — it
  references `PT_ENDERLEAF`, `PT_EL_IMAGES`, `PT_EL_VAL` (undefined; derived from a
  `../EnderLeaf` sibling) rather than this repo's own `data/validated/`. Now that
  acquisition and processing coexist, re-point them at `PT_NODE_VALIDATED` /
  `data/validated/` (the notebook's `src.*` imports are otherwise already updated
  to the split modules, e.g. `from src.common.image_proc import …`).
- **`PT_EXP_DATA` / `exp_data/`** is referenced by the notebook
  (`PT_EXP_DATA = PT_ROOT.joinpath("exp_data")`) but is **not** yet defined in
  `consts.py` — in-progress pipeline state.
- **The `.github/agents/` briefs still use pre-merge paths** (`src/*.py`,
  `data_in/`, `scripts/`, `src/data_handler_ui.py`) — map them to
  `src/enderprocess/*.py`, `datasets/`, `src/enderprocess/data_handler_ui.py`
  when acting on them.

**Resolved since the merge** (previously listed as broken):
- The `PT_DS_*` image-folder constants (`PT_DS_CROPPED`, `PT_DS_SAM_MASKS`,
  `PT_DS_MASKS`, `PT_DS_SEGMENTED`, `PT_DS_NATURALIST`, `PT_DS_CSVS`,
  `PT_DS_EXCELS`) are now defined in `src/common/consts.py`; the processing layer
  imports them cleanly.
- `src/common/` now has an `__init__.py`, matching the other `src/*` packages.
