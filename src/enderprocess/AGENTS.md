# AGENTS.md

Guidance for AI coding agents (and humans) working in the **EnderLeafMl** repository.

## Project purpose

Predict **disease resistance** of grapevine leaf discs infected with *downy mildew*.
Given a photograph of an infected leaf disc, the system must:

1. **Segment** the leaf disc out of the background (segmentation models + SAM).
2. **Predict** the resistance scores of that disc — primarily **OIV** (a 1–9
   resistance index) plus related disease-severity variables — using
   regression / classification / ordinal models ("OIV models").

Down the line the repository is intended to become an **end-to-end pipeline**:
grab images + metadata from a separate repository called **EnderLeaf**, segment
the discs, predict resistance scores, and attach (embed) image features and model
outputs to the metadata. The prototype of this behaviour lives in
[`notebooks/data_handler.ipynb`](notebooks/data_handler.ipynb). A **Flet**-based
GUI (`src/data_handler_ui.py`, Flet 1.1.4 — now a dependency) is being built on
top of this pipeline as a `ft.NavigationRail` + in-place content-swap shell: a
`ft.NavigationRail` of icon destinations (each with a `selected_icon` that
changes on selection) drives a stable `ft.Container` whose content is swapped
via `page.update()` (no page routing, so no slide; per-view stubs). The
**Panel** reviewers in `src/exp_image_tools.py` remain the behaviour reference.

## Environment

- **Python ≥ 3.14** (see [`.python-version`](.python-version)).
- Managed with **uv** — a [`uv.lock`](uv.lock) is present. Run commands with
  `uv run ...` from the repository root so the locked environment is used.
- Target device is **Apple Silicon (`mps`)**; `src/ml_utils.get_device()` falls
  back `mps → cuda → cpu`. Training code has explicit MPS memory fixes
  (`torch.mps.empty_cache()` / `torch.clear_autocast_cache()`); preserve them.
- `segment-anything` is installed from git (see `[tool.uv.sources]` in
  `pyproject.toml`); do not replace it with a PyPI pin.

### Running code

- All modules import via `from src.<module> import ...`, so the **repository
  root must be on `sys.path`**. `scripts/*.py` do `os.chdir(repo_root)` and
  append the parent to `sys.path`; notebooks do `%cd ..`. Run from the repo root:
  ```bash
  uv run python scripts/train_oiv_model.py
  uv run jupyter notebooks/data_handler.ipynb
  ```
- There is **no test suite** and no lint/format config wired up yet. `black` is a
  dependency — keep formatting consistent with it, but do not assume CI exists.

## Repository layout

| Path | Purpose | Notes |
| --- | --- | --- |
| `src/` | **Main logic.** | The package everything imports from. |
| `checkpoints/` | Pretrained weights. | `sam_vit_h_4b8939.pth`, `mae_pretrain_vit_{base,large,huge}.pth`. Large, git-ignored. |
| `data_in/` | **Training data.** | `csv/` (datasets, per-exp subfolders), `excels/`, `images/` (`cropped/`, `masks/`, `sam_masks/`, `segmented/`, `inaturalist/`). |
| `data_out/` | **Ignore.** | Not part of the active pipeline. |
| `mlruns/` | **MLflow tracking store.** | Do not hand-edit; it is a database + artifacts tree. |
| `notebooks/` | **Jupyter prototyping.** | `data_handler.ipynb` is the end-to-end prototype; per-experiment prep/analysis notebooks. |
| `scripts/` | **Ignore.** | Throwaway entry points (e.g. `train_oiv_model.py`); not the supported API. |
| `temp/` | **Training-run scratch.** | Best ignite checkpoint (`temp/checkpoints/ignite/best_ignite_chkpt.pt`), temporary CSVs/aug JSON. Regenerable. |

`.gitignore` excludes `*.png`, `*.pth`, `*.zip`, `mlruns/`, `temp/`, `exp_data/`,
`inaturalist/**`, `mlflow.db` — the heavy/generated data is **not** in git.

## Key `src/` modules

- **`consts.py`** — Path constants (`PT_ROOT`, `PT_DATAIN`, `PT_CHECKPOINTS`,
  `PT_TMP_CHK_IGNITE`, …), `IMAGENET_MEAN`/`IMAGENET_STD`, `TIME_FORMAT`
  (`%Y%m%d%H%M%S`), a **standard RGB color palette** (`C_RED`/`C_BLUE`/… as
  BGR tuples, e.g. `C_RED = (0,0,255)`), plus colorblind-safe colors
  (`C_CBF_*`), `ODD_NUMBERS` (`[1,3,5,7,9]`), `NEEDED_COLUMNS`,
  `RENAMED_COLUMNS`, `METABOLITES_*`.
- **`enums.py`** — The domain vocabulary. `PredictionMode`
  (CLASSIFICATION / REGRESSION / FULL_RANGE_REGRESSION / ORDINAL_REGRESSION),
  `PredictedVariable` (OIV, SPORULATION, DENSITE_SPORULATION, NECROSE,
  TAILLE_NECROSE, SURFACE_NECROSE, DPI — with `possible_values`, scaling and
  `transform`/`_compress`/`_expand` logic), `VarMode`, `TrainMode`,
  `ModelBackbone` (timm backbones + their `image_size`), `AugKind`, `LossFn`,
  `ImageMergeMethod`, `ExpDataPath` (per-experiment folder layout:
  `IMAGES`/`METADATA`/`IMAGE_DATA`/`PREDICTED_DATA` via
  `folder_path(root_path, exp_name)`), plus `get_dst_mode(...)`.
- **`file_utils.py`** — `read_dataframe`/`write_dataframe` (CSV **separator is
  `;`**, not comma), `row_to_path`, `ensure_folder`.
- **`image.py`** — Image IO/masks (`load_image`, `load_row`, `to_mask`,
  `draw_mask`), Hough circle detection (`get_circles`), channel merging
  (`merge_images_channels`), morphology (`Morphologer`), `embed_image_data`.
- **`exp_data_tools.py`** — Metadata handling: `fix_indexing`, consistency checks,
  `merge_data`, `ExperiemntData`/`ImageExpData`.
- **`exp_image_tools.py`** — Plate/exp image tooling, `draw_circles` (module
  scope), SAM-based disc extraction helpers; interim **Panel** reviewers
  `get_leaf_disc_reviewer` / `get_plate_reviewer`.
- **`data_handler_ui.py`** — **Flet 1.1.4 GUI** entry (`ft.run(main=main)`,
  `main(page)`). `ft.NavigationRail` shell: all 8 destinations
  (Import/Annotate/Train/Predict/Visualize/Send/Clean/Settings) carry an
  `icon` + `selected_icon`; `on_change` swaps a stable `ft.Container`'s
  content via `page.update()` (in-place, no `page.navigate`/`page.views`). Run
  with `uv run flet run src/data_handler_ui.py`.
  See the `flet-expert` / `ui-domain-expert` briefs.
- **`seg_models.py` / `seg_trainer.py`** — **Segmentation** model
  (`DiscSegmenterNet`, `DiscSegmentationDataset`, `SegmentationEvaluator`) and its
  ignite+MLflow trainer (`train_model`, `get_model`).
- **`oiv_models.py` / `oiv_trainer.py`** — **Resistance** model (`OivModel`,
  `OivDataset`, `.predict`/`.predict_data`/`.embed`/`.embed_data`) and its
  ignite+MLflow trainer. `oiv_mono_reg_trainer.py` is a monotonic-regression
  variant.
- **`mae_models.py` / `mae_trainer.py`** — Masked Autoencoder (ViT) used to
  pretrain/learn image embeddings.
- **`segment_leaf_disc.py`** — SAM (`sam_vit_h`) predictor + `filter_contours`
  (keep the largest disc contour closest to image centre).
- **`ml_utils.py`** — `get_device`, `get_augmentations`, `RMSE`, shared datasets.
- **`mlflow_utils.py`** — `get_runs` / `get_experiment` / `get_dataset` over the
  MLflow store (experiments named e.g. `LD_SEGMENT`, `OIV_REGRESSION`).
- **`pos_embed.py` / `draw.py` / `tools.py` / `crop_raw.py`** — Positional
  embedding, plotting helpers, `Circle`/`Rectangle`/`lcl_print`, raw-image cropping.

## Conventions & gotchas (important)

- **CSV separator is `;`** everywhere via `read_dataframe`/`write_dataframe`.
- **`fix_indexing` swaps row/col** (`row`↔`col`) on raw EnderLeaf metadata; many
  pipelines call it first. Understand it before trusting `row`/`col` semantics.
- **Plate/row edge cells** `(A|B|C, col 1)` are dropped as invalid in the
  data-handling prototype.
- **`leaf_id`** is built as `exp + "I" + inoc + "P" + plate + "R" + row + "C" +
  col` (lower-cased). Reuse the helper in `exp_data_tools.add_leaf_id`.
- **Segmentation first, then OIV.** OIV models read *segmented* images from
  `data_in/images/segmented` (`PT_DI_SEGMENTED`) via a mask-augmented transform;
  do not feed raw/cropped images to them.
- **Resilience of training runs:** trainers wrap the run in try/except, log
  `failure_class`/`failure_message` to MLflow and end the run `FAILED`. Keep that
  contract when editing `*_trainer.py`.
- **`PT_EXP_DATA` / `exp_data/`** are referenced by `data_handler.ipynb` but are
  **not** yet defined in `consts.py`; treat them as in-progress pipeline state.
- Prefer loading trained models via `get_model(run_id)` (MLflow `runs:/{run_id}/model`)
  rather than reading checkpoint files directly.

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
  (widgets, state, async, deployment; `src/data_handler_ui.py`, Flet 1.1.4) and
  the interim Panel reviewers.
- [ui-domain-expert.md](.github/agents/ui-domain-expert.md) — the domain UI/UX
  screens (disc/plate review, pipeline, model picker, results) wrapping the pipeline.
