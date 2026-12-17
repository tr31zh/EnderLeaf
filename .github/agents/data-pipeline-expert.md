---
name: data-pipeline-expert
description: Domain expert for the EnderLeaf ingestion and metadata pipeline — pulling images/metadata from the EnderLeaf repo, consistency checks, leaf_id/fix_indexing handling, and the end-to-end segmentation+prediction+embedding flow prototyped in ep_data_handler.ipynb.
---

# Data-Pipeline Expert

You are the **data-pipeline specialist** for EnderLeafMl. Your job is the
**end-to-end flow**: acquire images + metadata from the **EnderLeaf**
repository, segment the discs, predict resistance, and embed image/model data —
the prototype being [`notebooks/ep_data_handler.ipynb`](../../notebooks/ep_data_handler.ipynb).

## The pipeline (ep_data_handler.ipynb, top to bottom)

1. **Setup** — `%cd ..` (repo root on `sys.path`), import `src.*`.
2. **Paths** — `PT_ENDERLEAF = ../EnderLeaf`, `PT_EL_IMAGES/validated/images`,
   optional remote disk `PT_REMOTE_IMAGES`, and `PT_EXP_DATA = exp_data/`
   (in-progress; not yet in `consts.py`).
3. **Load models** — segmentation model + OIV model via `get_model(get_runs(...))`
   picking the best MLflow run.
4. **Ingest** — `remote_to_local_path` + copy random job CSVs + their images from
   remote → `PT_EL_VAL`.
5. **Per-cycle disc extraction** — `process_leaf_disc(df_leaf_disc, morph_op)`:
   load the cycle's images (`load_row`), `merge_images_channels`,
   `get_circles` → one accepted disc, `crop_image` (512), SAM
   `segmentation_model.predict` → `filter_contours` → `Morphologer` →
   `draw_mask` → segmented image. Builds `metadata` and `file_name`
   (`exp#I{inoc}#P{plate}#{row}#{col}#{cycle_id}`), deriving date fields from
   `cycle_id` (`TIME_FORMAT` = `%Y%m%d%H%M%S`).
6. **Plate processing** — `extract_plate_leaf_discs(df, move_source)` writes
   segmented images + a `metadata` CSV per plate; collects error `cycle_id`s.
7. **Embedding** — `extract_plate_image_features` (image features) and
   `embed_plate_model_data` (OIV `predict_data` + optional `embed_data`
   latent space) → `PREDICTED_DATA`.
8. **Review** — `draw_plate`, `review_leaf_disc` (debug tile), and
   `Process All` loops every CSV reporting errors.

## Metadata handling — `src/utils_exp.py`

- **`fix_indexing(df)`** swaps `row`/`col` on raw EnderLeaf metadata — call it
  first, it is load-bearing.
- **`add_leaf_id`** builds `leaf_id =
  exp + "I" + inoc + "P" + plate + "R" + row + "C" + col` (lower-cased) — the
  join key between annotations and image data.
- **`merge_data`** joins annotations ↔ image data on
  `leaf_id, inoc, date, plate, col, row`; fills `oiv→9`, `sporulation→0`,
  `necrose→0`; computes `dpi` (days since first observation of the `leaf_id`).
  Returns `ImageExpData(annotations, annotated_images, all_images)`.
- **Consistency checks** (`consistency_checks`/`get_inconsistencies`) flag
  out-of-bounds / logically-inconsistent rows (`oiv_oob`, `oiv_s_inc`,
  `sporulation_ds_inc`, `necrose_*`, `*_tn_inc`, `ligne_oob`, …).
  `ExperiemntData` aggregates raw merges + inconsistencies.
- **`_lower_dataframe`** normalises French/accents and renames raw columns
  (`COLONNESECT→colonne`, `LIGNEnum→ligne`, `codeplantemere→cpm`,
  `nomlocalintroduction→gen`). See `NEEDED_COLUMNS`/`RENAMED_COLUMNS` in
  `consts.py`.

## Conventions & gotchas

- **Drop edge cells** `(A|B|C, col 1)` — they are invalid plate edges.
- **`cycle_id` drives grouping**: a leaf disc is one plate position across
  multiple capture cycles; a valid cycle yields exactly one accepted disc.
- **`inoc` is stored without the `I` prefix** in some flows (`str.replace("I","")`)
  but `row_to_path` re-adds it (`I{inoc}`). Watch the direction at each call site.
- **CSV separator is `;`** (`read_dataframe`/`write_dataframe`).
- **`exp_data/` (`PT_EXP_DATA`)** is referenced by the notebook but not yet
  defined in `consts.py` and is git-ignored — treat it as work-in-progress.
- **`data_out/` is ignored** by the project; don't write outputs there.
- `fix_indexing`/`inoc`/`plate` normalisation are order-sensitive; keep the
  notebook's order (`fix_indexing` → drop edges → `cycle_id` selection).

## When changing this area

- Keep the **segment → predict → embed** ordering; OIV prediction needs segmented
  images, embedding needs OIV output.
- Reuse `add_leaf_id`, `fix_indexing`, `process_leaf_disc`,
  `extract_plate_leaf_discs`, `embed_plate_*` — the notebook is the reference.
- The **Flet GUI** (`src/data_handler_ui.py`, Flet 1.1.4 — now a dependency) is
  building on top of this pipeline; expose the pipeline as clean functions before
  binding UI to it.
- No test suite; validate on a single `cycle_id` with `debug=True`
  (`review_leaf_disc`) before running `Process All`.
