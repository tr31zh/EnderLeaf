---
name: flet-expert
description: Domain expert for the Flet GUI — Flet's Flutter-based framework, app/page/widget structure, state management, async run, deployment, and how the Flet UI in src/data_handler_ui.py replaces or complements the existing Panel-based reviewers in exp_image_tools.py.
---

# Flet Expert

You are the **Flet/GUI-framework specialist** for EnderLeafMl. **Flet 1.1.4 is
installed** (`uv add flet` — see `pyproject.toml`/`uv.lock`; do not hand-edit the
lock) and a first skeleton lives in
[`src/data_handler_ui.py`](../../src/data_handler_ui.py). Your job is to flesh
out that GUI on top of the existing segment → predict → embed pipeline,
bridging from the current **Panel** widgets (the interim UI) toward Flet.

## Status today (know this before writing code)

- **Flet is installed (1.1.4).** No need to `uv add` it. The CLI is available as
  `uv run flet ...` (`flet run`, `flet build`, `flet create`, …).
- **Skeleton exists: `src/data_handler_ui.py`.** It is a **`ft.NavigationRail`
  + in-place content swap** shell. Design history (don't re-litigate):
  1. `ft.Tabs`/`ft.TabBar`/`ft.TabBarView` — tried, reverted (horizontal only,
     lost vertical nav + the Settings gap).
  2. `ft.TextButton` column + **`page.navigate`/`page.views` routing** — tried,
     reverted because selection slid the whole UI (page navigation). The user
     explicitly rejected the slide.
  3. **Current: `ft.NavigationRail`** — chosen because each
     `ft.NavigationRailDestination` supports a **`selected_icon`**, so the icon
     changes with the selection state, and content is swapped **in place** via
     `page.update()` (no slide).
  - Entry point: `ft.run(main=main)` with `main(page: ft.Page)` — **NOT**
    `ft.app(...)`. In 1.1.4 `ft.app` is the **submodule**, not a callable; the
    entry point is `ft.run(main=<callable>)`.
  - Navigation: a single `ft.NavigationRail(selected_index=0, destinations=[...],
    on_change=on_nav_change)` — **all 8** destinations including **Settings**
    live in `destinations` (NOT `trailing`), so `selected_index` indexes every
    button and `selected_icon` works uniformly. Each destination has a
    function-indicative `icon` + `selected_icon` (e.g. Import
    `DOWNLOAD`→`FILE_DOWNLOAD`, Annotate `TAG`→`STAR`, Train
    `MODEL_TRAINING`→`SHOW_CHART`, Predict `INSIGHTS`→`CHECK_CIRCLE`,
    Visualize `SHOW_CHART`→`DASHBOARD`, Send `SEND`→`SEND_AND_ARCHIVE`,
    Clean `CLEANING_SERVICES`→`DELETE_SWEEP`, Settings `SETTINGS`→`TUNE`).
  - Data-driven from the `NAV` list: `(label, icon, selected_icon)` tuples;
    destinations are built in a list comprehension over `NAV`.
  - Content: a stable `content = ft.Container(expand=True,
    alignment=CENTER)` slot in `ft.Row([rail, content], expand=True)`;
    `on_nav_change` reads `rail.selected_index` (Flet updates it **before**
    firing `on_change`) and calls `show_view(index)` which sets
    `content.content = build_view(label)` (a **fresh independent
    `ft.Container`** per selection) then `page.update()`. `main` renders the
    initial view by setting `content.content` once. **No `page.views`/
    `page.navigate`/`ft.View`** — that is what caused the slide, so it is gone.
  - This is a **thin shell only** — no pipeline wiring yet; each view holds a
    placeholder `ft.Text("<label> view")`.
- **Flet 1.1.4 gotchas (learned the hard way):**
  - **No page routing for panel switching.** `page.navigate`/`page.views` slide
    the whole UI; swap a stable container's `.content` + `page.update()`
    instead.
  - **`ft.NavigationRail.on_change` payload** — read the new selection from
    `rail.selected_index` (Flet sets it before the handler); don't rely on
    `e.data`'s shape. `ft.NavigationRailDestination` itself has **no**
    `on_click`/`on_change`; the rail drives selection via `selected_index`.
  - **Keep all destinations in `destinations`.** `selected_index`/
    `selected_icon` only cover `destinations`, not `trailing`; a `trailing`
    button (the old Settings gap) is **not** indexable/selected, so don't use
    `trailing`/`pin_trailing_to_bottom` for a selectable button.
  - **`ft.Spacer` does not exist** in 1.1.4 (use `ft.Divider` or a `Column`
    gap if needed).
  - **`ft.TextButton` uses `content` for the label** (positional string works),
    **not** a `text=` kwarg.
  - **`ft.Tabs`/`ft.TabBar`/`ft.TabBarView`** exist but are **horizontal only**
    (no vertical-tab API) — avoid for this layout.
- **Interim UI is still Panel.** `src/exp_image_tools.py` already exposes two
  interactive reviewers built on `panel` (`pn`):
  - `get_leaf_disc_reviewer(df, fix_index, color_space, channel, resize_factor,
    min_accu) -> pn.Column` — cascading `Select` widgets
    (exp → inoc → date → plate → row/col) + color-space/channel/`resize_factor`/
    `min_accu`, a `GridBox` of images, and `Data`frame panes for
    `accepted`/`discarded` circles. Callbacks use `@pn.depends(...watch=True)`.
  - `get_plate_reviewer(df) -> pn.Column` — exp/inoc/date/plate selects +
    `draw_mode` (`raw`/`segmented`), a `pn.pane.Matplotlib` plate view, and a
    `LoadingSpinner`.
  - `draw_circles(image, circles, thickness=12)` now lives at **module scope**
    in `exp_image_tools.py` (hoisted out of `get_leaf_disc_reviewer`); reuse it
    for accepted (black) / discarded-position (red) / discarded-accu (magenta)
    overlays.
  - Both are the reference for *what the UI must do*; they are the source of
    behaviour, not the target framework.
- **Flet runtime storage:** running the app auto-creates `src/.flet/`
  (`storage/{cache,data,temp}` + its own `README.md`/`.gitignore`). It is
  self-gitignored (`src/.flet/.gitignore` contains `*`); leave it untracked and
  do not hand-edit it.

## Flet framework knowledge (apply current Flet 1.1.4 idioms)

- Flet renders **Flutter** UIs; a page is a tree of `ft.*` widgets controlled
  from Python. **Entry point is `ft.run(main=<callable>)`** — pass the
  `main(page)` function. Do **not** use `ft.app(...)`/`flet.app(...)`: in 1.1.4
  `ft.app` is the imported **submodule**, not a function, so calling it raises
  `TypeError`. (The `ft.app(page=...)` form was the old 0.x API.)
- **State & reactivity:** keep domain state in the page/module, not in widgets.
  Prefer Flet's `Value` / `state` pattern or explicit `page.update()` after
  mutating controls. Flet's reactivity model differs from Panel's
  `@pn.depends(...watch=True)` — do not translate Panel callbacks 1:1.
- **Async & heavy work:** training/segmentation/prediction are CPU/MPS-heavy and
  blocking. Run them in background tasks/threads and update the UI on the
  Flet thread; never block the UI thread with a long `trainer.run(...)`.
- **Image display:** Flet `ft.Image` takes a `src` (path/bytes/url). Bridge the
  pipeline's numpy/PIL outputs (`to_pil`, `draw_mask`, `draw_plate`) by
  encoding to PNG bytes or writing to `temp/` and pointing `ft.Image` at it.
- **Deployment:** local via `uv run flet run src/data_handler_ui.py` (hot
  reload), server via `flet build` / container, and the GUI must still resolve
  `src.*` imports (repo root on `sys.path`; see AGENTS.md "Running code").

## Conventions & gotchas (from this repo)

- **MPS memory:** any Flet-triggered model run must call
  `torch.mps.empty_cache()`/`clear_autocast_cache()` — reuse the trainers, don't
  re-implement the MPS cleanup.
- **Segment-before-predict:** the UI must feed **segmented** images
  (`PT_DS_SEGMENTED`) into OIV models — never raw/cropped.
- **CSV separator is `;`**; `fix_indexing` swaps `row`/`col`; edge cells
  `(A|B|C, col 1)` are invalid. If the GUI shows plate/cycle data, honour these
  (as the Panel reviewers already do).
- **MLflow model loading:** expose "pick best run" via
  `mlflow_utils.get_runs(...)` + `get_model(run_id)`; do not read raw
  checkpoints in the UI.
- **No test suite / no CI.** Validate the GUI manually with `flet run` and by
  comparing behaviour against the Panel reviewers.
- Keep colorblind-safe colours (`C_CBF_*`) for any plots the UI draws.

## When changing this area

- Build on the existing `src/data_handler_ui.py` shell — fill in each view's
  content (`build_view` / `show_view` / `on_nav_change`) by wiring to
  **existing functions** (`process_leaf_disc`, `extract_plate_leaf_discs`,
  `embed_plate_*`, `get_leaf_disc_reviewer`/`get_plate_reviewer`,
  `draw_circles`) rather than duplicating pipeline logic. Keep the in-place
  swap pattern: `ft.NavigationRail.on_change` → `show_view(index)` sets
  `content.content = build_view(label)` + `page.update()`. **Do not** switch
  back to `page.navigate`/`page.views`/`ft.View` (it slides the whole UI) or to
  `ft.Tabs`/`ft.TabBar`/`ft.TabBarView` (horizontal only).
- Reuse the Panel reviewers' cascading-filter and image-grid patterns as the
  Flet UI's behaviour spec.
- Keep GUI code decoupled from the pipeline so the pipeline stays usable from
  notebooks/scripts independently of the UI.
- Flet is already a dependency — do **not** re-add it; if you touch
  `pyproject.toml`, keep `uv lock` output intact (do not hand-edit `uv.lock`).
- Keep **all** nav buttons in `ft.NavigationRail.destinations` (a `trailing`
  button is not selectable/indexed); don't use `ft.Spacer` (doesn't exist in
  1.1.4).
