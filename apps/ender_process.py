import os
from pathlib import Path
import sys
import asyncio
from datetime import datetime as dt
import random

import cv2
import pandas as pd

import flet as ft
import flet_spinkit as spins

ROOT_FOLDER = Path(__file__).parent.parent
sys.path.append(str(ROOT_FOLDER))
os.chdir(str(ROOT_FOLDER))


from src.common.consts import (
    DEFAULT_DATETIME_FORMAT,
    PT_NODE_PROCESSED,
    PT_NODE_VALIDATED,
    PT_APPS,
)
from src.common.enums import (
    LogLevel,
    PredictionMode,
    PredictedVariable,
    TrainMode,
    ExpDataPath,
)
import src.enderprocess.utils_rclone as rclone
from src.common.utils_log import (
    level_to_color,
    to_logging,
    log_level_to_emoji,
    get_log_component,
    init_log,
)

logger = init_log(app_name="enderprocess", log_dir=PT_APPS.joinpath("log"))

from src.common.utils_file import read_dataframe
from src.common.image_proc import load_row, encode_image
from src.common.draw_primitives import generate_frame
from src.enderprocess.utils_process import (
    load_plate_df,
    extract_plate_leaf_discs,
    extract_plate_image_features,
    predict_scores,
    embed_plate_model_data,
    review_leaf_disc,
)

# Anything linked to MlFlow must be imported last
from src.enderprocess.utils_mlflow import get_runs
from src.enderprocess.seg_trainer import get_model as get_segmentation_model
from src.enderprocess.oiv_trainer import get_model as get_oiv_model

RCLONE_DST = "tages:enderleaf"


_segmentation_model = None
_oiv_model = None


def segmentation_model():
    """Lazily load and cache the best leaf-disc segmentation model.

    The model is loaded once, on first call, from the best MLflow run of the
    "LD_SEGMENT" experiment (highest final IoU) and cached for subsequent calls.

    Returns:
        DiscSegmenterNet: The cached segmentation model.
    """
    global _segmentation_model
    if _segmentation_model is None:
        _segmentation_model = get_segmentation_model(
            get_runs(
                experiment_names=["LD_SEGMENT"],
                order_by="metrics.final_mean_IoU",
                status=None,
                ascending=False,
            )
            .iloc[0]
            .run_id
        )
    return _segmentation_model


def oiv_model():
    """Lazily load and cache the best OIV regression model.

    The model is loaded once, on first call, from the best MLflow run of the
    standard OIV regression training (lowest final OIV loss) and cached for
    subsequent calls.

    Returns:
        OivModel: The cached OIV resistance model.
    """
    global _oiv_model
    if _oiv_model is None:
        _oiv_model = get_oiv_model(
            get_runs(
                experiment_names=[PredictionMode.REGRESSION],
                target_vars=[PredictedVariable.OIV],
                order_by="metrics.final_oiv_loss",
                exp_suuffix=TrainMode.STANDARD.target_exp,
            )
            .iloc[0]
            .run_id
        )
    return _oiv_model


def dummy_leaf_disc(text: str):
    """Generate a placeholder leaf-disc image with a text label.

    Used to render demo/empty grid cells and viewers where no real disc image is
    available.

    Args:
        text (str): The text to draw onto the placeholder frame.

    Returns:
        str: The base64-encoded PNG of the placeholder image.
    """
    return generate_frame(
        width=200,
        height=200,
        text=text,
        font_color="auto",
        font_scale=3.5,
        font_thickness=3,
    )


# MARK: Header
class ViewHeader:
    """The page header: a title flanked by two "working in progress" spinners.

    Args:
        No arguments. A module-level singleton is created as ``header``.
    """

    def __init__(self):
        """Build the header row with its title text and working spinners."""
        self._header_text = ft.Text("TITLE", size=36, color=ft.Colors.ON_PRIMARY)
        self.working_spin_1 = spins.Ring(
            color=ft.Colors.ON_PRIMARY,
            expand=True,
            visible=False,
            height=40,
            line_width=6,
        )
        self.working_spin_2 = spins.Ring(
            color=ft.Colors.ON_PRIMARY,
            expand=True,
            visible=False,
            height=40,
            line_width=6,
        )
        self._header = ft.Container(
            content=ft.Row(
                controls=[
                    ft.Container(
                        content=self.working_spin_1, alignment=ft.Alignment.CENTER
                    ),
                    ft.Container(
                        content=self._header_text, alignment=ft.Alignment.CENTER
                    ),
                    ft.Container(
                        content=self.working_spin_2, alignment=ft.Alignment.CENTER
                    ),
                ],
                expand=True,
                alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
            ),
            bgcolor=ft.Colors.PRIMARY,
        )

    @property
    def container(self):
        """The header container control."""
        return self._header

    @property
    def title(self):
        """The current header title text."""
        return self._header_text.value

    @title.setter
    def title(self, value: str):
        """Set the header title and refresh the displayed text.

        Args:
            value (str): The new title text.
        """
        self._header_text.value = value
        self._header_text.update()

    @property
    def wip(self):
        """Whether either working spinner is currently visible."""
        return self.working_spin_1.visible or self.working_spin_2.visible

    @wip.setter
    def wip(self, value):
        """Show or hide both working spinners together.

        Args:
            value (bool): The requested visibility of both spinners.
        """
        self.working_spin_1.visible = value
        self.working_spin_1.update()
        self.working_spin_2.visible = value
        self.working_spin_2.update()


header = ViewHeader()


# MARK: Base class
class SelectableView:
    """Base class for a navigable, selectable main view.

    Holds the view's title and icons (shown in the navigation rail) and a content
    container, plus hooks — ``pre_load``/``post_load`` — that subclasses use to
    populate and refresh their content.

    Args:
        title (str): The view title shown in the navigation rail.
        default_icon (ft.IconData): Icon shown when the view is not selected.
        selected_icon (ft.IconData): Icon shown when the view is selected.
    """

    def __init__(
        self, title: str, default_icon: ft.IconData, selected_icon: ft.IconData
    ):
        """Store the view identity and build a default title container."""
        self._title = title
        self._default_icon = default_icon
        self._selected_icon = selected_icon
        self._container = ft.Container(content=ft.Text(self._title, size=48))
        self._wip = False

    async def pre_load(self):
        """Populate the view before it is shown. Override in subclasses."""

    def post_load(self):
        """Refresh the view after it has been shown."""
        self._container.update()

    @property
    def container(self):
        """The view's content container."""
        return self._container

    @property
    def title(self):
        """The view title."""
        return self._title

    @property
    def default_icon(self):
        """The icon shown when the view is not selected."""
        return self._default_icon

    @property
    def selected_icon(self):
        """The icon shown when the view is selected."""
        return self._selected_icon

    @property
    def wip(self) -> bool:
        """Whether this view is currently working (a task is in progress)."""
        return self._wip

    @wip.setter
    def wip(self, value: bool):
        """Set the working state and mirror it onto the shared header.

        Args:
            value (bool): The requested working state.
        """
        self._wip = value
        header.wip = value


# MARK: Log
class LogView(SelectableView):
    """The log view: a rolling log list with a random-log test button.

    Args:
        title (str): The view title shown in the navigation rail.
        default_icon (ft.IconData): Icon shown when the view is not selected.
        selected_icon (ft.IconData): Icon shown when the view is selected.
    """

    def __init__(self, title, default_icon, selected_icon):
        """Build the log list and its random-log test button."""
        super().__init__(title, default_icon, selected_icon)
        self._log = get_log_component(expand=1, visible=True)
        self._bt_test_log = ft.Button(
            content="Log random",
            align=ft.Alignment.CENTER_RIGHT,
            on_click=self.test_log,
        )
        self._container = ft.Container(
            content=ft.Column(
                expand=True,
                controls=[
                    # self._bt_test_log,
                    self._log,
                ],
            )
        )
        self._new_logs = []

    def test_log(self):
        """Emit a random-level test log entry to exercise the log UI."""
        self.log(
            level=random.choice(
                [
                    LogLevel.INFO,
                    LogLevel.WARNING,
                    LogLevel.EXCEPTION,
                    LogLevel.ERROR,
                    LogLevel.CRITICAL,
                ]
            ),
            message="Test",
        )

    def log(self, level, message: str, source: str = "MAIN"):
        """Append a timestamped, level-colored entry to the log view.

        Args:
            level (LogLevel): The severity of the log entry.
            message (str): The message text to log.
            source (str, optional): The origin tag shown before the message.
                Defaults to "MAIN".
        """
        # Log the source-prefixed message, then reformat it with a timestamp and
        # level emoji for the on-screen entry.
        message = f"[{source}] {message}"
        to_logging(level=level, logger=logger, message=message)
        message = f"{dt.now().strftime(DEFAULT_DATETIME_FORMAT)} | {log_level_to_emoji(level=level)} {message}"
        self._log.controls.append(
            ft.Text(message, color=level_to_color(level=level), expand=True)
        )


view_log = LogView("Log", ft.Icons.TEXT_FIELDS, ft.Icons.TEXT_FIELDS_OUTLINED)


# MARK: Predict
class PredictView(SelectableView):
    """The processing view: segment, embed, and score plates for experiments.

    Lists the experiments available under the validated data folder and, on start,
    runs the full segment → embed image data → embed model data → predict pipeline
    over every selected experiment's plates, reporting progress with per-stage
    progress bars.

    Args:
        title (str): The view title shown in the navigation rail.
        default_icon (ft.IconData): Icon shown when the view is not selected.
        selected_icon (ft.IconData): Icon shown when the view is selected.
    """

    def __init__(self, title, default_icon, selected_icon):
        """Build the experiment checkboxes, progress bars, and start/stop buttons."""
        super().__init__(title, default_icon, selected_icon)
        self._available_exp = []
        self.chk_overwxrite = ft.Checkbox(label="Overwrite existing", value=False)
        self._bt_import = ft.FilledButton(
            content="Start", align=ft.Alignment.CENTER_RIGHT, on_click=self.do_execute
        )
        self._bt_stop = ft.Button(
            content="Stop",
            align=ft.Alignment.CENTER_RIGHT,
            on_click=self.do_request_stop,
            disabled=True,
        )
        self._stop_requested = False
        self._global_progress = ft.ProgressBar(value=0, bar_height=10, height=12)
        self._segment_progress = ft.ProgressBar(value=0, bar_height=10, height=12)
        self._image_embed_progress = ft.ProgressBar(value=0, bar_height=10, height=12)
        self._predict_progress = ft.ProgressBar(value=0, bar_height=10, height=12)
        self._model_embed_progress = ft.ProgressBar(value=0, bar_height=10, height=12)

    async def pre_load(self):
        """Build the view content from the validated experiments on disk."""
        self._available_exp = [
            ft.Checkbox(label=exp.name, value=True)
            for exp in PT_NODE_VALIDATED.glob("*")
            if exp.is_dir()
        ]
        self._container = ft.Container(
            content=ft.Row(
                expand=True,
                vertical_alignment=ft.CrossAxisAlignment.START,
                controls=[
                    ft.Column(
                        controls=[
                            ft.Text("Available experiments:"),
                            ft.ListView(
                                spacing=4,
                                scroll=ft.ScrollMode.ALWAYS,
                                expand=True,
                                controls=self._available_exp,
                                max_height=200,
                            ),
                            self.chk_overwxrite,
                            ft.Container(
                                content=ft.Row(
                                    controls=[self._bt_import, self._bt_stop],
                                    expand=True,
                                    alignment=ft.MainAxisAlignment.END,
                                )
                            ),
                            ft.Text("Global..."),
                            self._global_progress,
                            ft.Text("Segmentating..."),
                            self._segment_progress,
                            ft.Text("Embedding image data..."),
                            self._image_embed_progress,
                            ft.Text("Embedding model data..."),
                            self._model_embed_progress,
                            ft.Text("Predicting scores..."),
                            self._predict_progress,
                        ],
                        expand=True,
                    ),
                ],
            ),
        )

    async def update_global_progress(self, step: int, total: int = 1):
        """Update the global progress bar and report the stop flag.

        Doubles as a ``progress_func`` callback for the processing pipeline.

        Args:
            step (int): The current step.
            total (int, optional): The total number of steps. Defaults to 1.

        Returns:
            bool: Whether a stop has been requested, so the caller can abort.
        """
        self._global_progress.value = step / total
        self._global_progress.update()
        await asyncio.sleep(0)
        return self._stop_requested

    async def update_seg_progress(self, step: int, total: int = 1):
        """Update the segmentation progress bar and report the stop flag.

        Doubles as a ``progress_func`` callback for ``extract_plate_leaf_discs``.

        Args:
            step (int): The current step.
            total (int, optional): The total number of steps. Defaults to 1.

        Returns:
            bool: Whether a stop has been requested, so the caller can abort.
        """
        self._segment_progress.value = step / total
        self._segment_progress.update()
        await asyncio.sleep(0)
        return self._stop_requested

    async def update_image_embed_progress(self, step: int, total: int = 1) -> bool:
        """Update the image-embedding progress bar and report the stop flag.

        Doubles as a ``progress_func`` callback for ``extract_plate_image_features``.

        Args:
            step (int): The current step.
            total (int, optional): The total number of steps. Defaults to 1.

        Returns:
            bool: Whether a stop has been requested, so the caller can abort.
        """
        self._image_embed_progress.value = step / total
        self._image_embed_progress.update()
        await asyncio.sleep(0)
        return self._stop_requested

    async def update_model_embed_progress(self, step: int, total: int = 1) -> bool:
        """Update the model-embedding progress bar and report the stop flag.

        Doubles as a ``progress_func`` callback for ``embed_plate_model_data``.

        Args:
            step (int): The current step.
            total (int, optional): The total number of steps. Defaults to 1.

        Returns:
            bool: Whether a stop has been requested, so the caller can abort.
        """
        self._model_embed_progress.value = step / total
        self._model_embed_progress.update()
        await asyncio.sleep(0)
        return self._stop_requested

    async def update_predict_progress(self, step: int, total: int = 1) -> bool:
        """Update the prediction progress bar and report the stop flag.

        Doubles as a ``progress_func`` callback for ``predict_scores``.

        Args:
            step (int): The current step.
            total (int, optional): The total number of steps. Defaults to 1.

        Returns:
            bool: Whether a stop has been requested, so the caller can abort.
        """
        self._predict_progress.value = step / total
        self._predict_progress.update()
        await asyncio.sleep(0)
        return self._stop_requested

    async def do_execute(self):
        """Run the full processing pipeline over every selected experiment.

        For each enabled experiment, every plate metadata CSV is fed through the
        segment → embed image data → embed model data → predict stages, with the
        matching progress bar updated at each stage. A stop request is honoured
        between stages (and between plates), so the run aborts promptly.

        Returns:
            None: The outcome is reported via the log view, not the return value.
        """
        self.wip = True
        try:
            await self.update_global_progress(step=0)
            await self.update_seg_progress(step=0)
            await self.update_image_embed_progress(step=0)
            await self.update_model_embed_progress(step=0)
            await self.update_predict_progress(step=0)
            csvs = []
            for cb_exp in self._available_exp:
                if not cb_exp.value:
                    continue
                csvs.extend(
                    list(
                        ExpDataPath.METADATA.folder_path(
                            root_path=PT_NODE_VALIDATED, exp_name=cb_exp.label
                        ).glob("*.csv")
                    )
                )
            view_log.log(
                level=LogLevel.INFO,
                message="Starting data import",
                source=self.title.upper(),
            )
            # Process one plate at a time, aborting between each stage if a stop
            # was requested so the run stops promptly rather than finishing the
            # current plate.
            for idx_csv, csv in enumerate(csvs):
                view_log.log(
                    level=LogLevel.INFO,
                    message=f"Handling plate '{csv.stem}'",
                    source=self.title.upper(),
                )
                await self.update_global_progress(step=idx_csv + 1, total=len(csvs))
                await self.update_seg_progress(step=0)
                await self.update_image_embed_progress(step=0)
                await self.update_model_embed_progress(step=0)
                await self.update_predict_progress(step=0)
                await asyncio.sleep(0)
                if self._stop_requested:
                    break
                # Exp26DM data needs its row/col indexing fixed on load.
                df = load_plate_df(csv_file=csv, fix_inddex="Exp26DM" in csv.stem)
                # Segment leaf discs
                result = await extract_plate_leaf_discs(
                    df=df,
                    segmentation_model=segmentation_model(),
                    overwrite=self.chk_overwxrite.value,
                    progress_func=self.update_seg_progress,
                )
                if self._stop_requested:
                    break
                await self.update_seg_progress(step=1)
                # Embed image data
                await extract_plate_image_features(
                    df=result["metadata"],
                    overwrite=self.chk_overwxrite.value,
                    progress_func=self.update_image_embed_progress,
                )
                if self._stop_requested:
                    break
                await self.update_image_embed_progress(step=1)
                # Embed model data
                await embed_plate_model_data(
                    df=result["metadata"],
                    oiv_model=oiv_model(),
                    overwrite=self.chk_overwxrite.value,
                    progress_func=self.update_model_embed_progress,
                )
                if self._stop_requested:
                    break
                await self.update_model_embed_progress(step=1)
                # Predict scores
                await predict_scores(
                    df=result["metadata"],
                    oiv_model=oiv_model(),
                    overwrite=self.chk_overwxrite.value,
                    progress_func=self.update_predict_progress,
                )
                if self._stop_requested:
                    break
                await self.update_predict_progress(step=1)
        except Exception as e:
            view_log.log(
                level=LogLevel.EXCEPTION,
                message=f"Exception while importing data: '{str(e)}'",
                source=self.title.upper(),
            )
        else:
            if self._stop_requested:
                view_log.log(
                    level=LogLevel.WARNING,
                    message="File import stopped",
                    source=self.title.upper(),
                )
            else:
                view_log.log(
                    level=LogLevel.INFO,
                    message="Data import finished",
                    source=self.title.upper(),
                )
        finally:
            self._stop_requested = False
            self.wip = False

    async def do_request_stop(self):
        """Flag that the current processing run should stop."""
        view_log.log(
            level=LogLevel.WARNING,
            message="Import stop requested",
            source=self.title.upper(),
        )
        self._stop_requested = True

    @SelectableView.wip.getter
    def wip(self) -> bool:
        """Whether this view is currently processing."""
        return self._wip

    @wip.setter
    def wip(self, value: bool):
        """Set the working state, enabling/disabling the start/stop buttons.

        Args:
            value (bool): When True the run is in progress, so the stop button is
                enabled and the start button disabled.
        """
        self._wip = value
        self._bt_stop.disabled = not value
        self._bt_import.disabled = value
        self._bt_stop.update()
        self._bt_import.update()
        header.wip = value


# MARK: Review
class ReviewView(SelectableView):
    """The review view: browse a plate grid and inspect a selected leaf disc.

    Offers cascading experiment/plate/row/col selectors, a plate grid (one
    clickable cell per disc position), and a per-disc review tab. Selecting a
    cell renders either a demo placeholder (the "DEMO" experiment) or the
    segmented disc via ``review_leaf_disc``.

    Args:
        title (str): The view title shown in the navigation rail.
        default_icon (ft.IconData): Icon shown when the view is not selected.
        selected_icon (ft.IconData): Icon shown when the view is selected.
    """

    def __init__(self, title, default_icon, selected_icon):
        """Build the selectors, plate grid, leaf-disc viewer, and tab view."""
        super().__init__(title, default_icon, selected_icon)
        self.grid_spacing = 0
        self.cb_exp = ft.Dropdown(
            value="",
            options=[],
            label="Experiment",
            expand=2,
            on_select=self.handle_exp_select,
        )
        self.cb_plate = ft.Dropdown(
            value="",
            options=[],
            label="Plate",
            expand=4,
            on_select=self.handle_plate_selected,
        )
        self.rows = ["A", "B", "C", "D", "E", "F", "G", "H", "I"]
        self.cols = [1, 2, 3, 4, 5, 6, 7, 8, 9]
        self.cb_row = ft.Dropdown(
            value="A",
            options=[ft.DropdownOption(key=r, text=r) for r in self.rows],
            label="Row",
            expand=1,
            on_select=self.update_selected_cell,
        )
        self.cb_col = ft.Dropdown(
            value="1",
            options=[ft.DropdownOption(key=c, text=c) for c in self.cols],
            label="Col",
            expand=1,
            on_select=self.update_selected_cell,
        )
        self._plate_viewer = ft.GridView(
            spacing=self.grid_spacing,
            run_spacing=self.grid_spacing,
            scroll=ft.ScrollMode.ALWAYS,
            expand=True,
            controls=[],
            child_aspect_ratio=1,
            runs_count=9,
        )
        self._leaf_disc_viewer = ft.Image(
            src=dummy_leaf_disc(text="NA"),
            fit=ft.BoxFit.CONTAIN,
            gapless_playback=True,
            expand=True,
        )

        self._tab_bar = ft.TabBar(
            tabs=[ft.Tab(label="Plate"), ft.Tab(label="Leaf discs")],
            scrollable=False,
        )
        self._tab_bar_view = ft.TabBarView(
            expand=True,
            controls=[
                ft.Container(
                    content=self._plate_viewer,
                    bgcolor=ft.Colors.SECONDARY,
                    padding=self.grid_spacing,
                    expand=True,
                ),
                self._leaf_disc_viewer,
            ],
        )
        self._main_view = ft.Tabs(
            selected_index=0,
            length=len(self._tab_bar.tabs),
            expand=True,
            content=ft.Column(
                expand=True, controls=[self._tab_bar, self._tab_bar_view]
            ),
            on_change=self.on_tab_changed,
        )

        self._container = ft.Container(
            content=ft.Column(
                expand=True,
                horizontal_alignment=ft.CrossAxisAlignment.START,
                controls=[
                    ft.Container(
                        content=ft.Row(
                            controls=[
                                self.cb_exp,
                                self.cb_plate,
                                self.cb_row,
                                self.cb_col,
                            ],
                            expand=True,
                            alignment=ft.MainAxisAlignment.END,
                        )
                    ),
                    self._main_view,
                ],
            ),
        )

    async def on_image_clicked(self, e: ft.ControlEventHandler[ft.Container]):
        """Handle a plate cell click by selecting that disc position.

        Syncs the row/col selectors to the clicked cell and refreshes the
        leaf-disc viewer.

        Args:
            e (ft.ControlEventHandler[ft.Container]): The click event; the
                clicked container carries the disc's ``row``/``col``.
        """
        self.cb_col.value = str(e.control.col)
        self.cb_row.value = str(e.control.row)
        self.cb_col.update()
        self.cb_row.update()
        await self.update_selected_cell(None)

    def is_selected_leaf_disc(self, container: ft.Container) -> bool:
        """Whether a grid cell matches the currently selected disc position.

        Args:
            container (ft.Container): The grid cell to test (carries ``row``/
                ``col``).

        Returns:
            bool: True when the cell matches the selected row and column.
        """
        return (
            str(container.col) == self.cb_col.value
            and str(container.row) == self.cb_row.value
        )

    def on_hover(self, e: ft.Event[ft.Container]):
        """Highlight (or un-highlight) a grid cell on hover.

        The selected cell is left untouched so its selection border is not
        overwritten.

        Args:
            e (ft.Event[ft.Container]): The hover event; ``e.data`` is True on
                enter, False on leave.
        """
        if self.is_selected_leaf_disc(e.control):
            return
        e.control.border = ft.Border.all(
            4, (ft.Colors.BLUE if e.data else ft.Colors.SECONDARY)
        )
        e.control.update()

    def fill_grid(self, data: pd.DataFrame):
        """Rebuild the plate grid, one clickable cell per disc position.

        A "text" column renders demo placeholder images; otherwise the real
        segmented disc image is loaded and encoded. The selected cell is drawn
        with a distinct border.

        Args:
            data (pd.DataFrame): One row per plate position, with at least
                ``row``/``col`` (and optionally ``text``).
        """
        self._plate_viewer.controls = []
        for _, row in data.iterrows():
            # Demo data carries a "text" column to draw as a placeholder; real
            # data is loaded and encoded as a disc image.
            image = ft.Image(
                src=(
                    dummy_leaf_disc(text=row.text)
                    if "text" in data
                    else encode_image(load_row(row, root=PT_NODE_PROCESSED, rgb=False))
                ),
                expand=True,
                fit=ft.BoxFit.CONTAIN,
            )
            cnt = ft.Container(
                content=image,
                width=50,
                height=50,
                bgcolor=ft.Colors.GREEN,
                border_radius=8,
                alignment=ft.Alignment.CENTER,
                on_click=self.on_image_clicked,
                on_hover=self.on_hover,
            )
            cnt.col = row.col
            cnt.row = row.row
            cnt.border = ft.Border.all(
                4,
                (
                    ft.Colors.ORANGE_900
                    if self.is_selected_leaf_disc(cnt)
                    else ft.Colors.SECONDARY
                ),
            )
            self._plate_viewer.controls.append(cnt)

    async def update_selected_cell(self, e: ft.Event[ft.Dropdown]):
        """Re-highlight the selected cell and render its leaf disc.

        For the "DEMO" experiment a placeholder is shown; otherwise the process to 
        segment the leaf disc for the selected experiment/plate/row/col is rendered 
        via ``review_leaf_disc``.

        Args:
            e (ft.Event[ft.Dropdown] | None): The triggering dropdown event (may be
                None when called programmatically); unused.
        """
        self.wip = True
        await asyncio.sleep(0)
        try:
            # Redraw every cell border so only the selected disc is highlighted.
            for cnt in self._plate_viewer.controls:
                cnt.border = ft.Border.all(
                    4,
                    (
                        ft.Colors.ORANGE_900
                        if self.is_selected_leaf_disc(cnt)
                        else ft.Colors.SECONDARY
                    ),
                )
            self._plate_viewer.update()
            # "DEMO" is a placeholder-only experiment, so no real disc is rendered.
            if self.cb_exp.value == "DEMO":
                self._leaf_disc_viewer.src = dummy_leaf_disc(
                    text=f"{self.cb_row.value}{self.cb_col.value}"
                )
            else:
                self._leaf_disc_viewer.src = encode_image(
                    cv2.cvtColor(
                        review_leaf_disc(
                            experiment=self.cb_exp.value,
                            plate_id=self.cb_plate.value,
                            row=self.cb_row.value,
                            col=int(self.cb_col.value),
                            segmentation_model=segmentation_model(),
                            fix_inddex="Exp26DM" in self.cb_exp.value,
                        ),
                        cv2.COLOR_RGB2BGR,
                    )
                )
            self._leaf_disc_viewer.update()
        except Exception as e:
            view_log.log(
                level=LogLevel.EXCEPTION,
                message=f"Exception visualizing leaf disc: '{str(e)}'",
                source=self.title.upper(),
            )
        finally:
            self.wip = False
            await asyncio.sleep(0)

    async def on_tab_changed(self, e: ft.ControlEventHandler[ft.Tabs]):
        """Refresh the leaf-disc viewer when the "Leaf discs" tab opens.

        Args:
            e (ft.ControlEventHandler[ft.Tabs]): The tab-change event.
        """
        # The leaf-disc viewer only renders when its tab (index 1) is active.
        if e.control.selected_index == 1:
            await self.update_selected_cell(None)

    async def show_plate(self, exp: str, plate_id: str, update_viewer: bool) -> None:
        """Load and display the plate grid for a given experiment and plate.

        When the plate's metadata CSV is missing, a demo placeholder grid is
        shown instead.

        Args:
            exp (str): The experiment name.
            plate_id (str): The plate identifier.
            update_viewer (bool): Whether to refresh the plate viewer control.
        """
        self.wip = True
        await asyncio.sleep(0)
        try:
            csv_file = (
                ExpDataPath.METADATA.folder_path(PT_NODE_PROCESSED, exp)
                .joinpath(plate_id)
                .with_suffix(".csv")
            )
            # Render the real plate when its metadata exists or a demo grid.
            self.fill_grid(
                read_dataframe(csv_file).sort_values(["row", "col"])
                if csv_file.is_file()
                else pd.DataFrame(
                    {
                        "text": [f"{r}{c}" for c in self.cols for r in self.rows],
                        "col": [c for c in self.cols for r in self.rows],
                        "row": [r for c in self.cols for r in self.rows],
                    }
                ).sort_values(["row"])
            )
            if update_viewer:
                self._plate_viewer.update()
        except Exception as e:
            view_log.log(
                level=LogLevel.EXCEPTION,
                message=f"Exception visualizing plate: '{str(e)}'",
                source=self.title.upper(),
            )
        finally:
            self.wip = False
            await asyncio.sleep(0)

    async def handle_exp_select(self, e: ft.Event[ft.Dropdown]):
        """Rebuild the plate dropdown when the experiment changes.

        Args:
            e (ft.Event[ft.Dropdown]): The experiment dropdown selection event.
        """
        await self.update_plates(update_viewer=True)

    async def handle_plate_selected(self, e: ft.Event[ft.Dropdown]):
        """Display the plate chosen in the plate dropdown.

        Args:
            e (ft.Event[ft.Dropdown]): The plate dropdown selection event.
        """
        await self.show_plate(self.cb_exp.value, e.control.value, update_viewer=True)

    async def update_plates(self, update_viewer: bool):
        """Populate the plate dropdown from the selected experiment's data.

        Falls back to a placeholder option when the experiment has no processed
        plates, then shows the first available plate.

        Args:
            update_viewer (bool): Whether to refresh the plate dropdown and viewer.
        """
        # A "-------" placeholder keeps the dropdown usable when no plates exist.
        avaulable_plates = [
            plate.stem
            for plate in ExpDataPath.IMAGE_FEATURES.folder_path(
                root_path=PT_NODE_PROCESSED, exp_name=self.cb_exp.value
            ).glob("*")
        ]
        if not avaulable_plates:
            avaulable_plates = ["-------"]
        self.cb_plate.options = [
            ft.DropdownOption(key=plate, text=plate) for plate in avaulable_plates
        ]
        self.cb_plate.value = avaulable_plates[0]
        if update_viewer:
            self.cb_plate.update()
        await self.show_plate(
            exp=self.cb_exp.value,
            plate_id=self.cb_plate.value,
            update_viewer=update_viewer,
        )
        await asyncio.sleep(0)

    async def pre_load(self):
        """Build the view content from the processed experiments on disk."""
        available_experiments = ["DEMO"] + [
            exp.name for exp in PT_NODE_PROCESSED.glob("*") if exp.is_dir()
        ]
        self.cb_exp.options = [
            ft.DropdownOption(key=exp, text=exp) for exp in available_experiments
        ]
        self.cb_exp.value = available_experiments[0]
        await self.update_plates(update_viewer=False)


# MARK: Send
class SendView(SelectableView):
    """The send view: transfer processed experiments to the rclone remote.

    Lists the experiments available under the processed data folder and, on send,
    copies every selected experiment to the configured rclone destination,
    reporting progress with global and per-experiment progress bars.

    Args:
        title (str): The view title shown in the navigation rail.
        default_icon (ft.IconData): Icon shown when the view is not selected.
        selected_icon (ft.IconData): Icon shown when the view is selected.
    """

    def __init__(self, title, default_icon, selected_icon):
        """Build the experiment checkboxes, progress bars, and send/stop buttons."""
        super().__init__(title, default_icon, selected_icon)
        self._available_exp = []
        self._bt_send = ft.FilledButton(
            content="Send", align=ft.Alignment.CENTER_RIGHT, on_click=self.do_execute
        )
        self._bt_stop = ft.Button(
            content="Stop",
            align=ft.Alignment.CENTER_RIGHT,
            on_click=self.do_request_stop,
            disabled=True,
        )
        self._stop_requested = False
        self._global_progress = ft.ProgressBar(value=0, bar_height=10, height=12)
        self._experiment_progress = ft.ProgressBar(value=0, bar_height=10, height=12)

    async def pre_load(self):
        """Build the view content from the validated experiments on disk."""
        self._available_exp = [
            ft.Checkbox(label=exp.name, value=True)
            for exp in PT_NODE_PROCESSED.glob("*")
            if exp.is_dir()
        ]
        self._container = ft.Container(
            content=ft.Row(
                expand=True,
                vertical_alignment=ft.CrossAxisAlignment.START,
                controls=[
                    ft.Column(
                        controls=[
                            ft.Text("Available experiments:"),
                            ft.ListView(
                                spacing=4,
                                scroll=ft.ScrollMode.ALWAYS,
                                expand=True,
                                controls=self._available_exp,
                                max_height=200,
                            ),
                            ft.Container(
                                content=ft.Row(
                                    controls=[self._bt_send, self._bt_stop],
                                    expand=True,
                                    alignment=ft.MainAxisAlignment.END,
                                )
                            ),
                            ft.Text("Global..."),
                            self._global_progress,
                            ft.Text("Experiment..."),
                            self._experiment_progress,
                        ],
                        expand=True,
                    ),
                ],
            ),
        )

    async def rclone_listener(self, data: dict):
        """Forward an rclone progress update to the per-experiment progress bar.

        Doubles as the ``listener`` callback for ``rclone.copy``.

        Args:
            data (dict): The rclone progress update (``sent``/``total`` bytes).
        """
        await self.update_exp_progress(data.get("sent", 0), data.get("total", 0))

    async def update_global_progress(self, step: int, total: int = 1):
        """Update the global progress bar and report the stop flag.

        Args:
            step (int): The current step.
            total (int, optional): The total number of steps. Defaults to 1.

        Returns:
            bool: Whether a stop has been requested, so the caller can abort.
        """
        self._global_progress.value = step / total
        self._global_progress.update()
        await asyncio.sleep(0)
        return self._stop_requested

    async def update_exp_progress(self, step: int, total: int = 1):
        """Update the per-experiment progress bar.

        Args:
            step (int): The current number of bytes sent.
            total (int, optional): The total number of bytes. Defaults to 1.
        """
        self._experiment_progress.value = step / total
        self._experiment_progress.update()
        await asyncio.sleep(0)

    async def do_execute(self):
        """Transfer every selected experiment to the rclone remote.

        Skips unchecked experiments and honours a stop request between
        experiments, reporting progress per experiment via the rclone listener.

        Returns:
            None: The outcome is reported via the log view, not the return value.
        """
        self.wip = True
        try:
            await self.update_global_progress(step=0)
            for i, cb_exp in enumerate(self._available_exp):
                await self.update_global_progress(
                    step=i + 1, total=len(self._available_exp)
                )
                await self.update_exp_progress(step=0)
                if not cb_exp.value:
                    view_log.log(
                        level=LogLevel.INFO,
                        message=f"Skipping experiment '{cb_exp.label}'",
                        source=self.title.upper(),
                    )
                    continue
                if self._stop_requested:
                    break
                view_log.log(
                    level=LogLevel.INFO,
                    message=f"Sending experiment '{cb_exp.label}' to remote.",
                    source=self.title.upper(),
                )
                # Create the destination folders so an empty experiment still
                # transfers as an empty directory.
                await rclone.copy(
                    in_path=str(PT_NODE_PROCESSED.joinpath(cb_exp.label)),
                    out_path=RCLONE_DST + "/" + cb_exp.label,
                    args=["--create-empty-src-dirs"],
                    listener=self.rclone_listener,
                )
                view_log.log(
                    level=LogLevel.INFO,
                    message=f"Sent experiment '{cb_exp.label}' to remote.",
                    source=self.title.upper(),
                )
        except Exception as e:
            view_log.log(
                level=LogLevel.EXCEPTION,
                message=f"Exception while sending data: '{str(e)}'",
                source=self.title.upper(),
            )
        else:
            if self._stop_requested:
                view_log.log(
                    level=LogLevel.WARNING,
                    message="File sending stopped",
                    source=self.title.upper(),
                )
            else:
                view_log.log(
                    level=LogLevel.INFO,
                    message="File sending finished",
                    source=self.title.upper(),
                )
        finally:
            self._stop_requested = False
            self.wip = False

    async def do_request_stop(self):
        """Flag that the current transfer run should stop."""
        view_log.log(
            level=LogLevel.WARNING,
            message="Import stop requested",
            source=self.title.upper(),
        )
        self._stop_requested = True

    @SelectableView.wip.getter
    def wip(self) -> bool:
        """Whether this view is currently transferring data."""
        return self._wip

    @wip.setter
    def wip(self, value: bool):
        """Set the working state, enabling/disabling the send/stop buttons.

        Args:
            value (bool): When True the transfer is in progress, so the stop
                button is enabled and the send button disabled.
        """
        self._wip = value
        self._bt_stop.disabled = not value
        self._bt_send.disabled = value
        self._bt_stop.update()
        self._bt_send.update()
        header.wip = value


# MARK: Views
view_predict = PredictView(
    "Predict", ft.Icons.BATCH_PREDICTION, ft.Icons.BATCH_PREDICTION_OUTLINED
)
view_review = ReviewView("Review", ft.Icons.PREVIEW, ft.Icons.PREVIEW_OUTLINED)
view_send = SendView("Send", ft.Icons.SEND, ft.Icons.SEND_OUTLINED)
view_clean = SelectableView(
    "Clean", ft.Icons.CLEANING_SERVICES, ft.Icons.CLEANING_SERVICES_OUTLINED
)

view_export = SelectableView(
    "Export", ft.Icons.ARROW_OUTWARD, ft.Icons.ARROW_OUTWARD_OUTLINED
)
view_annotate = SelectableView("Annotate", ft.Icons.TAG, ft.Icons.TAG_OUTLINED)
view_train = SelectableView(
    "Train", ft.Icons.MODEL_TRAINING, ft.Icons.MODEL_TRAINING_OUTLINED
)
view_visualize = SelectableView(
    "Visualize", ft.Icons.SCATTER_PLOT, ft.Icons.SCATTER_PLOT_OUTLINED
)
view_settings = SelectableView(
    "Settings", ft.Icons.SETTINGS, ft.Icons.SETTINGS_OUTLINED
)


NAV = [
    view_predict,
    view_review,
    # view_export,
    # view_annotate,
    # view_train,
    # view_visualize,
    view_send,
    view_clean,
    view_log,
    # view_settings,
]


# MARK: Main
async def main(page: ft.Page):
    """Entry point that builds the navigation rail and the in-place view.

    A ``NavigationRail`` lists the views; selecting one swaps the content
    container in place via ``page.update()`` (no page routing, so the UI does
    not slide). The first view is shown on startup.

    Args:
        page (ft.Page): The Flet page to build the application on.
    """
    page.title = "EnderLeaf Processing"
    page.padding = 4

    content = ft.Container(expand=True, alignment=ft.Alignment.CENTER)

    async def build_view(nav: SelectableView) -> ft.Container:
        """Pre-load a view and return its container for display.

        Args:
            nav (SelectableView): The view to build.

        Returns:
            ft.Container: The view's content container.
        """
        await nav.pre_load()
        header.title = nav.title
        return nav.container

    async def show_view(index: int) -> None:
        """Swap the content container to the view at ``index`` and refresh.

        Args:
            index (int): The index into ``NAV`` of the view to display.
        """
        content.content = await build_view(NAV[index])
        page.update()
        NAV[index].post_load()
        page.update()

    async def on_nav_change(e: ft.ControlEventHandler[ft.NavigationRail]):
        """Show the view selected in the navigation rail.

        Args:
            e (ft.ControlEventHandler[ft.NavigationRail]): The selection event.
        """
        await show_view(rail.selected_index)

    rail = ft.NavigationRail(
        selected_index=0,
        destinations=[
            ft.NavigationRailDestination(
                icon=nav.default_icon, selected_icon=nav.selected_icon, label=nav.title
            )
            for nav in NAV
        ],
        on_change=on_nav_change,
    )

    page.add(
        ft.Row(
            [
                rail,
                ft.VerticalDivider(),
                ft.Column(controls=[header.container, content], expand=True),
            ],
            expand=True,
        )
    )

    content.content = await build_view(NAV[0])
    page.update()


if __name__ == "__main__":
    ft.run(main=main)
