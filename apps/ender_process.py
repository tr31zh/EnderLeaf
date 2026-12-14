from typing import Annotated, Optional, Union
import logging
import os
from pathlib import Path
import sys
import asyncio
from datetime import datetime as dt

from rich.pretty import pprint

import cv2
import pandas as pd

import flet as ft
from flet.utils.validation import V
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
from src.common.utils_log import (
    level_to_color,
    to_logging,
    log_level_to_emoji,
    get_log_component,
    init_log,
)
from src.common.utils_file import read_dataframe
from src.common.image_proc import load_row, encode_image
from src.common.draw_primitives import generate_frame
from src.enderprocess.utils_process import (
    load_plate_df,
    extract_plate_leaf_discs,
    embed_plate_image_data,
    predict_scores,
    embed_plate_model_data,
    review_leaf_disc,
)
from src.enderprocess.utils_mlflow import get_runs
from src.enderprocess.seg_trainer import get_model as get_segmentation_model
from src.enderprocess.oiv_trainer import get_model as get_oiv_model

logger = init_log(app_name="enderprocess", log_dir=PT_APPS.joinpath("log"))


_segmentation_model = None
_oiv_model = None


def segmentation_model():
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


# MARK: Header
class ViewHeader:
    def __init__(self):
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
        return self._header

    @property
    def title(self):
        return self._header_text.value

    @title.setter
    def title(self, value: str):
        self._header_text.value = value
        self._header_text.update()

    @property
    def wip(self):
        return self.working_spin_1.visible or self.working_spin_2.visible

    @wip.setter
    def wip(self, value):
        self.working_spin_1.visible = value
        self.working_spin_1.update()
        self.working_spin_2.visible = value
        self.working_spin_2.update()


header = ViewHeader()


# MARK: Base class
class SelectableView:
    def __init__(
        self, title: str, default_icon: ft.IconData, selected_icon: ft.IconData
    ):
        self._title = title
        self._default_icon = default_icon
        self._selected_icon = selected_icon
        self._container = ft.Container(content=ft.Text(self._title, size=48))
        self._wip = False

    async def pre_load(self):
        pass

    def post_load(self):
        pass

    @property
    def container(self):
        return self._container

    @property
    def title(self):
        return self._title

    @property
    def default_icon(self):
        return self._default_icon

    @property
    def selected_icon(self):
        return self._selected_icon

    @property
    def wip(self) -> bool:
        return self._wip

    @wip.setter
    def wip(self, value: bool):
        self._wip = value
        header.wip = value


# MARK: Log
class LogView(SelectableView):
    def __init__(self, title, default_icon, selected_icon):
        super().__init__(title, default_icon, selected_icon)
        self._log = get_log_component(expand=1, visible=True)
        self._container = ft.Container(
            content=ft.Column(expand=True, controls=[self._log])
        )
        self._new_logs = []

    def log(self, level, message: str, source: str = "MAIN"):
        to_logging(level=level, logger=logger, message=message)
        message = f"{dt.now().strftime(DEFAULT_DATETIME_FORMAT)} | {log_level_to_emoji(level=level)} [{source}] {message}"
        self._log.controls.append(
            ft.Text(message, color=level_to_color(level=level), expand=True)
        )


view_log = LogView("Log", ft.Icons.TEXT_FIELDS, ft.Icons.TEXT_FIELDS_OUTLINED)


# MARK: Predict
class PredictView(SelectableView):
    def __init__(self, title, default_icon, selected_icon):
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
        self._global_progress.value = step / total
        self._global_progress.update()
        await asyncio.sleep(0)
        return self._stop_requested

    async def update_seg_progress(self, step: int, total: int = 1):
        self._segment_progress.value = step / total
        self._segment_progress.update()
        await asyncio.sleep(0)
        return self._stop_requested

    async def update_image_embed_progress(self, step: int, total: int = 1) -> bool:
        self._image_embed_progress.value = step / total
        self._image_embed_progress.update()
        await asyncio.sleep(0)
        return self._stop_requested

    async def update_model_embed_progress(self, step: int, total: int = 1) -> bool:
        self._model_embed_progress.value = step / total
        self._model_embed_progress.update()
        await asyncio.sleep(0)
        return self._stop_requested

    async def update_predict_progress(self, step: int, total: int = 1) -> bool:
        self._predict_progress.value = step / total
        self._predict_progress.update()
        await asyncio.sleep(0)
        return self._stop_requested

    async def do_execute(self):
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
                await embed_plate_image_data(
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
        view_log.log(
            level=LogLevel.WARNING,
            message="Import stop requested",
            source=self.title.upper(),
        )
        self._stop_requested = True

    @SelectableView.wip.getter
    def wip(self) -> bool:
        return self._wip

    @wip.setter
    def wip(self, value: bool):
        self._wip = value
        self._bt_stop.disabled = not value
        self._bt_import.disabled = value
        self._bt_stop.update()
        self._bt_import.update()
        header.wip = value


# MARK: Review
class ReviewView(SelectableView):
    def __init__(self, title, default_icon, selected_icon):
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
            src=generate_frame(width=720, height=720),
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
        self.cb_col.value = str(e.control.col)
        self.cb_row.value = str(e.control.row)
        self.cb_col.update()
        self.cb_row.update()
        await self.update_selected_cell(None)

    def is_selected_leaf_disc(self, container:ft.container)->bool:
        return str(container.col) == self.cb_col.value and str(container.row) == self.cb_row.value

    def on_hover(self, e: ft.Event[ft.Container]):
        if self.is_selected_leaf_disc(e.control):
            return
        e.control.border = ft.Border.all(
            4, (ft.Colors.BLUE if e.data else ft.Colors.SECONDARY)
        )
        e.control.update()

    def fill_grid(self, data: pd.DataFrame):
        self._plate_viewer.controls = []
        for _, row in data.iterrows():
            image = ft.Image(
                src=(
                    generate_frame(
                        width=200,
                        height=200,
                        text=row.text,
                        font_color="auto",
                        font_scale=3.5,
                        font_thickness=3,
                    )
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
                on_hover=self.on_hover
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
        self.wip = True
        await asyncio.sleep(0)
        try:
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
            if self.cb_exp.value == "DEMO":
                self._leaf_disc_viewer.src = generate_frame(720, 720)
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
        if e.control.selected_index == 1:
            await self.update_selected_cell(None)

    async def show_plate(self, exp: str, plate_id: str, update_viewer: bool) -> None:
        self.wip = True
        await asyncio.sleep(0)
        try:
            csv_file = (
                ExpDataPath.METADATA.folder_path(PT_NODE_PROCESSED, exp)
                .joinpath(plate_id)
                .with_suffix(".csv")
            )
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
        await self.update_plates(update_viewer=True)

    async def handle_plate_selected(self, e: ft.Event[ft.Dropdown]):
        await self.show_plate(self.cb_exp.value, e.control.value, update_viewer=True)

    async def update_plates(self, update_viewer: bool):
        avaulable_plates = [
            plate.stem
            for plate in ExpDataPath.IMAGE_EMBEDED_DATA.folder_path(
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
        available_experiments = ["DEMO"] + [
            exp.name for exp in PT_NODE_PROCESSED.glob("*") if exp.is_dir()
        ]
        self.cb_exp.options = [
            ft.DropdownOption(key=exp, text=exp) for exp in available_experiments
        ]
        self.cb_exp.value = available_experiments[0]
        await self.update_plates(update_viewer=False)


# MARK: Views
view_predict = PredictView(
    "Predict", ft.Icons.BATCH_PREDICTION, ft.Icons.BATCH_PREDICTION_OUTLINED
)
view_review = ReviewView("Review", ft.Icons.PREVIEW, ft.Icons.PREVIEW_OUTLINED)
view_annotate = SelectableView("Annotate", ft.Icons.TAG, ft.Icons.TAG_OUTLINED)
view_train = SelectableView(
    "Train", ft.Icons.MODEL_TRAINING, ft.Icons.MODEL_TRAINING_OUTLINED
)
view_visualize = SelectableView(
    "Visualize", ft.Icons.SCATTER_PLOT, ft.Icons.SCATTER_PLOT_OUTLINED
)
view_send = SelectableView("Send", ft.Icons.SEND, ft.Icons.SEND_OUTLINED)
view_clean = SelectableView(
    "Clean", ft.Icons.CLEANING_SERVICES, ft.Icons.CLEANING_SERVICES_OUTLINED
)
view_settings = SelectableView(
    "Settings", ft.Icons.SETTINGS, ft.Icons.SETTINGS_OUTLINED
)


NAV = [
    view_predict,
    view_review,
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
    page.title = "EnderLeaf Processing"
    page.padding = 4
    # page.theme_mode = ft.ThemeMode.LIGHT

    content = ft.Container(expand=True, alignment=ft.Alignment.CENTER)

    async def build_view(nav: SelectableView) -> ft.Container:
        await nav.pre_load()
        header.title = nav.title
        return nav.container

    async def show_view(index: int) -> None:
        content.content = await build_view(NAV[index])
        page.update()
        NAV[index].post_load()
        page.update()

    async def on_nav_change(e):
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
