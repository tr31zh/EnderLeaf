import flet as ft


class SelectableView:
    def __init__(
        self, title: str, default_icon: ft.IconData, selected_icon: ft.IconData
    ):
        self._title = title
        self._default_icon = default_icon
        self._selected_icon = selected_icon
        self._container = ft.Container(content=ft.Text(self._title, size=48))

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


view_import = SelectableView("Import", ft.Icons.DOWNLOAD, ft.Icons.DOWNLOAD_OUTLINED)
view_annotate = SelectableView("Annotate", ft.Icons.TAG, ft.Icons.TAG_OUTLINED)
view_train = SelectableView(
    "Train", ft.Icons.MODEL_TRAINING, ft.Icons.MODEL_TRAINING_OUTLINED
)
view_predict = SelectableView(
    "Predict", ft.Icons.BATCH_PREDICTION, ft.Icons.BATCH_PREDICTION_OUTLINED
)
view_visualize = SelectableView(
    "Visualize", ft.Icons.SCATTER_PLOT, ft.Icons.SCATTER_PLOT_OUTLINED
)
view_send = SelectableView("Send", ft.Icons.SEND, ft.Icons.SEND_OUTLINED)
view_clean = SelectableView(
    "Clean", ft.Icons.CLEANING_SERVICES, ft.Icons.CLEANING_SERVICES_OUTLINED
)
view_log = SelectableView("Log", ft.Icons.TEXT_FIELDS, ft.Icons.TEXT_FIELDS_OUTLINED)
view_settings = SelectableView(
    "Settings", ft.Icons.SETTINGS, ft.Icons.SETTINGS_OUTLINED
)

# Workflow navigation destinations: (label, icon, selected_icon).
# The icon of each destination is indicative of its function and changes with
# the selection state (icon -> selected_icon). Every view rendered into the
# content area is its own independent Container so the panels stay decoupled.
NAV = [
    view_import,
    view_annotate,
    view_train,
    view_predict,
    view_visualize,
    view_send,
    view_clean,
    view_log,
    view_settings,
]


def main(page: ft.Page):
    page.title = "EnderLeafMl"
    page.padding = 0

    # Stable content slot in the layout; its inner control is swapped for a
    # fresh independent Container on each selection (no page navigation / slide).
    content = ft.Container(expand=True, alignment=ft.Alignment.CENTER)

    def build_view(nav) -> ft.Container:
        # One independent Container per view; placeholder content for now.
        return nav.container

    def show_view(index: int) -> None:
        content.content = build_view(NAV[index])
        page.update()

    def on_nav_change(e):
        # Flet updates rail.selected_index before firing on_change; read it.
        show_view(rail.selected_index)

    # A single rail of destinations (Settings included) so selected_index
    # indexes every button and selected_icon works uniformly.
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

    page.add(ft.Row([rail, ft.VerticalDivider(), content], expand=True))

    # Render the initial view (index 0).
    content.content = build_view(NAV[0])


if __name__ == "__main__":
    ft.run(main=main)
