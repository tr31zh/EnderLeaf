import flet as ft

# Workflow navigation destinations: (label, icon, selected_icon).
# The icon of each destination is indicative of its function and changes with
# the selection state (icon -> selected_icon). Every view rendered into the
# content area is its own independent Container so the panels stay decoupled.
NAV = [
    ("Import", ft.Icons.DOWNLOAD, ft.Icons.DOWNLOAD_OUTLINED),
    ("Annotate", ft.Icons.TAG, ft.Icons.TAG_OUTLINED),
    ("Train", ft.Icons.MODEL_TRAINING, ft.Icons.MODEL_TRAINING_OUTLINED),
    ("Predict", ft.Icons.INSIGHTS, ft.Icons.INSIGHTS_OUTLINED),
    ("Visualize", ft.Icons.SHOW_CHART, ft.Icons.SHOW_CHART_OUTLINED),
    ("Send", ft.Icons.SEND, ft.Icons.SEND_OUTLINED),
    ("Clean", ft.Icons.CLEANING_SERVICES, ft.Icons.CLEANING_SERVICES_OUTLINED),
    ("Log", ft.Icons.TEXT_FIELDS, ft.Icons.TEXT_FIELDS_OUTLINED),
    ("Settings", ft.Icons.SETTINGS, ft.Icons.SETTINGS_OUTLINED),
]


def main(page: ft.Page):
    page.title = "EnderLeafMl"
    page.padding = 0

    # Stable content slot in the layout; its inner control is swapped for a
    # fresh independent Container on each selection (no page navigation / slide).
    content = ft.Container(expand=True, alignment=ft.Alignment.CENTER)

    def build_view(label: str) -> ft.Container:
        # One independent Container per view; placeholder content for now.
        return ft.Container(
            content=ft.Text(f"{label} view"),
            expand=True,
            alignment=ft.Alignment.CENTER,
        )

    def show_view(index: int) -> None:
        label = NAV[index][0]
        content.content = build_view(label)
        page.update()

    def on_nav_change(e):
        # Flet updates rail.selected_index before firing on_change; read it.
        show_view(rail.selected_index)

    # A single rail of destinations (Settings included) so selected_index
    # indexes every button and selected_icon works uniformly.
    rail = ft.NavigationRail(
        selected_index=0,
        destinations=[
            ft.NavigationRailDestination(icon=icon, selected_icon=selected, label=label)
            for label, icon, selected in NAV
        ],
        on_change=on_nav_change,
    )

    page.add(ft.Row([rail, ft.VerticalDivider(), content], expand=True))

    # Render the initial view (index 0).
    content.content = build_view(NAV[0][0])


if __name__ == "__main__":
    ft.run(main=main)
