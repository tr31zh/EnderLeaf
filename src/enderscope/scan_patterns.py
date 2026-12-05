import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle
from matplotlib.figure import Figure

from src.enderscope.bed import bed


def raster(cols=4, rows=3):
    """Generate a left-to-right, top-to-bottom raster scan path.

    Args:
        cols (int, optional): Number of columns per row. Defaults to 4.
        rows (int, optional): Number of rows. Defaults to 3.

    Returns:
        np.ndarray: ``(rows * cols, 2)`` array of ``(x, y)`` positions.
    """
    return np.array(list((x, y) for y in range(rows) for x in range(cols)))


def snake(cols=4, rows=3):
    """Generate a snake (boustrophedon) scan path that alternates direction per row.

    Args:
        cols (int, optional): Number of columns per row. Defaults to 4.
        rows (int, optional): Number of rows. Defaults to 3.

    Returns:
        np.ndarray: ``(rows * cols, 2)`` array of ``(x, y)`` positions.
    """
    return np.array(
        list(
            (x, y)
            for y in range(rows)
            for x in range(
                (cols - 1) * (y % 2),
                cols - (cols + 1) * (y % 2),
                ((y + 1) % 2) - 1 * ((y % 2)),
            )
        )
    )


def rnd_mvt(num_points=10, seed=1):
    """Generate a reproducible set of random positions within a fixed square.

    Args:
        num_points (int, optional): Number of random points to generate.
            Defaults to 10.
        seed (int, optional): Random seed for reproducibility. Defaults to 1.

    Returns:
        np.ndarray: ``(num_points, 2)`` array of uniformly distributed
        ``(x, y)`` positions in the ``[0, 180] x [0, 180]`` range.
    """
    x_min, x_max = 0, 180  # Range for x values
    y_min, y_max = 0, 180  # Range for y values
    np.random.seed(seed)
    return np.column_stack(
        (
            np.random.uniform(x_min, x_max, num_points),
            np.random.uniform(y_min, y_max, num_points),
        )
    )


def spiral(num_points=50):
    """Generate a square-spiral scan path starting from the origin.

    Args:
        num_points (int, optional): Number of points in the spiral.
            Defaults to 50.

    Returns:
        np.ndarray: ``(num_points, 2)`` array of ``(x, y)`` positions tracing
        an outward square spiral.
    """
    directions = np.array([[1, 0], [0, 1], [-1, 0], [0, -1]])
    d = 0
    i = 1
    p = np.array([0, 0])
    sp = np.array([p])
    while len(sp) < num_points:
        for j in range(i):
            p = p + directions[d]
            sp = np.append(sp, [p], axis=0)
        d = (d + 1) % 4
        i = i + (d % 2 == 0)
    return np.array(sp[:num_points])


def plot_path(
    path=np.array([[0, 0]]),
    labels=True,
    field=(10, 10),
    title="Path preview",
    selected_rectangles: list | None = None,
    circle_diam: float | None = None,
):
    """Plot a scan path on the current Matplotlib axes over a bed outline.

    Args:
        path (np.ndarray, optional): ``(N, 2)`` array of ``(x, y)`` positions.
            Defaults to a single origin point.
        labels (bool, optional): Whether to label each point with its index.
            Defaults to True.
        field (tuple, optional): ``(width, height)`` of the sampling field
            drawn at each point. Defaults to (10, 10).
        title (str, optional): Figure title. Defaults to "Path preview".
        selected_rectangles (list | None, optional): Indices whose sampling
            fields are emphasized. ``None`` emphasizes all. Defaults to None.
        circle_diam (float | None, optional): Diameter of a circle drawn at each
            point; ``None`` draws no circle. Defaults to None.
    """
    x = path[:, 0]
    y = path[:, 1]
    field = Rectangle((0, 0), field[0], field[1])
    rectangle = Rectangle(
        (0, 0),
        bed.x_max,
        bed.y_max,
        edgecolor="green",
        facecolor="#00ff0010",
        linewidth=1,
    )
    plt.gca().add_patch(rectangle)
    plt.plot(x, y, marker="x")
    plt.axis("equal")
    ticks = np.arange(-25, bed.x_max - 10, 25)
    plt.xticks(ticks)
    plt.yticks(ticks)
    plt.grid(linestyle="--", linewidth=0.7, alpha=0.7)
    plt.xlim(bed.x_min - 10, bed.x_max + 10)
    plt.ylim(bed.y_min - 10, bed.y_max + 10)
    plt.xlabel("x axis")
    plt.ylabel("y axis")
    plt.title(title)
    if labels:
        for idx, (x_pos, y_pos) in enumerate(zip(x, y)):
            plt.text(
                x_pos,
                y_pos,
                str(idx + 1),
                fontsize=10,
                color="gray",
                ha="right",
                va="bottom",
            )
            if selected_rectangles is None or idx + 1 in selected_rectangles:
                f = Rectangle(
                    (x_pos - field.get_width() / 2, y_pos - field.get_height() / 2),
                    field.get_width(),
                    field.get_height(),
                    edgecolor="red",
                    facecolor="none",
                    linewidth=0.25 if selected_rectangles is None else 2,
                )
                plt.gca().add_patch(f)
            if circle_diam is not None:
                c = Circle(
                    xy=(x_pos, y_pos),
                    radius=circle_diam / 2,
                    edgecolor="green",
                    facecolor="none",
                    linewidth=1,
                )
                plt.gca().add_patch(c)


def plot_height(ax, z: float = 0):
    """Draw a single vertical bar showing the current Z height.

    Args:
        ax (matplotlib.axes.Axes): Axes to draw the height bar on.
        z (float, optional): Current Z value to display. Defaults to 0.
    """
    ax.bar(["z"], [z], width=0.5)
    ax.set_ylim(bed.z_min, bed.z_max)
    ax.set_yticks([])


def plot_path_status(
    path: np.ndarray | None = None,
    title="Path status",
    circle_diam: float | None = None,
    highlighted_indexes: int | list | None = None,
    z: float = 0,
):
    """Render a path-status figure with a path plot and a height gauge.

    Args:
        path (np.ndarray | None, optional): ``(N, 2)`` array of ``(x, y)``
            positions to plot; ``None`` yields an empty path. Defaults to None.
        title (str, optional): Title for the path axes. Defaults to
            "Path status".
        circle_diam (float | None, optional): Diameter of a circle drawn at each
            point; ``None`` draws no circle. Defaults to None.
        highlighted_indexes (int | list | None, optional): Index or indices to
            highlight on the path. Defaults to None.
        z (float, optional): Current Z height shown in the gauge. Defaults to 0.

    Returns:
        matplotlib.figure.Figure: The constructed figure.
    """
    fig = Figure(figsize=(4.8, 4))
    ax_path, ax_height = fig.subplots(nrows=1, ncols=2, width_ratios=(0.9, 0.1))
    plot_height(ax_height, z)
    ax_path.add_patch(
        Rectangle(
            (0, 0),
            bed.x_max,
            bed.y_max,
            edgecolor="green",
            facecolor="#00ff0005",
            linewidth=1,
        )
    )
    ax_path.set_xticks([])
    ax_path.set_yticks([])
    ax_path.set_xlim(bed.x_min, bed.x_max)
    ax_path.set_ylim(bed.y_min, bed.y_max)
    ax_path.set_xlabel("x axis")
    ax_path.set_ylabel("y axis")
    ax_path.set_title(title)
    if path is None:
        return fig
    x = path[:, 0]
    y = path[:, 1]
    ax_path.plot(x, y, marker=".")
    for idx, (x_pos, y_pos) in enumerate(zip(x, y)):
        if highlighted_indexes is None:
            facecolor = "none"
        elif isinstance(highlighted_indexes, list):
            facecolor = "lightgreen" if idx in highlighted_indexes else "none"
        else:
            facecolor = (
                "white"
                if idx < highlighted_indexes
                else "lightgreen" if highlighted_indexes == idx else "lightblue"
            )
        if circle_diam is not None:
            ax_path.add_patch(
                Circle(
                    xy=(x_pos, y_pos),
                    radius=circle_diam / 2,
                    edgecolor="green",
                    facecolor=facecolor,
                    linewidth=1,
                )
            )

    return fig


def plot_discs_status(
    path: np.ndarray,
    good_discs,
    bad_discs,
    highlighted_indexes: list = [],
    title="Disc status",
    circle_diam: float = 17,
    z: float = 0,
):
    """Render a disc-status figure color-coding good, bad, and highlighted discs.

    Args:
        path (np.ndarray): ``(N, 2)`` array of ``(x, y)`` positions.
        good_discs (list): Indices of discs considered good.
        bad_discs (list): Indices of discs considered bad.
        highlighted_indexes (list, optional): Indices emphasized in blue.
            Defaults to an empty list.
        title (str, optional): Title for the path axes. Defaults to
            "Disc status".
        circle_diam (float, optional): Diameter of the disc circle. Defaults to
            17.
        z (float, optional): Current Z height shown in the gauge. Defaults to 0.

    Returns:
        matplotlib.figure.Figure: The constructed figure.
    """
    fig = Figure(figsize=(4.8, 4))
    ax_path, ax_height = fig.subplots(nrows=1, ncols=2, width_ratios=(0.9, 0.1))
    plot_height(ax_height, z)
    ax_path.add_patch(
        Rectangle(
            (0, 0),
            bed.x_max,
            bed.y_max,
            edgecolor="green",
            facecolor="#00ff0005",
            linewidth=1,
        )
    )
    ax_path.set_xticks([])
    ax_path.set_yticks([])
    ax_path.set_xlim(bed.x_min, bed.x_max)
    ax_path.set_ylim(bed.y_min, bed.y_max)
    ax_path.set_xlabel("x axis")
    ax_path.set_ylabel("y axis")
    ax_path.set_title(title)
    if path is None:
        return fig
    x = path[:, 0]
    y = path[:, 1]
    ax_path.plot(x, y, marker=".")
    for idx, (x_pos, y_pos) in enumerate(zip(x, y)):
        ax_path.add_patch(
            Circle(
                xy=(x_pos, y_pos),
                radius=circle_diam / 2,
                edgecolor="blue",
                facecolor=(
                    "blue"
                    if idx in highlighted_indexes
                    else (
                        "green"
                        if idx in good_discs
                        else "red" if idx in bad_discs else "lavender"
                    )
                ),
                linewidth=1,
            )
        )

    return fig


def get_extremes(positions):
    """Return the four corner extremes of a set of positions, sorted by Y.

    Args:
        positions (iterable): Iterable of ``(x, y)`` pairs.

    Returns:
        list: Four pandas rows — the minimum-X point (lowest Y), minimum-X point
        (highest Y), maximum-X point (highest Y), and maximum-X point (lowest Y).
    """
    df_pos = pd.DataFrame(positions, columns=["x", "y"])
    df_min_x = df_pos[df_pos.x == df_pos.x.min()].sort_values("y")
    df_max_x = df_pos[df_pos.x == df_pos.x.max()].sort_values("y")
    return [df_min_x.iloc[0], df_min_x.iloc[-1], df_max_x.iloc[-1], df_max_x.iloc[0]]
