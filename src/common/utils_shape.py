from dataclasses import dataclass

import cv2

@dataclass
class Circle:
    x: float
    y: float
    r: float

    def __repr__(self):
        """Return a compact string of the circle's centre and radius."""
        return f"cx:{self.cx}|cy:{self.cy}|r:{self.r}"

    def draw(self, image, color, thickness):
        """Draw the circle onto an OpenCV image.

        Args:
            image (np.ndarray): Image to draw on.
            color (tuple): Circle color.
            thickness (int): Circle line thickness.

        Returns:
            np.ndarray: The image with the circle drawn.
        """
        return cv2.circle(
            image, (int(self.x), int(self.y)), int(self.r), color, thickness
        )


@dataclass
class Rectangle:
    top: int | None = None
    bottom: int | None = None
    left: int | None = None
    right: int | None = None

    def __repr__(self):
        """Return a compact string of the rectangle's bounds."""
        return (
            f"left:{self.left}|right:{self.right}|top:{self.top}|bottom:{self.bottom}"
        )

    @classmethod
    def from_circle(cls, circle, ensure_bound: bool = False):
        """Build a rectangle inscribing a circle.

        Args:
            circle (tuple): Circle as (cx, cy, r).
            ensure_bound (bool, optional): Clamp the top/left so they stay >= 0.
                Defaults to False.

        Returns:
            Rectangle: The inscribed rectangle.
        """
        cx, cy, r = circle
        return (
            cls(max(0, cy - r), cy + r, max(0, cx - r), cx + r)
            if ensure_bound is True
            else cls(cy - r, cy + r, cx - r, cx + r)
        )

    def empty(self) -> bool:
        """Report whether any bound is unset or the rectangle is degenerate.

        Returns:
            bool: True if the rectangle is missing a bound or has zero/negative
                extent.
        """
        return (
            self.top is None
            or self.bottom is None
            or self.left is None
            or self.right is None
            or self.top >= self.bottom
            or self.left >= self.right
        )

    def shrink(self, new_width, new_height):
        """Return a rectangle centred on this one with the given size.

        Args:
            new_width (float): Width of the returned rectangle.
            new_height (float): Height of the returned rectangle.

        Returns:
            Rectangle: A new rectangle centred at (cx, cy).
        """
        return self.__class__(
            top=self.cy - new_height / 2,
            bottom=self.cy + new_height / 2,
            left=self.cx - new_width / 2,
            right=self.cx + new_width / 2,
        )

    def ensure_int(self):
        """Return a copy of the rectangle with integer bounds.

        Returns:
            Rectangle: A new rectangle with all bounds rounded to ints.
        """
        return self.__class__(
            top=int(round(self.top)),
            bottom=int(round(self.bottom)),
            left=int(round(self.left)),
            right=int(round(self.right)),
        )

    def to_cv(self, image, color, thickness):
        """Draw the rectangle onto a copy of an OpenCV image.

        Args:
            image (np.ndarray): Image to draw on (copied before drawing).
            color (tuple): Rectangle color.
            thickness (int): Line thickness.

        Returns:
            np.ndarray: The copied image with the rectangle drawn.
        """
        return cv2.rectangle(
            image.copy(),
            (self.left, self.top),
            (self.right, self.bottom),
            color,
            thickness,
        )

    @property
    def width(self):
        """Return the rectangle's width."""
        return self.right - self.left

    @property
    def height(self):
        """Return the rectangle's height."""
        return self.bottom - self.top

    @property
    def cx(self):
        """Return the x-coordinate of the rectangle's centre."""
        return self.left + self.width / 2

    @property
    def cy(self):
        """Return the y-coordinate of the rectangle's centre."""
        return self.top + self.height / 2