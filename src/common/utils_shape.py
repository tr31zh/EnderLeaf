from dataclasses import dataclass

import cv2

@dataclass
class Circle:
    x: float
    y: float
    r: float

    def __repr__(self):
        return f"cx:{self.cx}|cy:{self.cy}|r:{self.r}"

    def draw(self, image, color, thickness):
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
        return (
            f"left:{self.left}|right:{self.right}|top:{self.top}|bottom:{self.bottom}"
        )

    @classmethod
    def from_circle(cls, circle, ensure_bound: bool = False):
        cx, cy, r = circle
        return (
            cls(max(0, cy - r), cy + r, max(0, cx - r), cx + r)
            if ensure_bound is True
            else cls(cy - r, cy + r, cx - r, cx + r)
        )

    def empty(self) -> bool:
        return (
            self.top is None
            or self.bottom is None
            or self.left is None
            or self.right is None
            or self.top >= self.bottom
            or self.left >= self.right
        )

    def shrink(self, new_width, new_height):
        return self.__class__(
            top=self.cy - new_height / 2,
            bottom=self.cy + new_height / 2,
            left=self.cx - new_width / 2,
            right=self.cx + new_width / 2,
        )

    def ensure_int(self):
        return self.__class__(
            top=int(round(self.top)),
            bottom=int(round(self.bottom)),
            left=int(round(self.left)),
            right=int(round(self.right)),
        )

    def to_cv(self, image, color, thickness):
        return cv2.rectangle(
            image.copy(),
            (self.left, self.top),
            (self.right, self.bottom),
            color,
            thickness,
        )

    @property
    def width(self):
        return self.right - self.left

    @property
    def height(self):
        return self.bottom - self.top

    @property
    def cx(self):
        return self.left + self.width / 2

    @property
    def cy(self):
        return self.top + self.height / 2