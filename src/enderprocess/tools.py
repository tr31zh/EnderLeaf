import time
import logging
from functools import wraps
from dataclasses import dataclass
from datetime import datetime as dt

from rich.pretty import pprint
import cv2

from src.enderprocess.consts import TIME_FORMAT
from src.enderprocess.enums import LogPrintMode


def lcl_print(out_str: str, log_print_mode:LogPrintMode= LogPrintMode.LOG):
    match log_print_mode:
        case LogPrintMode.SKIP:
            pass
        case LogPrintMode.PRINT:
            print(out_str)
        case LogPrintMode.PPRINT:
            pprint(out_str)
        case LogPrintMode.LOG:
            logging.info(out_str)


def timeit(func):
    @wraps(func)
    def timeit_wrapper(*args, **kwargs):
        start_time = time.perf_counter()
        result = func(*args, **kwargs)
        print(
            f"Function {func.__name__} Took {time.perf_counter() - start_time:.2f} seconds"
        )
        return result

    return timeit_wrapper


def format_datetime(t=None, time_format=TIME_FORMAT):
    return dt.now().strftime(time_format) if t is None else t.strftime(time_format)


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
