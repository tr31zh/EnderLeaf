from enum import Enum


class ImageMergeMode(Enum):
    MIN = "min"
    MAX = "max"
    AVG = "avg"
    MEDIAN = "median"


class ImageMergeMethod(Enum):
    RGB = ("rgb", [ImageMergeMode.MIN, ImageMergeMode.MIN, ImageMergeMode.MIN])
    HSV = ("hsv", [ImageMergeMode.MEDIAN, ImageMergeMode.MEDIAN, ImageMergeMode.MIN])
    LAB = ("lab", [ImageMergeMode.MIN, ImageMergeMode.MEDIAN, ImageMergeMode.MEDIAN])
    YUV = ("yuv", [ImageMergeMode.MIN, ImageMergeMode.MEDIAN, ImageMergeMode.MEDIAN])
    YCrCb = (
        "ycrcb",
        [ImageMergeMode.MIN, ImageMergeMode.MEDIAN, ImageMergeMode.MEDIAN],
    )


class MonotonicDirection(Enum):
    INCREASING = "INCREASING"
    DECREASING = "DECREASING"


class PredictionMode(Enum):
    CLASSIFICATION = "CLASSIFICATION"
    REGRESSION = "REGRESSION"
    ORDINAL_REGRESSION = "ORDINAL_REGRESSION"

    @staticmethod
    def to_exp_name(pm, suffix):
        return f"{suffix}_{pm.value}"


class ModelBackbone(str, Enum):
    SWIN_T_224 = "swin_tiny_patch4_window7_224"
    MAXVIT_B_224 = "maxvit_rmlp_base_rw_224.sw_in12k"
    MAXVIT_B_348 = "maxvit_rmlp_base_rw_384.sw_in12k_ft_in1k"


class LogPrintMode(Enum):
    SKIP = None
    PRINT = "print"
    PPRINT = "pprint"
    LOG = "log"
