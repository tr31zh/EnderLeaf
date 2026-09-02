from pathlib import Path
from enum import Enum

import numpy as np

PT_ROOT = Path(__file__).parent.parent.resolve()
PT_ENDERLEAF = PT_ROOT.parent.joinpath("EnderLeaf")

PT_RAW = PT_ENDERLEAF.joinpath("output")
PT_RAW_IMAGES = PT_RAW.joinpath("images")
PT_RAW_DATA = PT_RAW.joinpath("job_data")

PT_DATAIN = PT_ROOT.joinpath("data_in")
PT_DATAOUT = PT_ROOT.joinpath("data_out")
PT_TMP = PT_ROOT.joinpath("temp")
PT_CHECKPOINTS = PT_ROOT.joinpath("checkpoints")

PT_DI_IMAGES = PT_DATAIN.joinpath("images")
PT_DI_CROPPED = PT_DI_IMAGES.joinpath("cropped")
PT_DI_MASKS = PT_DI_IMAGES.joinpath("masks")
PT_DI_SEGMENTED = PT_DI_IMAGES.joinpath("segmented")
PT_DI_NATURALIST = PT_DI_IMAGES.joinpath("inaturalist")

PT_DI_CSVS = PT_DATAIN.joinpath("csv")
PT_DI_EXCELS = PT_DATAIN.joinpath("excels")

PT_DO_CHECKPOINTS = PT_DATAOUT.joinpath("checkpoints")
PT_DO_CHKPT_IGNITE = PT_DO_CHECKPOINTS.joinpath("ignite")
PT_DO_CHKPT_MLFLOW = PT_DO_CHECKPOINTS.joinpath("mlflow")
PT_DO_CHKPT_MLFLOW_TEST = PT_DO_CHECKPOINTS.joinpath("mlflow_test")

PT_DO_IMAGES = PT_DATAOUT.joinpath("images")
PT_DO_PLATES = PT_DO_IMAGES.joinpath("plates")

PT_TMP_SEQUENCE = PT_TMP.joinpath("sequence")
PT_TMP_CHECKPOINT = PT_TMP.joinpath("checkpoints")
PT_TMP_CHK_IGNITE = PT_TMP_CHECKPOINT.joinpath("ignite")
PT_TMP_DATASET = PT_TMP.joinpath("dataset")
TMP_IGNITE_CHKPT_NAME = "best_ignite_chkpt.pt"

LOG_PRINT_MODE: str | None = "log"

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406])
IMAGENET_STD = np.array([0.229, 0.224, 0.225])

TIME_FORMAT = "%Y%m%d%H%M%S"

# Colorblind safe colors
C_CBF_GREEN = (115, 158, 0)[::-1]
C_CBF_RED = (0, 94, 213)[::-1]
C_CBF_BLUE = (178, 114, 0)[::-1]
C_BLACK = (0, 0, 0)

COLOR_SPACES = {
    "rgb": ["r", "g", "b"],
    "hsv": ["h", "s", "v"],
    "yiq": ["y", "i", "q"],
    "lab": ["l", "a", "b"],
    "yuv": ["y", "u", "v"],
    "ycrcb": ["y", "cr", "cb"],
}

TIME_FORMAT = "%Y%m%d%H%M%S"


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


ODD_NUMBERS = [1, 3, 5, 7, 9]
NEEDED_COLUMNS = ["photo", "oiv", "s", "sq", "n", "fn", "tn", "ligne", "colonne"]
RENAMED_COLUMNS = [
    "experiment",
    "inoc",
    "plaque",
    "sheet",
    "ligne",
    "colonne",
    "image_name",
    "oiv",
    "sporulation",
    "surface_necrosee",
    "necrose",
    "densite_sporulation",
    "taille_necrose",
]
