from pathlib import Path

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
PT_DI_SAM_MASKS = PT_DI_IMAGES.joinpath("sam_masks")
PT_DI_MASKS = PT_DI_IMAGES.joinpath("masks")
PT_DI_SEGMENTED = PT_DI_IMAGES.joinpath("segmented")
PT_DI_NATURALIST = PT_DI_IMAGES.joinpath("inaturalist")

PT_DI_CSVS = PT_DATAIN.joinpath("csv")
PT_DI_EXCELS = PT_DATAIN.joinpath("excels")

PT_DO_IMAGES = PT_DATAOUT.joinpath("images")
PT_DO_PLATES = PT_DO_IMAGES.joinpath("plates")
PT_DO_CSVS = PT_DATAOUT.joinpath("csv")

PT_TMP_CHECKPOINT = PT_TMP.joinpath("checkpoints")
PT_TMP_CHK_IGNITE = PT_TMP_CHECKPOINT.joinpath("ignite")
TMP_IGNITE_CHKPT_NAME = "best_ignite_chkpt.pt"

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406])
IMAGENET_STD = np.array([0.229, 0.224, 0.225])

TIME_FORMAT = "%Y%m%d%H%M%S"

# Standard colors
C_BLACK = (0, 0, 0)
C_BLUE = (255, 0, 0)[::-1]
C_BLUE_VIOLET = (226, 43, 138)[::-1]
C_CABIN_BLUE = (209, 133, 67)[::-1]
C_CYAN = (255, 255, 0)[::-1]
C_DIM_GRAY = (105, 105, 105)[::-1]
C_FUCHSIA = (255, 0, 255)[::-1]
C_GREEN = (0, 128, 0)[::-1]
C_LIGHT_STEEL_BLUE = (222, 196, 176)[::-1]
C_LIME = (0, 255, 0)[::-1]
C_MAROON = (0, 0, 128)[::-1]
C_ORANGE = (80, 127, 255)[::-1]
C_PURPLE = (128, 0, 128)[::-1]
C_RED = (0, 0, 255)[::-1]
C_SILVER = (192, 192, 192)[::-1]
C_TEAL = (128, 128, 0)[::-1]
C_YELLOW = (0, 255, 255)[::-1]
C_WHITE = (255, 255, 255)
C_BROWN = (42, 42, 165)[::-1]
C_SIENNA = (45, 82, 160)[::-1]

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

METABOLITES_FULL = [
    "CER_002_Ceramide2",
    "CER_003_Ceramide3",
    "CER_004_Ceramide4",
    "GL_001_DEPG",
    # "CER_MAX",
    # "ALL_MAX",
]
METABOLITES_SHORT = [
    "CER_2",
    "CER_3",
    "CER_4",
    "GL_1",
    # "CER_MAX",
    # "ALL_MAX",
]
