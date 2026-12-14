from pathlib import Path

import numpy as np

# MARK: Colors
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
C_SIENNA = (45, 82, 160)[::-1]
C_SILVER = (192, 192, 192)[::-1]
C_TEAL = (128, 128, 0)[::-1]
C_YELLOW = (0, 255, 255)[::-1]
C_WHITE = (255, 255, 255)
C_BROWN = (42, 42, 165)[::-1]

# Colorblind safe colors
C_CBF_GREEN = (115, 158, 0)[::-1]
C_CBF_RED = (0, 94, 213)[::-1]
C_CBF_BLUE = (178, 114, 0)[::-1]

# Color spaces
COLOR_SPACES = {
    "rgb": ["r", "g", "b"],
    "hsv": ["h", "s", "v"],
    "yiq": ["y", "i", "q"],
    "lab": ["l", "a", "b"],
    "yuv": ["y", "u", "v"],
    "ycrcb": ["y", "cr", "cb"],
}

# MARK: Times
TIME_FORMAT = "%Y%m%d%H%M%S"
PRECISE_TIME_FORMAT = "%Y%m%d%H%M%S%f"
DEFAULT_DATETIME_FORMAT = "%Y-%m-%d %H:%M:%S"
DEFAULT_DATE_FORMAT = "%Y-%m-%d"
DEFAULT_TIME_FORMAT = "%H:%M:%S"

# MARK: Focus methods
FM_BREN = "BREN"
FM_FFTE = "FFTE"
FM_GLVA = "GLVA"
FM_GLVN = "GLVN"
FM_GRAE = "GRAE"
FM_GRAT = "GRAT"
FM_GRAS = "GRAS"
FM_LAPE = "LAPE"
FM_LAPM = "LAPM"
FM_LAPM = "LAPM"
FM_LAPV = "LAPV"
FM_LAPD = "LAPD"
FM_SFRQ = "SFRQ"
FM_TENG = "TENG"
FM_TENV = "TENV"
FM_VOLA = "VOLA"
FM_METHODS = [
    FM_BREN,
    # FM_FFTE,
    # FM_GLVA,
    # FM_GLVN,
    # FM_GRAE,
    FM_GRAS,
    FM_GRAT,
    FM_LAPD,
    FM_LAPE,
    FM_LAPM,
    FM_LAPV,
    FM_SFRQ,
]

# MARK: Variables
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
]
METABOLITES_SHORT = ["CER_2", "CER_3", "CER_4", "GL_1"]

# MARK: Paths

# EnderLeaf
PT_ROOT = Path(__file__).parent.parent.parent.resolve()
PT_APPS = PT_ROOT.joinpath("apps")
PT_ADDONS = PT_ROOT.joinpath("addons")
PT_CONF = PT_ADDONS.joinpath("conf")
PT_ADDRESSES = PT_CONF.joinpath("addresses.json")

# Data
PT_EXP_DATA = PT_ROOT.joinpath("experiment_data")
# Node output
PT_NODE_OUTPUT = PT_EXP_DATA.joinpath("node_output")
# Received
PT_NODE_RECEIVED = PT_EXP_DATA.joinpath("received")
PT_NR_IMAGES = PT_NODE_RECEIVED.joinpath("images")
PT_NR_METADATA = PT_NODE_RECEIVED.joinpath("metadata")
# Validated
PT_NODE_VALIDATED = PT_EXP_DATA.joinpath("validated")
PT_NV_IMAGES = PT_NODE_VALIDATED.joinpath("images")
PT_NV_METADATA = PT_NODE_VALIDATED.joinpath("metadata")
# Processed
PT_NODE_PROCESSED = PT_EXP_DATA.joinpath("processed")
PT_NP_IMAGES = PT_NODE_PROCESSED.joinpath("images")
PT_NP_METADATA = PT_NODE_PROCESSED.joinpath("metadata")

# EnderProcess
PT_NO_IMAGES = PT_NODE_OUTPUT.joinpath("images")
PT_NO_METADATA = PT_NODE_OUTPUT.joinpath("metadata")

PT_DATASETS = PT_ROOT.joinpath("datasets")
PT_TMP = PT_ROOT.joinpath("temp")
PT_CHECKPOINTS = PT_ROOT.joinpath("checkpoints")

PT_DS_IMAGES = PT_DATASETS.joinpath("images")
PT_DS_CROPPED = PT_DS_IMAGES.joinpath("cropped")
PT_DS_SAM_MASKS = PT_DS_IMAGES.joinpath("sam_masks")
PT_DS_MASKS = PT_DS_IMAGES.joinpath("masks")
PT_DS_SEGMENTED = PT_DS_IMAGES.joinpath("segmented")
PT_DS_NATURALIST = PT_DS_IMAGES.joinpath("inaturalist")

PT_DS_CSVS = PT_DATASETS.joinpath("csv")
PT_DS_EXCELS = PT_DATASETS.joinpath("excels")

PT_TMP_CHECKPOINT = PT_TMP.joinpath("checkpoints")
PT_TMP_CHK_IGNITE = PT_TMP_CHECKPOINT.joinpath("ignite")
TMP_IGNITE_CHKPT_NAME = "best_ignite_chkpt.pt"

# MARK: Other
MIN_HD_SPACE = 8
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406])
IMAGENET_STD = np.array([0.229, 0.224, 0.225])
