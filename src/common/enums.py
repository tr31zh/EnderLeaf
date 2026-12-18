from enum import Enum
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split

# MARK: Enderlights


class CardinalPoint(Enum):
    """Cardinal directions for light positioning"""

    NORTH = "NORTH"
    EAST = "EAST"
    SOUTH = "SOUTH"
    WEST = "WEST"


# MARK: EnderLeaf
class FocusMode(Enum):
    """Modes for adjusting the camera focus"""

    MANUAL = "MANUAL"
    HUNT = "HUNT"
    AUTO = "AUTO"


class CropMode(Enum):
    """Modes for image cropping and visualization"""

    CROP = "Cropped image"
    LINES = "Crop lines"
    IGNORE = "Ignore"


class CameraState(Enum):
    """Operational states of the camera"""

    IDLE = "idle"
    VIDEO = "video"
    STILL = "still"
    SIMULATION = "simulation"


class ELStatus(Enum):
    """General system status of EnderLeaf"""

    IDLE = "Idle"
    JOB_IN_PROGRESS = "Job in progress"
    STOP_REQUESTED = "Stop requested"


class ImageMergeMode(Enum):
    """Aggregation modes for merging multiple images"""

    MIN = "min"
    MAX = "max"
    AVG = "avg"
    MEDIAN = "median"


class ImageMergeMethod(Enum):
    """Color-space specific merge methods mapping a color space to its channel merge modes"""

    RGB = ("rgb", [ImageMergeMode.MIN, ImageMergeMode.MIN, ImageMergeMode.MIN])
    HSV = ("hsv", [ImageMergeMode.MEDIAN, ImageMergeMode.MEDIAN, ImageMergeMode.MIN])
    LAB = ("lab", [ImageMergeMode.MIN, ImageMergeMode.MEDIAN, ImageMergeMode.MEDIAN])
    YUV = ("yuv", [ImageMergeMode.MIN, ImageMergeMode.MEDIAN, ImageMergeMode.MEDIAN])
    YCrCb = (
        "ycrcb",
        [ImageMergeMode.MIN, ImageMergeMode.MEDIAN, ImageMergeMode.MEDIAN],
    )


# Each entry is one lighting configuration: the list of CardinalPoint quarters of
# the LED ring to illuminate. The order is OFF, FULL, then the single-quadrant
# (one-fourth), two-quadrant (two-fourths), and three-quadrant (three-fourths)
# configurations that LightsCycle groups below.
LIGHTS_CONF = [
    [],
    [CardinalPoint.EAST, CardinalPoint.NORTH, CardinalPoint.WEST, CardinalPoint.SOUTH],
    [CardinalPoint.NORTH],
    [CardinalPoint.WEST],
    [CardinalPoint.SOUTH],
    [CardinalPoint.EAST],
    [CardinalPoint.NORTH, CardinalPoint.WEST],
    [CardinalPoint.WEST, CardinalPoint.SOUTH],
    [CardinalPoint.SOUTH, CardinalPoint.EAST],
    [CardinalPoint.EAST, CardinalPoint.NORTH],
    [CardinalPoint.NORTH, CardinalPoint.WEST, CardinalPoint.SOUTH],
    [CardinalPoint.EAST, CardinalPoint.WEST, CardinalPoint.SOUTH],
    [CardinalPoint.EAST, CardinalPoint.NORTH, CardinalPoint.SOUTH],
    [CardinalPoint.EAST, CardinalPoint.NORTH, CardinalPoint.WEST],
]
LEN_LIGHTS_CONF = len(LIGHTS_CONF)


class LightsCycle(Enum):
    """Predefined lighting patterns"""

    OFF = [LIGHTS_CONF[0]]
    FULL = [LIGHTS_CONF[1]]
    ONE_FOURTH = [LIGHTS_CONF[2], LIGHTS_CONF[3], LIGHTS_CONF[4], LIGHTS_CONF[5]]
    TWO_FOURTHS = [LIGHTS_CONF[6], LIGHTS_CONF[7], LIGHTS_CONF[8], LIGHTS_CONF[9]]
    THREE_FOURTHS = [LIGHTS_CONF[10], LIGHTS_CONF[11], LIGHTS_CONF[12], LIGHTS_CONF[13]]


class MsgType(str, Enum):
    """Types of messages sent between system nodes"""

    PROGRESS = "PROGRESS".lower()
    RESULT = "RESULT".lower()
    IMAGE = "IMAGE".lower()
    MESSAGE = "MESSAGE".lower()
    PROBLEM = "PROBLEM".lower()
    FOCUS_PLOT = "FOCUS_PLOT".lower()
    POSITION_PLOT = "POSITION_PLOT".lower()
    CONFIG_DATA = "CONFIG_DATA".lower()
    POSITION_DATA = "POSITION_DATA".lower()


class LogLevel(str, Enum):
    """Logging levels with conversion utilities to/from integers"""

    DEBUG = "debug"
    INFO = "info"
    WARNING = "warning"
    EXCEPTION = "exception"
    ERROR = "error"
    CRITICAL = "critical"

    @staticmethod
    def log_level_to_int(log_level) -> int:
        """Convert a LogLevel enum to its corresponding integer value

        Args:
            log_level (LogLevel): The log level to convert.

        Returns:
            int: The integer value for the log level.
        """
        match log_level:
            case LogLevel.DEBUG:
                return 10
            case LogLevel.INFO:
                return 20
            case LogLevel.WARNING:
                return 30
            case LogLevel.EXCEPTION:
                return 40
            case LogLevel.ERROR:
                return 50
            case LogLevel.CRITICAL:
                return 60
            case _:
                raise NotImplementedError(f"Unknown log level: {log_level}")

    @staticmethod
    def int_to_log_level(value: int):
        """Convert an integer value back to its corresponding LogLevel enum

        Args:
            value (int): The integer log-level value to convert.

        Returns:
            LogLevel: The matching log level.
        """
        match value:
            case 10:
                return LogLevel.DEBUG
            case 20:
                return LogLevel.INFO
            case 30:
                return LogLevel.WARNING
            case 40:
                return LogLevel.EXCEPTION
            case 50:
                return LogLevel.ERROR
            case 60:
                return LogLevel.CRITICAL
            case _:
                raise NotImplementedError(f"Unknown log level: {value}")


class LaunchOptons(str, Enum):
    """Options available when launching a job"""

    PRECISE_FOCUS = "Precise focus"
    SWITCH_STATE = "Switch camera state"
    CENTER_OL = "Center on leaf"


class ControllerCommands(str, Enum):
    """Commands that can be sent to the system controller"""

    START = "Start"
    STOP = "Stop"
    PING = "Ping"
    IDENTIFY = "Identify"
    CAPTURE_STILL = "Capture still"
    FOCUS_AUTO = "Autofocus"
    FOCUS_CLOSE = "Focus close"
    FOCUS_FAR = "Focus far"
    CONNECT_PRINTER = "Connect printer"
    GO_HOME = "Go Home"
    GO_IDLE = "Go Idle"
    GO_PARK = "Go park"
    CENTER_ON_QR_CODE = "Center on QR code"
    CHECK_CORNERS = "Check corners"
    TOGGLE_LIGHTS = "Toggle lights"
    CYCLE_LIGHTS = "Cycle lights"
    MOVE_TO = "Move to"
    GET_CONFIG = "Get config"


class NodeViewOption(str, Enum):
    """View options for the node interface"""

    IMAGE = "Image"
    PLOT_POSITION = "Position"
    PLOT_FOCUS = "Focus"
    CONFIG = "Config"
    FILE_TRANFER = "File transfer"


class FileTransferStatus(str, Enum):
    """Status options for the file transfer task"""

    ACTIVE = "File tranfer in progress"
    PAUSED = "File transfer paused"
    STOP_REQUESTED = "Stopping file transfer tasks"
    STOPPED = "All transfers stopped"


# MARK: Ender¨Process


class ExpStatus(Enum):
    FINISHED = "FINISHED"
    RUNNING = "RUNNING"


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


class MorphOp(Enum):
    NONE = "NONE"
    ERODE = "ERODE"
    DILATE = "DILATE"
    OPEN = "OPEN"
    CLOSE = "CLOSE"


class LossFn(Enum):
    MSE = "MSE"
    RMSE = "RMSE"
    MAE = "MAE"


class PredictionMode(Enum):
    """Available prediction modes"""

    CLASSIFICATION = "CLASSIFICATION"
    """Classification mode"""
    REGRESSION = "REGRESSION"
    """Regression with compressed values"""
    FULL_RANGE_REGRESSION = "FULL_RANGE_REGRESSION"
    """Regression with compressed values"""
    ORDINAL_REGRESSION = "ORDINAL_REGRESSION"
    """Ordinal regression mode"""

    def to_exp_name(self, suffix):
        """Build an experiment name from a suffix and this mode.

        Args:
            suffix (str): Experiment name prefix.

        Returns:
            str: The combined experiment name, '<suffix>_<mode>'.
        """
        return f"{suffix}_{self.value}"


class ModelBackbone(str, Enum):
    SWIN_T_224 = "swin_tiny_patch4_window7_224"
    MAXVIT_B_224 = "maxvit_rmlp_base_rw_224.sw_in12k"
    MAXVIT_B_384 = "maxvit_rmlp_base_rw_384.sw_in12k_ft_in1k"
    RESNET18 = "resnet18"
    RESNET50 = "resnet50"
    EFFNET_B5_SW = "efficientnet_b5.sw_in12k_ft_in1k"
    MOBILNET_V4_HYB_MED = "mobilenetv4_hybrid_medium.ix_e550_r384_in1k"
    MOBILNET_V4_CONV_LARGE = "mobilenetv4_conv_aa_large.e230_r448_in12k_ft_in1k"

    @property
    def image_size(self) -> int:
        """Return the input image size this backbone expects."""
        match self:
            case ModelBackbone.MOBILNET_V4_CONV_LARGE:
                return 544
            case ModelBackbone.EFFNET_B5_SW | ModelBackbone.MOBILNET_V4_HYB_MED:
                return 448
            case (
                ModelBackbone.SWIN_T_224
                | ModelBackbone.MAXVIT_B_224
                | ModelBackbone.RESNET18
                | ModelBackbone.RESNET50
            ):
                return 224
            case ModelBackbone.MAXVIT_B_384:
                return 384
            case _:
                raise NotImplementedError(f"Unknown backend '{self}'")


class LogPrintMode(Enum):
    SKIP = None
    """Ignore instruction"""
    PRINT = "print"
    """Use default print statement"""
    PPRINT = "pprint"
    """Use pretty print statement"""
    LOG = "log"
    """Log instead of printing"""


class VarMode(Enum):
    SOURCE = "SOURCE"
    """Identical to source"""
    COMPRESSED = "COMPRESSED"
    """Discrete values without gaps"""
    CONTINUOUS = "CONTINUOUS"
    """Continuous values without gaps"""
    CONTINUOUS_AS_SOURCE = "CONTINUOUS_AS_SOURCE"
    """Source tranformed into floating values"""
    SCALED_TO_ONE = "SCALED_TO_ONE"
    """Scaled to 1"""
    LOG = "LOG"
    """Transform using log"""


class PredictedVariable(Enum):
    OIV = "oiv"
    SPORULATION = "sporulation"
    DENSITE_SPORULATION = "densite_sporulation"
    NECROSE = "necrose"
    TAILLE_NECROSE = "taille_necrose"
    SURFACE_NECROSE = "surface_necrosee"
    DPI = "dpi"

    def short(self):
        """Return the short column abbreviation for this variable."""
        match self:
            case PredictedVariable.OIV:
                return "o"
            case PredictedVariable.SPORULATION:
                return "s"
            case PredictedVariable.DENSITE_SPORULATION:
                return "ds"
            case PredictedVariable.NECROSE:
                return "n"
            case PredictedVariable.TAILLE_NECROSE:
                return "tn"
            case PredictedVariable.SURFACE_NECROSE:
                return "sn"
            case PredictedVariable.DPI:
                return "d"
            case _:
                raise NotImplementedError(f"Unknown variable: {self}")

    @property
    def pred(self):
        """Return the name of this variable's prediction column."""
        return self.value + "_pred"

    @property
    def possible_values(self):
        """Return the discrete set of values this variable can take."""
        match self:
            case PredictedVariable.OIV:
                return [1, 3, 5, 7, 9]
            case PredictedVariable.SPORULATION | PredictedVariable.NECROSE:
                return [0, 1]
            case (
                PredictedVariable.DENSITE_SPORULATION
                | PredictedVariable.TAILLE_NECROSE
                | PredictedVariable.SURFACE_NECROSE
            ):
                return [1, 3, 5, 7, 9, 11]
            case PredictedVariable.DPI:
                return [1, 2, 3, 4, 5, 6, 7]
            case _:
                raise NotImplementedError(f"Unknown variable: {self}")

    def _scale_down(self, var):
        """Scale a source value of this variable down to the range 0-1.

        Args:
            var: Value(s) in the variable's source range.

        Returns:
            The value(s) scaled to 0-1.
        """
        match self:
            case PredictedVariable.OIV:
                return (var - 1) / 8
            case PredictedVariable.SPORULATION | PredictedVariable.NECROSE:
                return var
            case (
                PredictedVariable.DENSITE_SPORULATION
                | PredictedVariable.TAILLE_NECROSE
                | PredictedVariable.SURFACE_NECROSE
            ):
                return (var - 1) / 10
            case PredictedVariable.DPI:
                return var / 7
            case _:
                raise NotImplementedError(f"Unknown variable: {self}")

    def _scale_up(self, var, to_int: bool):
        """Scale a 0-1 value of this variable back up to its source range.

        Args:
            var: Value(s) scaled to 0-1.
            to_int (bool): Cast the result to int when True.

        Returns:
            The value(s) in the variable's source range.
        """
        match self:
            case PredictedVariable.OIV:
                result = var * 8 + 1
            case PredictedVariable.SPORULATION | PredictedVariable.NECROSE:
                result = var
            case (
                PredictedVariable.DENSITE_SPORULATION
                | PredictedVariable.TAILLE_NECROSE
                | PredictedVariable.SURFACE_NECROSE
            ):
                result = var * 10 + 1
            case PredictedVariable.DPI:
                result = var * 7
            case _:
                raise NotImplementedError(f"Unknown variable: {self}")
        return result.astype(int) if to_int is True else result

    def _compress(self, var, to_int: bool):
        """Compress a source value of this variable to a gapless discrete scale.

        Args:
            var: Value(s) in the variable's source range.
            to_int (bool): Cast the result to int when True.

        Returns:
            The compressed value(s).
        """
        match self:
            case (
                PredictedVariable.OIV
                | PredictedVariable.DENSITE_SPORULATION
                | PredictedVariable.TAILLE_NECROSE
                | PredictedVariable.SURFACE_NECROSE
            ):
                result = (var - 1) / 2
            case (
                PredictedVariable.SPORULATION
                | PredictedVariable.NECROSE
                | PredictedVariable.DPI
            ):
                result = var
            case _:
                raise NotImplementedError(f"Unknown variable: {self}")
        return result.astype(int) if to_int is True else result

    def _expand(self, var, to_int: bool):
        """Expand a compressed value of this variable back to its source range.

        Args:
            var: Compressed value(s).
            to_int (bool): Cast the result to int when True.

        Returns:
            The value(s) in the variable's source range.
        """
        match self:
            case (
                PredictedVariable.OIV
                | PredictedVariable.DENSITE_SPORULATION
                | PredictedVariable.TAILLE_NECROSE
                | PredictedVariable.SURFACE_NECROSE
            ):
                result = var * 2 + 1
            case (
                PredictedVariable.SPORULATION
                | PredictedVariable.NECROSE
                | PredictedVariable.DPI
            ):
                result = var
            case _:
                raise NotImplementedError(f"Unknown variable: {self}")
        return result.astype(int) if to_int is True else result

    def transform(self, var, src, dst: VarMode):
        """Transform a value of this variable from one mode to another.

        Args:
            var: Value(s) in the source mode.
            src (VarMode): Source variable mode.
            dst (VarMode): Destination variable mode.

        Returns:
            The value(s) in the destination mode.
        """
        match src:
            case VarMode.SOURCE:
                match dst:
                    case VarMode.SOURCE:
                        return var
                    case VarMode.CONTINUOUS_AS_SOURCE:
                        return var.astype(float)
                    case VarMode.COMPRESSED:
                        return self._compress(var, to_int=True)
                    case VarMode.CONTINUOUS:
                        return self._compress(var, to_int=False)
                    case VarMode.SCALED_TO_ONE:
                        return self._scale_down(var)
                    case VarMode.LOG:
                        return np.log(var)
                    case _:
                        raise NotImplementedError(f"Unknown dst variable mode: {dst}")
            case VarMode.COMPRESSED:
                match dst:
                    case VarMode.SOURCE:
                        return self._expand(var, to_int=True)
                    case VarMode.COMPRESSED:
                        return var
                    case (
                        VarMode.CONTINUOUS
                        | VarMode.SCALED_TO_ONE
                        | VarMode.CONTINUOUS_AS_SOURCE
                        | VarMode.LOG
                    ):
                        raise NotImplementedError(f"No transform from {src} to {dst}")
                    case _:
                        raise NotImplementedError(f"Unknown dst variable mode: {dst}")
            case VarMode.CONTINUOUS:
                match dst:
                    case VarMode.SOURCE:
                        return self._expand(var, to_int=True)
                    case VarMode.CONTINUOUS_AS_SOURCE:
                        return self._expand(var, to_int=False)
                    case VarMode.COMPRESSED | VarMode.SCALED_TO_ONE | VarMode.LOG:
                        raise NotImplementedError(f"No transform from {src} to {dst}")
                    case VarMode.CONTINUOUS:
                        return var
                    case _:
                        raise NotImplementedError(f"Unknown dst variable mode: {dst}")
            case VarMode.SCALED_TO_ONE:
                match dst:
                    case VarMode.SOURCE:
                        return self._scale_up(var, to_int=True)
                    case VarMode.CONTINUOUS_AS_SOURCE:
                        return self._scale_up(var, to_int=False)
                    case VarMode.COMPRESSED | VarMode.CONTINUOUS | VarMode.LOG:
                        raise NotImplementedError(f"No transform from {src} to {dst}")
                    case VarMode.SCALED_TO_ONE:
                        return var
                    case _:
                        raise NotImplementedError(f"Unknown dst variable mode: {dst}")
            case VarMode.CONTINUOUS_AS_SOURCE:
                match dst:
                    case VarMode.CONTINUOUS_AS_SOURCE:
                        return var
                    case VarMode.SOURCE:
                        return var.astype(int)
                    case (
                        VarMode.COMPRESSED
                        | VarMode.CONTINUOUS
                        | VarMode.SCALED_TO_ONE
                        | VarMode.LOG
                    ):
                        raise NotImplementedError(f"No transform from {src} to {dst}")
                    case _:
                        raise NotImplementedError(f"Unknown dst variable mode: {dst}")
            case VarMode.LOG:
                match dst:
                    case VarMode.LOG:
                        return var
                    case VarMode.SOURCE:
                        return np.exp(var)
                    case (
                        VarMode.COMPRESSED
                        | VarMode.CONTINUOUS
                        | VarMode.SCALED_TO_ONE
                        | VarMode.CONTINUOUS_AS_SOURCE
                    ):
                        raise NotImplementedError(f"No transform from {src} to {dst}")
                    case _:
                        raise NotImplementedError(f"Unknown dst variable mode: {dst}")
            case _:
                raise NotImplementedError(
                    f"Unknown src variable mode: {src}, dst={dst}"
                )

    @staticmethod
    def all() -> list:
        """Return every PredictedVariable member."""
        return list(PredictedVariable)

    @staticmethod
    def annotated() -> list:
        """Return the variables that appear in annotated datasets."""
        return [
            PredictedVariable.OIV,
            PredictedVariable.SPORULATION,
            PredictedVariable.DENSITE_SPORULATION,
            PredictedVariable.NECROSE,
            PredictedVariable.TAILLE_NECROSE,
            PredictedVariable.SURFACE_NECROSE,
        ]

    @staticmethod
    def sporulation(add_oiv: bool, add_dpi: bool) -> list:
        """Return the sporulation variables, optionally with OIV and/or DPI.

        Args:
            add_oiv (bool): Include PredictedVariable.OIV.
            add_dpi (bool): Include PredictedVariable.DPI.

        Returns:
            list: The selected PredictedVariable members.
        """
        result = [PredictedVariable.SPORULATION, PredictedVariable.DENSITE_SPORULATION]
        if add_oiv is True:
            result.append(PredictedVariable.OIV)
        if add_dpi is True:
            result.append(PredictedVariable.DPI)
        return result

    @staticmethod
    def necrosis(add_oiv: bool, add_dpi: bool) -> list:
        """Return the necrosis variables, optionally with OIV and/or DPI.

        Args:
            add_oiv (bool): Include PredictedVariable.OIV.
            add_dpi (bool): Include PredictedVariable.DPI.

        Returns:
            list: The selected PredictedVariable members.
        """
        result = [
            PredictedVariable.NECROSE,
            PredictedVariable.TAILLE_NECROSE,
            PredictedVariable.SURFACE_NECROSE,
        ]
        if add_oiv is True:
            result.append(PredictedVariable.OIV)
        if add_dpi is True:
            result.append(PredictedVariable.DPI)
        return result

    @staticmethod
    def binary(add_oiv: bool, add_dpi: bool) -> list:
        """Return the binary (presence/absence) variables, optionally with OIV/DPI.

        Args:
            add_oiv (bool): Include PredictedVariable.OIV.
            add_dpi (bool): Include PredictedVariable.DPI.

        Returns:
            list: The selected PredictedVariable members.
        """
        result = [PredictedVariable.SPORULATION, PredictedVariable.NECROSE]
        if add_oiv is True:
            result.append(PredictedVariable.OIV)
        if add_dpi is True:
            result.append(PredictedVariable.DPI)
        return result

    @staticmethod
    def no_binary(add_oiv: bool, add_dpi: bool) -> list:
        """Return the non-binary (quantitative) variables, optionally with OIV/DPI.

        Args:
            add_oiv (bool): Include PredictedVariable.OIV.
            add_dpi (bool): Include PredictedVariable.DPI.

        Returns:
            list: The selected PredictedVariable members.
        """
        result = [
            PredictedVariable.DENSITE_SPORULATION,
            PredictedVariable.TAILLE_NECROSE,
            PredictedVariable.SURFACE_NECROSE,
        ]
        if add_oiv is True:
            result.append(PredictedVariable.OIV)
        if add_dpi is True:
            result.append(PredictedVariable.DPI)
        return result

    @staticmethod
    def oiv_dpi() -> list:
        """Return the OIV and DPI variables."""
        return [PredictedVariable.OIV, PredictedVariable.DPI]

    @staticmethod
    def long(short_name: str):
        """Resolve a short column abbreviation to its PredictedVariable.

        Args:
            short_name (str): Short abbreviation (e.g. "o", "ds", "sn").

        Returns:
            PredictedVariable: The matching variable.
        """
        match short_name:
            case "o":
                return PredictedVariable.OIV
            case "s":
                return PredictedVariable.SPORULATION
            case "ds":
                return PredictedVariable.DENSITE_SPORULATION
            case "n":
                return PredictedVariable.NECROSE
            case "tn":
                return PredictedVariable.TAILLE_NECROSE
            case "sn":
                return PredictedVariable.SURFACE_NECROSE
            case "d":
                return PredictedVariable.DPI
            case _:
                raise NotImplementedError(f"Unknown variable: {short_name}")

    @staticmethod
    def abridge(columns: list) -> str:
        """Join the short abbreviations of the given variables with dots.

        Args:
            columns (list): Iterable of PredictedVariable members.

        Returns:
            str: The dotted string of short abbreviations.
        """
        return ".".join([c.short() for c in PredictedVariable if c in columns])

    @staticmethod
    def embiggen(compressed_columns: str) -> list:
        """Expand a dotted string of short abbreviations to variables.

        Args:
            compressed_columns (str): Dotted string of short abbreviations.

        Returns:
            list: The resolved PredictedVariable members.
        """
        return [PredictedVariable.long(c) for c in compressed_columns.split(".")]

    @staticmethod
    def var_names(columns: list) -> str:
        """Return the value (full) names of the given variables.

        Args:
            columns (list): Iterable of PredictedVariable members.

        Returns:
            str: The full variable names (listed per the signature).
        """
        return [c.value for c in columns]

    @staticmethod
    def plot_order(vars: list) -> list:
        """Return the given variables in the canonical plotting order.

        Args:
            vars (list): PredictedVariable members to order.

        Returns:
            list: The variables sorted by their canonical plot position.
        """
        return [
            v
            for v in [
                PredictedVariable.OIV,
                PredictedVariable.SPORULATION,
                PredictedVariable.NECROSE,
                PredictedVariable.DPI,
                PredictedVariable.DENSITE_SPORULATION,
                PredictedVariable.TAILLE_NECROSE,
                PredictedVariable.SURFACE_NECROSE,
            ]
            if v in vars
        ]


class AugKind(Enum):
    RESIZE = "RESIZE"
    GEOMETRIC = "GEOMETRIC"
    FLIP = "FLIP"
    ROTATE = "ROTATE"
    ROTATE90 = "ROTATE90"
    COLOR = "COLOR"
    NORMALIZE = "NORMALIZE"
    UN_NORMALIZE = "UN_NORMALIZE"
    TO_TENSOR = "TO_TENSOR"


def get_dst_mode(
    prediction_mode: PredictionMode, predicted_vars: list[PredictedVariable]
) -> VarMode:
    """Return the destination VarMode implied by a prediction mode and its vars.

    Args:
        prediction_mode (PredictionMode): The prediction mode.
        predicted_vars (list[PredictedVariable]): The variables being predicted.

    Returns:
        VarMode: The destination variable mode for the given configuration.
    """
    match prediction_mode:
        case PredictionMode.CLASSIFICATION | PredictionMode.ORDINAL_REGRESSION:
            return VarMode.COMPRESSED
        case PredictionMode.FULL_RANGE_REGRESSION:
            return VarMode.CONTINUOUS_AS_SOURCE
        case PredictionMode.REGRESSION:
            return (
                VarMode.CONTINUOUS
                if len(predicted_vars) == 1
                else VarMode.SCALED_TO_ONE
            )
        case _:
            raise NotImplementedError(f"Unknwon prediction mode: '{prediction_mode}'")


def transform_variables(
    df: pd.DataFrame, variables: list[PredictedVariable], src: VarMode, dst: VarMode
) -> pd.DataFrame:
    """Transform the value and prediction columns of a dataframe between modes.

    For each variable, both its source column and its '<value>_pred' column are
    transformed from src to dst in place.

    Args:
        df (pd.DataFrame): Dataframe holding the variable columns.
        variables (list[PredictedVariable]): Variables to transform.
        src (VarMode): Source variable mode.
        dst (VarMode): Destination variable mode.

    Returns:
        pd.DataFrame: The dataframe with the transformed columns assigned.
    """
    return df.assign(
        **{
            v.value: lambda x: v.transform(var=x[v.value], src=src, dst=dst)
            for v in variables
        }
    ).assign(
        **{
            v.pred: lambda x: v.transform(var=x[v.pred], src=src, dst=dst)
            for v in variables
        }
    )


class TrainMode(Enum):
    STANDARD = "STANDARD"
    NO_DPI6 = "NO_DPI6"
    SAMPLE_GEN = "SAMPLE_GEN"
    HAIR_DETECTION = "HAIR_DETECTION"

    def transform_data(self, data) -> pd.DataFrame:
        """Return the training data prepared for this mode.

        Args:
            data (pd.DataFrame): Raw training data.

        Returns:
            pd.DataFrame: The mode-specific subset/filtered training data.
        """
        match self:
            case TrainMode.STANDARD | TrainMode.HAIR_DETECTION:
                return data
            case TrainMode.NO_DPI6:
                return data[
                    ~((data.dpi == 6) & (data.exp == "Exp26DM09"))
                    | (data.type == "thd")
                ]
            case TrainMode.SAMPLE_GEN:
                df_keep = data[(data.exp != "Exp26DM09") | (data.type == "thd")]
                df_sample = data[(data.exp == "Exp26DM09") & (data.type == "g")]
                df_genotypes = pd.DataFrame(
                    df_sample[df_sample.dpi == 6].groupby("gen").oiv.mean() // 2 - 1
                ).reset_index()
                df_genotypes, _ = train_test_split(
                    df_genotypes,
                    test_size=0.2,
                    stratify=df_genotypes.oiv,
                    random_state=42,
                )
                return pd.concat(
                    [df_keep, df_sample[df_sample.gen.isin(df_genotypes.gen)]]
                )
            case _:
                raise NotImplementedError("Unknown mode {self}")

    def split_train_val_test(self, data) -> tuple:
        """Split the data into train/val/test sets as this mode requires.

        Args:
            data (pd.DataFrame): Data to split.

        Returns:
            tuple: (train, test) split for STANDARD, or (data, None) otherwise.
        """
        match self:
            case TrainMode.STANDARD:
                return train_test_split(
                    data, test_size=0.09, random_state=42, stratify=data["strat_col"]
                )
            case TrainMode.NO_DPI6 | TrainMode.SAMPLE_GEN | TrainMode.HAIR_DETECTION:
                return data, None
            case _:
                raise NotImplementedError("Unknown mode {self}")

    @property
    def target_exp(self) -> str:
        """Return the MLflow experiment name this mode trains under."""
        match self:
            case TrainMode.STANDARD:
                return "OIV"
            case TrainMode.NO_DPI6:
                return "OIV_N6"
            case TrainMode.SAMPLE_GEN:
                return "OIV_SMPL_GEN"
            case TrainMode.HAIR_DETECTION:
                return "HAIR"
            case _:
                raise NotImplementedError("Unknown mode {self}")


class ExpDataPath(Enum):
    """Contains the available folders for experiment data.
    Is the sole responsable for data hierarchy."""
    # CSVs
    METADATA = "metadata"
    PREDICTED_DATA = "predicted_data"
    MODEL_EMBEDED_DATA = "model_embeded_data"
    LEAF_DISC_DATA = "leaf_disc_data"
    # Images
    IMAGES = "images"
    IMAGE_CROPPED = "cropped"
    IMAGE_MASKS = "masks"
    IMAGE_SAM_MASKS = "sam_masks"
    # Other
    EXCEL = "excel"


    def folder_path(self, root_path: Path, exp_name: str) -> Path:
        """Build the folder path for this data kind under an experiment.

        Args:
            root_path (Path): Root the path is built under.
            exp_name (str): Experiment name.

        Returns:
            Path: root_path/ <exp_name>/ <kind> .
        """
        return root_path.joinpath(exp_name).joinpath(self.value)
