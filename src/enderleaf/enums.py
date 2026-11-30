from enum import Enum

from src.enderscope.enderlights_pi import CardinalPoint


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