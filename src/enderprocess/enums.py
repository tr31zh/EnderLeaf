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
    MAXVIT_B_384 = "maxvit_rmlp_base_rw_384.sw_in12k_ft_in1k"
    RESNET18 = "resnet18"
    RESNET50 = "resnet50"
    EFFNET_B5_SW = "efficientnet_b5.sw_in12k_ft_in1k"
    MOBILNET_V4_HYB_MED = "mobilenetv4_hybrid_medium.ix_e550_r384_in1k"
    MOBILNET_V4_CONV_LARGE = "mobilenetv4_conv_aa_large.e230_r448_in12k_ft_in1k"


class LogPrintMode(Enum):
    SKIP = None
    PRINT = "print"
    PPRINT = "pprint"
    LOG = "log"


def encoder_to_size(backbone: ModelBackbone) -> int:
    match backbone:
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
            raise NotImplementedError(f"Unknown backend '{backbone}'")
