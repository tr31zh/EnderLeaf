from enum import Enum

import pandas as pd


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

    def to_exp_name(self, suffix):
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
    PRINT = "print"
    PPRINT = "pprint"
    LOG = "log"


class VarMode(Enum):
    SOURCE = "SOURCE"
    COMPRESSED = "COMPRESSED"
    CONTINUOUS = "CONTINUOUS"
    SCALED_TO_ONE = "SCALED_TO_ONE"


class PredictedVariable(Enum):
    OIV = "oiv"
    SPORULATION = "sporulation"
    DENSITE_SPORULATION = "densite_sporulation"
    NECROSE = "necrose"
    TAILLE_NECROSE = "taille_necrose"
    SURFACE_NECROSE = "surface_necrosee"
    DPI = "dpi"

    def short(self):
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
        return self.value + "_pred"

    def _scale_down(self, var):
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

    def _scale_up(self, var):
        match self:
            case PredictedVariable.OIV:
                return var * 8 + 1
            case PredictedVariable.SPORULATION | PredictedVariable.NECROSE:
                return var
            case (
                PredictedVariable.DENSITE_SPORULATION
                | PredictedVariable.TAILLE_NECROSE
                | PredictedVariable.SURFACE_NECROSE
            ):
                return var * 10 + 1
            case PredictedVariable.DPI:
                return var * 7
            case _:
                raise NotImplementedError(f"Unknown variable: {self}")

    def _compress(self, var, to_int: bool):
        match self:
            case (
                PredictedVariable.OIV
                | PredictedVariable.DENSITE_SPORULATION
                | PredictedVariable.TAILLE_NECROSE
                | PredictedVariable.SURFACE_NECROSE
            ):
                return (var - 1) // 2
            case (
                PredictedVariable.SPORULATION
                | PredictedVariable.NECROSE
                | PredictedVariable.DPI
            ):
                return var
            case _:
                raise NotImplementedError(f"Unknown variable: {self}")
        return var.astype(int) if to_int is True else var

    def _expand(self, var, to_int: bool):
        match self:
            case (
                PredictedVariable.OIV
                | PredictedVariable.DENSITE_SPORULATION
                | PredictedVariable.TAILLE_NECROSE
                | PredictedVariable.SURFACE_NECROSE
            ):
                return var * 2 + 1
            case (
                PredictedVariable.SPORULATION
                | PredictedVariable.NECROSE
                | PredictedVariable.DPI
            ):
                return var
            case _:
                raise NotImplementedError(f"Unknown variable: {self}")
        return var.astype(int) if to_int is True else var

    def transform(self, var, src, dst: VarMode):
        match src:
            case VarMode.SOURCE:
                match dst:
                    case VarMode.SOURCE:
                        return var
                    case VarMode.COMPRESSED:
                        return self._compress(var, to_int=True)
                    case VarMode.CONTINUOUS:
                        return self._compress(var, to_int=False)
                    case VarMode.SCALED_TO_ONE:
                        return self._scale_down(var)
                    case _:
                        raise NotImplementedError(f"Unknown dst variable mode: {dst}")
            case VarMode.COMPRESSED:
                match dst:
                    case VarMode.SOURCE:
                        return self._expand(var, to_int=True)
                    case VarMode.COMPRESSED:
                        return var
                    case VarMode.CONTINUOUS | VarMode.SCALED_TO_ONE:
                        raise NotImplementedError(f"No transform from {src} to {dst}")
                    case _:
                        raise NotImplementedError(f"Unknown dst variable mode: {dst}")
            case VarMode.CONTINUOUS:
                match dst:
                    case VarMode.SOURCE:
                        return self._expand(var, to_int=True)
                    case VarMode.COMPRESSED | VarMode.SCALED_TO_ONE:
                        raise NotImplementedError(f"No transform from {src} to {dst}")
                    case VarMode.CONTINUOUS:
                        return var
                    case _:
                        raise NotImplementedError(f"Unknown dst variable mode: {dst}")
            case VarMode.SCALED_TO_ONE:
                match dst:
                    case VarMode.SOURCE:
                        return self._scale_up(var)
                    case VarMode.COMPRESSED | VarMode.CONTINUOUS:
                        raise NotImplementedError(f"No transform from {src} to {dst}")
                    case VarMode.SCALED_TO_ONE:
                        return var
                    case _:
                        raise NotImplementedError(f"Unknown dst variable mode: {dst}")
            case _:
                raise NotImplementedError(f"Unknown src variable mode: {src}")

    @staticmethod
    def all() -> list:
        return list(PredictedVariable)

    @staticmethod
    def annotated() -> list:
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
        result = [PredictedVariable.SPORULATION, PredictedVariable.DENSITE_SPORULATION]
        if add_oiv is True:
            result.append(PredictedVariable.OIV)
        if add_dpi is True:
            result.append(PredictedVariable.DPI)
        return result

    @staticmethod
    def necrosis(add_oiv: bool, add_dpi: bool) -> list:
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
        result = [PredictedVariable.SPORULATION, PredictedVariable.NECROSE]
        if add_oiv is True:
            result.append(PredictedVariable.OIV)
        if add_dpi is True:
            result.append(PredictedVariable.DPI)
        return result

    @staticmethod
    def no_binary(add_oiv: bool, add_dpi: bool) -> list:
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
        return [PredictedVariable.OIV, PredictedVariable.DPI]

    @staticmethod
    def long(short_name: str):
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
            case PredictedVariable.SURFACE_NECROSE:
                return PredictedVariable.SURFACE_NECROSE
            case "d":
                return PredictedVariable.DPI
            case _:
                raise NotImplementedError(f"Unknown variable: {short_name}")

    @staticmethod
    def abridge(columns: list) -> str:
        return ".".join([c.short() for c in PredictedVariable if c in columns])

    @staticmethod
    def embiggen(compressed_columns: str) -> list:
        return [PredictedVariable.long(c) for c in compressed_columns.split(".")]

    @staticmethod
    def var_names(columns: list) -> str:
        return [c.value for c in columns]


class AugKind(Enum):
    RESIZE = "RESIZE"
    GEOMETRIC = "GEOMETRIC"
    COLOR = "COLOR"
    NORMALIZE = "NORMALIZE"
    UN_NORMALIZE = "UN_NORMALIZE"
    TO_TENSOR = "TO_TENSOR"


def get_dst_mode(
    prediction_mode: PredictionMode, predicted_vars: list[PredictedVariable]
) -> VarMode:
    return (
        VarMode.COMPRESSED
        if prediction_mode
        in [PredictionMode.CLASSIFICATION, PredictionMode.ORDINAL_REGRESSION]
        else VarMode.CONTINUOUS if len(predicted_vars) == 1 else VarMode.SCALED_TO_ONE
    )


def transform_variables(
    df: pd.DataFrame, variables: list[PredictedVariable], src: VarMode, dst: VarMode
) -> pd.DataFrame:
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
