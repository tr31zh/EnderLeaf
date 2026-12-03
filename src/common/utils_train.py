import logging

from rich.pretty import pprint

from src.common.enums import LogPrintMode

def lcl_print(out_str: str, log_print_mode:LogPrintMode= LogPrintMode.LOG):
    """Emit a string according to the selected print mode.

    Depending on log_print_mode the string is skipped, printed, pretty-printed
    via rich, or sent to the Python logging system.

    Args:
        out_str (str): The string to emit.
        log_print_mode (LogPrintMode, optional): How to emit the string.
            Defaults to LogPrintMode.LOG.
    """
    match log_print_mode:
        case LogPrintMode.SKIP:
            pass
        case LogPrintMode.PRINT:
            print(out_str)
        case LogPrintMode.PPRINT:
            pprint(out_str)
        case LogPrintMode.LOG:
            logging.info(out_str)