import logging

from rich.pretty import pprint

from src.common.enums import LogPrintMode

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