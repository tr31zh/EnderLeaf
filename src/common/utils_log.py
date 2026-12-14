from pathlib import Path
import os
import psutil
import logging
from datetime import datetime as dt

import flet as ft

from src.common.enums import LogLevel
from src.common.utils_file import ensure_folder


class MemoryFilter(logging.Filter):
    """Logging filter that annotates each record with the process memory usage.

    A class-level attribute tracks the previous memory percentage so that each
    record can carry a trend indicator relative to the last logged record.

    Args:
        last_process_mem (float): Memory percentage captured for the previous
            record. Used to compute the up/down/flat trend arrow.
    """

    last_process_mem = 0

    def filter(self, record):
        """Annotate the log record with the process memory usage and its trend

        Attfributes:
            record (logging.LogRecord): The record to enrich with memory data.

        Returns:
            bool: Always True, keeping every record.
        """
        process: psutil.Process = psutil.Process(os.getpid())
        pmp = process.memory_percent()
        # Determine the memory trend relative to the previously recorded sample.
        sign = (
            "⬆"
            if pmp > self.last_process_mem
            else "⬇" if pmp < self.last_process_mem else "="
        )
        record.mem_data = f"µ{sign} {pmp:02.2f}%"
        self.last_process_mem = pmp
        return True


def level_to_color(level: LogLevel | int):
    """Map a log level to a Flet color used for alert emphasis.

    Args:
        level (LogLevel | int): The log level to map, either a LogLevel enum
            member or a raw integer that is first converted to a LogLevel.

    Returns:
        ft.Color | None: A Flet color for warning-level-and-above entries, or
        None when no emphasis color is required.
    """
    if isinstance(level, int):
        level = LogLevel.int_to_log_level(level)
    match level:
        case LogLevel.INFO:
            return None
        case LogLevel.WARNING:
            return ft.Colors.YELLOW
        case LogLevel.EXCEPTION:
            return ft.Colors.ORANGE_400
        case LogLevel.ERROR:
            return ft.Colors.ORANGE_800
        case LogLevel.CRITICAL:
            return ft.Colors.RED
        case _:
            return None


def to_logging(level: LogLevel, logger: logging.Logger, message: str):
    match level:
        case LogLevel.DEBUG:
            logger.debug(message)
        case LogLevel.INFO:
            logger.info(message)
        case LogLevel.WARNING:
            logger.warning(message)
        case LogLevel.EXCEPTION:
            logger.exception(message)
        case LogLevel.ERROR:
            logger.error(message)
        case LogLevel.CRITICAL:
            logger.critical(message)
        case _:
            logger.critical(message)


def log_level_to_emoji(level: LogLevel):
    match level:
        case LogLevel.DEBUG:
            return "🐞 "
        case LogLevel.INFO:
            return "ℹ️ "
        case LogLevel.WARNING:
            return "⚠️ "
        case LogLevel.EXCEPTION:
            return "🤬 "
        case LogLevel.ERROR:
            return "⛔️ "
        case LogLevel.CRITICAL:
            return "☢️ "
        case _:
            return "⁉️ "
    return ""


def get_log_component(expand: int | bool = 1, visible: bool = False):
    return ft.ListView(
        spacing=10,
        padding=20,
        auto_scroll=True,
        expand=expand,
        visible=visible,
        auto_scroll_animation=0,
    )


def init_log(app_name: str, log_dir: Path):
    ensure_folder(log_dir)
    print(log_dir)
    log_file_handler = logging.FileHandler(
        log_dir.joinpath(f"{app_name}_{dt.now().strftime('%Y_%m_%d_%H%M%S')}.log"),
        mode="a",
        delay=True,
    )
    # Annotate every log line with the process memory trend.
    log_file_handler.addFilter(MemoryFilter())

    # Configure the root logger to write to the file handler with the memory-augmented
    # format string.
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s | %(mem_data)s | %(name)s | %(levelname)s] - %(message)s",
        handlers=[log_file_handler],
    )

    # Module-level logger used throughout this module.
    logger = logger = logging.getLogger(__name__)
    logger.info("")
    logger.info("==== Starting session ====")
    logger.info("")

    return logger
