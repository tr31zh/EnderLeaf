from timeit import default_timer as timer
from datetime import datetime as dt
from functools import wraps
import time

from src.common.consts import TIME_FORMAT


def format_time(seconds) -> str:
    """Transform seconds into a human readable time string

    Args:
        seconds (float): Seconds to convert.

    Returns:
        str: Seconds as a human readable string.
    """

    mg, sg = divmod(seconds, 60)
    hg, mg = divmod(mg, 60)
    return "{:02.0f}:{:02.0f}:{:02.3f}".format(hg, mg, sg)


def time_method(f):
    """Decorator that prints a function's execution time

    Args:
        f (function): Function to decorate.

    Returns:
        function: The decorated function.
    """

    def new_function(*args, **kwargs):
        """Time the decorated call and print its elapsed time

        Returns:
            Any: The decorated function's return value, unchanged.
        """
        before = timer()
        x = f(*args, **kwargs)
        after = timer()
        print('"{}" process time = {}'.format(f.__name__, format_time(after - before)))
        return x

    return new_function


def format_datetime(t=None, time_format=TIME_FORMAT) -> str:
    """Return a formatted datetime string

    Args:
        t (datetime, optional): Datetime to format. If None, the current local time is used.
        time_format (str, optional): Strftime format string. Defaults to TIME_FORMAT.

    Returns:
        str: The formatted datetime string.
    """
    return dt.now().strftime(time_format) if t is None else t.strftime(time_format)


def timeit(func):
    """Decorator that prints a function's wall-clock execution time.

    Args:
        func (function): Function to time.

    Returns:
        function: The wrapped function, which prints its elapsed time on each call.
    """
    @wraps(func)
    def timeit_wrapper(*args, **kwargs):
        """Run the wrapped call and print its wall-clock execution time.

        Returns:
            Any: The wrapped function's return value, unchanged.
        """
        start_time = time.perf_counter()
        result = func(*args, **kwargs)
        print(
            f"Function {func.__name__} Took {time.perf_counter() - start_time:.2f} seconds"
        )
        return result

    return timeit_wrapper
