# Extracted from https://github.com/Johannes11833/rclone_python to add async behaviour


from pathlib import Path
from functools import wraps
from typing import (
    Optional,
    Tuple,
    Union,
    List,
    Dict,
    Callable,
    Any,
    NewType,
    Awaitable,
)
from shutil import which
import logging
import asyncio
import inspect
import shlex
import json
import tempfile

logger = logging.getLogger("rclone_python")


# MARK: Utils
TaskID = NewType("TaskID", int)

# A progress listener may be a synchronous callback or an async (coroutine) one.
RcloneListener = Optional[
    Union[Callable[[Dict], None], Callable[[Dict], Awaitable[None]]]
]


class RcloneException(ChildProcessError):
    def __init__(self, description: str, error_msg: str):
        self.description = description
        self.error_msg = error_msg
        super().__init__(f"{description}. Error message: \n{error_msg}")


class Config:
    """Config set up as singleton"""

    _instance = None
    _initialized = False
    config_path = None
    executable_path = "rclone"

    def __new__(cls, *args, **kwargs):
        """Create a new instance of the Config class if it doesn't exist yet."""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        config_path: Union[str, Path] = None,
        executable_path: Union[str, Path] = None,
    ):
        if not self._initialized:
            self.config_path = config_path
            if executable_path is not None:
                self.executable_path = executable_path
            self.__class__._initialized = True


def shorten_filepath(in_path: Union[str, Path], max_length: int) -> str:
    in_path = str(in_path)

    if len(in_path) > max_length:
        if ":" in in_path:
            in_path = (
                in_path[in_path.index(":") + 1 :]
                if in_path.index(":") + 1 < len(in_path)
                else in_path[0 : in_path.index(":")]
            )
        return Path(in_path).name
    else:
        return in_path


def args2string(args: List[str]) -> str:
    # separate flags/ named arguments by a space
    if args:
        return " " + " ".join(args)

    return ""


def extract_rclone_progress(line: str) -> Tuple[bool, Union[Dict[str, Any], None]]:
    """Extracts and returns the progress updates from the rclone transfer operation.
    The returned Dictionary includes the original rclone stats output inside of "rclone_output".
    All file sizes and speeds are give in bytes.

    Args:
        line (str): One output line of the rclone transfer operation with the --use-json-log flag enabled.

    Returns:
        Tuple[bool, Union[Dict[str, Any], None]]: The retrieved update Dictionary or error message.
    """
    stats = None

    try:
        log_item: Dict = json.loads(line)
        level = log_item.get("level", None)
        if level != "info":
            if level in ("error", "critical"):
                # return error message
                return False, log_item
        else:
            # stats updates use the "info" level
            stats = log_item.get("stats", None)
    except ValueError:
        stats = None

    if stats is not None and stats.get("totalBytes", 0) > 0:
        # get the progress of the individual files
        tasks = []
        for t in stats.get("transferring", []):
            total = t.get("size", 0)
            sent = t.get("bytes", 0)
            tasks.append(
                {
                    # sometime not all the task information is available right from the start
                    "name": t.get("name", "N/A"),
                    "total": total,
                    "sent": sent,
                    "progress": sent / total if total != 0 else 0,
                    "transfer_speed": t.get("speed", 0),
                }
            )

        out = {
            "tasks": tasks,
            "total": stats["totalBytes"],
            "sent": stats["bytes"],
            "progress": (
                stats["bytes"] / stats["totalBytes"] if stats["totalBytes"] != 0 else 0
            ),
            "transfer_speed": stats["speed"],
            "rclone_output": stats,
        }

        return True, out
    else:
        return False, None


async def _invoke_listener(
    listener: RcloneListener, update_dict: Dict
) -> None:
    """Call a progress listener, awaiting it when it is a coroutine.

    Args:
        listener (RcloneListener): A synchronous or async listener to call.
        update_dict (Dict): The progress update dictionary to pass to the
            listener.
    """
    if not listener:
        return
    result = listener(update_dict)
    if inspect.isawaitable(result):
        await result


async def rclone_progress(
    command: str, listener: RcloneListener = None
) -> Tuple[asyncio.subprocess.Process, List[str]]:
    """Run an rclone command and stream its progress updates asynchronously.

    Launches the rclone command as an async subprocess so the event loop keeps
    running while the transfer proceeds, and invokes the listener (if any) for
    every stats update. A listener may be synchronous or a coroutine function —
    coroutine listeners are awaited so the caller can update the UI on its own
    event-loop thread.

    Args:
        command (str): The shell command line to run (rclone with its flags).
        listener (RcloneListener, optional): A sync or async callback invoked
            with each progress update. Defaults to None.

    Returns:
        Tuple[asyncio.subprocess.Process, List[str]]: The finished process and
            the list of error messages rclone reported.
    """
    errors: List[str] = []

    # Set the config path if defined by the user,
    # otherwise the default rclone config path is used:
    config = Config()
    if config.config_path is not None:
        command += f' --config="{config.config_path}"'

    process = await asyncio.create_subprocess_shell(
        command,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )

    # rclone prints stats to stderr. each line is one update
    async for raw in process.stderr:
        line = raw.decode()

        valid, update_dict = extract_rclone_progress(line)

        if valid:
            # call the listener (sync or async)
            await _invoke_listener(listener, update_dict)
            logger.debug(line)

        else:
            if update_dict is not None:
                obj = update_dict.get("object", "")
                msg = update_dict.get("msg", "<Error message missing>")
                errors.append((obj + ": " if obj else "") + msg)
                logger.warning(f"Rclone omitted an error: {update_dict}")

    await process.wait()
    return process, errors


async def run_rclone_cmd(
    command: str,
    args: List[str] = (),
    shell: bool = True,
    encoding: str = "utf-8",
    raise_errors: bool = True,
) -> Union[Tuple[str, str], Tuple[int, str, str]]:
    """Run a single rclone command as an async subprocess.

    Builds the full command line from the (optionally custom) executable and
    config paths, runs it via ``asyncio`` so the event loop keeps running, and
    decodes the output. A shell-based run is the default; when ``shell`` is
    False the command is split with ``shlex`` and executed directly.

    Args:
        command (str): The rclone sub-command, e.g. ``'listremotes'``.
        args (List[str], optional): Additional arguments/flags. Defaults to ().
        shell (bool, optional): Run through the shell when True. Defaults to
            True.
        encoding (str, optional): Encoding used to decode the output. Defaults to
            "utf-8".
        raise_errors (bool, optional): When True, a non-zero exit raises
            ``RcloneException`` and the result omits the exit code. Defaults to
            True.

    Raises:
        RcloneException: If the command exits non-zero and ``raise_errors`` is
            True.

    Returns:
        Tuple[str, str] | Tuple[int, str, str]: ``(stdout, stderr)`` when
            ``raise_errors`` is True, otherwise
            ``(returncode, stdout, stderr)``.
    """
    # Set the config path if defined by the user,
    # otherwise the default rclone config path is used:
    config = Config()

    # Use custom executable path if defined, otherwise use default "rclone"
    executable = config.executable_path

    if config.config_path is not None:
        base_command = f"{executable} --config={config.config_path}"
    else:
        base_command = executable

    # add optional arguments and flags to the command
    args_str = args2string(args)
    full_command = f"{base_command} {command} {args_str}"

    logger.debug(f"Running command: {full_command}")

    if shell:
        process = await asyncio.create_subprocess_shell(
            full_command,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
    else:
        process = await asyncio.create_subprocess_exec(
            *shlex.split(full_command),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )

    stdout_b, stderr_b = await process.communicate()
    stdout = stdout_b.decode(encoding) if stdout_b else ""
    stderr = stderr_b.decode(encoding) if stderr_b else ""

    if process.returncode != 0 and raise_errors:
        msg = f'Rclone "{command}" command failed'
        if len(args) > 0:
            msg += 'with args "{args_str}"'

        raise RcloneException(msg, stderr)

    if raise_errors is True:
        return stdout, stderr
    else:
        return process.returncode, stdout, stderr


# MARK: RClone
def is_installed() -> bool:
    """Check whether rclone is available on this system.

    Returns:
        bool: True if rclone is on the system PATH or a valid custom
            executable path is configured.
    """
    # Check if rclone is in system PATH
    if which("rclone") is not None:
        return True

    # Check if a custom executable path was set
    config = Config()
    if config.executable_path != "rclone":
        return Path(config.executable_path).is_file()

    return False


def __check_installed(func):
    @wraps(func)
    async def wrapper(*args, **kwargs):
        if not is_installed():
            raise Exception(
                "rclone is not installed on this system. Please install it here: https://rclone.org/"
            )
        return await func(*args, **kwargs)

    return wrapper


@__check_installed
async def purge(path: str, args=None):
    """Purges the specified folder, removing its contents and sub-folders.

    Unlike ``delete``, the folder structure itself is also removed.

    Args:
        path (str): The path of the folder that should be purged.
        args (List[str], optional): Additional arguments/ flags. Defaults to
            None.

    Raises:
        RcloneException: If the purge command exits non-zero.
    """
    if args is None:
        args = []

    command = f'purge "{path}"'
    await run_rclone_cmd(command, args)


@__check_installed
async def delete(path: str, args=None):
    """Deletes a file or a folder's contents without removing its structure.

    When deleting a folder, all the files in it and its subdirectories are
    removed, but not the folder structure itself.

    Args:
        path (str): The path of the folder that should be deleted.
        args (List[str], optional): Additional arguments/ flags. Defaults to
            None.

    Raises:
        RcloneException: If the delete command exits non-zero.
    """
    if args is None:
        args = []

    command = f'delete "{path}"'
    await run_rclone_cmd(command, args)


@__check_installed
async def _rclone_transfer_operation(
    in_path: str,
    out_path: str,
    command: str,
    command_descr: str,
    ignore_existing=False,
    listener: RcloneListener = None,
    args=None,
):
    """Executes the rclone transfer operation and displays the progress of every individual file.

    Runs the rclone transfer (e.g. copy) as an async subprocess and forwards each
    progress update to the listener, awaiting coroutine listeners so the caller
    can update a UI on the event loop without blocking.

    Args:
        in_path (str): The source path to use. Specify the remote with 'remote_name:path_on_remote'.
        out_path (str): The destination path to use. Specify the remote with 'remote_name:path_on_remote'.
        command (str): The rclone command to execute (e.g. rclone copyto).
        command_descr (str): The description of this command that should be displayed.
        ignore_existing (bool, optional): If True, all existing files are ignored and not overwritten. Defaults to False.
        listener (RcloneListener, optional): A sync or async event-listener that is called with every update of rclone. Defaults to None.
        args (List[str], optional): A list of additional arguments/ flags. Defaults to None.

    Raises:
        RcloneException: If the rclone transfer finishes with a non-zero exit code.
    """
    if args is None:
        args = []

    # add global rclone flags
    if ignore_existing:
        command += " --ignore-existing"

    # in path
    command += f' "{in_path}"'
    # out path
    command += f' "{out_path}"'

    command += " --stats 0.1s --stats-unit bytes --use-json-log -v"

    # optional named arguments/flags
    command += args2string(args)

    # execute the upload command
    process, errors = await rclone_progress(command, listener=listener)

    if process.returncode == 0:
        logger.info("Cloud upload completed.")
    else:
        raise RcloneException(
            description=f"{command_descr} from {in_path} to {out_path} failed",
            error_msg="\n".join(errors),
        )


@__check_installed
async def get_remotes() -> List[str]:
    """Return the list of all configured rclone remotes.

    Returns:
        List[str]: The names of all available remotes.
    """
    command = "listremotes"
    stdout, _ = await run_rclone_cmd(command)
    return stdout.split()


@__check_installed
async def check_remote_existing(remote_name: str) -> bool:
    """Check whether a rclone remote is already configured.

    Args:
        remote_name (str): The name of the remote to check. A trailing ``:`` is
            added automatically when missing.

    Returns:
        bool: True if the remote exists, False otherwise.
    """
    # get the available remotes
    remotes = await get_remotes()

    # add the trailing ':' if it is missing
    if not remote_name.endswith(":"):
        remote_name = f"{remote_name}:"

    return remote_name in remotes


async def copy(
    in_path: str,
    out_path: str,
    ignore_existing=False,
    listener: RcloneListener = None,
    args=None,
):
    """Copies a file or a directory from a src path to a destination path.

    Runs the rclone copy as an async subprocess and forwards progress updates to
    the listener, awaiting coroutine listeners so a UI can be updated on the
    event loop.

    Args:
        in_path (str): The source path to use. Specify the remote with
            'remote_name:path_on_remote'.
        out_path (str): The destination path to use. Specify the remote with
            'remote_name:path_on_remote'.
        ignore_existing (bool, optional): If True, all existing files are ignored
            and not overwritten. Defaults to False.
        listener (RcloneListener, optional): A sync or async event-listener that
            is called with every update of rclone. Defaults to None.
        args (List[str], optional): A list of additional arguments/ flags.
            Defaults to None.

    Raises:
        RcloneException: If the copy finishes with a non-zero exit code.
    """
    if args is None:
        args = []

    await _rclone_transfer_operation(
        in_path,
        out_path,
        ignore_existing=ignore_existing,
        command="rclone copy",
        command_descr="Copying",
        listener=listener,
        args=args,
    )


@__check_installed
async def check(
    source: str,
    dest: str,
    combined: str = None,
    size_only: bool = False,
    download: bool = False,
    one_way: bool = False,
    args: List[str] = None,
) -> Tuple[bool, List[Tuple[str, str]]]:
    """Checks the files in the source and destination match.

    Args:
        source (str): The source path.
        dest (str): The destination path.
        combined (str, optional): Path to the combined file. Defaults to None.
        size_only (bool, optional): Only compare the sizes not the hashes as well. 
            Use this for a quick check. Defaults to False.
        download (bool, optional): Download the data from both remotes and check them 
            against each other on the fly. This can be useful for remotes that don't 
            support hashes or if you really want to check all the data. Defaults to False.
        one_way (bool, optional): Only check that files in the source match the files in 
            the destination, not the other way around. This means that extra files in 
            the destination that are not in the source will not be detected. Defaults to False.
        args (List[str], optional): Optional additional list of flags and arguments. Defaults to None.

    Raises:
        RcloneException: Raised when the rclone command does not succeed.

    Returns:
        Tuple[bool, List[Tuple[str, str]]]: The bool is true if source and dest match.
                                            The list contains a symbol and all file paths in both directories. The following symbols are used:
                                                "=" path means path was found in source and destination and was identical
                                                "-" path means path was missing on the source, so only in the destination
                                                "+" path means path was missing on the destination, so only in the source
                                                "*" path means path was present in source and destination but different.
                                                "!" path means there was an error reading or hashing the source or dest.

    """
    if args is None:
        args = []
    if size_only:
        args.append("--size-only")
    if download:
        args.append("--download")
    if one_way:
        args.append("--one-way")

    tmp = None
    if not combined:
        tmp = tempfile.TemporaryDirectory()
        combined = Path(tmp.name, "combined_file")
    # even if --combined is also specified by the user through args,
    # this one will be used as apparently rclone uses the last specification.
    args.append(f'--combined "{combined}"')

    returncode, _, stderr = await run_rclone_cmd(
        f'check "{source}" "{dest}"', args, raise_errors=False
    )

    logger.debug(f"Rclone check stderr output:\n{stderr}")

    # read the combined file and extract all elements
    combined_file = Path(combined)
    if returncode != 0 and not combined_file.is_file():
        raise RcloneException(
            f'check command failed on source: "{source}" dest: "{dest}"',
            stderr,
        )
    out = [
        # the file holds the symbol followed by a space and then the filepath
        tuple(line.split(" ", maxsplit=1))
        for line in combined_file.read_text().splitlines()
    ]

    if tmp:
        tmp.cleanup()

    return returncode == 0, out
