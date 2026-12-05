import time
import glob
import sys
import os
import atexit
import threading
import socket
import io
import warnings
from typing import Optional, Dict, Tuple, List
from time import sleep
from timeit import default_timer as timer

import serial
from serial.tools.list_ports import comports

from IPython.display import Image
import matplotlib.pyplot as plt

from src.enderscope.bed import bed


class _VirtualPositionHistory:
    """Thread-safe buffer of timestamped stage positions.

    Stores ``(time, x, y, z, e)`` tuples and exposes lock-protected snapshots
    used by the virtual stage path plotter.
    """

    def __init__(self):
        """Initialize an empty, lock-protected position buffer."""
        self._lock = threading.Lock()
        # Store tuples of (t, x, y, z, e)
        self._points: List[Tuple[float, float, float, float, float]] = []

    def add(self, x: float, y: float, z: float, e: float) -> None:
        """Append a new position sampled at the current wall-clock time.

        Args:
            x (float): X coordinate.
            y (float): Y coordinate.
            z (float): Z coordinate.
            e (float): Extruder coordinate.
        """
        with self._lock:
            self._points.append((time.time(), float(x), float(y), float(z), float(e)))

    def snapshot_xyz(self) -> List[Tuple[float, float, float]]:
        """Return a copy of the history as ``(x, y, z)`` tuples.

        Returns:
            List[Tuple[float, float, float]]: The history with timestamps and
            extruder values removed.
        """
        with self._lock:
            return [(p[1], p[2], p[3]) for p in self._points]

    def snapshot_xyze(self) -> List[Tuple[float, float, float, float]]:
        """Return a copy of the history as ``(x, y, z, e)`` tuples.

        Returns:
            List[Tuple[float, float, float, float]]: The history without the
            leading timestamp.
        """
        with self._lock:
            return [(p[1], p[2], p[3], p[4]) for p in self._points]

    def clear(self) -> None:
        """Empty the history buffer."""
        with self._lock:
            self._points.clear()

    def reset_to(self, x: float, y: float, z: float, e: float = 0.0) -> None:
        """Clear the buffer and seed it with a single starting position.

        Args:
            x (float): X coordinate of the new starting point.
            y (float): Y coordinate of the new starting point.
            z (float): Z coordinate of the new starting point.
            e (float, optional): Extruder coordinate. Defaults to 0.0.
        """
        with self._lock:
            self._points.clear()
            self._points.append((time.time(), float(x), float(y), float(z), float(e)))

    def set_xyz(self, points: List[Tuple[float, float, float]], e: float = 0.0) -> None:
        """Replace the history with a list of (x, y, z) points.

        Args:
            points (list of tuple): ``(x, y, z)`` points to store.
            e (float, optional): Extruder value assigned to every point.
                Defaults to 0.0.
        """
        with self._lock:
            self._points = [
                (time.time(), float(x), float(y), float(z), float(e))
                for (x, y, z) in points
            ]


class _VirtualStagePathPlotter:
    """Live plot of the virtual stage XYZ path.

    Uses a Matplotlib timer to refresh from the history buffer.
    """

    def __init__(
        self, history: _VirtualPositionHistory, title: str = "Virtual Stage Path"
    ):
        """Build a live 3D plot bound to a position history buffer.

        Args:
            history (_VirtualPositionHistory): The history buffer to visualize.
            title (str, optional): Title of the plot. Defaults to
                "Virtual Stage Path".
        """
        self._history = history
        self._title = title
        self._last_len = 0
        self._timer = None
        self._closed = False
        self._display_handle = None
        self._warned_interactive = False
        self._inline_backend = False
        self._scatter = None

        # Create a 3D plot.
        self._fig = plt.figure()
        self._ax = self._fig.add_subplot(111, projection="3d")
        self._ax.set_title(self._title)
        self._ax.set_xlabel("X")
        self._ax.set_ylabel("Y")
        self._ax.set_zlabel("Z")
        try:
            self._ax.set_xlim(*bed.x_lim)
            self._ax.set_ylim(*bed.y_lim)
            self._ax.set_zlim(*bed.z_lim)
        except Exception:
            pass
        (self._line,) = self._ax.plot([], [], [], "-", linewidth=1)
        (self._pt,) = self._ax.plot([], [], [], "o", color="lightgreen", markersize=12)

        try:
            self._fig.canvas.mpl_connect("close_event", self._on_close)
        except Exception:
            pass

        # In Jupyter, the default inline backend won't execute GUI timers.
        # - For interactive GUI backends, we use a canvas timer.
        # - For inline backends, we use an IPython display handle and refresh on-demand.
        try:
            import matplotlib

            backend = (matplotlib.get_backend() or "").lower()
        except Exception:
            backend = ""

        if "inline" in backend:
            self._inline_backend = True
            if not self._warned_interactive:
                self._warned_interactive = True
                warnings.warn(
                    "Matplotlib is using the inline backend, so the virtual-stage plot is not interactive. "
                    "For zoom/rotate/pan in JupyterLab: install `ipympl` and run `%matplotlib widget` before creating the Stage.",
                    RuntimeWarning,
                )
            try:
                from IPython.display import display

                self._display_handle = display(self._fig, display_id=True)
                # Prevent the inline backend from auto-displaying the same figure
                # again at the end of the cell execution.
                try:
                    plt.close(self._fig)
                except Exception:
                    pass
            except Exception:
                self._display_handle = None
        else:
            # Start a periodic refresh timer (runs in GUI event loop).
            try:
                self._timer = self._fig.canvas.new_timer(interval=200)
                self._timer.add_callback(self._refresh)
                self._timer.start()
            except Exception:
                self._timer = None

            # Attempt to pop up a window without blocking.
            try:
                plt.show(block=False)
            except Exception:
                pass

    def _on_close(self, *_args):
        """Mark the plotter closed and stop its refresh timer.

        Args:
            *_args: Ignored; accepts any arguments from the close event.
        """
        self._closed = True
        try:
            if self._timer is not None:
                self._timer.stop()
        except Exception:
            pass

    def _refresh(self):
        """Redraw the path plot from the current history buffer.

        No-op when the figure is closed or the history length is unchanged.
        """
        if self._closed:
            return
        pts = self._history.snapshot_xyz()
        if len(pts) == self._last_len:
            return
        self._last_len = len(pts)
        if not pts:
            # History cleared: clear artists so the plot reflects it.
            try:
                self._line.set_data([], [])
                self._line.set_3d_properties([])
            except Exception:
                pass
            try:
                if self._scatter is not None:
                    self._scatter.remove()
                    self._scatter = None
            except Exception:
                pass
            try:
                self._pt.set_data([], [])
                self._pt.set_3d_properties([])
            except Exception:
                pass

            # Force a draw/update.
            if self._display_handle is not None and self._inline_backend:
                try:
                    self._fig.canvas.draw()
                    buf = io.BytesIO()
                    self._fig.savefig(buf, format="png")
                    self._display_handle.update(Image(data=buf.getvalue()))
                except Exception:
                    pass
            else:
                try:
                    self._fig.canvas.draw_idle()
                except Exception:
                    pass
                if self._display_handle is not None:
                    try:
                        self._display_handle.update(self._fig)
                    except Exception:
                        pass
            return

        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        zs = [p[2] for p in pts]

        # Line connecting positions.
        try:
            self._line.set_data(xs, ys)
            self._line.set_3d_properties(zs)
        except Exception:
            pass

        # Markers for the full history.
        try:
            if self._scatter is not None:
                self._scatter.remove()
        except Exception:
            pass

        try:
            self._scatter = self._ax.scatter(
                xs, ys, zs, c="red", s=12, depthshade=False
            )
        except Exception:
            self._scatter = None
        self._pt.set_data([xs[-1]], [ys[-1]])
        self._pt.set_3d_properties([zs[-1]])

        # Use fixed limits for a stable view.
        try:
            self._ax.set_xlim(*bed.x_lim)
            self._ax.set_ylim(*bed.y_lim)
            self._ax.set_zlim(*bed.z_lim)
        except Exception:
            pass

        # Draw/update depending on backend.
        if self._display_handle is not None and self._inline_backend:
            # Inline backend: explicitly render to PNG and update the output.
            # Updating the raw Figure object can be deferred until cell end.
            try:
                self._fig.canvas.draw()
                buf = io.BytesIO()
                self._fig.savefig(buf, format="png")
                self._display_handle.update(Image(data=buf.getvalue()))
            except Exception:
                pass
        else:
            try:
                self._fig.canvas.draw_idle()
            except Exception:
                pass

            if self._display_handle is not None:
                try:
                    self._display_handle.update(self._fig)
                except Exception:
                    pass

    def force_refresh(self) -> None:
        """Force a refresh (useful for Jupyter inline backends)."""
        try:
            self._refresh()
        finally:
            # Some interactive backends need an event flush.
            try:
                self._fig.canvas.flush_events()
            except Exception:
                pass


G_CODES = {
    "absolute": "G90",
    "relative": "G91",
    "homing": "G28",
    "finish": "M400",
    "set_speed_limit": "M203",
    "current_position": "M114",
}
DIRECTION_PREFIXES = {
    "north": "Y",
    "south": "Y-",
    "east": "X",
    "west": "X-",
    "up": "Z",
    "down": "Z-",
}


# ------------------------------------------------------------
# Virtual Marlin serial device (pure Python)
#
# Usage: Stage('virtual', 115200)
# - macOS/Linux: creates a PTY slave path and connects via pyserial.
# - Windows: uses a TCP server and connects via pyserial's socket:// URL.
# ------------------------------------------------------------


def _vs_strip_comments(line: str) -> str:
    """Strip a Marlin-style trailing comment and surrounding whitespace.

    Args:
        line (str): A single line, possibly ending with a ``;`` comment.

    Returns:
        str: The line with everything from the first ``;`` removed and
        whitespace trimmed.
    """
    # Very small Marlin-like comment handling: ';' starts a comment.
    if ";" in line:
        line = line.split(";", 1)[0]
    return line.strip()


def _vs_is_float(s: str) -> bool:
    """Return whether ``s`` can be parsed as a float.

    Args:
        s (str): The string to test.

    Returns:
        bool: True if ``float(s)`` succeeds, False otherwise.
    """
    try:
        float(s)
        return True
    except ValueError:
        return False


def _vs_parse_args(tokens: List[str]) -> Dict[str, float]:
    """Parse Marlin-style command tokens into an argument mapping.

    Supports both compact form (X10) and split form (X 10) used in
    enderscope.py.

    Args:
        tokens (list of str): The command tokens, excluding the leading
            command word.

    Returns:
        Dict[str, float]: Arguments keyed by axis/command letter (e.g. 'X').
    """
    args: Dict[str, float] = {}
    i = 0
    while i < len(tokens):
        t = tokens[i]
        if not t:
            i += 1
            continue
        t = t.strip()
        if len(t) == 1 and t.upper() in ("X", "Y", "Z", "E", "F", "S"):
            # Split form: X 10
            if i + 1 < len(tokens) and _vs_is_float(tokens[i + 1]):
                args[t.upper()] = float(tokens[i + 1])
                i += 2
                continue
        # Compact form: X10, Y-5
        k = t[0].upper()
        if k in ("X", "Y", "Z", "E", "F", "S") and len(t) > 1 and _vs_is_float(t[1:]):
            args[k] = float(t[1:])
        i += 1
    return args


class _VirtualMarlinState:
    """Mutable kinematic state for the virtual Marlin firmware.

    Holds the current XYZE position, absolute/relative flags, feedrate, and a
    position history.
    """

    def __init__(self):
        """Initialize the firmware at the origin with default settings."""
        self.x = 0.0
        self.y = 0.0
        self.z = 0.0
        self.e = 0.0
        self.absolute_xyz = True
        self.absolute_e = True
        self.feedrate = 1500.0
        self.history = _VirtualPositionHistory()
        self.history.add(self.x, self.y, self.z, self.e)


class _VirtualMarlinProtocol:
    """Parse Marlin commands and update the virtual firmware state.

    Invokes a position-update callback whenever a move or home changes the
    reported position.
    """

    def __init__(self, on_position_update=None):
        """Create the protocol.

        Args:
            on_position_update (Callable | None, optional): Callback invoked as
                ``cb(x, y, z, e)`` after a position change. Defaults to None.
        """
        self.state = _VirtualMarlinState()
        self._on_position_update = on_position_update

    def startup_lines(self) -> List[str]:
        """Return the banner lines emitted on virtual firmware startup.

        Returns:
            List[str]: Lines the device writes before the first command.
        """
        # Keep it minimal; Stage.write_code will skip until it sees "ok".
        return ["start", "echo:Marlin (virtual)"]

    def handle(self, raw_line: str) -> List[str]:
        """Process one incoming line and return the firmware's response lines.

        Args:
            raw_line (str): A raw serial line (may include a checksum/newlines).

        Returns:
            List[str]: Response lines to write back to the host.
        """
        line = raw_line.strip("\r\n")
        if not line:
            return []

        # Accept and ignore checksums/line numbers like: N123 G0 X10*45
        line_wo_checksum = line.split("*", 1)[0].strip()
        if line_wo_checksum.upper().startswith("N"):
            parts = line_wo_checksum.split()
            if len(parts) >= 2:
                line_wo_checksum = " ".join(parts[1:])

        line_wo_checksum = _vs_strip_comments(line_wo_checksum)
        if not line_wo_checksum:
            return []

        parts = line_wo_checksum.split()
        cmd = parts[0].upper()
        args = _vs_parse_args(parts[1:])

        if cmd in ("G0", "G00", "G1", "G01"):
            return self._handle_move(args)
        if cmd == "G28":
            return self._handle_home(args)
        if cmd == "G90":
            self.state.absolute_xyz = True
            return ["ok"]
        if cmd == "G91":
            self.state.absolute_xyz = False
            return ["ok"]
        if cmd == "M82":
            self.state.absolute_e = True
            return ["ok"]
        if cmd == "M83":
            self.state.absolute_e = False
            return ["ok"]
        if cmd == "M203":
            # Speed limits (ignored, but acknowledged)
            return ["ok"]
        if cmd == "M400":
            # Finish moves
            return ["ok"]
        if cmd == "M114":
            # Current position: Stage.get_position expects one line, then an ok line.
            s = self.state
            pos = (
                f"X:{s.x:.2f} Y:{s.y:.2f} Z:{s.z:.2f} E:{s.e:.2f} " f"Count X:0 Y:0 Z:0"
            )
            return [pos, "ok"]

        return [f'echo:Unknown command: "{line_wo_checksum}"', "ok"]

    def _handle_home(self, args: Dict[str, float]) -> List[str]:
        """Handle a G28 home command, zeroing the requested (or all) axes.

        Args:
            args (Dict[str, float]): Parsed command arguments keyed by axis.

        Returns:
            List[str]: The firmware response (``["ok"]``).
        """
        # Home selected axes if specified, else all.
        has_axis = any(k in args for k in ("X", "Y", "Z"))
        if not has_axis:
            self.state.x = 0.0
            self.state.y = 0.0
            self.state.z = 0.0
        else:
            if "X" in args:
                self.state.x = 0.0
            if "Y" in args:
                self.state.y = 0.0
            if "Z" in args:
                self.state.z = 0.0

        self.state.history.add(self.state.x, self.state.y, self.state.z, self.state.e)
        if self._on_position_update is not None:
            try:
                self._on_position_update(
                    self.state.x, self.state.y, self.state.z, self.state.e
                )
            except Exception:
                pass
        return ["ok"]

    def _handle_move(self, args: Dict[str, float]) -> List[str]:
        """Handle a G0/G1 move command, updating position and feedrate.

        Args:
            args (Dict[str, float]): Parsed command arguments keyed by axis.

        Returns:
            List[str]: The firmware response (``["ok"]``).
        """
        s = self.state
        if "F" in args:
            s.feedrate = float(args["F"])

        def apply_axis(cur: float, key: str) -> float:
            """Resolve an axis value honoring the absolute/relative XYZ mode.

            Args:
                cur (float): The current coordinate on that axis.
                key (str): Axis key (``X``/``Y``/``Z``) to look up in ``args``.

            Returns:
                float: The target coordinate, or the current value if the axis
                is absent from ``args``.
            """
            if key not in args:
                return cur
            v = float(args[key])
            return v if s.absolute_xyz else (cur + v)

        s.x = apply_axis(s.x, "X")
        s.y = apply_axis(s.y, "Y")
        s.z = apply_axis(s.z, "Z")

        # E is rarely used by your Stage, but keep it consistent.
        if "E" in args:
            ev = float(args["E"])
            s.e = ev if s.absolute_e else (s.e + ev)

        s.history.add(s.x, s.y, s.z, s.e)
        if self._on_position_update is not None:
            try:
                self._on_position_update(s.x, s.y, s.z, s.e)
            except Exception:
                pass

        return ["ok"]


class _VirtualSerialBackend:
    """Abstract transport for the virtual Marlin device.

    Subclasses expose a pyserial endpoint (a PTY on Unix, a socket on Windows)
    so the firmware loop can speak serial over a real file descriptor.
    """

    def endpoint(self) -> str:
        """Return the pyserial endpoint this backend exposes.

        Returns:
            str: The endpoint path/URL.
        """
        raise NotImplementedError

    def start(self) -> None:
        """Open the underlying transport for use."""
        raise NotImplementedError

    def close(self) -> None:
        """Release the underlying transport."""
        raise NotImplementedError

    def read_line(self, timeout: float) -> Optional[bytes]:
        """Read one newline-terminated line from the transport.

        Args:
            timeout (float): Seconds to wait before giving up.

        Returns:
            Optional[bytes]: A line including its terminator, or ``None`` if no
            complete line arrived within the timeout.
        """
        raise NotImplementedError

    def write(self, data: bytes) -> None:
        """Write raw bytes to the transport.

        Args:
            data (bytes): The bytes to write.
        """
        raise NotImplementedError


class _PtyBackend(_VirtualSerialBackend):
    """Unix PTY transport for the virtual Marlin device."""

    def __init__(self):
        """Initialize the PTY backend with no open descriptors."""
        self._master_fd: Optional[int] = None
        self._slave_name: Optional[str] = None
        self._buf = bytearray()

    def start(self) -> None:
        """Open a new PTY pair and expose its slave as the endpoint."""
        import pty

        mfd, sfd = pty.openpty()
        self._master_fd = mfd
        self._slave_name = os.ttyname(sfd)
        try:
            os.set_blocking(self._master_fd, False)
        except Exception:
            pass

    def endpoint(self) -> str:
        """Return the PTY slave device path.

        Raises:
            RuntimeError: If the backend has not been started.

        Returns:
            str: The slave device path.
        """
        if not self._slave_name:
            raise RuntimeError("PTY backend not started")
        return self._slave_name

    def close(self) -> None:
        """Close the master file descriptor if open."""
        if self._master_fd is not None:
            try:
                os.close(self._master_fd)
            except OSError:
                pass
            self._master_fd = None

    def read_line(self, timeout: float) -> Optional[bytes]:
        """Read one line from the PTY master within the timeout.

        Args:
            timeout (float): Seconds to wait for a complete line.

        Returns:
            Optional[bytes]: A terminated line, or ``None`` if none arrived.
        """
        if self._master_fd is None:
            return None
        deadline = time.time() + timeout
        while time.time() < deadline:
            try:
                chunk = os.read(self._master_fd, 1024)
                if chunk:
                    self._buf.extend(chunk)
                line = self._try_split_line()
                if line is not None:
                    return line
            except BlockingIOError:
                pass
            except OSError:
                return None
            time.sleep(0.01)
        return None

    def _try_split_line(self) -> Optional[bytes]:
        """Pull one complete line out of the read buffer.

        Handles both ``\\n`` and ``\\r\\n`` terminators.

        Returns:
            Optional[bytes]: The consumed line including its terminator, or
            ``None`` if no complete line is buffered.
        """
        for sep in (b"\n", b"\r"):
            idx = self._buf.find(sep)
            if idx != -1:
                out = bytes(self._buf[: idx + 1])
                del self._buf[: idx + 1]
                if out.endswith(b"\r") and self._buf[:1] == b"\n":
                    del self._buf[:1]
                    out = out[:-1] + b"\n"
                return out
        return None

    def write(self, data: bytes) -> None:
        """Write bytes to the PTY master, ignoring transient OSErrors.

        Args:
            data (bytes): The bytes to write.
        """
        if self._master_fd is None:
            return
        try:
            os.write(self._master_fd, data)
        except OSError:
            pass


class _SocketBackend(_VirtualSerialBackend):
    """Windows socket transport for the virtual Marlin device."""

    def __init__(self, host: str = "127.0.0.1", port: int = 0):
        """Create the socket backend.

        Args:
            host (str, optional): Bind host. Defaults to "127.0.0.1".
            port (int, optional): Bind port; ``0`` lets the OS pick one.
                Defaults to 0.
        """
        self.host = host
        self.port = port
        self._srv: Optional[socket.socket] = None
        self._conn: Optional[socket.socket] = None
        self._buf = bytearray()

    def start(self) -> None:
        """Bind and listen on the socket, capturing the assigned port."""
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind((self.host, self.port))
        srv.listen(1)
        srv.settimeout(0.2)
        self._srv = srv
        self.port = srv.getsockname()[1]

    def endpoint(self) -> str:
        """Return the pyserial ``socket://`` endpoint for this backend.

        Returns:
            str: A ``socket://host:port`` URL.
        """
        return f"socket://{self.host}:{self.port}"

    def close(self) -> None:
        """Close the client connection and the listening socket."""
        if self._conn is not None:
            try:
                self._conn.close()
            except OSError:
                pass
            self._conn = None
        if self._srv is not None:
            try:
                self._srv.close()
            except OSError:
                pass
            self._srv = None

    def _ensure_conn(self) -> Optional[socket.socket]:
        """Accept and cache an incoming client connection.

        Returns:
            Optional[socket.socket]: The cached connection, or ``None`` if none
            is available yet.
        """
        if self._conn is not None:
            return self._conn
        if self._srv is None:
            return None
        try:
            conn, _ = self._srv.accept()
            conn.settimeout(0.2)
            self._conn = conn
            return conn
        except socket.timeout:
            return None
        except OSError:
            return None

    def read_line(self, timeout: float) -> Optional[bytes]:
        """Read one line from the client connection within the timeout.

        Args:
            timeout (float): Seconds to wait for a complete line.

        Returns:
            Optional[bytes]: A terminated line, or ``None`` if none arrived.
        """
        deadline = time.time() + timeout
        while time.time() < deadline:
            conn = self._ensure_conn()
            if conn is None:
                time.sleep(0.01)
                continue
            try:
                chunk = conn.recv(1024)
                if not chunk:
                    try:
                        conn.close()
                    except OSError:
                        pass
                    self._conn = None
                    continue
                self._buf.extend(chunk)
                line = self._try_split_line()
                if line is not None:
                    return line
            except socket.timeout:
                time.sleep(0.01)
            except OSError:
                self._conn = None
                return None
        return None

    def _try_split_line(self) -> Optional[bytes]:
        """Pull one complete line out of the read buffer.

        Handles both ``\\n`` and ``\\r\\n`` terminators.

        Returns:
            Optional[bytes]: The consumed line including its terminator, or
            ``None`` if no complete line is buffered.
        """
        for sep in (b"\n", b"\r"):
            idx = self._buf.find(sep)
            if idx != -1:
                out = bytes(self._buf[: idx + 1])
                del self._buf[: idx + 1]
                if out.endswith(b"\r") and self._buf[:1] == b"\n":
                    del self._buf[:1]
                    out = out[:-1] + b"\n"
                return out
        return None

    def write(self, data: bytes) -> None:
        """Send bytes to the client, dropping the connection on error.

        Args:
            data (bytes): The bytes to send.
        """
        conn = self._ensure_conn()
        if conn is None:
            return
        try:
            conn.sendall(data)
        except OSError:
            self._conn = None


class _VirtualMarlinDevice:
    """Wire a virtual Marlin firmware to a pyserial endpoint over a thread.

    Spawns a daemon thread that feeds host commands to the protocol and writes
    responses back through the chosen backend (PTY on Unix, socket on Windows).
    """

    def __init__(self, baudrate: int):
        """Create and start the virtual device.

        Args:
            baudrate (int): Baud rate to pass through to pyserial.
        """
        self._position_update_event = threading.Event()

        def _notify_position_update(_x, _y, _z, _e):
            """Signal that the position changed.

            Args:
                _x (float): X coordinate (unused).
                _y (float): Y coordinate (unused).
                _z (float): Z coordinate (unused).
                _e (float): Extruder coordinate (unused).
            """
            self._position_update_event.set()

        self._proto = _VirtualMarlinProtocol(on_position_update=_notify_position_update)
        self.history = self._proto.state.history
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

        if os.name == "nt":
            self._backend: _VirtualSerialBackend = _SocketBackend()
        else:
            self._backend = _PtyBackend()

        self._backend.start()

        # Connect with pyserial to the exposed endpoint
        ep = self._backend.endpoint()
        if ep.startswith("socket://"):
            self.serial = serial.serial_for_url(
                ep, baudrate=baudrate, timeout=1, write_timeout=1
            )
        else:
            self.serial = serial.Serial(
                ep, baudrate=baudrate, timeout=1, write_timeout=1
            )

        # Emit a short startup banner
        for line in self._proto.startup_lines():
            self._backend.write((line + "\n").encode("utf-8"))

        self._thread = threading.Thread(
            target=self._run, name="VirtualMarlin", daemon=True
        )
        self._thread.start()

        atexit.register(self.close)

    def close(self):
        """Stop the firmware thread and release the backend and serial port."""
        self._stop.set()
        try:
            if self._thread is not None:
                self._thread.join(timeout=0.5)
        except Exception:
            pass
        try:
            self._backend.close()
        except Exception:
            pass
        try:
            self.serial.close()
        except Exception:
            pass

    def _run(self):
        """Firmware loop: relay host commands into the protocol and back out."""
        while not self._stop.is_set():
            raw = self._backend.read_line(timeout=0.1)
            if not raw:
                continue
            try:
                text = raw.decode("utf-8", errors="replace")
            except Exception:
                continue
            for out in self._proto.handle(text):
                self._backend.write((out + "\n").encode("utf-8"))


def list_ports():
    """List the serial ports available on this machine.

    Returns:
        list: The pyserial ``comports()`` result.
    """
    return comports()


def default_printer_port(pattern: str = "USB"):
    """Return the first serial port whose description matches a pattern.

    Args:
        pattern (str, optional): Substring to look for in a port's
            description. Defaults to "USB".

    Returns:
        The first matching port, or the first port when none match.
    """
    ports = list_ports()
    for port in ports:
        if pattern in port.description:
            return port
    return ports[0]


class SerialDevice:
    """Base serial wrapper for a printer/firmware over pyserial.

    Pass ``port="virtual"`` to attach a pure-Python Marlin firmware instead of
    a physical serial port.
    """

    def __init__(
        self,
        port,
        baud_rate,
        parity=serial.PARITY_NONE,
        stop_bits=serial.STOPBITS_ONE,
        byte_size=serial.EIGHTBITS,
    ):
        """Open the serial port, or a virtual Marlin device for ``"virtual"``.

        Args:
            port: A serial port string/path, a pyserial port object, or the
                literal string ``"virtual"``.
            baud_rate (int): Baud rate of the connection.
            parity: Parity setting. Defaults to ``serial.PARITY_NONE``.
            stop_bits: Stop-bit count. Defaults to ``serial.STOPBITS_ONE``.
            byte_size: Byte size. Defaults to ``serial.EIGHTBITS``.
        """
        self._virtual_device = None
        if isinstance(port, str) and port.lower() == "virtual":
            # Create a virtual Marlin device and attach pyserial to it.
            self._virtual_device = _VirtualMarlinDevice(baudrate=baud_rate)
            self.serial = self._virtual_device.serial
        else:
            self.serial = serial.Serial()
            self.serial.port = port if isinstance(port, str) else port.device
            self.serial.baudrate = baud_rate
            self.serial.parity = parity
            self.serial.stopbits = stop_bits
            self.serial.bytesize = byte_size
            self.serial.timeout = 1
            self.serial.write_timeout = 1
            self.serial.open()
            while not self.serial.isOpen():
                sleep(0.1)

    def flush_serial_buffer(self):
        """Drain all pending bytes from the serial input buffer."""
        while self.serial.in_waiting > 0:
            self.serial.read()

    def write_code(self, code):
        """Write a single G-code/M-code line to the serial port.

        Args:
            code (str): The command string; a trailing newline is added if
                missing.
        """
        if not code.endswith("\n"):
            code += "\n"
        self.serial.write(bytes(code, "utf-8"))


class Stage(SerialDevice):
    """
    This is the 3 axis stage that moves the sample
    """

    def __init__(
        self,
        port,
        baud_rate,
        homing=False,
        parity=serial.PARITY_NONE,
        stop_bits=serial.STOPBITS_ONE,
        byte_size=serial.EIGHTBITS,
        plot_virtual_path: bool = True,
    ):
        """Open a serial (or virtual) stage and optionally home it.

        Args:
            port: Serial port path/object, or the string ``"virtual"`` for a
                pure-Python Marlin firmware.
            baud_rate (int): Baud rate of the connection.
            homing (bool, optional): Home the stage on all axes after opening.
                Defaults to False.
            parity: Parity setting. Defaults to ``serial.PARITY_NONE``.
            stop_bits: Stop-bit count. Defaults to ``serial.STOPBITS_ONE``.
            byte_size: Byte size. Defaults to ``serial.EIGHTBITS``.
            plot_virtual_path (bool, optional): For a virtual stage, show a live
                XYZ path plot. Defaults to True.
        """
        super().__init__(port, baud_rate, parity, stop_bits, byte_size)

        # If we're using the virtual stage, pop up a live XYZ path plot.
        self._virtual_path_plotter = None
        if plot_virtual_path and getattr(self, "_virtual_device", None) is not None:
            try:
                self._virtual_path_plotter = _VirtualStagePathPlotter(
                    self._virtual_device.history,
                    title="Virtual Stage XYZ Path",
                )
            except Exception:
                self._virtual_path_plotter = None

        if homing == True:
            self.home()

    def get_position_history(self, xyze: bool = False):
        """Return the recorded position history for a virtual stage.

        Args:
            xyze (bool, optional): When True, return ``(x, y, z, e)`` tuples; when
                False, return ``(x, y, z)`` tuples. Defaults to False.

        Returns:
            list: The position history, or an empty list for a non-virtual stage.
        """
        vd = getattr(self, "_virtual_device", None)
        if vd is None or not hasattr(vd, "history"):
            return []
        return vd.history.snapshot_xyze() if xyze else vd.history.snapshot_xyz()

    def get_history(self, xyze: bool = False):
        """Return the recorded history for a virtual stage.

        When ``xyze`` is False, extruder values are stripped from the
        ``(x, y, z, e)`` elements; when True, the underlying elements are
        returned unchanged. Non-virtual stages return an empty list.

        Args:
            xyze (bool, optional): When True, keep ``(x, y, z, e)`` tuples;
                when False, return ``(x, y, z)`` tuples. Defaults to False.

        Returns:
            list: The history tuples, or an empty list for a non-virtual stage.
        """
        hist = self.get_position_history(xyze=xyze)
        if not xyze:
            try:
                return [(x, y, z) for (x, y, z, _e) in hist]
            except Exception:
                return [(p[0], p[1], p[2]) for p in hist]
        return list(hist)

    def clear_history(self, keep_current: bool = True, debug: bool = False):
        """Clear the recorded position history for a virtual stage.

        Args:
            keep_current (bool, optional): When True, reset the history to the
                current ``(x, y, z)`` position rather than emptying it. Defaults
                to True.
            debug (bool, optional): Forwarded to the position query. Defaults to
                False.
        """
        vd = getattr(self, "_virtual_device", None)
        if vd is None or not hasattr(vd, "history"):
            return

        if keep_current:
            try:
                x, y, z = self.get_position(debug=debug)
                vd.history.reset_to(x, y, z, 0.0)
            except Exception:
                try:
                    vd.history.clear()
                except Exception:
                    pass
        else:
            try:
                vd.history.clear()
            except Exception:
                pass

    def set_history(self, points: List[Tuple[float, float, float]]):
        """Replace the virtual stage history with a list of (x, y, z) points.

        Updates the live plot when one is enabled.

        Args:
            points (list of tuple): ``(x, y, z)`` points that become the new
                history.
        """
        vd = getattr(self, "_virtual_device", None)
        if vd is None or not hasattr(vd, "history"):
            return

        try:
            vd.history.set_xyz(points)
        except Exception:
            # Fallback: clear and re-add
            try:
                vd.history.clear()
                for x, y, z in points:
                    vd.history.add(x, y, z, 0.0)
            except Exception:
                pass

        if getattr(self, "_virtual_path_plotter", None) is not None:
            try:
                self._virtual_path_plotter._last_len = -1
            except Exception:
                pass
            try:
                self._virtual_path_plotter.force_refresh()
            except Exception:
                pass

        # Ensure the plot updates even if the length matches a prior state.
        if getattr(self, "_virtual_path_plotter", None) is not None:
            try:
                self._virtual_path_plotter._last_len = -1
            except Exception:
                pass
            try:
                self._virtual_path_plotter.force_refresh()
            except Exception:
                pass

    async def write_code(self, code, check_ok=True, debug=False, call_back=None):
        """Write a command and read the firmware's response line.

        Args:
            code (str): The G-code/M-code command string.
            check_ok (bool, optional): When True, keep reading until a line
                starting with ``ok`` is received. Defaults to True.
            debug (bool, optional): Echo the command and non-ok responses.
                Defaults to False.
            call_back (Callable | None, optional): Awaitable callback invoked
                between response reads. Defaults to None.

        Returns:
            str: The final response line read from the serial port.
        """
        super().write_code(code)
        response = self.serial.readline().decode("utf-8")
        if check_ok:
            while not response.startswith("ok"):
                if debug:
                    print(response.strip("\n"))
                if call_back is not None:
                    await call_back()
                response = self.serial.readline().decode("utf-8")
        if debug:
            print(code)

        # In notebooks (inline backend), timers may not run; refresh after each
        # command that could update the position.
        if getattr(self, "_virtual_path_plotter", None) is not None:
            try:
                head = (code.strip().split()[:1] or [""])[0].upper()
                if head in ("G0", "G00", "G1", "G01", "G28", "M114"):
                    self._virtual_path_plotter.force_refresh()
            except Exception:
                pass
        return response

    async def set_speed(self, speed, debug=False, call_back=None):
        """Set the stage feedrate (in mm/min) without moving.

        Args:
            speed (float): Feedrate in mm/min.
            debug (bool, optional): Echo the command. Defaults to False.
            call_back (Callable | None, optional): Awaitable callback forwarded to
                :meth:`write_code`. Defaults to None.
        """
        code = f"G0 F{speed}"
        await self.write_code(code, debug=debug, call_back=call_back)

    async def set_speed_limit(self, speed, axis="x", debug=False, call_back=None):
        """Set the speed limit for a single axis.

        Args:
            speed (float): Speed limit in mm/min.
            axis (str, optional): Axis to limit, one of 'x', 'y', 'z'.
                Defaults to "x".
            debug (bool, optional): Echo the command. Defaults to False.
            call_back (Callable | None, optional): Awaitable callback forwarded to
                :meth:`write_code`. Defaults to None.
        """
        await self.write_code(
            f'{G_CODES["set_speed_limit"]} {axis.upper()}{speed}',
            debug=debug,
            call_back=call_back,
        )

    async def move_absolute(self, x, y, z=None, debug=False, call_back=None):
        """Move the stage to absolute coordinates.

        Args:
            x (float): Target X coordinate in mm.
            y (float): Target Y coordinate in mm.
            z (float, optional): Target Z coordinate in mm; when omitted, Z is
                left unchanged. Defaults to None.
            debug (bool, optional): Echo the command. Defaults to False.
            call_back (Callable | None, optional): Awaitable callback forwarded to
                :meth:`write_code`. Defaults to None.
        """
        await self.set_absolute()
        if z is None:
            code = f"G0 X {x} Y {y}"
        else:
            code = f"G0 X {x} Y {y} Z {z}"
        await self.write_code(code, debug=debug, call_back=call_back)

    async def move_position(self, p, debug=False, call_back=None):
        """Move the stage to a stored ``(x, y)`` or ``(x, y, z)`` position.

        Args:
            p (tuple, optional): A 2- or 3-tuple of coordinates; when None, no
                move is issued.
            debug (bool, optional): Echo the command. Defaults to False.
            call_back (Callable | None, optional): Awaitable callback forwarded to
                :meth:`write_code`. Defaults to None.
        """
        if p is not None:
            await self.set_absolute()
            if len(p) < 3:
                x, y = p
                code = f"G0 X {x} Y {y}"
            else:
                x, y, z = p
                code = f"G0 X {x} Y {y} Z {z}"
            await self.write_code(code, debug=debug, call_back=call_back)

    async def move_relative(self, x, y, z=None, debug=False, call_back=None):
        """Move the stage by a relative distance in mm.

        Args:
            x (float): Relative X displacement in mm.
            y (float): Relative Y displacement in mm.
            z (float, optional): Relative Z displacement in mm; when omitted, Z
                is left unchanged. Defaults to None.
            debug (bool, optional): Echo the command. Defaults to False.
            call_back (Callable | None, optional): Awaitable callback forwarded to
                :meth:`write_code`. Defaults to None.
        """
        await self.set_relative(debug=debug)
        if z is None:
            code = f"G0 X {x} Y {y}"
        else:
            code = f"G0 X {x} Y {y} Z {z}"
        if debug:
            print(code)
        await self.write_code(code, debug=debug, call_back=call_back)

    async def move_towards(self, direction, distance, debug=False, call_back=None):
        """Move the stage a distance in a named direction.

        Args:
            direction (str): A direction name, one of 'up', 'down', 'north',
                'south', 'east', 'west'.
            distance (float): Distance to move in mm.
            debug (bool, optional): Echo the command. Defaults to False.
            call_back (Callable | None, optional): Awaitable callback forwarded to
                :meth:`write_code`. Defaults to None.
        """
        await self.set_relative()
        if direction.lower() in ("up", "down"):
            code = f"G0 {DIRECTION_PREFIXES[direction.lower()]}{distance}"
        else:
            code = f"G0 {DIRECTION_PREFIXES[direction.lower()]}{distance}"
        await self.write_code(code, debug=debug, call_back=call_back)

    async def move_axis(self, axis, distance, debug=False, call_back=None):
        """Move the stage a relative distance along a single axis.

        Args:
            axis (str): Axis to move along, one of 'x', 'y', 'z'.
            distance (float): Distance to move in mm.
            debug (bool, optional): Echo the command. Defaults to False.
            call_back (Callable | None, optional): Awaitable callback forwarded to
                :meth:`write_code`. Defaults to None.
        """
        await self.set_relative()
        code = f"G0 {axis.upper()}{distance}"
        await self.write_code(code, debug=debug, call_back=call_back)

    async def get_position(self, dict=False, debug=False, call_back=None):
        """Query and return the stage's current position.

        Args:
            dict (bool, optional): When True, return a ``{axis: value}``
                mapping; otherwise return an ``(x, y, z)`` tuple. Defaults to
                False.
            debug (bool, optional): Echo the raw response. Defaults to False.
            call_back (Callable | None, optional): Awaitable callback forwarded
                to :meth:`write_code`. Defaults to None.

        Returns:
            The current position as a tuple or dict (see ``dict``), or ``None``
            if the response is not acknowledged.
        """
        self.flush_serial_buffer()
        response = await self.write_code(
            G_CODES["current_position"], check_ok=False, call_back=call_back
        )
        if debug:
            print(response)
        ok = self.serial.readline()
        if not ok.decode("utf-8").startswith("ok"):
            print("Error reading stage position")
            return
        position = response.split(" Count")[0]
        parts = position.split()
        positions = {part.split(":")[0]: float(part.split(":")[1]) for part in parts}
        if dict == False:
            order = ["X", "Y", "Z"]
            positions = tuple([positions[field] for field in order])
        return positions

    async def home(self, debug=False, call_back=None):
        """Home the stage on all axes.

        Args:
            debug (bool, optional): Echo the command. Defaults to False.
            call_back (Callable | None, optional): Awaitable callback forwarded
                to :meth:`write_code`. Defaults to None.
        """
        await self.write_code(G_CODES["homing"], debug=debug, call_back=call_back)

    async def safe_home(self, debug=False, call_back=None):
        """Home the stage and detect whether the homing was likely incomplete.

        Args:
            debug (bool, optional): Echo the command. Defaults to False.
            call_back (Callable | None, optional): Awaitable callback forwarded
                to :meth:`write_code`. Defaults to None.

        Returns:
            bool: True if the homing took longer than 2 s, which may indicate an
            incomplete or stuck home.
        """
        before = timer()
        await self.home(debug=debug, call_back=call_back)
        after = timer()
        return after - before > 2

    async def finish_moves(self, debug=False, call_back=None):
        """Block until the current move queue is drained.

        Args:
            debug (bool, optional): Echo the command. Defaults to False.
            call_back (Callable | None, optional): Awaitable callback forwarded
                to :meth:`write_code`. Defaults to None.
        """
        await self.write_code(G_CODES["finish"], debug=debug, call_back=call_back)

    async def set_relative(self, debug=False, call_back=None):
        """Switch the stage to relative (incremental) motion mode.

        Args:
            debug (bool, optional): Echo the command. Defaults to False.
            call_back (Callable | None, optional): Awaitable callback forwarded
                to :meth:`write_code`. Defaults to None.
        """
        await self.write_code(G_CODES["relative"], debug=debug, call_back=call_back)

    async def set_absolute(self, debug=False, call_back=None):
        """Switch the stage to absolute motion mode.

        Args:
            debug (bool, optional): Echo the command. Defaults to False.
            call_back (Callable | None, optional): Awaitable callback forwarded
                to :meth:`write_code`. Defaults to None.
        """
        await self.write_code(G_CODES["absolute"], debug=debug, call_back=call_back)
