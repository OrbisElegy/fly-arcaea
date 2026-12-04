"""Play normalized touch events through the scrcpy v3.3.4 control socket."""

from __future__ import annotations

import hashlib
import math
import re
import secrets
import socket
import struct
import subprocess
import tempfile
import time
from collections.abc import Iterable, Iterator, Sequence
from contextlib import ExitStack, contextmanager, suppress
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path
from typing import Protocol


SERVER_VERSION = "3.3.4"
SERVER_URL = "https://github.com/Genymobile/scrcpy/releases/download/v3.3.4/scrcpy-server-v3.3.4"
SERVER_SHA256 = "8588238c9a5a00aa542906b6ec7e6d5541d9ffb9b5d0f6e1bc0e365e2303079e"

# See app/src/control_msg.c and server/.../control/Controller.java at v3.3.4.
_TOUCH_MESSAGE = struct.Struct("!BBQiiHHHII")
_INJECT_TOUCH = 2
_ACTION = {"down": 0, "up": 1, "move": 2}
_MAX_TOUCHES = 10


class TouchEvent(Protocol):
    t_ms: float
    contact_id: int
    phase: str
    x: float
    y: float


@dataclass(frozen=True)
class PlaybackResult:
    event_count: int
    frame_count: int
    duration_ms: float
    screen_size: tuple[int, int] | None


@dataclass(frozen=True)
class _Event:
    t_ms: float
    contact_id: int
    phase: str
    x: float
    y: float


def _number(value: float, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be numeric")
    try:
        result = float(value)
    except OverflowError as error:
        raise ValueError(f"{label} must be finite") from error
    if not math.isfinite(result):
        raise ValueError(f"{label} must be finite")
    return result


def _validate_events(events: Iterable[TouchEvent]) -> list[_Event]:
    validated = []
    active: set[int] = set()
    previous = 0.0
    for index, event in enumerate(events, start=1):
        t_ms = _number(event.t_ms, f"event {index} time")
        if t_ms < previous:
            raise ValueError(f"event {index} time must be nonnegative and nondecreasing")
        pointer = event.contact_id
        if type(pointer) is not int or not 0 <= pointer < 1 << 63:
            raise ValueError(f"event {index} contact_id must be a nonnegative signed 64-bit integer")
        phase = event.phase
        if phase not in ("down", "move", "up"):
            raise ValueError(f"unknown phase at event {index}: {phase!r}")
        x = _number(event.x, f"event {index} x")
        y = _number(event.y, f"event {index} y")
        if not 0 <= x <= 1 or not 0 <= y <= 1:
            raise ValueError(f"event {index} coordinates must be within [0, 1]")
        if phase == "down":
            if pointer in active:
                raise ValueError(f"event {index} presses an already active contact {pointer}")
            active.add(pointer)
            if len(active) > _MAX_TOUCHES:
                raise ValueError(f"at most {_MAX_TOUCHES} Android contacts can be active")
        elif pointer not in active:
            raise ValueError(f"event {index} uses an inactive contact {pointer}")
        elif phase == "up":
            active.remove(pointer)
        validated.append(_Event(t_ms, pointer, phase, x, y))
        previous = t_ms
    if active:
        raise ValueError(f"missing up events for contacts {sorted(active)}")
    return validated


def _validate_screen_size(size: tuple[int, int]) -> None:
    width, height = size
    if type(width) is not int or type(height) is not int or not 0 < height < width <= 65535:
        raise ValueError("Android screen size must be a landscape width and height in pixels")


def _validate_viewport(
    viewport: tuple[int, int, int, int],
    size: tuple[int, int] | None,
) -> None:
    left, top, width, height = viewport
    if any(type(value) is not int for value in viewport):
        raise ValueError("viewport must contain four integer pixel coordinates or dimensions")
    if left < 0 or top < 0 or width <= 0 or height <= 0:
        raise ValueError("viewport must have a nonnegative origin and positive dimensions")
    if size is not None and (left + width > size[0] or top + height > size[1]):
        raise ValueError("viewport must fit inside the Android screen")


def _verify_server(server_path: Path) -> None:
    digest = hashlib.sha256()
    with server_path.open("rb") as server:
        for block in iter(lambda: server.read(65536), b""):
            digest.update(block)
    if digest.hexdigest() != SERVER_SHA256:
        raise ValueError(f"scrcpy-server SHA-256 does not match official v{SERVER_VERSION}: {server_path}")


def _adb(adb: Sequence[str], *args: str) -> str:
    try:
        result = subprocess.run(
            [*adb, *args], capture_output=True, text=True, encoding="utf-8",
            errors="replace", timeout=15, check=False,
        )
    except subprocess.TimeoutExpired as error:
        raise RuntimeError(f"ADB {args[0]} timed out") from error
    if result.returncode:
        detail = result.stderr.strip() or result.stdout.strip()
        raise RuntimeError(f"ADB {args[0]} failed ({result.returncode}): {detail}")
    return result.stdout.strip()


def _display_size(adb: Sequence[str]) -> tuple[int, int] | None:
    output = _adb(adb, "shell", "dumpsys", "window", "displays")
    primary = False
    for line in output.splitlines():
        display = re.search(r"^\s*Display:\s+mDisplayId=(\d+)\b", line)
        if display:
            primary = display[1] == "0"
        if primary:
            match = re.search(r"\bcur=(\d+)x(\d+)\b", line)
            if match:
                return (int(match[1]), int(match[2]))
    return None


def _quiet_adb(adb: Sequence[str], *args: str) -> None:
    with suppress(OSError, RuntimeError):
        _adb(adb, *args)


def _wait_for_server(port: int, process: subprocess.Popen) -> socket.socket:
    deadline = time.monotonic() + 8.0
    while time.monotonic() < deadline and process.poll() is None:
        try:
            connection = socket.create_connection(("127.0.0.1", port), timeout=0.3)
        except OSError:
            time.sleep(0.03)
            continue
        try:
            # The ADB forward accepts TCP before the Android process starts listening.
            # The server's dummy byte confirms that the control socket actually opened.
            if connection.recv(1) == b"\x00":
                connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                connection.settimeout(2.0)
                return connection
        except OSError:
            pass
        except BaseException:
            connection.close()
            raise
        connection.close()
        time.sleep(0.03)
    raise RuntimeError("scrcpy control socket did not become ready")


def _stop_server(process: subprocess.Popen) -> None:
    try:
        process.wait(timeout=2)
    except subprocess.TimeoutExpired:
        process.terminate()
        try:
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=2)


@contextmanager
def _control_socket(adb: Sequence[str], server_path: Path) -> Iterator[socket.socket]:
    scid = f"{secrets.randbits(31):08x}"
    remote = f"/data/local/tmp/flyarcaea-{scid}.jar"
    with ExitStack() as cleanup, tempfile.TemporaryFile() as log:
        cleanup.callback(_quiet_adb, adb, "shell", "rm", "-f", remote)
        _adb(adb, "push", str(server_path), remote)
        port_text = _adb(adb, "forward", "tcp:0", f"localabstract:scrcpy_{scid}")
        if not port_text.isdecimal() or not 0 < int(port_text) <= 65535:
            raise RuntimeError(f"ADB did not return a TCP forward port: {port_text!r}")
        cleanup.callback(_quiet_adb, adb, "forward", "--remove", f"tcp:{port_text}")
        command = [
            *adb, "shell", f"CLASSPATH={remote}", "app_process", "/",
            "com.genymobile.scrcpy.Server", SERVER_VERSION, f"scid={scid}",
            "tunnel_forward=true", "video=false", "audio=false", "control=true",
            "send_device_meta=false", "send_dummy_byte=true", "power_on=false",
            "clipboard_autosync=false", "cleanup=false",
        ]
        process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        cleanup.callback(_stop_server, process)
        try:
            connection = _wait_for_server(int(port_text), process)
        except RuntimeError as error:
            log.seek(0)
            detail = log.read(8192).decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"{error}\n{detail}".rstrip()) from error
        with connection:
            try:
                yield connection
            finally:
                # Send FIN after the queued input so the server can process the final releases.
                with suppress(OSError):
                    connection.shutdown(socket.SHUT_WR)
        try:
            status = process.wait(timeout=3)
        except subprocess.TimeoutExpired as error:
            raise RuntimeError("scrcpy did not exit after playback") from error
        if status != 0:
            log.seek(0)
            detail = log.read(8192).decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"scrcpy exited with status {status}\n{detail}".rstrip())


def _packet(
    pointer: int,
    phase: str,
    point: tuple[int, int],
    size: tuple[int, int],
) -> bytes:
    return _TOUCH_MESSAGE.pack(
        _INJECT_TOUCH, _ACTION[phase], pointer, *point, *size,
        0 if phase == "up" else 0xFFFF, 0, 0,
    )


def _send_events(
    connection: socket.socket,
    events: list[_Event],
    size: tuple[int, int],
    viewport: tuple[int, int, int, int],
    lead_ms: float,
) -> None:
    left, top, width, height = viewport
    active: dict[int, tuple[int, int]] = {}
    start = time.perf_counter() + lead_ms / 1000
    try:
        for timestamp, frame in groupby(events, key=lambda event: event.t_ms):
            packets = []
            updates = {}
            for event in frame:
                point = (left + round(event.x * (width - 1)), top + round(event.y * (height - 1)))
                packets.append(_packet(event.contact_id, event.phase, point, size))
                updates[event.contact_id] = None if event.phase == "up" else point
            remaining = start + timestamp / 1000 - time.perf_counter()
            if remaining > 0:
                time.sleep(remaining)
            # The server converts the ordered records to Android multi-pointer events.
            connection.sendall(b"".join(packets))
            for pointer, point in updates.items():
                if point is None:
                    active.pop(pointer, None)
                else:
                    active[pointer] = point
    finally:
        if active:
            releases = (_packet(pointer, "up", point, size) for pointer, point in active.items())
            with suppress(OSError):
                connection.sendall(b"".join(releases))


def play(
    events: Iterable[TouchEvent],
    serial: str | None = None,
    server_path: str | Path | None = None,
    *,
    screen_size: tuple[int, int] | None = None,
    viewport: tuple[int, int, int, int] | None = None,
    lead_ms: float = 250,
    dry_run: bool = False,
    adb: str | Path = "adb",
) -> PlaybackResult:
    """Play ordered contacts on an explicitly selected landscape Android device.

    Times are offsets from playback start. A frame is a batch of events with
    the same timestamp. Coordinates are normalized to the viewport, which
    defaults to the entire screen. Dry-run validation performs no ADB or file I/O.
    """
    validated = _validate_events(events)
    lead = _number(lead_ms, "lead_ms")
    if lead < 0:
        raise ValueError("lead_ms must be nonnegative")
    if screen_size is not None:
        _validate_screen_size(screen_size)
    if viewport is not None:
        _validate_viewport(viewport, screen_size)

    duration = validated[-1].t_ms if validated else 0.0
    frame_count = sum(1 for _ in groupby(validated, key=lambda event: event.t_ms))
    if dry_run or not validated:
        return PlaybackResult(len(validated), frame_count, duration, screen_size)
    if serial is None or not serial.strip() or server_path is None:
        raise ValueError("live Android playback requires an explicit ADB serial and scrcpy-server file")

    server = Path(server_path).resolve(strict=True)
    _verify_server(server)
    device = [str(adb), "-s", serial]
    if _adb(device, "get-state") != "device":
        raise RuntimeError(f"ADB device {serial} is not available")
    detected = _display_size(device)
    if detected is not None and screen_size is not None and detected != screen_size:
        raise ValueError(f"configured Android size {screen_size} differs from active display {detected}")
    size = screen_size if screen_size is not None else detected
    if size is None:
        raise RuntimeError("could not detect Android display size; supply its landscape size explicitly")
    _validate_screen_size(size)
    bounds = viewport if viewport is not None else (0, 0, *size)
    _validate_viewport(bounds, size)

    with _control_socket(device, server) as connection:
        _send_events(connection, validated, size, bounds, lead)
    return PlaybackResult(len(validated), frame_count, duration, size)
