"""Device-independent training status, persisted per serial and per run."""

from __future__ import annotations

from contextlib import ExitStack, contextmanager
from copy import deepcopy
from datetime import datetime, timezone
import errno
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import threading
import time
from typing import Any, BinaryIO
from uuid import uuid4


class TrainingBusy(RuntimeError):
    """Another training session holds the serial's operating-system lock."""


def _device_key(serial: str) -> str:
    if not isinstance(serial, str) or not serial.strip():
        raise ValueError("a nonempty device serial is required")
    stem = re.sub(r"[^a-zA-Z0-9_-]", "_", serial)[:40]
    digest = hashlib.sha256(serial.encode("utf-8")).hexdigest()[:20]
    return f"device-{stem}-{digest}"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _retry_sharing(operation, *args, **kwargs):
    # Windows can deny an open or rename briefly during atomic replacement.
    for attempt in range(50):
        try:
            return operation(*args, **kwargs)
        except PermissionError:
            if os.name != "nt" or attempt == 49:
                raise
            time.sleep(0.01)


def _write_json(path: Path, value: Any) -> None:
    data = json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    pending = path.with_suffix(".tmp")
    pending.write_text(data, encoding="utf-8")
    _retry_sharing(pending.replace, path)


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(_retry_sharing(path.read_text, encoding="utf-8"))


def _try_lock(stream: BinaryIO) -> bool:
    try:
        if os.name == "nt":
            import msvcrt
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        if exc.errno in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
            return False
        raise
    return True


@contextmanager
def _held_lock(path: Path):
    # Closing the descriptor releases the kernel lock, including on process death.
    # Keep the file in place so two contenders can never lock different inodes.
    with path.open("a+b") as stream:
        if not _try_lock(stream):
            raise TrainingBusy(f"training lock in use: {path}")
        yield


@contextmanager
def _device_lock(key: str):
    if os.name == "nt":
        # TEMP can differ between the trainer, agent and separate sandbox sessions.
        # A kernel name reserves the serial even when archives and TEMP differ.
        import ctypes
        from ctypes import wintypes
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        create = kernel.CreateMutexW
        create.argtypes = (wintypes.LPVOID, wintypes.BOOL, wintypes.LPCWSTR)
        create.restype = wintypes.HANDLE
        close = kernel.CloseHandle
        close.argtypes = (wintypes.HANDLE,)
        close.restype = wintypes.BOOL
        ctypes.set_last_error(0)
        handle = create(None, False, "Local\\FlyArcaea-training-" + key)
        error = ctypes.get_last_error()
        if not handle:
            raise ctypes.WinError(error)
        try:
            if error == 183:  # ERROR_ALREADY_EXISTS
                raise TrainingBusy(f"training already owns {key}")
            yield
        finally:
            close(handle)
    else:
        lock_dir = Path(tempfile.gettempdir()) / f"flyarcaea-training-{os.getuid()}"
        lock_dir.mkdir(mode=0o700, exist_ok=True)
        with _held_lock(lock_dir / (key + ".lock")):
            yield


def _run_active(run_dir: Path) -> bool:
    with (run_dir / "owner.lock").open("rb") as stream:
        if os.name == "nt":
            # Windows byte locks deny reads through other handles. Observers
            # do not take the lock, so concurrent readers cannot impersonate
            # the owner after it exits.
            try:
                stream.read(1)
            except OSError as exc:
                if exc.errno == errno.EACCES:
                    return True
                raise
        else:
            import fcntl
            try:
                fcntl.flock(stream, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                return True
        return False


def read_status(root: str | Path, serial: str) -> dict[str, Any]:
    """Return the latest status without connecting to a device or creating files."""
    device_dir = Path(root) / _device_key(serial)
    try:
        pointer = _read_json(device_dir / "current.json")
    except FileNotFoundError:
        return {"schema_version": 1, "serial": serial, "run_state": "idle",
                "active": False, "run_id": None, "phase": "idle"}
    run_id = pointer["run_id"]
    if not re.fullmatch(r"[0-9a-f]{32}", run_id):
        raise ValueError("invalid training run pointer")
    run_dir = device_dir / "runs" / run_id
    path = run_dir / "status.json"
    state = _read_json(path)
    if state["run_state"] == "running" and not _run_active(run_dir):
        # The owner may have published a terminal revision while we checked the lock.
        state = _read_json(path)
        if state["run_state"] == "running":
            state.update(run_state="interrupted", error="training process exited without finalizing")
    if state["run_state"] in ("failed", "interrupted"):
        # An episode may have committed just before the status write failed.
        next_episode = run_dir / "episodes" / f"{state['episode_count'] + 1:06d}.json"
        if next_episode.is_file():
            state["last_episode"] = _read_json(next_episode)
            state["episode_count"] += 1
    state["active"] = state["run_state"] == "running"
    return state


class StatusSession:
    """Single writer for a serial. Use a new context manager for each batch."""

    def __init__(self, root: str | Path, serial: str) -> None:
        self.serial = serial
        self._key = _device_key(serial)
        self._device_dir = Path(root).resolve() / self._key
        self.run_id = uuid4().hex
        self.run_dir = self._device_dir / "runs" / self.run_id
        self._locks: ExitStack | None = None
        self._mutex = threading.RLock()
        self._state: dict[str, Any] = {}

    @property
    def snapshot(self) -> dict[str, Any]:
        with self._mutex:
            return deepcopy(self._state)

    def __enter__(self) -> StatusSession:
        if self._state:
            raise RuntimeError("use a new status session for each run")
        # Coordinate different archive roots targeting the same local ADB device.
        with ExitStack() as stack:
            stack.enter_context(_device_lock(self._key))
            self._device_dir.mkdir(parents=True, exist_ok=True)
            stack.enter_context(_held_lock(self._device_dir / "device.lock"))
            previous = read_status(self._device_dir.parent, self.serial)
            if previous["run_state"] == "interrupted":
                # Before switching the pointer, preserve the last observation in
                # the old archive as well. No guessed time of death is assigned.
                prior_dir = self._device_dir / "runs" / previous["run_id"]
                _write_json(prior_dir / "status.json", previous)
            self.run_dir.mkdir(parents=True)
            owner = self.run_dir / "owner.lock"
            owner.write_bytes(b"1")
            stack.enter_context(_held_lock(owner))
            (self.run_dir / "episodes").mkdir()
            stamp = _now()
            self._state = {
                "schema_version": 1, "serial": self.serial, "run_id": self.run_id,
                "run_dir": str(self.run_dir), "pid": os.getpid(), "started_at": stamp,
                "updated_at": stamp, "revision": 1, "run_state": "running", "active": True,
                "phase": "starting", "chart": None, "last_action": None, "error": None,
                "episode_count": 0, "last_episode": None,
            }
            _write_json(self.run_dir / "status.json", self._state)
            _write_json(self._device_dir / "current.json", {"run_id": self.run_id})
            self._locks = stack.pop_all()
        return self

    def _publish(self, fields: dict[str, Any]) -> None:
        if self._locks is None:
            raise RuntimeError("training session is not active")
        state = {**self._state, **deepcopy(fields),
                 "updated_at": _now(), "revision": self._state["revision"] + 1}
        _write_json(self.run_dir / "status.json", state)
        self._state = state

    def update(self, **fields: Any) -> None:
        """Publish JSON-compatible state fields together in one revision."""
        reserved = {"schema_version", "serial", "run_id", "run_dir", "pid", "started_at",
                    "updated_at", "revision", "run_state", "active", "episode_count", "last_episode"}
        if conflicts := reserved.intersection(fields):
            raise ValueError(f"reserved status fields: {', '.join(sorted(conflicts))}")
        with self._mutex:
            self._publish(fields)

    def record_episode(self, record: dict[str, Any]) -> Path:
        """Commit one episode and expose its outcome in the next status revision."""
        with self._mutex:
            if self._locks is None:
                raise RuntimeError("training session is not active")
            number = self._state["episode_count"] + 1
            path = self.run_dir / "episodes" / f"{number:06d}.json"
            _write_json(path, record)
            self._publish({"last_episode": record, "episode_count": number})
            return path

    def __exit__(self, exc_type, exc, traceback) -> None:
        with self._mutex:
            try:
                if exc_type is None:
                    self._publish({"run_state": "completed", "active": False})
                elif isinstance(exc, (KeyboardInterrupt, SystemExit)):
                    self._publish({"run_state": "interrupted", "active": False,
                                   "error": str(exc) or exc_type.__name__})
                else:
                    self._publish({"run_state": "failed", "active": False,
                                   "error": f"{exc_type.__name__}: {exc}"})
            finally:
                if self._locks is not None:
                    self._locks.close()
                    self._locks = None
