"""Fail-closed, read-only guest network guard for live injection.

The real account and game run on the Android guest.  Before any live touch is
allowed, the guest must have airplane mode on, Wi-Fi and cellular data off, no
default route, and no active default network.  Every command is a read-only ADB
shell invocation with an explicit ``-s SERIAL``; nothing is pinged or fetched.
"""

from __future__ import annotations

import re
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence


class NetworkGuardError(RuntimeError):
    """The guest is not verifiably offline; live injection must not start."""


@dataclass(frozen=True, slots=True)
class GuardCheck:
    name: str
    ok: bool
    detail: str


@dataclass(frozen=True, slots=True)
class NetworkGuardResult:
    serial: str
    checks: tuple[GuardCheck, ...]
    evidence: dict[str, str] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return all(check.ok for check in self.checks)

    def summary(self) -> dict[str, Any]:
        return {
            "serial": self.serial,
            "ok": self.ok,
            "checks": [
                {"name": check.name, "ok": check.ok, "detail": check.detail}
                for check in self.checks
            ],
            "evidence": self.evidence,
        }


def _run(adb: str | Path, serial: str, *args: str, timeout: float = 8.0) -> str:
    command = [str(adb), "-s", serial, "shell", *args]
    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise NetworkGuardError(f"read-only ADB check failed: {error}") from error
    if result.returncode != 0:
        detail = (result.stderr or result.stdout).strip()
        raise NetworkGuardError(
            f"read-only ADB check {args!r} failed ({result.returncode}): {detail}"
        )
    return result.stdout.strip()


def _setting(value: str) -> str:
    return value.strip().lower()


def _has_default_route(routes: str) -> bool:
    for line in routes.splitlines():
        fields = line.split()
        if fields and fields[0].lower() in ("default", "0.0.0.0/0", "::/0"):
            return True
    return False


def _active_default_network(dumpsys: str) -> str | None:
    """Return the active default network token, or None when unparseable.

    Only an explicit ``Active default network: none`` is accepted by the guard.
    A missing/malformed line must fail closed; an absent line is not evidence of
    an offline guest.
    """

    for line in dumpsys.splitlines():
        match = re.search(
            r"Active default network:\s*([^\s]+)", line, re.IGNORECASE
        )
        if match:
            return match.group(1).strip().rstrip(".")
    return None


def assert_guest_offline(
    adb: str | Path,
    serial: str,
    *,
    runner: Any = None,
    timeout: float = 8.0,
) -> NetworkGuardResult:
    """Verify offline state with read-only commands, or raise.

    ``runner`` is injectable for tests: ``runner(adb, serial, *args)`` returns
    stdout.  No external network request is made by this module or its tests.
    """

    if not serial or not str(serial).strip():
        raise NetworkGuardError("live injection requires an explicit ADB serial")
    run = runner or (lambda adb_path, device, *args: _run(adb_path, device, *args, timeout=timeout))
    evidence: dict[str, str] = {}
    checks: list[GuardCheck] = []

    def read(name: str, *args: str) -> str | None:
        try:
            value = run(adb, serial, *args)
        except NetworkGuardError:
            raise
        except Exception as error:  # noqa: BLE001 - always fail closed
            checks.append(GuardCheck(name, False, f"read failed: {error}"))
            return None
        evidence[name] = value
        return value

    airplane = read("airplane_mode_on", "settings", "get", "global", "airplane_mode_on")
    if airplane is not None:
        ok = _setting(airplane) == "1"
        checks.append(GuardCheck("airplane_mode_on", ok, airplane))
    wifi = read("wifi_on", "settings", "get", "global", "wifi_on")
    if wifi is not None:
        ok = _setting(wifi) == "0"
        checks.append(GuardCheck("wifi_on", ok, wifi))
    mobile = read("mobile_data", "settings", "get", "global", "mobile_data")
    if mobile is not None:
        ok = _setting(mobile) == "0"
        checks.append(GuardCheck("mobile_data", ok, mobile))

    routes4 = read("ip_route", "ip", "route")
    if routes4 is not None:
        ok = not _has_default_route(routes4)
        checks.append(GuardCheck("ipv4_default_route", ok, routes4 or "(no routes)"))
    routes6 = read("ip_route6", "ip", "-6", "route")
    if routes6 is not None:
        ok = not _has_default_route(routes6)
        checks.append(GuardCheck("ipv6_default_route", ok, routes6 or "(no routes)"))
    connectivity = read("connectivity", "dumpsys", "connectivity")
    if connectivity is not None:
        active = _active_default_network(connectivity)
        ok = active is not None and active.lower() == "none"
        checks.append(
            GuardCheck(
                "active_default_network",
                ok,
                active if active is not None else "missing Active default network line",
            )
        )

    required = {
        "airplane_mode_on",
        "wifi_on",
        "mobile_data",
        "ipv4_default_route",
        "ipv6_default_route",
        "active_default_network",
    }
    present = {check.name for check in checks}
    missing = sorted(required - present)
    for name in missing:
        checks.append(GuardCheck(name, False, "could not verify (fail closed)"))
    result = NetworkGuardResult(serial=serial, checks=tuple(checks), evidence=evidence)
    if not result.ok:
        failures = "; ".join(f"{check.name}={check.detail}" for check in checks if not check.ok)
        raise NetworkGuardError(
            "guest is not verifiably offline; refusing live injection: " + failures
        )
    return result


class NetworkGuardWorker:
    """Single-outstanding, asynchronous periodic offline check.

    Startup and pre-arm checks stay strict/synchronous in the caller.  This
    worker only refreshes the cached verdict; the injection loop polls it and
    fails closed on a failure or an expired cache without waiting on ADB.
    """

    def __init__(
        self,
        adb: str | Path,
        serial: str,
        *,
        interval_s: float = 5.0,
        timeout: float = 8.0,
        max_age_s: float | None = None,
        checker: Callable[[], NetworkGuardResult] | None = None,
    ) -> None:
        if interval_s <= 0 or timeout <= 0:
            raise ValueError("network guard interval/timeout must be positive")
        self.adb = adb
        self.serial = serial
        self.interval_s = float(interval_s)
        self.timeout = float(timeout)
        self.max_age_ns = int(
            max(max_age_s if max_age_s is not None else interval_s * 2.5, 8.0) * 1e9
        )
        self._checker = checker or (
            lambda: assert_guest_offline(adb, serial, timeout=self.timeout)
        )
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._last_ok_ns: int | None = None
        self._last_summary: dict[str, Any] | None = None
        self._failure: str | None = None
        self._checking = False
        self._checks = 0
        self._started_ns = time.monotonic_ns()

    def start(self, *, now_ns: int | None = None) -> None:
        if self._thread is not None:
            return
        if now_ns is not None:
            self.note_external_pass(now_ns, {})
        self._thread = threading.Thread(
            target=self._loop, name="realtime-network-guard", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=2.0)
        self._thread = None

    def note_external_pass(self, now_ns: int, summary: dict[str, Any] | None = None) -> None:
        with self._lock:
            self._last_ok_ns = int(now_ns)
            if summary is not None:
                self._last_summary = summary
            self._failure = None

    def run_once(self) -> None:
        with self._lock:
            if self._checking:
                return
            self._checking = True
        try:
            result = self._checker()
            if not result.ok:
                raise NetworkGuardError("periodic offline check returned an unsafe result")
            now = time.monotonic_ns()
            with self._lock:
                self._last_ok_ns = now
                self._last_summary = result.summary()
                self._failure = None
                self._checks += 1
        except Exception as error:  # noqa: BLE001 - any failure is fail-closed
            with self._lock:
                self._failure = f"{type(error).__name__}: {error}"
        finally:
            with self._lock:
                self._checking = False

    def poll(self, now_ns: int | None = None) -> str:
        """Return ``ok``, ``pending``, ``failure``, or ``expired`` without I/O."""

        now = time.monotonic_ns() if now_ns is None else int(now_ns)
        with self._lock:
            if self._failure is not None:
                return "failure"
            if self._last_ok_ns is None:
                return "pending"
            if now - self._last_ok_ns > self.max_age_ns:
                return "expired"
            return "ok"

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "state": self.poll(),
                "last_ok_ns": self._last_ok_ns,
                "max_age_ns": self.max_age_ns,
                "failure": self._failure,
                "checks": self._checks,
                "checking": self._checking,
                "last_result": self._last_summary,
            }

    def _loop(self) -> None:
        while not self._stop.wait(self.interval_s):
            self.run_once()
            if self.poll() == "failure":
                return
