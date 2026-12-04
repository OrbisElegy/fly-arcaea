"""Measure host send to Android touch callback using an existing fixture run."""
import argparse
import json
from pathlib import Path
import subprocess
import threading
import time
import zipfile

import numpy as np

from .android_lane import MS, _read_app


def clock_interval(samples, pair):
    """Bound host minus guest MONOTONIC, including uptime's 10 ms truncation."""
    low = max(before - boot - 10 * MS for before, after, boot in samples)
    high = min(after - boot for before, after, boot in samples)
    low += pair["elapsed_realtime_ns"] - pair["mono_after_ns"]
    high += pair["elapsed_realtime_ns"] - pair["mono_before_ns"]
    if high < low:
        raise ValueError("host and guest clock samples have no common offset")
    return low, high


def probe(adb, serial):
    # Reuse one ADB channel so process startup does not dominate the bounds.
    command = [str(adb), "-s", serial, "shell", "-T",
               "while read token; do cat /proc/uptime; done"]
    samples = []
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        watchdog = threading.Timer(10, proc.kill)
        watchdog.start()
        try:
            for _ in range(80):
                before = time.monotonic_ns()
                proc.stdin.write(b"x\n")
                proc.stdin.flush()
                line = proc.stdout.readline().split()
                after = time.monotonic_ns()
                if not line:
                    raise RuntimeError("guest clock probe closed before responding")
                samples.append([before, after, round(float(line[0]) * 1e9)])
        finally:
            proc.stdin.close()
            try:
                proc.wait(timeout=2)
            finally:
                if proc.poll() is None:
                    proc.kill()
                watchdog.cancel()
    return samples


def _quantiles(values):
    return dict(zip(("p10", "p50", "p95", "max"),
                    np.percentile(values, [10, 50, 95, 100]), strict=True))


def down_readout_latency(rows, offset):
    """Pair a pixel-policy decision with its own MotionEvent in host time."""
    samples = []
    for row in rows:
        ready = row["source"].get("readout_ready_host_ns")
        due = row.get("down_due_host_ns")
        if ready is None or due is None:  # Transport smoke or older archive.
            continue
        actionable = max(ready, due)
        send = row["down_send_host_ns"]
        callback = row["down_callback_ns"] + offset
        samples.append({
            "readout_to_callback_ms": (callback - ready) / MS,
            "planned_wait_ms": (actionable - ready) / MS,
            "actionable_to_send_ms": (send - actionable) / MS,
            "actionable_to_callback_ms": (callback - actionable) / MS,
        })
    if not samples:
        return None
    return {"count": len(samples),
            **{key: _quantiles([s[key] for s in samples]) for key in samples[0]}}


def measure(archive, adb, serial):
    with zipfile.ZipFile(archive) as saved:
        summary = json.loads(saved.read("summary.json"))
        truth = json.loads(saved.read("truth.json"))
    if not summary["transport_valid"] or summary["serial"] != serial:
        raise ValueError("expected a verified fixture run from the selected serial")
    pair = json.loads(_read_app(adb, serial, "clock.json"))
    if pair["run_id"] != truth["run_id"]:
        raise ValueError("the guest clock belongs to a different fixture run")
    samples = probe(adb, serial)
    low, high = clock_interval(samples, pair)
    previous = [(s["host_before_ns"], s["host_after_ns"], round(float(s["guest_boottime_text"]) * 1e9))
                for s in summary["clock_calibration"]["samples"]]
    old_low, old_high = clock_interval(previous, pair)
    low, high = max(low, old_low), min(high, old_high)
    if high < low:
        raise ValueError("current clock offset is inconsistent with the recorded fixture")
    offset = (low + high) // 2
    rows = summary["touch_pairs"]
    if not rows:
        raise ValueError("the fixture has no paired host and guest touches")
    measures = {}
    for phase in ("down", "up"):
        for endpoint, key in (("event", phase + "_ns"), ("callback", phase + "_callback_ns")):
            durations = [(row[key] + offset - row[phase + "_send_host_ns"]) / MS for row in rows]
            measures[f"{phase}_send_to_{endpoint}_ms"] = _quantiles(durations)
    return dict(serial=serial, run_id=truth["run_id"], sample_count_per_phase=len(rows),
                guest_to_host_ns=offset, bounds_ns=[low, high], clock_pair=pair,
                samples=samples, measurements=measures, down_readout=down_readout_latency(rows, offset),
                optical=summary["clock_calibration"]["optical"])


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--archive", required=True, type=Path)
    cli.add_argument("--adb", type=Path, default=Path("runtime/sdk/platform-tools/adb.exe"))
    cli.add_argument("--serial", required=True)
    cli.add_argument("--out", required=True, type=Path)
    args = cli.parse_args()
    result = measure(args.archive, args.adb, args.serial)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    printed = dict(result["measurements"])
    if result["down_readout"] is not None:
        printed["down_readout"] = result["down_readout"]
    print(json.dumps(printed))


if __name__ == "__main__":
    main()
