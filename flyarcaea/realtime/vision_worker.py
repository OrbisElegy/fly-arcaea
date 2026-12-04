"""Run the vision perceiver off the injection/gate loop.

At 640 px the sibling vision perceiver can take ~40 ms per frame.  Blocking the
gate and touch-deadline loop for that long is unacceptable, so frames go into a
one-slot mailbox and the worker always processes the newest one.  Results are
returned in PTS order; dropped older frames are counted.
"""

from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np


@dataclass(slots=True)
class VisionJob:
    rgb: np.ndarray
    pts_ns: int
    recv_ns: int
    sequence: int
    submitted_host_ns: int


@dataclass(slots=True)
class VisionResult:
    job: VisionJob
    frame: Any
    process_ms: float
    completed_host_ns: int


class VisionWorker:
    def __init__(
        self,
        perceiver: Any,
        *,
        output_capacity: int = 4,
        on_frame: Callable[[np.ndarray, int, int], None] | None = None,
    ) -> None:
        self.perceiver = perceiver
        self.on_frame = on_frame
        self._input: queue.Queue[VisionJob] = queue.Queue(maxsize=1)
        self._output: queue.Queue[VisionResult] = queue.Queue(maxsize=max(1, output_capacity))
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.submitted = 0
        self.processed = 0
        self.dropped_input = 0
        self.dropped_output = 0
        self.errors: list[str] = []
        self.hook_errors: list[str] = []
        self.process_ms: list[float] = []

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._run, name="realtime-vision", daemon=True)
        self._thread.start()

    def submit(self, rgb: np.ndarray, pts_ns: int, recv_ns: int, sequence: int) -> bool:
        job = VisionJob(
            rgb=np.ascontiguousarray(rgb),
            pts_ns=int(pts_ns),
            recv_ns=int(recv_ns),
            sequence=int(sequence),
            submitted_host_ns=time.monotonic_ns(),
        )
        try:
            self._input.put_nowait(job)
            self.submitted += 1
            return True
        except queue.Full:
            try:
                old = self._input.get_nowait()
                self.dropped_input += 1
                del old
            except queue.Empty:
                pass
            try:
                self._input.put_nowait(job)
                self.submitted += 1
                return True
            except queue.Full:
                self.dropped_input += 1
                return False

    def drain(self) -> list[VisionResult]:
        results = []
        while True:
            try:
                results.append(self._output.get_nowait())
            except queue.Empty:
                break
        results.sort(key=lambda item: item.job.pts_ns)
        return results

    def stop(self) -> None:
        self._stop.set()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=2.0)
        self._thread = None

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                job = self._input.get(timeout=0.1)
            except queue.Empty:
                continue
            started = time.monotonic_ns()
            try:
                frame = self.perceiver.process(job.rgb, job.pts_ns)
            except Exception as error:  # noqa: BLE001 - surfaced by pipeline
                self.errors.append(f"vision worker: {type(error).__name__}: {error}")
                if len(self.errors) > 20:
                    del self.errors[:-20]
                continue
            completed = time.monotonic_ns()
            duration_ms = (completed - started) / 1e6
            self.process_ms.append(duration_ms)
            if len(self.process_ms) > 2000:
                del self.process_ms[:-2000]
            # The optional judgement frame hook runs here, off the injection
            # loop.  Its own exceptions must not stop vision.
            if self.on_frame is not None:
                try:
                    self.on_frame(job.rgb, job.pts_ns, job.recv_ns)
                except Exception as error:  # noqa: BLE001
                    self.hook_errors.append(
                        f"judgement on_frame: {type(error).__name__}: {error}"
                    )
                    if len(self.hook_errors) > 20:
                        del self.hook_errors[:-20]
            result = VisionResult(
                job=job,
                frame=frame,
                process_ms=duration_ms,
                completed_host_ns=completed,
            )
            try:
                self._output.put_nowait(result)
                self.processed += 1
            except queue.Full:
                try:
                    self._output.get_nowait()
                    self.dropped_output += 1
                except queue.Empty:
                    pass
                try:
                    self._output.put_nowait(result)
                    self.processed += 1
                except queue.Full:
                    self.dropped_output += 1

    def status(self) -> dict[str, Any]:
        values = self.process_ms
        return {
            "submitted": self.submitted,
            "processed": self.processed,
            "dropped_input": self.dropped_input,
            "dropped_output": self.dropped_output,
            "process_ms_mean": round(float(np.mean(values)), 2) if values else None,
            "process_ms_p95": round(float(np.percentile(values, 95)), 2) if values else None,
            "process_ms_max": round(max(values), 2) if values else None,
            "errors": list(self.errors),
            "hook_errors": list(self.hook_errors),
        }
