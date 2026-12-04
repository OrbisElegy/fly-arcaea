"""Telemetry, raw calibration artifacts, and summaries for the live loop."""

from __future__ import annotations

import json
import math
import time
import wave
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np


def _jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, np.generic):
        return _jsonable(value.item())
    if isinstance(value, np.ndarray):
        return value.tolist()
    if is_dataclass(value) and not isinstance(value, type):
        return _jsonable(asdict(value))
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_jsonable(item) for item in value]
    if hasattr(value, "to_dict"):
        try:
            return _jsonable(value.to_dict())
        except Exception:
            pass
    return repr(value)


def _stamp() -> str:
    return time.strftime("%Y%m%d-%H%M%S", time.localtime())


class Recorder:
    """Append-only JSONL plus optional WAV/PPM calibration artifacts.

    The recorder is intentionally single-consumer: the live loop owns it.  It
    never raises for telemetry serialization issues; losing a telemetry line must
    not take down a game session.
    """

    def __init__(
        self,
        out_dir: str | Path | None,
        *,
        tag: str = "capture",
        save_pcm: bool = False,
        save_screens: bool = False,
        screens_every: int = 30,
        max_screens: int = 240,
        jsonl: bool = True,
    ) -> None:
        self.out_dir = Path(out_dir) if out_dir is not None else Path("output/realtime") / f"{tag}-{_stamp()}"
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.summary_path = self.out_dir / "summary.json"
        self.jsonl_path = self.out_dir / "telemetry.jsonl"
        self._jsonl = (
            self.jsonl_path.open("w", encoding="utf-8") if jsonl else None
        )
        self._wav: wave.Wave_write | None = None
        self._wav_path = self.out_dir / "audio.wav"
        self.save_pcm = save_pcm
        self.save_screens = save_screens
        self.screens_every = max(0, int(screens_every))
        self.max_screens = max(0, int(max_screens))
        self.screen_count = 0
        self.event_count = 0
        self.sequence = 0
        self.started_ns = time.monotonic_ns()
        self.counts: dict[str, int] = {}
        self.stats: dict[str, Any] = {
            "tag": tag,
            "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "out_dir": str(self.out_dir.resolve()),
        }
        self.audio_rms: list[float] = []
        self.schedule_errors_ms: list[float] = []
        self.injection_calls_ms: list[float] = []
        self.down_readout_to_send_ms: list[float] = []
        self.audio_ablation_ms: list[float] = []
        self.deadline_errors_ms: list[float] = []
        self.deadline_misses = 0
        self.shadow_deadline_misses = 0
        self.gate_to_injection_ms: list[float] = []
        self.vision_process_ms: list[float] = []
        self.errors: list[str] = []
        self._wav_frames = 0

    def count(self, name: str, amount: int = 1) -> None:
        self.counts[name] = self.counts.get(name, 0) + int(amount)

    def add_error(self, message: str) -> None:
        self.errors.append(message)
        if len(self.errors) > 200:
            del self.errors[:-200]

    def event(self, kind: str, **fields: Any) -> None:
        self.sequence += 1
        self.event_count += 1
        payload = {
            "seq": self.sequence,
            "kind": kind,
            "host_ns": time.monotonic_ns(),
            **fields,
        }
        if self._jsonl is None:
            return
        try:
            self._jsonl.write(json.dumps(_jsonable(payload), separators=(",", ":")) + "\n")
        except (OSError, TypeError, ValueError) as error:
            self.add_error(f"telemetry write failed: {error}")

    def track_snapshot(
        self,
        *,
        pts_ns: int,
        time_s: float,
        notes: tuple[Any, ...],
        arcs: tuple[Any, ...],
        targets: tuple[Any, ...],
        detections: int,
        dropped: int,
        processing_shape: tuple[int, int],
        vanished: tuple[Any, ...] = (),
    ) -> None:
        self.event(
            "vision",
            pts_ns=pts_ns,
            time_s=time_s,
            detections=detections,
            dropped=dropped,
            processing_shape=processing_shape,
            notes=[
                {
                    "track_id": getattr(track, "track_id", None),
                    "kind": getattr(track, "kind", None),
                    "xy": getattr(track, "xy", None),
                    "bbox": getattr(track, "bbox", None),
                    "zone": getattr(track, "zone", None),
                    "velocity": getattr(track, "velocity", None),
                    "eta_s": getattr(track, "eta_s", None),
                    "target_xy": getattr(track, "target_xy", None),
                    "confidence": getattr(track, "confidence", None),
                    "color": getattr(track, "color", None),
                    "hits": getattr(track, "hits", None),
                    "misses": getattr(track, "misses", None),
                    "approaching": getattr(track, "approaching", None),
                }
                for track in notes
            ],
            arcs=[
                {
                    "track_id": getattr(track, "track_id", None),
                    "xy": getattr(track, "xy", None),
                    "eta_s": getattr(track, "eta_s", None),
                    "target_xy": getattr(track, "target_xy", None),
                    "confidence": getattr(track, "confidence", None),
                    "color": getattr(track, "color", None),
                    "points": getattr(track, "points", ()),
                    "touch_path": getattr(track, "touch_path", ()),
                    "hits": getattr(track, "hits", None),
                    "misses": getattr(track, "misses", None),
                    "approaching": getattr(track, "approaching", None),
                }
                for track in arcs
            ],
            targets=[
                {
                    "track_id": getattr(target, "track_id", None),
                    "kind": getattr(target, "kind", None),
                    "target_xy": getattr(target, "target_xy", None),
                    "eta_s": getattr(target, "eta_s", None),
                    "confidence": getattr(target, "confidence", None),
                    "color": getattr(target, "color", None),
                }
                for target in targets
            ],
            vanished=[
                {
                    "track_id": getattr(track, "track_id", None),
                    "kind": getattr(track, "kind", None),
                    "last_xy": getattr(track, "last_xy", None),
                    "last_seen_s": getattr(track, "last_seen_s", None),
                }
                for track in vanished
            ],
        )

    def audio_snapshot(
        self,
        block: Any,
        result: Any | None,
        rms_dbfs: float,
        *,
        gain_db: float = 0.0,
        raw_peak_dbfs: float | None = None,
        perception_peak_dbfs: float | None = None,
    ) -> None:
        self.audio_rms.append(float(rms_dbfs))
        self.event(
            "audio",
            pts_ns=getattr(block, "pts_ns", None),
            recv_ns=getattr(block, "recv_ns", None),
            sample_rate=getattr(block, "sample_rate", None),
            channels=getattr(block, "channels", None),
            frames=int(getattr(block, "raw", np.empty((0, 1))).shape[0]),
            rms_dbfs=float(rms_dbfs),
            gain_db=float(gain_db),
            raw_peak_dbfs=raw_peak_dbfs,
            perception_peak_dbfs=perception_peak_dbfs,
            result=None
            if result is None
            else {
                "sequence": getattr(result, "sequence", None),
                "t_s": getattr(result, "t_s", None),
                "pts_ns": getattr(result, "pts_ns", None),
                "onsets_s": getattr(result, "new_onsets_s", None),
                "onsets_pts_ns": getattr(result, "new_onsets_pts_ns", None),
                "retained_onsets_pts_ns": getattr(result, "onsets_pts_ns", None),
                "bpm": getattr(result, "bpm", None),
                "beat_phase": getattr(result, "beat_phase", None),
                "next_beat_s": getattr(result, "next_beat_s", None),
                "next_beat_pts_ns": getattr(result, "next_beat_pts_ns", None),
                "confidence": getattr(result, "beat_confidence", None),
                "confident": getattr(result, "confident", None),
                "onset_strength": getattr(result, "onset_strength", None),
                "rms_dbfs": getattr(result, "rms_dbfs", None),
                "silent": getattr(result, "silent", None),
            },
        )

    def write_pcm(self, raw: np.ndarray, sample_rate: int) -> None:
        if not self.save_pcm or raw.size == 0:
            return
        if raw.ndim == 1:
            raw = raw.reshape(-1, 1)
        if raw.dtype != np.int16:
            raw = np.clip(raw, -32768, 32767).astype(np.int16)
        if self._wav is None:
            self._wav = wave.open(str(self._wav_path), "wb")
            self._wav.setnchannels(int(raw.shape[1]))
            self._wav.setsampwidth(2)
            self._wav.setframerate(int(sample_rate))
        self._wav.writeframes(raw.tobytes())
        self._wav_frames += int(raw.shape[0])

    def maybe_screenshot(
        self,
        rgb: np.ndarray,
        *,
        pts_ns: int,
        frame_index: int,
        detections: int,
        force: bool = False,
    ) -> Path | None:
        if not self.save_screens or self.screen_count >= self.max_screens:
            return None
        due = force or (self.screens_every and frame_index % self.screens_every == 0)
        if not due:
            return None
        path = self.out_dir / "screens" / f"frame-{frame_index:06d}-{pts_ns}.ppm"
        path.parent.mkdir(parents=True, exist_ok=True)
        image = np.asarray(rgb)
        if image.ndim != 3 or image.shape[2] < 3:
            return None
        header = f"P6\n{image.shape[1]} {image.shape[0]}\n255\n".encode("ascii")
        try:
            path.write_bytes(header + np.ascontiguousarray(image[:, :, :3], dtype=np.uint8).tobytes())
        except OSError as error:
            self.add_error(f"screenshot failed: {error}")
            return None
        self.screen_count += 1
        self.event(
            "screenshot",
            path=str(path),
            pts_ns=pts_ns,
            width=int(image.shape[1]),
            height=int(image.shape[0]),
            detections=detections,
        )
        return path

    def merge_stats(self, **values: Any) -> None:
        self.stats.update(values)

    def close(self, extra: Mapping[str, Any] | None = None) -> dict[str, Any]:
        if self._wav is not None:
            self._wav.close()
            self._wav = None
        if self._jsonl is not None:
            self._jsonl.close()
            self._jsonl = None
        counts = dict(sorted(self.counts.items()))
        stage_counts = self.stats.pop("stage_counts", None)
        summary = {
            **self.stats,
            "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "wall_seconds": round((time.monotonic_ns() - self.started_ns) / 1e9, 3),
            "events": self.event_count,
            "counts": counts,
            "audio_dbfs_mean": round(float(np.mean(self.audio_rms)), 3)
            if self.audio_rms
            else None,
            "audio_dbfs_min": round(float(np.min(self.audio_rms)), 3)
            if self.audio_rms
            else None,
            "audio_dbfs_max": round(float(np.max(self.audio_rms)), 3)
            if self.audio_rms
            else None,
            "schedule_error_ms_mean": round(float(np.mean(self.schedule_errors_ms)), 3)
            if self.schedule_errors_ms
            else None,
            "schedule_error_ms_max_abs": round(float(np.max(np.abs(self.schedule_errors_ms))), 3)
            if self.schedule_errors_ms
            else None,
            "injection_call_ms_mean": round(float(np.mean(self.injection_calls_ms)), 3)
            if self.injection_calls_ms
            else None,
            "deadline_error_ms_mean": round(float(np.mean(self.deadline_errors_ms)), 3)
            if self.deadline_errors_ms
            else None,
            "deadline_error_ms_max": round(float(np.max(self.deadline_errors_ms)), 3)
            if self.deadline_errors_ms
            else None,
            "deadline_misses": int(self.deadline_misses),
            "shadow_deadline_misses": int(self.shadow_deadline_misses),
            "gate_to_injection_ms_mean": round(float(np.mean(self.gate_to_injection_ms)), 3)
            if self.gate_to_injection_ms
            else None,
            "down_readout_to_send_ms": {
                "n": len(self.down_readout_to_send_ms),
                **{f"p{p}": round(float(np.percentile(self.down_readout_to_send_ms, p)), 3)
                   for p in (50, 95) if self.down_readout_to_send_ms}
            },
            "vision_process_ms_mean": round(float(np.mean(self.vision_process_ms)), 2)
            if self.vision_process_ms
            else None,
            "vision_process_ms_p95": round(float(np.percentile(self.vision_process_ms, 95)), 2)
            if self.vision_process_ms
            else None,
            "audio_ablation_ms_mean": round(float(np.mean(self.audio_ablation_ms)), 3)
            if self.audio_ablation_ms
            else None,
            "audio_ablation_ms_max_abs": round(float(np.max(np.abs(self.audio_ablation_ms))), 3)
            if self.audio_ablation_ms
            else None,
            "pcm_frames": self._wav_frames if self.save_pcm else 0,
            "screenshots": self.screen_count,
            "errors": self.errors,
            "files": {
                "telemetry": str(self.jsonl_path) if self.jsonl_path.exists() else None,
                "pcm": str(self._wav_path) if self._wav_path.exists() else None,
                "screens": str(self.out_dir / "screens")
                if (self.out_dir / "screens").exists()
                else None,
            },
        }
        if stage_counts and isinstance(stage_counts, Mapping):
            summary["counts"].update(_jsonable(dict(stage_counts)))
        if extra:
            extra = dict(extra)
            extra_stage_counts = extra.pop("stage_counts", None)
            summary.update(_jsonable(extra))
            if isinstance(extra_stage_counts, Mapping):
                summary["counts"].update(_jsonable(dict(extra_stage_counts)))
        self.summary_path.write_text(json.dumps(_jsonable(summary), indent=2) + "\n", encoding="utf-8")
        return summary
