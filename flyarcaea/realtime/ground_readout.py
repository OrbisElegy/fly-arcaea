"""Experimental RGB-to-ground-tap proposals. Device I/O stays in the normal gate."""

from __future__ import annotations

from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from ..direct_vision.lane_benchmark import Predictor
from ..direct_vision.lane_game_shadow import FloorAperture
from ..direct_vision.lane_readout import LaneFeatures, LaneReadout
from ..perception.models import Target


FIRST_TRACK_ID = 1 << 48


class GroundReadout:
    def __init__(self, directory, mapping, data, calibration):
        directory = Path(directory)
        cfg = json.loads((directory / "real.json").read_text(encoding="utf-8"))
        model_path = directory / "real.npz"
        self.model_sha256 = hashlib.sha256(model_path.read_bytes()).hexdigest()
        model = LaneReadout.load(model_path)
        stream = LaneFeatures(mapping, data, "real")
        if model.mean.shape != (4, stream.n_features):
            raise ValueError("ground readout does not match the four-lane feature stream")
        self.threshold = float(cfg["threshold"])
        if not 0 <= self.threshold <= 1:
            raise ValueError("ground readout threshold must be between zero and one")
        self.predictor = Predictor(stream, model, self.threshold, min_lead_ms=cfg.get("min_lead_ms", 15),
                                   decision_lead_ms=cfg.get("decision_lead_ms", 100))
        config = calibration.to_dict()
        edges = np.asarray(config["detector"]["lane_edges_at_line"], dtype=float)
        if edges.shape != (5,) or not np.all(np.diff(edges) > 0):
            raise ValueError("ground readout requires calibrated edges for four floor lanes")
        self.floor = FloorAperture(config, floor_input=cfg.get("floor_input", "rgb"))
        self.lane_x = (edges[:-1] + edges[1:]) / 2
        self.line = np.asarray(config["judgement_line"])
        self.directory = str(directory)
        self.mapping = str(mapping)
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ground-readout")
        self._job = None
        self._pending = None
        self._ready = deque()
        self._origins = {}
        self._next_id = FIRST_TRACK_ID
        self._epoch = 0
        self._enabled = False
        self._worker_epoch = None
        self._last_pts = None
        self._elapsed = deque(maxlen=2048)
        self.counts = Counter()

    def set_enabled(self, enabled):
        if self._enabled != enabled:
            self._epoch += 1
            self._enabled = enabled
            self.counts["scene_dropped_queued_decisions"] += len(self._ready)
            self._ready.clear()
            self._pending = None

    def _process(self, epoch, rgb, pts, recv):
        if self._worker_epoch != epoch or self._last_pts is None or pts-self._last_pts > 400_000_000:
            self.predictor.features.reset()
            self.predictor.predicted_times.fill(-np.inf)
            self._last_pts = None
        self._worker_epoch = epoch
        started = time.monotonic_ns()
        proposals = []
        if self._last_pts is None or pts > self._last_pts:
            for decision in self.predictor.observe(self.floor(rgb), pts):
                proposals.append(dict(**decision, source_pts_ns=pts, source_recv_ns=recv,
                                      target_pts_ns=pts + round(decision["eta_ms"] * 1e6)))
            self._last_pts = pts
        return epoch, proposals, (time.monotonic_ns()-started)/1e6

    def poll(self):
        if self._job is not None and self._job.done():
            future, self._job = self._job, None
            epoch, proposals, elapsed = future.result()
            self._elapsed.append(elapsed)
            self.counts["processed_frames"] += 1
            if epoch == self._epoch and self._enabled:
                self._ready.extend(proposals)
                self.counts["proposed"] += len(proposals)
            else:
                self.counts["scene_dropped_worker_decisions"] += len(proposals)
        if self._job is None and self._pending is not None:
            args, self._pending = self._pending, None
            self._job = self._pool.submit(self._process, *args)

    def submit(self, rgb, pts, recv):
        if not self._enabled:
            return
        if self._pending is not None:
            self.counts["replaced_frames"] += 1
        self._pending = (self._epoch, rgb, int(pts), int(recv))
        self.counts["submitted_frames"] += 1
        self.poll()

    def merge(self, frame, now_media_ns, event):
        """Rebase only still-actionable proposals to this controller frame's PTS."""
        self.poll()
        confirmed_holds = {track.track_id for track in frame.notes if track.hold_active}
        stock = [target for target in frame.targets
                 if target.kind != "note" or target.hold_active or target.track_id in confirmed_holds]
        self.counts["stock_tap_targets_removed"] += len(frame.targets) - len(stock)
        if any(target.track_id >= FIRST_TRACK_ID for target in stock):
            raise ValueError("legacy track ID overlaps the reserved ground-readout namespace")
        pts = int(frame.pts_ns)
        while self._ready and self._ready[0]["source_pts_ns"] <= pts:
            proposal = self._ready.popleft()
            target_pts = proposal["target_pts_ns"]
            remaining = (target_pts - pts) * 1e-9
            lane = int(proposal["lane"])
            reason = None
            if now_media_ns is None or target_pts < max(pts, now_media_ns):
                reason = "expired_prediction"
            elif any((t.kind == "hold" or t.hold_active or t.track_id in confirmed_holds)
                     and t.lane == lane and t.eta_s is not None
                     and abs(t.eta_s - remaining) <= .10 for t in stock):
                reason = "overlapping_hold"
            if reason:
                self.counts[reason] += 1
                event("ground_readout_drop", reason=reason, controller_pts_ns=pts,
                      media_now_ns=now_media_ns, **proposal)
                continue
            track_id = self._next_id
            self._next_id += 1
            x = float(self.lane_x[lane])
            y = float(np.interp(x, self.line[:, 0], self.line[:, 1]))
            stock.append(Target(track_id, "note", (x, y), remaining, proposal["probability"],
                                "floor", "ground_readout", lane=lane))
            self._origins[track_id] = proposal
            if len(self._origins) > 2048:
                del self._origins[next(iter(self._origins))]
            self.counts["admitted_proposals"] += 1
            event("ground_readout_proposal", track_id=track_id, controller_pts_ns=pts,
                  media_now_ns=now_media_ns, **proposal)
        return replace(frame, targets=tuple(stock))

    def provenance(self, key):
        if key and key[0] == "note" and key[1] >= FIRST_TRACK_ID:
            return {"ground_readout": self._origins.get(key[1], {}), "target_source": "ground_readout"}
        return {}

    def status(self):
        return dict(model_directory=self.directory, model_sha256=self.model_sha256, mapping=self.mapping,
                    floor_input=self.floor.floor_input, threshold=self.threshold,
                    min_lead_ms=self.predictor.min_lead_ms, decision_lead_ms=self.predictor.decision_lead_ms,
                    counts=dict(self.counts),
                    worker_ms_p95=float(np.percentile(self._elapsed, 95)) if self._elapsed else None)

    def stop(self):
        self.set_enabled(False)
        self._pool.shutdown(wait=True, cancel_futures=True)
        if self._job is not None and not self._job.cancelled():
            self.poll()
