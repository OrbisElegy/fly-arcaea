"""CPU inference for the frozen two-colour spatiotemporal arc heatmap."""

from collections import deque
import json
from pathlib import Path

import cv2
import numpy as np

from .arc_retina import H, W, SpatialRetina


def _silu(x):
    return x / (1 + np.exp(-np.clip(x, -80, 80)))


class ArcHeatmap:
    """The exported convolution, batch-normalization, and head parameters from training."""

    def __init__(self, weights):
        with np.load(weights) as data:
            self.state = dict(data)
        self.layers = {}
        for name in ("high.0", "high.1", "mid.0", "mid.1", "low.0", "low.1",
                     "low.2", "join1", "join2.0", "join2.1"):
            conv = self.state[name + ".0.weight"]
            bn = name + ".1."
            scale = self.state[bn+"weight"] / np.sqrt(self.state[bn+"running_var"] + 1e-5)
            bias = self.state[bn+"bias"] - self.state[bn+"running_mean"] * scale
            kernel = (conv * scale[:,None,None,None]).reshape(len(scale), -1).T
            self.layers[name] = np.ascontiguousarray(kernel), bias
        self.grid = self.state["grid"].transpose(1,2,0)

    def _conv(self, x, name, stride=1):
        kernel, bias = self.layers[name]
        padded = np.pad(x, ((1,1),(1,1),(0,0)))
        windows = np.lib.stride_tricks.sliding_window_view(padded, (3,3), axis=(0,1))[::stride,::stride]
        height,width = windows.shape[:2]
        patches = np.ascontiguousarray(windows.reshape(height*width, -1))
        result = (patches @ kernel).reshape(height,width,-1)
        return _silu(result + bias)

    def _color(self, x):
        x = np.concatenate((x, self.grid), axis=2)
        hi = self._conv(self._conv(x, "high.0"), "high.1")
        mid = self._conv(self._conv(hi, "mid.0", 2), "mid.1")
        low = self._conv(self._conv(self._conv(mid, "low.0", 2), "low.1"), "low.2")
        mid_size = (mid.shape[1], mid.shape[0])
        joined = self._conv(np.concatenate((mid, cv2.resize(low, mid_size)), axis=2), "join1")
        joined = np.concatenate((hi, cv2.resize(joined, (W,H))), axis=2)
        features = self._conv(self._conv(joined, "join2.0"), "join2.1")
        # Output index 1 is the trained 145 ms horizon.
        heat = features @ self.state["heat.weight"][1,:,0,0] + self.state["heat.bias"][1]
        pooled = np.stack([low[start:end,2*c:2*c+2].mean((0,1))
                           for start,end in ((0,3),(2,5)) for c in range(4)], axis=1).ravel()
        hidden = _silu(self.state["occ.2.weight"] @ pooled + self.state["occ.2.bias"])
        occupancy = self.state["occ.5.weight"][1] @ hidden + self.state["occ.5.bias"][1]
        row,col = np.unravel_index(heat.argmax(), heat.shape)
        peak = heat[row,col]
        logit = occupancy + peak + np.log(np.exp(heat-peak).sum()) - 6.356108
        ys = slice(max(0,row-2), min(H,row+3))
        xs = slice(max(0,col-2), min(W,col+3))
        weights = np.exp(heat[ys,xs]-peak)
        position = np.sum(self.grid[ys,xs] * weights[:,:,None], axis=(0,1)) / weights.sum()
        return 1 / (1 + np.exp(-np.clip(logit,-80,80))), position

    def predict(self, history):
        p,xy = [],[]
        for order in ((0,1,2,3),(1,0,2,3)):
            maps = history[:,order].reshape(-1,H,W).transpose(1,2,0).astype(np.float32) / 127
            probability,position = self._color(maps)
            p.append(probability)
            xy.append(position)
        return np.asarray(p), np.asarray(xy)


class ArcStream:
    def __init__(self, directory, *, brain, native_library=None):
        directory = Path(directory)
        config = json.loads((directory/"threshold.json").read_bytes())
        self.threshold = config["threshold"]
        self.lags = np.asarray(config["temporal_lags_ms"], np.int64)*1_000_000
        self.head = ArcHeatmap(directory/"state.npz")
        self.retina = SpatialRetina(brain, directory/"routing.npz", native_library=native_library)
        self.reset()

    def reset(self):
        self.retina.reset()
        self.recent = deque()
        self.previous_pts = None

    def observe(self, rgb, pts_ns):
        if self.previous_pts is not None and pts_ns <= self.previous_pts:
            raise ValueError("Expected strictly increasing source video timestamps")
        self.previous_pts = pts_ns
        value = self.retina.observe(rgb, pts_ns)
        if value is None:
            return None
        self.recent.append((pts_ns, np.uint8(np.clip(np.rint(value*127),0,255))))
        while len(self.recent)>1 and self.recent[1][0] <= pts_ns-self.lags[-1]:
            self.recent.popleft()
        times = np.asarray([t for t,_ in self.recent])
        ids = np.maximum(0, np.searchsorted(times,pts_ns-self.lags,side="right")-1)
        return self.head.predict(np.stack([self.recent[int(i)][1] for i in ids]))
