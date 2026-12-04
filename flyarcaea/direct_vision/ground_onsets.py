"""Causal six-lane ground onset detection from full-connectome postsynaptic voltages."""

from collections import deque
import json
from pathlib import Path

import numpy as np

from ..neural_runtime import NeuralRuntime
from ..neural_runtime.native import NativeRuntime

MS = 1_000_000
ROWS = 36
SHAPE = (6, 2, 2, ROWS)

class LaneRetina:
    """Bin colour-selective support across the lane core; no object positions or ETA enter."""
    def __init__(self, *, near=False):
        self.near = near
        ys = np.linspace(.245,.855,ROWS+1)*360
        y = ys[:-1,None] + np.diff(ys)[:,None]*np.array([.15,.4,.65,.9])
        dy = (y+10)/(306.5+10)
        lane = np.arange(6)[:,None,None,None,None]-2.5
        scale = np.array([1.,1.5])[None,:,None,None,None]
        offsets = np.linspace(-.26,.26,9)
        coords = 320 + 136*(lane+offsets)*dy[None,None,:,:,None]/scale
        self.x = np.clip(np.rint(coords).astype(int),0,639)
        self.valid = (coords>1)&(coords<638)
        self.y = np.rint(y).astype(int)[None,None,:,:,None]

    def encode(self, rgb):
        # The samples use the actual source resolution, including QHD.
        h,w=rgb.shape[:2]
        x=np.minimum((self.x*(w/640)).astype(np.int32),w-1)
        y=np.minimum((self.y*(h/360)).astype(np.int32),h-1)
        r,g,b = np.moveaxis(rgb[y,x].astype(np.int16),-1,0)
        cyan = (b-r>45)&(g-r>22)&(b>125)&(g>105)
        violet = (b>174)&(g>138)&(r>155)&(b-g>8)&(b-r<53)&(r-g>-3)&(r-g<63)
        bits=np.stack([((a&self.valid).sum(-1).max(-1)>=6) for a in (cyan,violet)],axis=2)
        if self.near:
            bits[..., :27] = False
        return bits


class GroundSensors:
    def __init__(self, brain, routing, *, near=False, native_library=None):
        if brain.mode != "real" or (brain.n_neurons, brain.n_edges) != (138639, 15091983):
            raise ValueError("The frozen model requires the real v783 connectome")
        with np.load(routing) as weights:
            self.sources = weights["sources"]
            probes = weights["probes"]
            self.decoder = weights["decoder"]
        if self.decoder.shape != (np.prod(SHAPE), len(probes)) or len(self.sources) != np.prod(SHAPE):
            raise ValueError("Unexpected shape for the six-lane retinal calibration")
        if native_library is None:
            self.runtime = NeuralRuntime(brain, probe_indices=probes)
        else:
            self.runtime = NativeRuntime(brain, native_library, probe_indices=probes)
        self.retina = LaneRetina(near=near)
        self.reset()

    def reset(self):
        self.runtime.reset()
        self.origin=None
        self.last=None
    def observe(self,rgb,pts_ns):
        if self.last is not None and pts_ns<=self.last:
            raise ValueError("PTS must increase")
        if self.origin is None:
            self.origin=pts_ns
        if self.last is not None and pts_ns-self.last<3*MS:
            return None
        self.last=pts_ns
        bits=self.retina.encode(rgb).ravel()
        step=round((pts_ns-self.origin)/100_000)
        rt=self.runtime
        rt.cue_neurons(step*.1, ((int(n),12.) for n in self.sources[bits]))
        rt.advance_to((step+17)*.1)
        v0=rt.probe_voltage_mv()
        rt.advance_to((step+18)*.1)
        v1=rt.probe_voltage_mv()
        rt.advance_to((step+19)*.1)
        v2=rt.probe_voltage_mv()
        # The delayed synaptic input enters this sample's membrane equation.
        # The second-order difference cancels prior exponentially decaying state.
        transient=(v2-(rt._membrane_decay+rt._conductance_decay)*v1
                   +rt._membrane_decay*rt._conductance_decay*v0)/rt._gain
        decoded=self.decoder@transient
        return np.clip(decoded.reshape(SHAPE),0,1)

LEADS = np.arange(32.,225.,16.)
LAGS = np.array([0,32,65,102,151],np.int64)*MS
VIDEO_NS = 80*MS
READ_NS = 2*MS
TICK = 2*MS


def appearance(values):
    """Palette-independent thin bands, local contrast and shared playfield context."""
    x=np.asarray(values,dtype=np.float32)
    if x.ndim !=5:
        raise ValueError("expected (frames,lanes,views,palettes,rows)")
    background=np.pad(x,((0,0),(0,0),(0,0),(0,0),(4,4)),mode="edge")
    surrounds=(background[...,:-8]+background[...,2:-6]+background[...,6:-2]+background[...,8:])*.25
    field=x.mean(1,keepdims=True)
    foreground=np.maximum(x-.60*surrounds-.24*field,0)
    # Cyan/lavender identities need not be learned on each new skin.
    focus=foreground.max(axis=3)
    broad=x.max(axis=3)
    sharp=(x-surrounds).max(axis=3)
    compressed=broad.reshape(len(x),6,2,ROWS//3,3).mean(-1)
    contrast=sharp.reshape(len(x),6,2,ROWS//3,3).max(-1)
    global_rows=focus.mean(1).reshape(len(x),2,ROWS//6,6).mean(-1)
    scene=np.broadcast_to(global_rows.reshape(len(x),1,-1),(len(x),6,2*(ROWS//6)))
    return np.concatenate([focus.reshape(len(x),6,-1),compressed.reshape(len(x),6,-1),
                           contrast.reshape(len(x),6,-1),scene],axis=2)


def history(current, times, select):
    inds=np.searchsorted(times,times[select,None]-LAGS,side="right")-1
    inds=np.maximum(inds,0)
    stacked=current[inds].transpose(0,2,1,3).reshape(len(select),6,-1)
    outer=np.broadcast_to(np.array([1,0,0,0,0,1],np.float32)[None,:,None],(len(select),6,1))
    age=(times[select,None]-times[inds])/MS
    dt=np.broadcast_to(np.minimum(age/200,1.)[:,None,:],(len(select),6,len(LAGS)))
    return np.concatenate((stacked,outer,dt),axis=2).astype(np.float32)


class OnsetModel:
    def __init__(self, weights):
        self.w1,self.b1,self.w2,self.b2,self.w3,self.b3=weights

    @classmethod
    def load(cls,path):
        with np.load(path) as data:
            return cls([data[name] for name in ("w1","b1","w2","b2","w3","b3")])

    def predict(self,x):
        h=np.maximum(x@self.w1+self.b1,0)
        q=np.maximum(h@self.w2+self.b2,0)
        return 1/(1+np.exp(-np.clip(q@self.w3+self.b3,-30,30)))


def peaks(prob):
    index=np.argmax(prob,axis=-1)
    p0=np.take_along_axis(prob,index[...,None],axis=-1)[...,0]
    left=np.take_along_axis(prob,np.maximum(index-1,0)[...,None],axis=-1)[...,0]
    right=np.take_along_axis(prob,np.minimum(index+1,len(LEADS)-1)[...,None],axis=-1)[...,0]
    delta=np.clip((left-right)/(2*np.minimum(left+right-2*p0,-1e-6)),-.5,.5)
    return p0,LEADS[index]+16*delta


class Trigger:
    def __init__(self,config):
        self.config=config
        self.last=np.full(6,-np.inf)

    def proposals(self,pts,score,eta):
        cfg=self.config
        result=[]
        for lane in range(6):
            t=float(eta[lane]+cfg["bias"])
            target=pts+round(t*MS)
            ready=((pts+VIDEO_NS+READ_NS+TICK-1)//TICK)*TICK
            if (score[lane]<cfg["threshold"] or not cfg["min_lead"]<=t<=cfg["max_lead"]
                or target-self.last[lane]<cfg["refractory"]*MS):
                continue
            self.last[lane]=target
            result.append(dict(source_pts_ns=int(pts),ready_ns=int(ready),target_ns=int(target),
                               lane=lane,confidence=float(score[lane]),eta_ms=t))
        return result


class GroundStream:
    """Observe one raw RGB frame at a strictly increasing media PTS. reset() starts another take."""
    def __init__(self, directory, *, brain, routing=None, native_library=None):
        directory=Path(directory)
        self.model=OnsetModel.load(directory/"model.npz")
        self.config=json.loads((directory/"config.json").read_bytes())
        self.sensors = GroundSensors(brain, routing or directory/"routing.npz",
                                     near=self.config.get("near",False), native_library=native_library)
        self.reset()

    def reset(self):
        self.sensors.reset()
        self.policy=Trigger(self.config)
        self.recent=deque()

    def observe(self,rgb,pts_ns):
        value=self.sensors.observe(rgb,pts_ns)
        if value is None:
            return []
        frame=appearance(np.rint(value[None]*255)/255)[0]
        self.recent.append((pts_ns,frame))
        while len(self.recent)>2 and self.recent[1][0]<pts_ns-int(LAGS[-1]):
            self.recent.popleft()
        pts=np.array([t for t,_ in self.recent],np.int64)
        data=np.stack([f for _,f in self.recent])
        x=history(data,pts,np.array([len(data)-1]))[0]
        score,eta=peaks(self.model.predict(x))
        return self.policy.proposals(pts_ns,score,eta)
