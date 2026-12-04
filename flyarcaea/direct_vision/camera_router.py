"""Causal camera-scale sensor and optical routing head for existing ground proposals."""
from pathlib import Path
import numpy as np

from .ground_onsets import GroundSensors, SHAPE, MS

SCALES=np.linspace(1,1.5,9)
EDGES=np.array([-3,-2,-1,1,2,3.])
DEPTHS=np.linspace(.48,.827,8)
INTERVAL=75*MS


class EdgeRetina:
    """Oriented luminance ridges at six floor boundaries over candidate perspective widths."""
    def __init__(self):
        ys=DEPTHS*360
        widths=SCALES[None,:,None]
        dy=(ys+10)/(306.5+10)
        center=320+136*EDGES[:,None,None]*dy[None,None,:]/widths
        self.valid=(center>12)&(center<627)
        self.centers=center[...,None,None]+np.arange(-4,5)[None,None,None,:,None]+np.array([-5,-2,0,2,5])
        self.ys=ys[None,None,:,None,None]

    def encode(self,rgb):
        h,w=rgb.shape[:2]
        x=np.clip(np.rint(self.centers*w/640).astype(int),0,w-1)
        y=np.clip(np.rint(self.ys*h/360).astype(int),0,h-1)
        p=rgb[y,x].astype(np.float32)
        lum=p[...,0]*.299+p[...,1]*.587+p[...,2]*.114
        edge=np.max(np.abs(lum[...,3]-lum[...,1]),axis=-1)
        ridge=np.max(lum[...,2]-.5*(lum[...,0]+lum[...,4]),axis=-1)
        bits=np.stack(((edge>14)&self.valid,(ridge>11)&self.valid),axis=-1)
        return bits.reshape(SHAPE)


def edge_profiles(values):
    values=values.reshape(-1,6,9,8,2).astype(np.float32)
    return np.concatenate((values.mean(axis=3).reshape(len(values),-1),
                        values.mean(axis=(1,3)).reshape(len(values),-1),
                        values.mean(axis=(1,4)).reshape(len(values),-1)),axis=-1)


class CameraRouter:
    """After observe(rgb, pts), scale is the current floor width divisor (1.0..1.5)."""
    def __init__(self, model_dir, *, brain, routing, native_library=None):
        self.sensors = GroundSensors(brain, routing, native_library=native_library)
        self.sensors.retina=EdgeRetina()
        with np.load(Path(model_dir)/"scale.npz") as c:
            self.weight=c["weight"]
            self.bias=float(c["bias"])
        self.reset()

    def reset(self):
        self.sensors.reset()
        self.previous=None
        self.fast=None
        self.slow=None
        self.scale=1.

    def observe(self,rgb,pts_ns):
        if self.previous is not None and pts_ns-self.previous<INTERVAL:
            return self.scale
        bits=self.sensors.observe(rgb,pts_ns)
        quant=np.rint(bits*255)/255
        raw=edge_profiles(quant[None])[0]
        if self.previous is None:
            self.fast=raw.copy()
            self.slow=raw.copy()
        else:
            dt=(pts_ns-self.previous)/MS
            self.fast+=(1-np.exp(-dt/130))*(raw-self.fast)
            self.slow+=(1-np.exp(-dt/380))*(raw-self.slow)
        self.previous=pts_ns
        self.scale=1+.5*float(np.clip(np.r_[self.fast,self.slow]@self.weight+self.bias,0,1))
        return self.scale
