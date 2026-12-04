"""Retinotopic full-connectome input for the causal arc heatmap readout."""

import cv2
import numpy as np

from ..neural_runtime import NeuralRuntime
from ..neural_runtime.native import NativeRuntime

H,W=18,32
PLANES=4
SENSORS=PLANES*H*W
FEATURE_STEP_MS=7.1


def receptor_map(rgb):
    """Local chromatic and brightness/edge contrasts on a fixed retinotopic grid."""
    img=cv2.resize(rgb,(W*8,H*8),interpolation=cv2.INTER_AREA).astype(np.float32)
    red,green,blue=cv2.split(img)
    cyan=np.clip((np.minimum(green,blue)-red-6)/90,0,1)
    cyan=np.maximum(cyan,np.clip((blue-np.maximum(green,red)-12)/100,0,1)*.72)
    pink=np.clip((red-green-6)/72,0,1)*np.clip((blue-green+24)/80,0,1)
    neutral=np.minimum(np.minimum(red,green),blue)
    # Local positive intensity, including the luminous near face of a ribbon.
    bright=np.clip((neutral-cv2.GaussianBlur(neutral,(0,0),4)-8)/60,0,1)
    gray=cv2.cvtColor(img,cv2.COLOR_RGB2GRAY)
    detail=np.clip((np.abs(gray-cv2.GaussianBlur(gray,(0,0),1.8))-3)/28,0,1)
    maps=np.stack([cyan,pink,bright,detail])
    # Static interface margins. No pointer observations or detected object positions are supplied.
    maps[:,:8]=0
    maps[:,:23,195:]=0
    maps[:,:,:9]=0
    maps[:,138:]=0
    out=maps.reshape(PLANES,H,8,W,8)
    pooled=.60*out.mean((2,4))+.40*np.sqrt((out**2).mean((2,4)))
    return pooled


class SpatialRetina:
    """Only the disjoint postsynaptic membrane signals leave the neural front end."""
    def __init__(self,brain,routing,*,near=False,native_library=None):
        if brain.mode!="real" or (brain.n_neurons,brain.n_edges)!=(138639,15091983):
            raise ValueError("Expected the real v783 connectome")
        with np.load(routing) as data:
            self.sources,self.destinations,self.weight=(data[k] for k in ("sources","probes","weight"))
        if any(a.shape!=(SENSORS,) for a in (self.sources,self.destinations,self.weight)):
            raise ValueError("Unexpected arc receptor mapping")
        self.rt=(NeuralRuntime(brain,probe_indices=self.destinations) if native_library is None else
                 NativeRuntime(brain,native_library,probe_indices=self.destinations))
        self.near=near
        self.reset()

    def reset(self):
        self.rt.reset()
        self.origin=None
        self.previous_bin=-1
        self.pulses=0

    def observe(self,rgb,pts):
        if self.origin is None:
            self.origin=int(pts)
        relative=int(pts)-self.origin
        bin_num=relative*30//1_000_000_000
        if bin_num<=self.previous_bin or relative/1e6 < self.rt.next_step_ms:
            return None
        self.previous_bin=bin_num
        now=relative/1e6
        self.rt.advance_to(now)
        # Local synaptic state before this frame; remove its passive evolution
        # from the measured response without using the stimulus in the readout.
        vm=self.rt.probe_voltage_mv()
        conductance=self.rt._conductance[self.destinations].copy()
        start_step=self.rt.next_step_ms
        if self.near:
            y0,y1=round(rgb.shape[0]*13/18),round(rgb.shape[0]*17/18)
            masked=np.zeros_like(rgb)
            masked[y0:y1]=rgb[y0:y1]
            activity=receptor_map(masked)
            activity[:,:13,:]=0
            activity[:,17:,:]=0
        else:
            activity=receptor_map(rgb)
        activity=activity.flatten()
        codes=np.where(activity>=.035,np.clip(np.ceil(np.sqrt(activity)*6),1,6),0).astype(int)
        for q in range(1,7):
            selected=self.sources[codes==q]
            if len(selected):
                self.rt.cue_neurons(start_step+(6-q)*.9,((int(j),12.) for j in selected))
                self.pulses+=len(selected)
        self.rt.advance_to(now+FEATURE_STEP_MS)
        dt=(self.rt.next_step_ms-start_step)
        a,b=np.exp(-dt/20),np.exp(-dt/5)
        residual=self.rt.probe_voltage_mv()-vm*a-conductance*((a-b)/3)
        return np.clip(residual/(.16*self.weight),0,2).reshape(PLANES,H,W).astype(np.float32)
