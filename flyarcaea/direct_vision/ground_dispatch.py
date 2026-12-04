"""Dispatch time-stamped floor proposals through the neural gate on a virtual media clock."""

from collections import defaultdict

import numpy as np

from ..neural_runtime import NeuralRuntime
from ..neural_runtime.native import NativeRuntime
from .ground_onsets import MS, TICK, VIDEO_NS

from ..perception.models import Target, VisionFrame
from ..realtime.clock import MediaClock
from ..realtime.control import ContactController
from ..realtime.fusion import AudioFusion
from ..realtime.gate import NeuralGate, TouchInjector

HOST=10**15


def due(t):
    return (int(t)+TICK-1)//TICK*TICK


def floor_xy(lane, calibration):
    left,right=calibration["lane1"],calibration["lane4"]
    scale=1.5 if lane in (0,5) else 1.
    frac=.5+(lane-2.5)/(3*scale)
    return tuple(float(a+frac*(b-a)) for a,b in zip(left,right))


class GroundReplay:
    """Each run starts at rest. Rows take old-API lane=0..3 (outer=-1/4) or explicit chart_lane."""
    def __init__(self, brain, *, native_library=None):
        self.runtime = (NeuralRuntime(brain) if native_library is None
                        else NativeRuntime(brain, native_library))
        self.latencies=self.runtime.calibrate(channels=8)

    def run(self, pts, proposals, calibration, *, video_delay_ns=VIDEO_NS):
        """Replay on the media clock. Each proposal supplies its own ready timestamp."""
        if not isinstance(video_delay_ns,(int,np.integer)) or video_delay_ns<0:
            raise ValueError("Expected a nonnegative video delivery delay in nanoseconds")
        pts=np.asarray(pts,np.int64)
        if len(pts)==0 or np.any(np.diff(pts)<=0):
            raise ValueError("expected increasing media PTS")
        base=int(pts[0])//TICK*TICK
        clock=MediaClock()
        clock.observe(0,HOST+base,"video")
        self.runtime.reset()
        gate=NeuralGate(self.runtime,self.latencies)
        controller=ContactController(clock,channels=8,max_contacts=6,observe_lead_ms=90,
                                     schedule_lead_ms=0,tap_hold_ms=32)
        injector=TouchInjector(None,controller,enabled=False,lead_ms=0,dispatch_on_readout=False)
        fusion=AudioFusion()
        frame_ticks={due(t+video_delay_ns) for t in pts}
        arrivals=defaultdict(list)
        for seq,row in enumerate(proposals):
            if row["ready_ns"]<row["source_pts_ns"]:
                raise ValueError("proposal ready before input")
            arrivals[due(row["ready_ns"])].append((seq,row))
        end=max(max(arrivals,default=base),int(pts[-1]),max((int(r["target_ns"]) for r in proposals),default=base))+600*MS
        dispatched=[]
        for now in range(base,end+1,TICK):
            host=HOST+now
            if now in frame_ticks or now in arrivals:
                targets=[]
                for seq,r in arrivals.get(now,()):
                    lane=int(r.get("chart_lane",int(r["lane"])+1))
                    point=tuple(r["xy"]) if "xy" in r else floor_xy(lane,calibration)
                    eta=(int(r["target_ns"])-now)/1e9
                    targets.append(Target(seq,"note",point,eta,float(r["probability"]),"floor","neural_readout",lane=lane-1))
                # Normalize the driver's media clock at the beginning of the recording.
                # The source camera PTS stays attached to the original proposal for audit.
                t=now-base
                frame=VisionFrame(t,t/1e9,(),(),tuple(targets),len(targets),0,(720,1280))
                controller.update(frame,fusion,host,use_audio=False)
            for action in controller.observe_due(host):
                if not gate.observe_action(action,clock):
                    raise RuntimeError(gate.errors)
            injector.enqueue(gate.advance(clock,host,controller,ahead_ms=4),host)
            dispatched.extend(injector.flush(host))
            previous=len(injector.safety_events)
            injector.enforce_release_deadline(host,controller)
            dispatched.extend(injector.safety_events[previous:])
        assert not gate.errors and not injector.errors and not injector.active,(gate.errors,injector.errors,injector.active)
        active={}
        out=[]
        for seq,event in enumerate(dispatched):
            track=event["track_key"][1]
            source=proposals[track]
            lane=int(source.get("chart_lane",int(source["lane"])+1))
            native=event["contact_id"]
            phase=event["phase"]
            if phase=="down":
                assert native not in active
                used=set(active.values())
                pointer=lane if lane not in used else next(i for i in range(6) if i not in used)
                active[native]=pointer
            else:
                assert phase=="up"
                pointer=active.pop(native)
            safety=event.get("release_mode")=="shadow_pointer"
            sent=event["sent_host_ns"]-HOST
            assert sent>=source["ready_ns"]
            out.append(dict(seq=seq,phase=phase,pointer_id=pointer,lane=lane,x=event["x"],y=event["y"],
                            source_pts_ns=source["source_pts_ns"],ready_ns=source["ready_ns"],
                            target_ns=event["target_media_ns"]+base,predicted_down_ns=source["target_ns"],
                            gate_target_ns=(event["up_target_host_ns"] if safety else event["target_host_ns"])-HOST,
                            send_deadline_ns=(event["up_target_host_ns"]+160*MS if safety else event["send_deadline_host_ns"])-HOST,
                            send_ns=sent,native_contact_id=native,track_id=track,probability=source["probability"],
                            release_source=("timeout" if safety else "neural_gate") if phase=="up" else None))
        assert not active and all(a["send_ns"]<=b["send_ns"] for a,b in zip(out,out[1:]))
        return out,dict(gate=gate.counts,injector=injector.counts,controller=controller.counts,
                        frames=len(pts),proposals=len(proposals),motor_latencies_ms=self.latencies,
                        neurons=self.runtime.n_neurons,edges=self.runtime.n_edges,spikes=self.runtime.total_spikes,
                        fired_neurons=self.runtime.active_neurons)
