"""Read ground taps and coloured arc trajectories from a recording with the frozen visual heads."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from ..android_touch import play
from ..brain import load_brain
from ..controller import TouchEvent
from .arc_dispatch import events as arc_events
from .arc_positions import ArcStream
from .camera_router import CameraRouter
from .ground_dispatch import GroundReplay
from .ground_onsets import GroundStream
from .video import iter_capture_rgb, iter_rgb_frames


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("recording", type=Path, help="Video file or original H.264 capture directory")
    p.add_argument("--ground-model", type=Path, required=True)
    p.add_argument("--arc-model", type=Path, required=True)
    p.add_argument("--camera-model", type=Path, help="Estimate wide-camera lane coordinates from past RGB")
    p.add_argument("--data-dir", type=Path, default=Path("data/flywire"))
    p.add_argument("--native-library", type=Path)
    p.add_argument("--calibration", type=Path, help="JSON with normalized lane1 and lane4 coordinates")
    p.add_argument("--start-s", type=float, default=0.0)
    p.add_argument("--end-s", type=float)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.resolve() == args.recording.resolve():
        p.error("Choose a separate output trace path")
    cv2.setNumThreads(1)
    brain = load_brain(args.data_dir, mode="real")
    ground = GroundStream(args.ground_model, brain=brain, native_library=args.native_library)
    arc = ArcStream(args.arc_model, brain=brain, native_library=args.native_library)
    dispatch = GroundReplay(brain, native_library=args.native_library)
    camera = None if args.camera_model is None else CameraRouter(
        args.camera_model, brain=brain, routing=args.ground_model/"routing.npz", native_library=args.native_library)
    calibration = (json.loads(args.calibration.read_bytes()) if args.calibration else
                   {"lane1":[.181640625,.852],"lane4":[.818359375,.852]})
    loader = iter_capture_rgb if args.recording.is_dir() else iter_rgb_frames
    frames = loader(args.recording,start_s=args.start_s,end_s=args.end_s)
    times,proposals,arc_times,prob,positions,cost = [],[],[],[],[],[]
    wall = perf_counter()
    for rgb,t in frames:
        if times and t==times[-1]:
            continue
        if times and t<times[-1]:
            raise ValueError("Nonmonotone video timestamps")
        times.append(t)
        before = perf_counter()
        if camera is not None:
            scale = camera.observe(rgb,t)
        for decision in ground.observe(rgb,t):
            if camera is not None:
                f=.5+(decision["lane"]-2.5)/(3*scale)
                decision["xy"]=[float(np.clip(a+f*(b-a),0,1)) for a,b in zip(calibration["lane1"],calibration["lane4"])]
            proposals.append(dict(decision, chart_lane=decision["lane"], probability=decision["confidence"]))
        arc_decision = arc.observe(rgb,t)
        if arc_decision is not None:
            arc_times.append(t)
            prob.append(arc_decision[0])
            positions.append(arc_decision[1])
        cost.append(1000*(perf_counter()-before))
    if not times:
        p.error("No video frames in the requested interval")
    ground_touches,stats = dispatch.run(times,proposals,calibration)
    origin = round(args.start_s*1e9)
    end = times[-1] if args.end_s is None else round(args.end_s*1e9)
    arcs = arc_events(arc_times,prob,positions,arc.threshold,end)
    timeline = sorted([*(e|{"head":"ground"} for e in ground_touches),
                       *(e|{"head":"arc"} for e in arcs)],key=lambda e:e["send_ns"])
    for seq,e in enumerate(timeline):
        e["seq"] = seq
    touches = [TouchEvent((e["send_ns"]-origin)/1e6, e["pointer_id"], e["phase"], e["x"], e["y"],
                          "floor" if e["head"]=="ground" else "sky") for e in timeline]
    playback = play(touches,"",None,dry_run=True)
    report = dict(event_clock="ms from start of selected video window",window_start_pts_ns=origin,
                  video_frames=len(times),arc_observations=len(arc_times),neurons=brain.n_neurons,
                  edges=brain.n_edges,ground=stats,arc_threshold=arc.threshold,dry_run=asdict(playback),
                  vision_p50_p95_ms=np.percentile(cost,[50,95]).tolist(),wall_seconds=perf_counter()-wall)
    payload = dict(version=1,report=report,events=[asdict(e) for e in touches],timeline=timeline)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(payload,allow_nan=False),encoding="utf-8")
    print(json.dumps(report,ensure_ascii=False,allow_nan=False))


if __name__=="__main__":
    main()
