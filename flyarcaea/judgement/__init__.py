"""Standalone, observation-only Arcaea judgement/reward module.

Public surface
--------------
``JudgementDetector``    confidence-gated frame detector (PURE/FAR/LOST, EARLY/LATE)
``JudgementTracker``     PTS-based grouping of repeated overlay frames
``RewardModel``          reward + bounded timing bias from attributable judgements
``RealtimeJudgementHook`` optional realtime hook (``on_frame``, ``bias_ms``, ...)
``detect_video``         offline scan of an already-recorded gameplay video

The module never selects a chart, presses Start, opens a network connection, or
injects a touch.  It only reads RGB frames supplied by the caller or by an
existing recording.
"""

from __future__ import annotations

from .config import DetectorConfig, RewardConfig, TrackerConfig, load_calibration
from .detector import JudgementDetector
from .hook import (
    JudgementRuntime,
    RealtimeJudgementHook,
    create_hook,
    create_realtime_hook,
)
from .offline import VideoDetection, decode_image, detect_video, iter_video_frames, summarize_events
from .reward import RewardModel
from .tracker import JudgementTracker
from .types import (
    ColourProfile,
    Direction,
    FrameDetection,
    Grade,
    HueRange,
    JudgementEvent,
    LabelCandidate,
    Position,
    RewardResult,
    TapRecord,
    TimingCue,
)

__all__ = [
    "ColourProfile",
    "DetectorConfig",
    "Direction",
    "FrameDetection",
    "Grade",
    "HueRange",
    "JudgementDetector",
    "JudgementEvent",
    "JudgementRuntime",
    "JudgementTracker",
    "LabelCandidate",
    "Position",
    "RealtimeJudgementHook",
    "RewardConfig",
    "RewardModel",
    "RewardResult",
    "TapRecord",
    "TimingCue",
    "TrackerConfig",
    "VideoDetection",
    "create_hook",
    "create_realtime_hook",
    "decode_image",
    "detect_video",
    "iter_video_frames",
    "load_calibration",
    "summarize_events",
]
