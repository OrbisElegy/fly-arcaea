"""Causal, offline RGB + audio perception primitives for Arcaea-like play.

Public surface (stable enough for the realtime/controller modules):

Calibration
    ``calibrate(image_rgb, pts_ns=None, config=...)``
    ``Calibration``, ``Zone``, ``load_calibration``, ``save_calibration``

Vision
    ``VisionPerceiver(calibration=None, config=None)``
    ``VisionPerceiver.process(frame_rgb, pts_ns) -> VisionFrame``

Audio
    ``AudioPerceiver(config=None)``
    ``AudioPerceiver.process_block(pcm, pts_ns=None) -> AudioFrame``
    ``AudioPerceiver.set_clock(pts_ns)``

Fusion
    ``FusionController(vision, audio, config=None)``
    ``FusionController.step(frame_rgb, pts_ns, pcm_block=None,
                            audio_pts_ns=None) -> Action``
    ``FusionController.fuse(vision_frame, audio_frame) -> Action``

All image input is explicitly RGB.  All pixel-space public coordinates are
normalized.  PTS values are absolute integer nanoseconds and may use the shared
scrcpy video/audio clock.  No chart, game asset, or device operation is present
in this package.
"""

from .audio import AudioPerceiver
from .calibration import (
    Calibration,
    Zone,
    calibrate,
    infer_horizon_fraction,
    load_calibration,
    save_calibration,
)
from .fusion import FusionController
from .models import (
    Action,
    ArcTrack,
    AudioFrame,
    NoteTrack,
    Target,
    VanishedTrack,
    VisionFrame,
)
from .synthetic import (
    DenseFixture,
    VisionFixture,
    iter_vision_fixture,
    make_background,
    make_click_track,
    make_dense_vision_fixture,
    make_silence,
    make_vision_fixture,
    synthetic_calibration,
)
from .vision import VisionPerceiver, opencv_available

__all__ = [
    "Action",
    "ArcTrack",
    "AudioFrame",
    "AudioPerceiver",
    "Calibration",
    "DenseFixture",
    "FusionController",
    "NoteTrack",
    "Target",
    "VanishedTrack",
    "VisionFixture",
    "VisionFrame",
    "VisionPerceiver",
    "Zone",
    "calibrate",
    "infer_horizon_fraction",
    "iter_vision_fixture",
    "load_calibration",
    "make_background",
    "make_click_track",
    "make_dense_vision_fixture",
    "make_silence",
    "make_vision_fixture",
    "opencv_available",
    "save_calibration",
    "synthetic_calibration",
]
