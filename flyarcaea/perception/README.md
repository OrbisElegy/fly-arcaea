# `flyarcaea.perception`

Causal, offline **RGB video + audio** perception primitives for an Arcaea-like
controller. This package contains no chart lookup, no game art, no proprietary
assets, and no device/APK interaction. A controller consumes its targets and
schedules touches; this package only perceives and gates.

The implementation is heuristic and screenshot-tuned. It is **not** a claim of
general rhythm-game vision or of in-game accuracy. Re-calibrate the palette,
zones, and judgement line from real emulator screenshots before judging it.

## Public API

```python
from flyarcaea.perception import (
    AudioPerceiver, FusionController, VisionPerceiver,
    calibrate, load_calibration, save_calibration,
)

# One-time / occasional, from an RGB screenshot (not BGR):
cal = calibrate(frame_rgb, pts_ns=pts_ns, config="calibration.json")
save_calibration(cal, "calibration.json")

vision = VisionPerceiver(cal)           # backend auto: optional OpenCV else NumPy
audio = AudioPerceiver({"sample_rate": sample_rate})   # no fixed 48k assumption
fusion = FusionController(vision, audio)               # audio is required by default

vf = vision.process(frame_rgb, pts_ns)                 # VisionFrame
af = audio.process_block(pcm_block, pts_ns=audio_pts_ns)  # AudioFrame
action = fusion.step(frame_rgb, video_pts_ns, pcm_block,
                     audio_pts_ns=audio_pts_ns)          # Action
```

`pts_ns` is an **absolute integer nanosecond PTS**, ideally the shared scrcpy
monotonic clock. For audio, the PTS passed to `process_block`/`step` is the PTS
of the **first sample in that PCM block**. The returned `AudioFrame.pts_ns` is
the PTS at the end of the submitted block; `next_beat_pts_ns` is an absolute
predicted beat PTS.

If a caller has no per-block PTS, `audio.set_clock(next_sample_pts_ns)` can set
the clock before the first block. Mid-stream clock changes belong in
`process_block(..., pts_ns=...)`; a large discontinuity resets short-term audio
state and sets `AudioFrame.clock_reset=True` rather than pretending samples were
contiguous.

`fusion.step(..., pcm_block=None)` reuses the previous audio frame only while it
passes the `max_audio_age_s` gate. By default an action is gated when audio is
missing, silent, stale, or unconfident. Set
`FusionController(..., config={"require_audio_confident": False})` only for an
intentional visual-only fallback; it reports `timing_source="vision"` and never
invents an audio correction.

### Vision results

`VisionFrame` has `notes`, `arcs`, `targets`, and `vanished`.

* `NoteTrack`: `track_id`, `kind` (`note`/`hold`), normalized `xy` and `bbox`,
  `velocity`, `color`, `zone`, `lane`, `eta_s`, `target_xy`, `confidence`,
  `hits`, `misses`, and hold lifecycle fields (`hold_active`, `hold_start_s`,
  `hold_duration_s`, `contact_xy`). A confirmed hold retains the same track ID
  from its first floor appearance through release.
* `ArcTrack`: the same plus `points` (raw centerline) and `touch_path` (ordered
  from the farther end toward the judgement-line head). Treat `touch_path` as a
  route, not a point note; `color` and `track_id` are retained while tracked.
* `Target`: `track_id`, `kind`, `target_xy`, `eta_s`, `confidence`, `lane`, and
  active-hold fields.
* `VanishedTrack`: emitted once when a track's miss budget is exceeded. Stable
  IDs are never reused. A confirmed hold emits `reason="hold_released"` with its
  duration. `FusionController` propagates these as
  `Action.cancelled_track_ids` and `Action.target_state="vanished"`.
* `VisionFrame.judgement_line` / `line_confidence`: the causal per-frame
  judgement-line fit when `dynamic_judgement_line` is enabled. This follows the
  real ±~50 px camera/playfield roll seen in the captured clip; low-confidence
  fits fall back to the calibrated static line.

Coordinates and bboxes are normalized to the full input image; velocities are
normalized units/second. Vision tracks are causal: only the current and previous
frames are used. A backwards video PTS raises an error; call `reset()` to start a
new stream.

### Audio results

`AudioFrame` exposes `new_onsets_s`, `onsets_s`, `onset_strength`, `chroma`,
`bpm`, `beat_phase`, `next_beat_s`, `beat_confidence`, `confident`, `pts_ns`,
`next_beat_pts_ns`, and PTS versions of onsets. `beat_phase` is the fraction of
the current beat period since the latest estimated beat.

The analyser is incremental: Hann STFT, positive log-magnitude spectral flux,
adaptive causal onset threshold, peak-interpolated 12-bin chroma, causal onset
envelope autocorrelation, octave-ambiguity correction, and a circular onset-phase
estimate. Window and hop are configured in **seconds** and converted at the
actual sample rate. Input must be resampled by the caller if its rate differs
from `sample_rate`; the package does not silently resample.

PCM may be `(frames,)` or `(frames, 2)`; float in [-1, 1], or int16/int32. Empty
blocks return the current causal frame with `updated=False`.

### Action

`Action` carries `target_xy`, visual/refined `eta_s`, absolute
`touch_pts_ns`/`touch_time_s`, `track_id`, `kind` (`note`/`hold`/`arc`),
`confidence`, `gated`, `reason`, `timing_source`, `audio_confident`,
`audio_pts_ns`, `target_state`, `touch_path` for arcs, `lane`,
`hold_active`/`hold_start_s`/`hold_duration_s`, and `line_confidence`. Never
send a touch when `gated` is true. The controller should release a touch whose ID
appears in `cancelled_track_ids`. An active hold means keep the contact down on
the same ID; a `hold_released` event means release it.

Default fusion policy selects the earliest confident visual target within
`max_action_eta_s`. It only proposes a fixed absolute touch time; it does not
schedule threads or device events.

## Calibration JSON

`calibrate()` takes an RGB HxWx3 NumPy image and an optional JSON mapping. If
zones are absent, it estimates the strongest smoothed row-colour boundary as the
horizon and creates full-width sky/floor polygons. This inference is only a
bootstrap; inspect and correct the polygons using real screenshots.

```json
{
  "version": 1,
  "zone_order": ["sky", "floor"],
  "zones": {
    "sky": {
      "polygon": [[0, 0], [1, 0], [1, 0.55], [0, 0.55]],
      "accepts": ["note", "arc"]
    },
    "floor": {
      "polygon": [[0, 0.55], [1, 0.55], [1, 1], [0, 1]],
      "accepts": ["note", "arc"]
    }
  },
  "judgement_line": [[0.06, 0.90], [0.94, 0.90]],
  "palette": [
    {"name": "pink", "rgb": [242, 70, 130], "tolerance": 70,
     "kind": "any", "min_saturation": 0.28, "min_value": 0.15}
  ],
  "detector": {
    "processing_max_width": 384,
    "backend": "auto",
    "min_area_frac": 0.00008,
    "arc_min_elongation": 2.8,
    "max_track_misses": 4,
    "eta_max_s": 8.0,
    "target_horizon_s": 6.0
  }
}
```

Palette entries are RGB prototypes; `kind` may be `note`, `arc`, or `any`.
Detection and tracking thresholds are in the `detector` object. All area and
length thresholds are normalized fractions, so they scale when
`processing_max_width` changes. Calibration round-trips preserve zone order and
the inferred flag.

### Screenshot workflow

Save a representative RGB frame as a NumPy array of shape (height, width, 3). With the locked dependencies installed, run the following from the repository root.

```sh
uv run --no-sync python -m flyarcaea.perception calibrate screenshot.npy --out calibration.json
```

Inspect the inferred lane boundaries, judgement line, colours and sky region against the original frame. Existing per-device overrides can be supplied with `--config overrides.json`.

## Real gameplay preset

`presets/grimheart_past2_1280x720.json` contains a reference calibration for one 1280×720 gameplay capture.

* four lanes at x≈232/504/776/1048 px, edges 95/370/640/910/1185 px at the
  judgement band; judgement y≈.852; vanishing point (.50,.074); sky line y≈.40;
* `floor_mode="lanes"` detects the bright translucent floor overlays per lane,
  rather than relying on the synthetic note-disc palette;
* `dynamic_judgement_line=true` fits the dark floor line each frame. In the real
  arc passage this line rolls by up to ~50 px left-to-right, so a static y would
  miss by ~.07 normalized;
* the arc palette is limited to the saturated cyan and magenta sky ribbons.
  `arc_active_target` makes an in-sky arc expose its ordered path head as an
  immediate touch target, while `arc_target_top_frac`, a minimum bbox height,
  and static-track rejection remove sky-line/background fragments;
* `processing_max_width=320` is used for the real preset because the dynamic
  line + arc path work is more expensive than the synthetic palette path.

Real preset instantiation is covered by the regression suite. The preset is a
calibration for this capture and source resolution, not a universal Arcaea
preset; re-check palette/zone polygons for different backgrounds or UI scaling.

## Generated fixtures and benchmark

Run the local synthetic demo, or time the pipeline on the current machine. These commands generate their inputs and take no recording or device connection.

```sh
uv run --no-sync python -m flyarcaea.perception demo
uv run --no-sync python -m flyarcaea.perception.bench --frames 120
uv run --no-sync python -m flyarcaea.realtime verify-sensors
```

Report frame rate, processing width, backend and input scene alongside timing results. Score real-game recall using independently annotated playable intervals from your own recordings.

## Realtime handoff (scrcpy)

1. Resolve one shared clock for video and audio (scrcpy PTS).
2. Pass the video frame PTS to `vision.process`/`fusion.step`.
3. Pass the PTS of the **first sample** of each audio block. Do not pass a block
   end time unless you subtract the block duration.
4. Feed RGB, never BGR or BGRA; strip alpha first.
5. On `Action.gated`, send nothing. On an active action, schedule at
   `touch_pts_ns`/`touch_time_s`. On `cancelled_track_ids`, release those IDs.
6. Do not reuse a `VisionPerceiver`/`AudioPerceiver` across clock discontinuities
   without `reset()` or a PTS-discontinuity reset.

The package is not thread-safe. A single owner thread per perceiver is simplest;
audio can be analyzed on its own thread and passed to `fusion.fuse(vf, af)` if
the controller serializes access.

## Known limits

* Palette matching assumes emissive, reasonably saturated note/arc colours. Real
  anti-aliasing, UI effects, or overlapping same-colour elements need calibration.
* ETA is a constant-velocity visual projection to the calibrated judgement line;
  it is not chart-aware and can be uncertain during occlusion or direction change.
* Track association is greedy; same-colour crossings can swap IDs.
* Arc ETA is approximate and lower confidence; the primary arc output is the
  ordered `touch_path`.
* Audio tempo can be octave-ambiguous on sparse music. Confidence and gating are
  designed to reject rather than guess; beat timing is only used within
  `max_snap_s` of the visual ETA.
* The synthetic fixture is generated locally and does not prove generalization.
