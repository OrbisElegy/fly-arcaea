# flyarcaea.judgement

Standalone, observation-only detection of the judgement text that Arcaea
actually draws on screen, plus a reward/timing-bias API for the live touch loop.

It does **not** touch ADB, the emulator, the APK, the account, or the network. It
never selects a chart, presses Start, or creates a touch. Inputs are RGB frames
from a recording (`detect_video`) or from the existing realtime frame feed
(`RealtimeJudgementHook.on_frame`). The only source of a grade or EARLY/LATE is
visible pixels.

## Public API

```python
from flyarcaea.judgement import (
    JudgementDetector, JudgementTracker, RewardModel,
    DetectorConfig, TrackerConfig, RewardConfig,
    RealtimeJudgementHook, create_realtime_hook,
    detect_video, decode_image,
)

detector = JudgementDetector(DetectorConfig())
frame = detector.detect(rgb, pts_ns)          # FrameDetection (may abstain)
events = JudgementTracker().update(frame)     # PTS-grouped JudgementEvent

reward = RewardModel(RewardConfig())
reward.note_injected(record)                  # or note_tap(...) in tests
results = reward.observe_events(events, judge_host_ns=recv_ns)
reward.bias_ms()                              # bounded touch-timing bias
```

`detect_video(path, start_s=..., end_s=...)` returns a `VideoDetection` with
de-duplicated events, counts, and per-event `start_pts_ns` / `last_seen_pts_ns`
/ `frame_count`. `decode_image(path)` reads one PNG/JPEG without a device.

The optional realtime hook is auto-discovered by
`flyarcaea.realtime.judgement.load_judgement_hook()`:

```python
hook = create_realtime_hook()                 # or RealtimeJudgementHook()
hook.on_frame(rgb, pts_ns, recv_ns)           # from the bounded frame feed
hook.bias_ms(contact)                         # clamped ±120 ms by realtime
hook.on_action(action)                        # scheduled tap (diagnostics)
hook.on_injected(record)                      # actual emitted down required
hook.summary()                                # frames/events/rewards/bias/errors
```

`on_frame` is the new frame hook already supplied by the realtime pipeline. It is
thread-isolated; any detector failure is recorded and never stops the touch loop.

## What is detected

| Overlay | Where | Evidence |
|---|---|---|
| PURE / FAR / LOST | floor lanes 1–4 | colour group + word shape in two vertical bands |
| PURE / FAR / LOST | arc/sky positions | same word shape on the playfield above the floor |
| EARLY / LATE | centre ROI | blue/red text shape, ambiguous cue abstains |

Reference calibration is in [`calibration.json`](calibration.json) and is the
default in `config.py`:

* four floor lanes: `x = 232, 504, 776, 1048`;
* floor text bands: `y = 458–505` and `498–555` (the game draws the word near the
  judged note, so the reference contains both ~472 and ~518);
* centre timing ROI: `(600, 303, 80, 42)`;
* arc ROI: `(70, 90, 1140, 360)` above the floor;
* calibrated HUD/decoration exclusions, including the top-right score/song block
  and the static right-edge pink decoration that can look like `PURE`.

Colour classes are hue bands with saturation/value floors. The detector does not
recreate the UI or rely on OCR/font rendering. Candidate words must pass a
text-shape score (width, height, component count, column runs, fill, expected
position); anything else abstains. Floor and arc strips also reject noisy masks
with too many components or too little fill.

Temporal rules in `JudgementTracker`:

* repeated overlay frames are one event keyed by media PTS;
* a new event needs two sightings (`confirm_frames=2`), removing one-frame grade
  flickers; an EARLY/LATE cue likewise needs two sightings before it may train;
* a still-confirmed LOST cannot flip to PURE/FAR while its pink glow fades
  (`lost_flip_guard_ms=220`);
* the centre EARLY/LATE cue is attached only to a freshly started PURE/FAR;
  floor words take precedence over arc words; LOST never receives a direction;
* if more than one fresh word shares one global cue, the direction is left null.

## Throughput backend

OpenCV is optional. When `cv2` is importable (the project `[realtime]` extra
pins `opencv-python-headless==5.1.0.95`), connected components use
`connectedComponentsWithStatsWithAlgorithm(..., CCL_SAUF)` with the same mask,
4/8 connectivity, `min_size` filter, bbox/area fields, and row-major first-pixel
discovery order as the pure-Python flood fallback. The SAUF labels are stable
sorted by area descending, which reproduces the fallback's output exactly
(including equal-size ties). Older OpenCV without SAUF uses the top-row
first-pixel tie recovery; no OpenCV at all uses the fallback directly.

`rgb_to_hsv` uses explicit per-channel `np.maximum`/`np.minimum` ufuncs and an
in-place division; its arrays are bit-identical to the previous implementation.
The two overlapping floor bands now share one HSV conversion per lane. No RGB
threshold, ROI, confidence gate, grouping rule, grade decision, or attribution
rule was changed.

## Reward and timing-bias contract

`RewardModel.observe_events()` returns one `RewardResult` per event revision:

* scalar reward: `PURE=+1.0`, `FAR=+0.35`, `LOST=-0.75`, scaled by confidence;
* grade, visible direction, confidence, attribution, contact id, tap age;
* bounded bias: `EARLY -> +delta` (delay the next touch), `LATE -> -delta`
  (advance it), clamped to `±max_bias_ms` (default 60 ms);
* timing bias is updated **only** when all of these hold:
  * floor PURE/FAR with a detected direction;
  * grade confidence ≥ 0.70 and direction confidence ≥ 0.65;
  * a recent **actually injected** down (`phase="injected-down"`) matches the
    event's lane and attribution window (default 900 ms);
  * the contact kind is timing-capable. `target_kind` from realtime
    `_action_provenance` takes precedence over legacy `kind`; `note` and unknown
    kinds are timing-capable, `hold` may match the scalar grade but never moves
    the bias, and `arc`/`sustain-in-sky`/`sky-lane` inputs are never consumed by
    floor events even when their mapped x is a floor lane;
  * the event is not an ambiguous chord and the event has not already trained.
* FAR/LOST penalties never invent a timing error;
* unassigned floor hits/misses are logged (`unassigned_misses`), not timed;
* arc ticks and sustained arc counts are never attributed to a floor tap and
  never train tap timing; they are logged separately as timing-neutral ticks;
* scheduled-only taps do not qualify; blank/ambiguous timing abstains.

The bias is global because the realtime `Contact` exposes no lane at
`bias_ms(contact)` time. It is intentionally conservative; if attribution
confidence is low, no update is made.

## Offline usage

Run the generated-fixture tests from the repository root after installing the realtime dependencies.

```sh
uv run --no-sync python -m flyarcaea.judgement selftest
uv run --no-sync python -m unittest -v flyarcaea.judgement.tests.test_judgement flyarcaea.judgement.tests.test_backends
```

To inspect your own recording, select an interval containing gameplay. For a recording with gameplay between 37 and 80 seconds, use

```sh
uv run --no-sync python -m flyarcaea.judgement detect --video recording.mkv --start 37 --end 80 --json judgement-events.json
```

Compare the emitted events with the visible words in that interval. A long-lived word may cover several note judgements and overlapping words can merge. Use the end-of-song screen for the aggregate game score. Some optional regression tests compare against privately supplied recordings or reference images and skip in their absence.
