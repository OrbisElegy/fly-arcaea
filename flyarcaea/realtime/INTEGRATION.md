# Realtime integration contract (flyarcaea.realtime)

This directory is the **user-facing live loop**. It does not modify the offline
AFF `plan` / `play-android` commands, `flyarcaea.live`,
`flyarcaea.perception`, `flyarcaea.neural_runtime`, or `flyarcaea.judgement`.

## CLI

Every device command uses an explicit serial and passes `-s SERIAL` to ADB. The
CLI defaults to `emulator-5554`. `capture` and `run` without `--inject` are observe-only; `--inject` is
the only switch that may send touch.

```powershell
# Observe only. Opens scrcpy with control=False; never sends Android input.
uv run --no-sync python -m flyarcaea.realtime capture `
    --serial emulator-5554 `
    --server data/scrcpy-server-v3.3.4 `
    --out output/realtime/capture-001 `
    --duration 30 `
    --save-pcm --save-screens

# Full loop but still observe-only.
uv run --no-sync python -m flyarcaea.realtime run --serial emulator-5554 --duration 120

# Live control. Requires the read-only offline guest guard and gameplay arming.
uv run --no-sync python -m flyarcaea.realtime run --serial emulator-5554 --inject `
    --arm-mode both --duration 120

# Fully synthetic, no ADB / emulator / APK.
uv run --no-sync python -m flyarcaea.realtime run --dry-run --duration 8
uv run --no-sync python -m flyarcaea.realtime verify-sensors
uv run --no-sync python -m flyarcaea.realtime self-test

# Whole-FlyWire controls.
# Change --mode to shuffled or silenced for the corresponding control.
uv run --no-sync python -m flyarcaea.realtime run --dry-run --mode real
```

Key options: `--calibration`, `--fps`, `--vision-width` (default 480),
`--vision-thread/--no-vision-thread`, `--audio-ablation`, `--save-pcm`,
`--save-screens`, `--screens-every`, `--schedule-lead-ms`, `--tap-hold-ms`,
`--gate-ahead-ms`, `--observe-lead-ms`, `--max-contacts`, `--serial`,
`--server`, `--adb`, `--arm-mode`, `--arm-evidence-frames`, `--arm-lost-ms`,
`--handoff-file`, `--handoff-ttl-ms`, `--network-guard-timeout`, `--network-recheck-s`,
`--audio-gain-db`, `--scene-anchors/--no-scene-anchors`.

`run --dry-run --inject` is rejected. Capture is never allowed to call touch.
For physical `--inject`, `--arm-mode` must be `both`; evidence-only/handoff-only
and `--no-scene-anchors` are rejected by the CLI. The scene-anchor toggle is
available for observe/dry-run only.

### Audio gain and quiet passages

`--audio-gain-db` defaults to **0** and applies only to the normalized
interleaved PCM copy handed to `AudioPerceiver`. Saved WAV PCM, raw RMS values,
and raw peak telemetry are unchanged. Inspect clipping and onset counts on your own recordings when increasing this setting.

Retained, timestamped AudioPerceiver onsets (`onsets_pts_ns`, not just the
latest block's `.03` flux) are eligible for fusion by age (≤700 ms) and visual
agreement. Direct onsets must satisfy both the 95 ms onset window and the
general 55 ms `max_adjust` agreement. Fusion only refines an existing vision target;
there is no audio-only press and no blanket onset snapping.

A short causal pulse projection is also available: ≥4 recent onsets with
consecutive intervals in 65–180 ms, a median-period fit, bounded per-interval
residual (≤~12 ms) and phase residual, extended at most 2 periods. It is only
considered when the vision strike is still ahead of the current PCM and is
within ~20 ms of the projected pulse; provenance is `source="pulse"`. Otherwise
the existing confident beat grid or near validated onset path is used. Holds and
arcs remain vision-only (`kind != "note"` abstention), and stale/silent audio
still blocks refinement.

## Real-title assumptions

The operator confirmed 1280x720 H.264 + 48 kHz stereo PCM from the official
scrcpy v3.3.4 server, with the game already upright landscape. Do **not** force
`@90`; the CLI passes `capture_orientation=None` by default. The transport
decodes frames and supplies the **actual encoded frame size**; vision
coordinates and touch coordinates are normalized to that frame.

## Offline guest guard (live `--inject` only)

Before the scrcpy session starts, `network_guard.assert_guest_offline()` runs
read-only commands with `adb -s SERIAL shell`:

```text
settings get global airplane_mode_on
settings get global wifi_on
settings get global mobile_data
ip route
ip -6 route
dumpsys connectivity
```

It requires airplane mode on, Wi-Fi/cellular data off, no IPv4/IPv6 default
route, and **an explicit `Active default network: none` line**. Missing or
malformed connectivity text fails closed; there is no bypass. Startup and
pre-arm checks are synchronous. While armed, a single-outstanding background
worker refreshes the cached verdict (ADB check measured ~240 ms) every
`--network-recheck-s`; the injection loop only polls the cache and fails closed
on failure or expiry before every flush. It never pings, resolves DNS, or makes
an external request.

## Gameplay-only arming (physical `--inject`)

The standalone `realtime run --inject` command leaves song selection and
Start to the operator. The separate training command confirms the selected row,
sends the menu action, and grants a single handoff on a fresh playfield.
The menu actions and neural touches have distinct logs.

1. One consumed handoff from the operator or the current training episode.
   The standalone command accepts Enter or a freshly updated handoff file.
2. fresh, sustained moving-playfield evidence. Static arc point counts do not
   count; recent track position change and sane visual ETA are required.

Once armed, coherent pink-stripe playfield plus fresh central-playfield RGB
temporal motion (causal PTS/receive age; HUD/edge/lower-stripe excluded) can
retain control when active holds have stationary/faded centers and the moving
tail/camera supplies the motion. Motion is retention-only: it never contributes
to the sustained track-evidence count required to arm. A static verified
palette without track evidence still disarms; explicit scene-anchor loss,
pause/results cues, stale results, and video gaps fail immediately. Arm/disarm
events include same-frame scene_ok/pink_fraction and motion stats/decline
reason, without logging account or screenshot content. A duplicate handoff
while already armed is consumed and ignored without changing armed state.
Loss, detected pause/results, unrecovered scene-anchor loss, authorization
expiry (`--handoff-ttl-ms`, default 8 s), stalled observation, or any disarm
clears the handoff and requires a **new** explicit handoff plus fresh evidence
to rearm. A handoff pressed on a non-playfield/scene-vetoed frame is discarded,
not held for later. While physical control is disarmed, no neural observations
are scheduled and the graph is not advanced; arming/rearming resets the runtime
(not just ContactGate) and fast-forwards it quiescently to the current media sim
time so no old cue can reproduce into a new contact.
Pre-arm injector events are not scheduled; the queue and active set are cleared
on false→true and on disarm.

Live injection requires a pink judgement stripe with support across the
playfield in the band x 0.05–0.95, y 0.79–0.94. The latest decoded frame is
checked before touch flush. Stripe loss fences touch, observation, and RGB
judgement until a fresh confirmation. A visible, recently advancing song bar
can keep the existing handoff for up to 180 ms during stripe loss. If play
is confirmed in time, active contacts are released and stale queued work is
cleared before sensing resumes. A missing bar, explicit pause/results, or stale
video vetoes immediately when detected. `--no-scene-anchors` is available in
observe and dry-run modes. Delayed vision results older than 250 ms cannot
renew authorization. Gate event records include the host start/end timestamps,
the simulation interval requested, and the exact number of steps integrated.

## Required sibling APIs

### flyarcaea.live.transport (present)

```python
session = ScrcpySession.start(
    serial, server_path, *,
    adb="adb", control=True, capture_orientation=None,
    require_audio=True, pixel_format="rgb24", ...
)
```

The loop uses `session.grabber.latest_video()` and taps the grabber's
`publish_audio` producer so **every** PCM block is queued in sequence order.
Frames carry `pts_ns` (original device media PTS) and `received_ns` (host
monotonic receipt); `touch`/`release_all` are immediate. `control=False` leaves
`session.touch is None`.

### flyarcaea.perception (present)

```python
vision = VisionPerceiver(calibration, config)   # config can lower processing width
frame = vision.process(frame_rgb, pts_ns)       # VisionFrame
audio = AudioPerceiver(config)
block = audio.process_block(pcm, pts_ns=first_sample_pts_ns)
```

`VisionFrame` exposes `pts_ns`, `time_s`, `notes`, `arcs`, `targets`,
`vanished`. Tracks/targets expose `track_id`, `kind`, `target_xy`, `eta_s`,
`confidence`, `points`/`touch_path`, `velocity`, `approaching`, `hits`.
Coordinates are normalized to the full encoded frame. `AudioFrame` exposes
`new_onsets_s`, `onsets_s`, `bpm`, `beat_phase`, `next_beat_s`,
`next_beat_pts_ns`, `beat_confidence`, `confident`, `rms_dbfs`, `clock_reset`,
`pts_ns`. Audio PTS supplied to `process_block` is the first sample PTS.

### flyarcaea.neural_runtime (present)

```python
rt = open_runtime(data_dir, mode)           # real | shuffled | silenced
latencies = rt.calibrate(channels=8)        # always 8 for ContactGate
gate = ContactGate(rt, latencies, tolerance_ms, late_policy="immediate")
gate.observe(Observation(t_ms, contact_id, phase, x, y, channel))
events = gate.advance_to(sim_elapsed_ms)    # -> Contact(t_ms, ...)
```

Only `Contact` objects returned by the gate are injected. The runtime clock is
the shared media simulation timeline; the loop never resets it except at startup
or a fresh gameplay arm (observations are reset, the clock continues).

### flyarcaea.judgement

The realtime layer loads `flyarcaea.judgement.create_realtime_hook()` for image
judgements and rewards. The adapter accepts these entry points:

```python
create_realtime_hook() -> hook
RealtimeJudgementHook(...)
create_hook() -> hook
```

Optional hook methods (all failures are isolated and logged):

```python
bias_ms(contact) -> float          # per-contact timing bias, clamped to ±120 ms
on_action(action)                  # scheduled down/move/up (not reward truth)
on_gated(event)                    # readout-gated phase
on_injected(record)                # actual emitted touch PTS/coords/provenance only
on_frame(rgb, pts_ns, recv_ns)     # optional; queued off the injection loop
summary() -> dict                 # PURE/FAR/LOST, early/late, reward, etc.
```

`on_frame` is fed only while physical control is armed, a handoff was
consumed, fresh sustained in-play evidence is present, and the scene anchor is
valid. RGB is delivered on a bounded thread (2-frame queue); pregame/account/
selection frames are never fed or auto-saved by `run`. `on_injected` receives
only actual injected contacts (never shadow/would-inject records), including
`sent_host_ns`, coordinates, `track_key`, `target_media_ns`, `audio_used`,
`fusion_source`, `bias_ms`, and deadline error. Rewards must not be derived from
predicted timing.

`record` includes `contact_id`, `phase`, `target_host_ns`, `sent_host_ns`,
`event_error_ms`, `scheduled_error_ms`, `shadow`, and coordinates. Actions carry
`track_key`, `kind`, `audio_used`, `audio_delta_ms`, `vision_media_ns`, and
`bias_ms`. The local `JudgementTelemetry.summary()` always reports independent
contact/timing counts even without the sibling module. Safety releases are
recorded as separate `safety_release` events, not `on_injected`.

### Carrying floor tap timing between episodes

`run --timing-state-out FILE` starts the ordinary floor tap policy at zero and
writes its checkpoint after a successful run. Pass that file to the next
episode with `--timing-state-in FILE`. Use distinct output files to retain the
episode history. `--freeze-timing` holds the initial bias fixed for a comparison
run, including when the initial bias is zero. The top-level `timing_state` in
`summary.json` records the policy, initial/final bias in milliseconds, number
of updates in this episode, and whether updates were frozen.

A valid seed has `schema_version: 1`, `policy: "floor_tap_timing"`, and a finite
numeric `bias_ms` within the reward model's configured limit (default ±60 ms).
The scheduler adds the signed bias to the ordinary floor tap's target time.
An attributed EARLY delays the next tap. LATE advances it. Updates require a
recent actual DOWN on the same lane and a qualifying directional floor judgement.
The current profile uses PURE and FAR steps of 0.5 and 1.0 ms, weighted by
confidence. Holds, arcs and sky taps retain their own scheduling. Each episode
starts with empty contacts, attribution history, and update counts. Shadow runs
can check seed loading and scheduling without collecting physical reward.

## Time contract

1. Device media PTS is authoritative for perception/prediction. Audio and video
   are **not** independently zeroed.
2. One `MediaClock` maps both streams to host `time.monotonic_ns` using
   `min(recv_ns - pts_ns)` low-delay anchors over a rolling window.
3. Host time is only used for injection deadlines: `mapped_target - lead`.
4. Audio fusion freshness uses host monotonic age since the last actual audio
   result, never a host-minus-device subtraction. `AudioFrame.clock_reset`
   clears the old audio epoch, onsets, and beat grid.
5. A media PTS rewind over 500 ms terminates the run after safe release rather
   than freezing a pre-reset brain clock.
6. Telemetry records original PTS, host receipt, clock offsets/jitter/rewinds,
   vision process time, scheduled/frozen/gated/injected phases, deadline error,
   audio energy, PCM drops (from the AudioTap sequence), screenshots/PCM, and
   transport stats.

## Implemented orchestration

* persistent track and contact lifecycle; taps scheduled from ETA well before
  the judgement line; moving arcs with continuous moves; simultaneous contacts
  and a channel pool;
* stable note-family identity across `Target.kind` `note` -> `hold`, with a
  fixed floor contact point. Holds use one DOWN and one UP on visual end/vanish
  (or safety deadline); a positive approaching hold ETA retimes a pending,
  unfrozen DOWN using the same fusion/bias path as taps. No retime occurs after
  freeze or on detail-only updates without an active Target. A late promotion
  cancels a not-yet-injected tap UP, suppresses duplicate contact allocation,
  and a same-ID vanish releases the channel after the UP; `hold_after_release`
  is terminal and logs one drop per track. While an emitted hold is active, a
  known floor lane it owns rejects admission of a distinct ordinary tap DOWN
  from the overlapping hold body; unknown lanes, other lanes, hold starts, and
  sky arcs are unaffected. The candidate track is carried, and after the
  genuine hold UP the next fresh target may schedule under normal ETA/late
  conditions. An earlier not-yet-injected same-lane tap DOWN/UP is canceled
  with channel bookkeeping (shadow and actual). Genuine floor taps keep their
  short `tap_hold_ms`; tap UP timing is derived from
  `effective_down + tap_hold_ms`, including late-clamp and bias corrections,
  with a causal-order guard against frozen UPs;
* causal audio/vision fusion with an observational vision-only ablation; only
  agreeing onsets/predicted beats can move timing, no blanket snapping;
* vision runs in a worker thread / reduced width so full vision does not block
  gate observation or touch deadlines;
* gate-confirmed injection only, stale down/move dropped, move/up only after a
  sent down, failed up triggers emergency release, missed neural up triggers a
  separately logged safety release deadline;
* offline guest guard with asynchronous periodic refresh, both-handoff-and-
  evidence gameplay arming, scene-anchor veto, and safe release in `finally`;
* synthetic session/verify-sensors/self-test, including arc-route moves and a
  120 BPM audible beat case that proves audio changes the scheduled time by
  +14.4 ms. Summary counts merge controller/gate/injector phases so
  `actions_down`, `actions_move`, `actions_up`, `gated`, `would_inject`, and
  injection/deadline counts are visible together.

For physical injections `readout_ready_host_ns` is the host monotonic time
when the contact gate returned its batch. `send_start_host_ns` precedes the
touch call and `sent_host_ns` follows it. `readout_to_send_ms` includes any
intentional dispatch wait. The summary's `down_readout_to_send_ms` gives the
count and P50/P95 for actual DOWNs. The legacy `gate_to_injection_ms_mean`
uses the mapped event target as its origin. Android callback timestamps
require a receiving application instrumented on the guest.

## Measurement limits

Audio tempo confidence may require a few seconds of usable music. Early notes can remain vision-only. Overlapping HUD judgements may merge and brief words may be missed. Use the game result screen for the aggregate score. Physical callback latency needs an instrumented receiver. [Judgement detector](../judgement/README.md) · [Android calibration](../../examples/android-calibration/README.md)
