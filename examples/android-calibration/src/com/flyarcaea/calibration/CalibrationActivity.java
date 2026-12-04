package com.flyarcaea.calibration;

import android.app.Activity;
import android.content.Intent;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Paint;
import android.net.LocalServerSocket;
import android.net.LocalSocket;
import android.os.Bundle;
import android.os.SystemClock;
import android.util.AtomicFile;
import android.util.Log;
import android.view.MotionEvent;
import android.view.View;
import android.view.WindowManager;
import org.json.JSONArray;
import org.json.JSONException;
import org.json.JSONObject;

import java.io.BufferedWriter;
import java.io.BufferedReader;
import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStreamReader;
import java.io.OutputStreamWriter;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Random;
import java.util.UUID;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.FutureTask;
import java.util.concurrent.ExecutionException;

/** A four-lane calibration surface with application-side input and draw observations. */
public final class CalibrationActivity extends Activity {
    private final ExecutorService io = Executors.newSingleThreadExecutor();
    private BufferedWriter events;
    private StepServer stepServer;

    @Override public void onCreate(Bundle saved) {
        super.onCreate(saved);
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON
                | WindowManager.LayoutParams.FLAG_FULLSCREEN);
        getWindow().getDecorView().setSystemUiVisibility(View.SYSTEM_UI_FLAG_FULLSCREEN
                | View.SYSTEM_UI_FLAG_HIDE_NAVIGATION | View.SYSTEM_UI_FLAG_IMMERSIVE_STICKY
                | View.SYSTEM_UI_FLAG_LAYOUT_FULLSCREEN | View.SYSTEM_UI_FLAG_LAYOUT_HIDE_NAVIGATION
                | View.SYSTEM_UI_FLAG_LAYOUT_STABLE);
        try {
            events = new BufferedWriter(new OutputStreamWriter(
                    openFileOutput("events.jsonl", MODE_PRIVATE), StandardCharsets.UTF_8));
            new AtomicFile(new File(getFilesDir(), "session.json")).delete();
            new AtomicFile(new File(getFilesDir(), "clock.json")).delete();
        } catch (IOException e) {
            throw new IllegalStateException("Cannot open calibration logs", e);
        }
        Field field = new Field(getIntent());
        setContentView(field);
        if (field.stepped) {
            stepServer = new StepServer(field);
            stepServer.start();
        }
    }

    @Override protected void onDestroy() {
        if (stepServer != null) stepServer.stopServing();
        io.execute(() -> {
            try {
                events.close();
            } catch (IOException e) {
                Log.e("FlyCalibration", "Could not close events log", e);
            }
        });
        io.shutdown();
        super.onDestroy();
    }

    /** Serial requests are applied on the same looper that draws and receives native input. */
    private final class StepServer extends Thread {
        private final Field field;
        private final LocalServerSocket listener;
        private LocalSocket client;
        private volatile boolean stopped;

        StepServer(Field field) {
            super("calibration-step");
            this.field = field;
            try {
                listener = new LocalServerSocket("flyarcaea-calibration-step");
            } catch (IOException e) {
                throw new IllegalStateException("Could not open calibration step socket", e);
            }
        }

        synchronized void stopServing() {
            stopped = true;
            interrupt();
            try {
                listener.close();
            } catch (IOException ignored) { }
            try {
                if (client != null) client.close();
            } catch (IOException ignored) { }
        }

        @Override public void run() {
            while (!stopped) {
                try (LocalSocket socket = listener.accept()) {
                    synchronized (this) {
                        if (stopped) return;
                        client = socket;
                    }
                    BufferedReader reader = new BufferedReader(new InputStreamReader(
                            socket.getInputStream(), StandardCharsets.UTF_8));
                    BufferedWriter writer = new BufferedWriter(new OutputStreamWriter(
                            socket.getOutputStream(), StandardCharsets.UTF_8));
                    String line;
                    while (!stopped && (line = reader.readLine()) != null) {
                        final String request = line;
                        FutureTask<JSONObject> result = new FutureTask<>(() -> {
                            if (stopped) return object("ok", false, "error", "closed");
                            try {
                                return field.command(new JSONObject(request));
                            } catch (JSONException e) {
                                return field.state("bad_request");
                            }
                        });
                        runOnUiThread(result);
                        writer.write(result.get().toString());
                        writer.newLine();
                        writer.flush();
                    }
                } catch (IOException | ExecutionException e) {
                    if (!stopped) Log.w("FlyCalibration", "Step connection closed", e);
                } catch (InterruptedException e) {
                    return;
                } finally {
                    synchronized (this) { client = null; }
                }
            }
        }
    }

    private static JSONObject object(Object... pairs) {
        JSONObject value = new JSONObject();
        try {
            for (int i = 0; i < pairs.length; i += 2) {
                value.put((String) pairs[i], pairs[i + 1]);
            }
        } catch (JSONException e) {
            throw new IllegalArgumentException("Invalid calibration value", e);
        }
        return value;
    }

    private void logEvent(JSONObject event) {
        io.execute(() -> {
            try {
                events.write(event.toString());
                events.newLine();
                events.flush();
            } catch (IOException e) {
                Log.e("FlyCalibration", "Could not append event", e);
            }
        });
    }

    private void publishFile(String name, JSONObject data) {
        io.execute(() -> {
            AtomicFile file = new AtomicFile(new File(getFilesDir(), name));
            FileOutputStream stream = null;
            try {
                stream = file.startWrite();
                stream.write(data.toString().getBytes(StandardCharsets.UTF_8));
                file.finishWrite(stream);
            } catch (IOException e) {
                if (stream != null) {
                    file.failWrite(stream);
                }
                Log.e("FlyCalibration", "Could not publish " + name, e);
            }
        });
    }

    private static int readInt(Intent intent, String key, int defaultValue, int min, int max) {
        int value = intent.getIntExtra(key, defaultValue);
        if (value < min || value > max) {
            throw new IllegalArgumentException(key + " must be in [" + min + "," + max + "]");
        }
        return value;
    }

    private static final class Note {
        final int group;
        final int lane;
        final long targetNs;
        boolean hit;

        Note(int group, int lane, long targetNs) {
            this.group = group;
            this.lane = lane;
            this.targetNs = targetNs;
        }
    }

    private final class Field extends View {
        private static final long NS_PER_MS = 1_000_000L;
        private final Paint paint = new Paint();
        private final ArrayList<Note> notes = new ArrayList<>();
        private final String runId = UUID.randomUUID().toString();
        private final String profile;
        private final int seed, groups, leadMs, startMs, intervalMs;
        private final boolean mirror, stepped;
        private long t0, finalTarget;
        private int frameSeq, ackSeq;
        private int drawnStep = -1, drawnAck = -1, hits, extraDowns;
        private boolean started, complete;

        Field(Intent intent) {
            super(CalibrationActivity.this);
            String clockMode = intent.hasExtra("clock_mode") ? intent.getStringExtra("clock_mode") : "wall";
            if (!"step".equals(clockMode) && !"wall".equals(clockMode)) {
                throw new IllegalArgumentException("Unknown clock_mode: " + clockMode);
            }
            stepped = "step".equals(clockMode);
            profile = intent.hasExtra("profile") ? intent.getStringExtra("profile") : "mixed";
            if (!"blank".equals(profile) && !"singles".equals(profile)
                    && !"chords".equals(profile) && !"mixed".equals(profile) && !"dense".equals(profile)) {
                throw new IllegalArgumentException("Unknown profile: " + profile);
            }
            seed = intent.getIntExtra("seed", 1);
            groups = readInt(intent, "groups", 12, 1, 512);
            leadMs = readInt(intent, "lead_ms", 900, 150, 5000);
            startMs = readInt(intent, "start_ms", 2600, leadMs, 120000);
            intervalMs = readInt(intent, "interval_ms", "dense".equals(profile) ? 150 : 570, 120, 10000);
            mirror = intent.getBooleanExtra("mirror", false);
            paint.setAntiAlias(false);
            setFocusable(true);
        }

        private void start(long now) {
            t0 = now;
            started = true;
            long monoBefore = System.nanoTime();
            long bootTime = SystemClock.elapsedRealtimeNanos();
            long monoAfter = System.nanoTime();
            publishFile("clock.json", object("schema_version", 1, "run_id", runId,
                    "mono_before_ns", monoBefore, "elapsed_realtime_ns", bootTime,
                    "mono_after_ns", monoAfter));
            Random random = new Random(seed);
            JSONArray truth = new JSONArray();
            for (int group = 0; group < groups; group++) {
                long target = t0 + (startMs + (long) group * intervalMs) * NS_PER_MS;
                finalTarget = target;
                if (profile.equals("blank")) {
                    continue;
                }
                int lane = random.nextInt(4);
                addNote(truth, group, lane, target);
                if (profile.equals("dense")) {
                    int offset = 1 + random.nextInt(3);
                    for (int n = 0; n < group % 4; n++) {
                        addNote(truth, group, (lane + 1 + (offset - 1 + n) % 3) % 4, target);
                    }
                } else if (profile.equals("chords") || (profile.equals("mixed") && group % 3 == 1)) {
                    int partner = (lane + 1 + random.nextInt(3)) % 4;
                    addNote(truth, group, partner, target);
                }
            }
            publishFile("session.json", object("schema_version", 1, "run_id", runId,
                    "clock_mode", stepped ? "step" : "wall",
                    "t0_ns", t0, "uptime_ms", SystemClock.uptimeMillis(),
                    "elapsed_realtime_ns", SystemClock.elapsedRealtimeNanos(),
                    "width", getWidth(), "height", getHeight(), "profile", profile,
                    "seed", seed, "groups", groups, "lead_ms", leadMs,
                    "start_ms", startMs, "interval_ms", intervalMs, "mirror", mirror,
                    "notes", truth));
        }

        private long logicalNs() {
            return frameSeq * 1_000_000_000L / 60;
        }

        private JSONObject state(String error) {
            return object("ok", error == null, "error", error, "run_id", runId,
                    "ready", started, "step", frameSeq, "logical_ns", logicalNs(),
                    "frame_seq", frameSeq, "ack_seq", ackSeq, "drawn_step", drawnStep,
                    "drawn_ack", drawnAck, "complete", complete);
        }

        private JSONObject command(JSONObject request) throws JSONException {
            String cmd = request.getString("cmd");
            if ("state".equals(cmd)) return state(null);
            if (!"step".equals(cmd)) return state("bad_command");
            if (!runId.equals(request.getString("run_id"))) return state("run_mismatch");
            if (request.getLong("from") != frameSeq) return state("step_mismatch");
            long expected = request.getLong("expect_ack");
            if (ackSeq != expected) return state(ackSeq < expected ? "ack_pending" : "ack_mismatch");
            if (!started) return state("not_ready");
            if (drawnStep != frameSeq || drawnAck != ackSeq) return state("not_drawn");
            if (complete) return state("complete");
            frameSeq++;
            invalidate();
            return state(null);
        }

        private void addNote(JSONArray truth, int group, int lane, long target) {
            int actualLane = mirror ? 3 - lane : lane;
            truth.put(object("id", notes.size(), "group", group, "lane", actualLane, "target_ns", target));
            notes.add(new Note(group, actualLane, target));
        }

        private void rect(Canvas c, float x0, float y0, float x1, float y1, int color) {
            paint.setColor(color);
            c.drawRect(x0 * getWidth(), y0 * getHeight(),
                    x1 * getWidth(), y1 * getHeight(), paint);
        }

        private void marker(Canvas c, int code, float y, int fingerprint, float tagX, float bitsX) {
            rect(c, tagX, y, tagX + .015f, y + .025f, fingerprint);
            for (int i = 0; i < 16; i++) {
                float x = bitsX + i * .016f;
                int color = ((code >>> i) & 1) == 1 ? Color.rgb(230, 230, 230) : Color.rgb(45, 54, 68);
                rect(c, x, y, x + .012f, y + .025f, color);
            }
        }

        @Override protected void onDraw(Canvas c) {
            long drawNs = System.nanoTime();
            long now = stepped ? logicalNs() : drawNs;
            if (!started) {
                start(now);
            }
            if (!stepped) frameSeq++;
            c.drawColor(Color.rgb(17, 20, 28));
            for (int i = 0; i < 5; i++) {
                float x = .10f + .20f * i;
                rect(c, x - .001f, .20f, x + .001f, .87f, Color.rgb(40, 47, 57));
            }
            rect(c, .10f, .779f, .90f, .781f, Color.rgb(73, 80, 90));
            for (Note note : notes) {
                long remaining = note.targetNs - now;
                if (remaining > leadMs * NS_PER_MS || remaining < -80 * NS_PER_MS) {
                    continue;
                }
                float x = .20f * (1 + note.lane);
                float y = .78f - .56f * remaining / (leadMs * (float) NS_PER_MS);
                rect(c, x - .0375f, y - .0175f, x + .0375f, y + .0175f, Color.rgb(244, 244, 232));
            }
            marker(c, frameSeq, .045f, Color.rgb(233, 88, 146), .010f, .040f);
            marker(c, ackSeq, .092f, Color.rgb(62, 188, 225), .010f, .040f);
            marker(c, (int) (now / NS_PER_MS), .045f, Color.rgb(100, 215, 95), .335f, .380f);
            drawnStep = frameSeq;
            drawnAck = ackSeq;
            logEvent(object("kind", "draw", "frame_seq", frameSeq, "draw_ns", drawNs, "ack_seq", ackSeq,
                    "step", stepped ? frameSeq : null, "logical_ns", stepped ? now : null));
            if (now < finalTarget + 250 * NS_PER_MS) {
                if (!stepped) postInvalidateOnAnimation();
            } else if (!complete) {
                complete = true;
                logEvent(object("kind", "complete", "run_id", runId, "draw_ns", drawNs,
                        "frame_seq", frameSeq, "ack_seq", ackSeq, "step", stepped ? frameSeq : null,
                        "logical_ns", stepped ? now : null, "hits", stepped ? hits : null,
                        "misses", stepped ? notes.size() - hits : null, "extra_downs", stepped ? extraDowns : null));
            }
        }

        @Override public boolean onTouchEvent(MotionEvent event) {
            long callback = System.nanoTime();
            int action = event.getActionMasked();
            String phase;
            switch (action) {
                case MotionEvent.ACTION_DOWN: phase = "down"; break;
                case MotionEvent.ACTION_POINTER_DOWN: phase = "pointer_down"; break;
                case MotionEvent.ACTION_MOVE: phase = "move"; break;
                case MotionEvent.ACTION_POINTER_UP: phase = "pointer_up"; break;
                case MotionEvent.ACTION_UP: phase = "up"; break;
                case MotionEvent.ACTION_CANCEL: phase = "cancel"; break;
                default: return super.onTouchEvent(event);
            }
            JSONArray pointers = new JSONArray();
            for (int i = 0; i < event.getPointerCount(); i++) {
                pointers.put(object("id", event.getPointerId(i), "x", event.getX(i), "y", event.getY(i)));
            }
            ackSeq++;
            logEvent(object("kind", "touch", "seq", ackSeq, "phase", phase,
                    "action_index", event.getActionIndex(), "event_ns", event.getEventTimeNanos(),
                    "callback_ns", callback, "uptime_ms", SystemClock.uptimeMillis(),
                    "step", stepped ? frameSeq : null, "logical_ns", stepped ? logicalNs() : null,
                    "pointers", pointers));
            if (stepped && (action == MotionEvent.ACTION_DOWN || action == MotionEvent.ACTION_POINTER_DOWN)) {
                judgeDown(event.getX(event.getActionIndex()));
            }
            if (stepped) invalidate(); else postInvalidateOnAnimation();
            return true;
        }

        private void judgeDown(float x) {
            int lane = Math.round(x / getWidth() * 5) - 1;
            long now = logicalNs();
            int nearest = -1;
            long bestError = Long.MAX_VALUE;
            for (int i = 0; i < notes.size(); i++) {
                Note note = notes.get(i);
                long absError = Math.abs(now - note.targetNs);
                if (!note.hit && note.lane == lane && absError <= 100 * NS_PER_MS && absError < bestError) {
                    nearest = i;
                    bestError = absError;
                }
            }
            Long signedError = null;
            if (nearest >= 0) {
                Note note = notes.get(nearest);
                note.hit = true;
                hits++;
                signedError = now - note.targetNs;
            } else {
                extraDowns++;
            }
            logEvent(object("kind", "judgement", "run_id", runId, "touch_seq", ackSeq,
                    "step", frameSeq, "logical_ns", now, "lane", lane, "matched", nearest >= 0,
                    "note_id", nearest >= 0 ? nearest : JSONObject.NULL,
                    "signed_error_ns", signedError == null ? JSONObject.NULL : signedError));
        }
    }
}
