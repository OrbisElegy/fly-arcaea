"""Check annotated sky taps against one device-free, source-aligned replay."""

from __future__ import annotations

import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256
import json
from math import dist, isfinite
from pathlib import Path
from statistics import median
import sys


NS_PER_MS = 1_000_000
NS_PER_S = 1_000_000_000


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def nearest_frame(frames, pts_times, pts, tolerance_ns):
    index = bisect_left(pts_times, pts)
    nearby = pts_times[max(0, index - 1):index + 1]
    if not nearby:
        return None
    best = min(nearby, key=lambda value: (abs(value - pts), value))
    return frames[best] if abs(best - pts) <= tolerance_ns else None


def arctap_centers(frame, size):
    return {
        track["track_id"]: [axis * scale for axis, scale in zip(track["xy"], size)]
        for track in frame["notes"]
        if track.get("kind") == "arctap" and track.get("misses") == 0 and track.get("xy") is not None
    }


def assign_centers(points, candidates, limit_px):
    """Maximize matches within one labeled frame, then minimize total error."""

    edges = [
        [(track_id, dist(pixel, center)) for track_id, center in candidates.items()
         if dist(pixel, center) <= limit_px]
        for _, pixel in points
    ]

    @lru_cache(None)
    def assignment(index, used):
        if index == len(points):
            return ()
        alternatives = [assignment(index + 1, used)]
        for track_id, error in edges[index]:
            if track_id not in used:
                alternatives.append(((index, track_id, error),) + assignment(index + 1, used | {track_id}))
        return min(alternatives, key=lambda match: (-len(match), sum(row[2] for row in match), match))

    return {index: (track_id, error) for index, track_id, error in assignment(0, frozenset())}


def position_metrics(annotations, frames, start_ns, end_ns, frame_ms, radius_px):
    size = annotations["frame_size"]
    tolerance_ns = round(frame_ms * NS_PER_MS)
    points_by_pts = defaultdict(list)
    for track in annotations["positive_tracks"]:
        for point in track["points"]:
            if start_ns <= point["pts_ns"] <= end_ns:
                points_by_pts[point["pts_ns"]].append((track["id"], [point["x_px"], point["y_px"]]))

    timestamps = sorted(frames)
    positive_rows = []
    identity_counts = defaultdict(Counter)
    for pts, points in sorted(points_by_pts.items()):
        frame = nearest_frame(frames, timestamps, pts, tolerance_ns)
        candidates = arctap_centers(frame, size) if frame is not None else {}
        assignment = assign_centers(points, candidates, radius_px)
        for index, (annotation_id, xy) in enumerate(points):
            match = assignment.get(index)
            status = "no_replay_frame" if frame is None else "unmatched"
            row = {
                "annotation_id": annotation_id, "annotation_pts_ns": pts, "annotation_xy_px": xy,
                "replay_pts_ns": frame["pts_ns"] if frame is not None else None,
                "replay_frame_delta_ms": (frame["pts_ns"] - pts) / NS_PER_MS if frame is not None else None,
                "candidate_count": len(candidates), "status": status,
                "closest_candidate_distance_px": min((dist(xy, p) for p in candidates.values()), default=None),
            }
            if match is not None:
                track_id, error = match
                row.update(status="matched", replay_track_id=track_id,
                           replay_xy_px=candidates[track_id], center_error_px=error)
                identity_counts[annotation_id][track_id] += 1
            positive_rows.append(row)

    negatives = []
    for box in annotations["negative_boxes"]:
        pts = box["pts_ns"]
        if not start_ns <= pts <= end_ns:
            continue
        frame = nearest_frame(frames, timestamps, pts, tolerance_ns)
        candidates = arctap_centers(frame, size) if frame is not None else {}
        x0, y0, x1, y1 = box["bbox_xyxy_px"]
        inside = [track_id for track_id, (x, y) in candidates.items() if x0 <= x <= x1 and y0 <= y <= y1]
        negatives.append(box | {"replay_pts_ns": frame["pts_ns"] if frame is not None else None,
                                "arctap_tracks_in_box": inside})

    # A tie or an ID shared by multiple independent labels is unresolved.
    dominant = {}
    for annotation_id, counts in identity_counts.items():
        ranked = counts.most_common()
        if len(ranked) == 1 or ranked[0][1] > ranked[1][1]:
            dominant[annotation_id] = ranked[0][0]
    uses = Counter(dominant.values())
    unique_ids = {key: track_id for key, track_id in dominant.items() if uses[track_id] == 1}
    errors = [row["center_error_px"] for row in positive_rows if row["status"] == "matched"]
    return {
        "frame_tolerance_ms": frame_ms, "assignment_radius_px": radius_px,
        "annotated_points": len(positive_rows),
        "points_with_replay_frame": sum(row["replay_pts_ns"] is not None for row in positive_rows),
        "matched_points": len(errors), "matched_within_24_px": sum(error <= 24 for error in errors),
        "matched_center_error_px_median": median(errors) if errors else None,
        "exact_pts_points": sum(row["replay_frame_delta_ms"] == 0 for row in positive_rows),
        "negative_boxes_sampled": sum(box["replay_pts_ns"] is not None for box in negatives),
        "negative_boxes_with_candidate": sum(bool(box["arctap_tracks_in_box"]) for box in negatives),
        "identity_support_counts": identity_counts, "uniquely_associated_track_ids": unique_ids,
        "positive_points": positive_rows, "negative_boxes": negatives,
    }


def lifecycle_metrics(rows, media_epoch_ns):
    actions = {}
    projections = {}
    action_projections = {}
    observations = {}
    gate = defaultdict(list)
    sent = defaultdict(list)
    for row in rows:
        kind = row["kind"]
        if kind == "arctap_projection":
            for item in row["projections"]:
                if item["admitted"] and item["target_pts_ns"] is not None:
                    projections[item["track_id"], item["target_pts_ns"]] = {
                        **item, "source_frame_pts_ns": row["pts_ns"],
                    }
        elif kind == "action" and row.get("target_kind") == "arctap":
            actions[row["action_id"]] = row
            track_key = row.get("track_key")
            if track_key and row["phase"] == "down":
                action_projections[row["action_id"]] = projections.get((track_key[1], row["target_media_ns"]))
        elif kind == "observation":
            observations[row["action_id"]] = row
        elif kind == "gate_event":
            gate[row["action_id"]].append(row)
        elif kind == "shadow_injection" and row.get("target_kind") == "arctap":
            sent[row["action_id"]].append(row)

    by_track = defaultdict(list)
    for action_id, action in actions.items():
        track_key = action.get("track_key")
        if not track_key or track_key[0] != "arctap":
            continue
        observation = observations.get(action_id)
        gates = gate[action_id]
        shadows = sent[action_id]
        event = gates[0] if len(gates) == 1 else None
        shadow = shadows[0] if len(shadows) == 1 else None
        event_pts = None
        send_pts = None
        if event is not None and media_epoch_ns is not None:
            event_pts = media_epoch_ns + round(event["event_sim_ms"] * NS_PER_MS)
        if shadow is not None and event_pts is not None:
            send_pts = event_pts + shadow["sent_host_ns"] - event["event_host_ns"]
        by_track[track_key[1]].append({
            "action_id": action_id, "contact_id": action["contact_id"], "phase": action["phase"],
            "visual_media_ns": action.get("vision_media_ns"), "scheduled_media_ns": action["target_media_ns"],
            "observed": observation is not None, "observed_lead_ms": observation.get("observed_late_ms")
            if observation else None, "gate_event_count": len(gates), "shadow_send_count": len(shadows),
            "gate_media_ns": event_pts, "shadow_send_media_ns": send_pts,
            "shadow_send_seq": shadow["seq"] if shadow is not None else None,
            "shadow_vs_gate_ms": shadow.get("event_error_ms") if shadow is not None else None,
            "x": shadow["x"] if shadow is not None else action["x"],
            "y": shadow["y"] if shadow is not None else action["y"],
            "audio_used": action["audio_used"], "fusion_reason": action.get("fusion_reason"),
            "arctap_projection": action_projections.get(action_id),
        })
    contacts = defaultdict(list)
    for events in by_track.values():
        for line in events:
            contacts[line["contact_id"]].append(line)
    contact_shapes = {}
    for contact_id, events in contacts.items():
        phases = Counter()
        for line in events:
            phases[line["phase"]] += line["shadow_send_count"]
        ordered_sends = sorted((item for item in events if item["shadow_send_seq"] is not None),
                               key=lambda item: item["shadow_send_seq"])
        contact_shapes[contact_id] = {
            "action_counts": Counter(item["phase"] for item in events), "shadow_send_counts": phases,
            "complete_ordered_pair": len(events) == 2 and all(
                item["observed"] and item["gate_event_count"] == 1 for item in ordered_sends
            ) and [item["phase"] for item in ordered_sends] == ["down", "up"],
        }
    return {
        "arctap_contacts_with_actions": len(contacts),
        "complete_single_shadow_contact_count": sum(item["complete_ordered_pair"] for item in contact_shapes.values()),
        "arctap_action_count": sum(len(events) for events in by_track.values()),
        "contacts": contact_shapes, "tracks": by_track,
    }


def signed_bracket_ms(pts, start, end):
    if pts is None:
        return None
    if pts < start:
        return (pts - start) / NS_PER_MS
    return (pts - end) / NS_PER_MS if pts > end else 0.0


def timing_proxies(annotations, position, lifecycle, frames, start_ns, end_ns):
    target_entries = defaultdict(list)
    for pts, frame in sorted(frames.items()):
        for target in frame["targets"]:
            if target.get("kind") == "arctap" and target.get("eta_s") is not None:
                target_entries[target["track_id"]].append((pts, target["eta_s"]))
    out = []
    for bracket in annotations["temporal_evidence"]:
        start, end = bracket["last_visible_pts_ns"], bracket["first_absent_pts_ns"]
        if not start_ns <= start <= end <= end_ns:
            continue
        for label in bracket["positive_ids"]:
            track_id = position["uniquely_associated_track_ids"].get(label)
            track_actions = lifecycle["tracks"].get(track_id, [])
            down = [item for item in track_actions if item["phase"] == "down"]
            pts, eta_s = next(iter(target_entries[track_id]), (None, None))
            result = {"annotation_id": label, "replay_track_id": track_id,
                      "bracket_pts_ns": [start, end], "evidence": bracket["evidence"], "down_actions": down,
                      "first_target_pts_ns": pts, "first_target_eta_ms": eta_s * 1000 if eta_s is not None else None,
                      "first_target_lead_to_last_visible_ms": (start - pts) / NS_PER_MS if pts is not None else None}
            if len(down) == 1:
                for stage in ("visual_media_ns", "scheduled_media_ns", "gate_media_ns", "shadow_send_media_ns"):
                    result[stage.removesuffix("_ns") + "_offset_from_bracket_ms"] = signed_bracket_ms(
                        down[0][stage], start, end,
                    )
            out.append(result)
    return out


def annotated_contacts(geometry, lifecycle):
    annotations = {point["annotation_id"] for point in geometry["positive_points"]}
    report = []
    for label in sorted(annotations):
        track_id = geometry["uniquely_associated_track_ids"].get(label)
        actions = lifecycle["tracks"].get(track_id, [])
        contact_ids = sorted({row["contact_id"] for row in actions})
        report.append({
            "annotation_id": label, "replay_track_id": track_id, "contact_ids_with_actions": contact_ids,
            "complete_shadow_contact_ids": [i for i in contact_ids if lifecycle["contacts"][i]["complete_ordered_pair"]],
        })
    return report


def verify_frame_identity(source, alternate, timestamps):
    if source.resolve() == alternate.resolve() or not timestamps:
        return 0
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from flyarcaea.direct_vision.video import iter_rgb_frames

    def snapshot(path):
        return {
            pts: sha256(image).digest() for image, pts in iter_rgb_frames(
                path, start_s=min(timestamps) / NS_PER_S, end_s=max(timestamps) / NS_PER_S,
            ) if pts in timestamps
        }

    source_image, alternate_image = snapshot(source), snapshot(alternate)
    if set(source_image) != timestamps or source_image != alternate_image:
        raise ValueError("alternate recording differs in RGB or exact PTS at a required source frame")
    return len(timestamps)


def depth_metrics(path, replay_source, frames, lifecycle, start, end, frame_ms, radius):
    dataset = read_json(path)
    image_labels = {"frame_size": dataset["native_frame_size"], "negative_boxes": [], "positive_tracks": []}
    eligible = []
    timestamps = set()
    for obj in dataset["objects"]:
        crossing = obj["crossings"].get("floor_center_crossing")
        if not crossing or not start <= crossing["before_pts_ns"] <= crossing["after_pts_ns"] <= end:
            continue
        eligible.append((obj["object_id"], crossing))
        timestamps.update((crossing["before_pts_ns"], crossing["after_pts_ns"]))
        points = []
        for entry in obj["measurements"]:
            cube = entry.get("cube") or {}
            if cube.get("center_xy_px") and not cube.get("meets_roi_boundary") and start <= entry["pts_ns"] <= end:
                x, y = cube["center_xy_px"]
                points.append({"pts_ns": entry["pts_ns"], "x_px": x, "y_px": y})
                timestamps.add(entry["pts_ns"])
        image_labels["positive_tracks"].append({"id": obj["object_id"], "points": points})

    depth_source = Path(dataset["source"])
    if not depth_source.is_absolute() and not depth_source.exists():
        depth_source = path.parent / depth_source
    verified = verify_frame_identity(replay_source, depth_source, timestamps)
    geometry = position_metrics(image_labels, frames, start, end, frame_ms, radius)
    results = []
    for object_id, crossing in eligible:
        track_id = geometry["uniquely_associated_track_ids"].get(object_id)
        row = {"object_id": object_id, "calibration_object": object_id in dataset["training_object_ids"],
               "replay_track_id": track_id, "geometry_matches": geometry["identity_support_counts"].get(object_id, {}),
               "independent_floor_shadow_crossing": crossing}
        downs = [item for item in lifecycle["tracks"].get(track_id, ()) if item["phase"] == "down"]
        row["down_actions"] = downs
        if len(downs) == 1:
            down = downs[0]
            proxy_pts = crossing["interpolated_pts_ns"]
            for key in ("scheduled_media_ns", "gate_media_ns", "shadow_send_media_ns"):
                if down[key] is not None:
                    row[key.removesuffix("_ns") + "_minus_interpolated_shadow_crossing_ms"] = (
                        down[key] - proxy_pts
                    ) / NS_PER_MS
            expected_point = crossing.get("interpolated_cube_center_xy_px")
            if expected_point is not None:
                x_max, y_max = dataset["native_frame_size"]
                row["down_point_to_interpolated_cube_center_px"] = dist((down["x"] * x_max, down["y"] * y_max),
                                                                       expected_point)
        results.append(row)
    return {"source": str(path), "verified_alternate_rgb_frames": verified, "objects": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="Directory with replay telemetry.jsonl and summary.json")
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--depth-proxies", type=Path, help="Independent geometric floor-shadow crossings")
    parser.add_argument("--frame-tolerance-ms", type=float, default=20)
    parser.add_argument("--match-radius-px", type=float, default=36)
    args = parser.parse_args()

    annotations = read_json(args.annotations)
    summary = read_json(args.run / "summary.json")
    replay = summary.get("replay")
    if not summary.get("dry_run") or summary.get("inject") or not replay or summary.get("exit_code") != 0:
        parser.error("a successful device-free recorded replay is required")
    replay_source = Path(replay["video"])
    if not all(isfinite(value) and value > 0 for value in (args.frame_tolerance_ms, args.match_radius_px)):
        parser.error("comparison tolerances must be positive")
    with (args.run / "telemetry.jsonl").open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    if any(row["kind"] == "injection" for row in rows):
        parser.error("physical injection records cannot be interpreted as shadow sends")

    frames = {row["pts_ns"]: row for row in rows if row["kind"] == "vision"}
    start_ns = round(replay["start_s"] * NS_PER_S)
    end_ns = (round(replay["end_s"] * NS_PER_S) if replay["end_s"] is not None
              else max(frames, default=start_ns))
    timestamps = {point["pts_ns"] for track in annotations["positive_tracks"] for point in track["points"]}
    timestamps.update(box["pts_ns"] for box in annotations["negative_boxes"])
    for bracket in annotations["temporal_evidence"]:
        timestamps.update((bracket["last_visible_pts_ns"], bracket["first_absent_pts_ns"]))
    verified = verify_frame_identity(replay_source, Path(annotations["source"]),
                                     {pts for pts in timestamps if start_ns <= pts <= end_ns})
    geometry = position_metrics(annotations, frames, start_ns, end_ns,
                                args.frame_tolerance_ms, args.match_radius_px)
    lifecycle = lifecycle_metrics(rows, summary["clock"]["media_epoch_ns"])
    proxies = timing_proxies(annotations, geometry, lifecycle, frames, start_ns, end_ns)
    report = {
        "run": str(args.run), "annotations": str(args.annotations), "replay": replay,
        "verified_alternate_annotation_rgb_frames": verified,
        "processed_replay_frames": len(frames), "geometry": geometry, "lifecycle": lifecycle,
        "annotated_contacts": annotated_contacts(geometry, lifecycle),
        "timing_proxies": proxies,
        "timing_proxy_count": len(proxies),
        "timing_proxy_with_shadow_send_count": sum(
            row.get("shadow_send_media_offset_from_bracket_ms") is not None for row in proxies
        ),
        "limits": [
            "Geometry compares measured image centers using nearest source PTS. Labels do not supply touch coordinates.",
            "Unlabeled chart regions cannot establish precision. Sampled negative boxes only test the marked objects.",
            "Disappearance brackets approximate visual event time. They are not game judge windows or calibrated contact times.",
            "Floor shadow proxies measure an independent projected geometric plane. They do not establish scoring tolerance.",
            "Gate time uses media epoch plus event simulation time; shadow media time adds the virtual host send error.",
            "Shadow output does not exercise handoff, live Android input, actual physical dwell, or scoring.",
        ],
    }
    if args.depth_proxies is not None:
        report["floor_shadow_timing_proxies"] = depth_metrics(
            args.depth_proxies, replay_source, frames, lifecycle, start_ns, end_ns,
            args.frame_tolerance_ms, args.match_radius_px,
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Geometry {geometry['matched_points']}/{geometry['annotated_points']}; "
          f"complete shadow contacts {lifecycle['complete_single_shadow_contact_count']}; "
          f"timing proxies reached {report['timing_proxy_with_shadow_send_count']}/{len(proxies)}")


if __name__ == "__main__":
    main()
