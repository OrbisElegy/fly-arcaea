"""Catalog and copy plaintext AFFs from Arcaea's installed Android APKs.

python -m flyarcaea.aff_export --serial emulator-5554 --out output/aff-export \
    --all-charts --select arcahv:0 --select brandnewworld:2

--select SONG_ID:RATING_CLASS additionally copies the full matching audio when
present. --apk PATH (repeatable) catalogs a local copy without device access.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import re
import subprocess
import tarfile
import tempfile
from zipfile import ZipFile

PACKAGE = "moe.low.arc"
SONGLIST = "assets/songs/songlist"
CHART_PATH = re.compile(r"assets/songs/([A-Za-z0-9_-]+)/([0-4])(?:\.(?:aff|acf|chart|txt))?", re.I)
DOWNLOAD_DIR = f"/data/user/0/{PACKAGE}/files/dl"
DOWNLOAD_CHART = re.compile(r"([A-Za-z0-9_-]+)_([0-4])")
CLASSES = (("PST", "Past"), ("PRE", "Present"), ("FTR", "Future"),
           ("BYD", "Beyond"), ("ETR", "Eternal"))


def file_sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def publish(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file() and file_sha(path) == hashlib.sha256(data).hexdigest():
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as out:
        temp = Path(out.name)
        try:
            out.write(data)
        except BaseException:
            out.close()
            temp.unlink(missing_ok=True)
            raise
    try:
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def json_bytes(value):
    return (json.dumps(value, indent=2, ensure_ascii=False) + "\n").encode("utf-8")


def pull_installed(adb, serial, workdir):
    def run(*args):
        return subprocess.run([str(adb), "-s", serial, *args], capture_output=True,
                              check=True, timeout=300).stdout.decode("utf-8").strip()

    paths = run("shell", "pm", "path", PACKAGE).splitlines()
    if not paths or any(not re.fullmatch(r"package:/data/app/[a-zA-Z0-9_./+=~-]+\.apk", p) for p in paths):
        raise ValueError(f"could not identify installed {PACKAGE} APKs on {serial}")
    versions = run("shell", "dumpsys", "package", PACKAGE)
    info = dict(kind="adb-install", package=PACKAGE, serial=serial,
                version_name=re.search(r"\bversionName=(\S+)", versions)[1],
                version_code=int(re.search(r"\bversionCode=(\d+)", versions)[1]),
                build_fingerprint=run("shell", "getprop", "ro.build.fingerprint"),
                acquired_utc=datetime.now(timezone.utc).isoformat())
    apks = []
    for idx, line in enumerate(paths):
        remote = line.removeprefix("package:")
        path = workdir / f"pull-{idx}.apk"
        run("pull", remote, str(path))
        host_hash = file_sha(path)
        if run("shell", "sha256sum", remote).split()[0] != host_hash:
            raise ValueError(f"installed and pulled hashes differ for {remote}")
        apks.append((path, dict(origin=remote, sha256=host_hash, bytes=path.stat().st_size)))
    return apks, info


def aff_offset(data):
    try:
        lines = data.decode("utf-8-sig").splitlines()
        boundary = next(i for i, line in enumerate(lines) if line.strip() == "-")
    except (UnicodeDecodeError, StopIteration):
        return None
    for line in lines[:boundary]:
        match = re.fullmatch(r"\s*AudioOffset\s*:\s*([+-]?\d+)\s*", line, re.I)
        if match:
            return int(match[1])
    return None


def pull_downloads(adb, serial, *, filenames=None):
    """Read only chart candidates from the resource directory on a userdebug AVD."""
    prefix = [str(adb), "-s", serial]

    def run(*args):
        return subprocess.run([*prefix, *args], capture_output=True, check=True, timeout=120).stdout

    if not serial.startswith("emulator-") or run("shell", "getprop", "ro.debuggable").strip() != b"1":
        raise ValueError("Downloaded-chart export requires a debuggable Android emulator")
    if filenames is None:
        listing = run("shell", "su", "0", "ls", "-1", DOWNLOAD_DIR).decode("utf-8").splitlines()
        names = sorted(name for name in listing if DOWNLOAD_CHART.fullmatch(name) and not name.startswith("-"))
    else:
        names = sorted(set(filenames))
        if any(not DOWNLOAD_CHART.fullmatch(name) or name.startswith("-") for name in names):
            raise ValueError("invalid downloaded chart filename")
    charts = {}
    for start in range(0, len(names), 100):
        batch = names[start:start + 100]
        blob = run("exec-out", "su", "0", "tar", "-cf", "-", "-C", DOWNLOAD_DIR, *batch)
        hashes = {
            path.rsplit("/", 1)[-1]: digest
            for digest, path in (line.split(maxsplit=1) for line in run(
                "shell", "su", "0", "sha256sum", *(f"{DOWNLOAD_DIR}/{name}" for name in batch)
            ).decode("ascii").splitlines())
        }
        with tarfile.open(fileobj=BytesIO(blob), mode="r:") as archive:
            entries = archive.getmembers()
            if ({entry.name for entry in entries} != set(batch) or len(entries) != len(batch)
                    or any(not entry.isfile() for entry in entries)):
                raise ValueError("unexpected files returned by downloaded-chart read")
            for entry in entries:
                data = archive.extractfile(entry).read()
                if hashlib.sha256(data).hexdigest() != hashes.get(entry.name):
                    raise ValueError(f"downloaded chart changed while reading: {entry.name}")
                charts[entry.name] = data
    return charts


def chart_record(song, sid, ordinal, offset, chart, full_audio=None):
    diff = next((d for d in song.get("difficulties", []) if d["ratingClass"] == ordinal), {})
    rating = diff.get("rating")
    title = diff.get("title_localized", song.get("title_localized", {}))
    code, difficulty = CLASSES[ordinal]
    return dict(song_id=sid, title=title.get("en") or next(iter(title.values()), None),
                artist=song.get("artist"), rating_class=ordinal, difficulty_class=code,
                difficulty_name=difficulty, display_level=None if rating is None else
                str(rating) + ("+" if diff.get("ratingPlus") else ""),
                audio_offset_ms=offset, chart=chart, full_audio=full_audio)


def export(apks, provenance, out, selections=(), all_charts=False, *, downloads=None):
    selections = set(selections)
    out = Path(out)
    with ExitStack() as stack:
        archives = [stack.enter_context(ZipFile(path)) for path, _ in apks]
        members = {}
        for idx, archive in enumerate(archives):
            for entry in archive.infolist():
                name = entry.filename
                if name == SONGLIST or CHART_PATH.fullmatch(name) or name.startswith("assets/songs/") and name.endswith(".ogg"):
                    if name in members:
                        raise ValueError(f"duplicate asset member: {name}")
                    members[name] = idx
        def read(name):
            return archives[members[name]].read(name)

        def asset(name, data):
            return dict(member=name, archive_index=members[name], bytes=len(data),
                        sha256=hashlib.sha256(data).hexdigest())

        raw_list = read(SONGLIST)
        songs = {s["id"]: s for s in json.loads(raw_list)["songs"]}
        records, payloads, skipped = {}, {}, []
        audio_meta = {}
        for name in sorted(members):
            m = CHART_PATH.fullmatch(name)
            if not m:
                continue
            data = read(name)
            offset = aff_offset(data)
            if offset is None:
                skipped.append(dict(member=name, reason="no plaintext AFF header"))
                continue
            folder, ordinal = m[1], int(m[2])
            sid = folder.removeprefix("dl_") if folder not in songs else folder
            song = songs.get(sid, {})
            diff = next((d for d in song.get("difficulties", []) if d["ratingClass"] == ordinal), {})
            folder_path = name.rsplit("/", 1)[0]
            override = f"{folder_path}/{ordinal}.ogg"
            audio_name = override if override in members or diff.get("audioOverride") else f"{folder_path}/base.ogg"
            if audio_name in members and audio_name not in audio_meta:
                raw = read(audio_name)
                audio_meta[audio_name] = asset(audio_name, raw) if raw.startswith(b"OggS") else None
            key = f"{sid}:{ordinal}"
            if key in payloads:
                raise ValueError(f"multiple chart members for {key}")
            payloads[key] = data
            records[key] = chart_record(song, sid, ordinal, offset, asset(name, data),
                                        audio_meta.get(audio_name))
        downloaded_exact = []
        downloaded_revisions = []
        for name, data in sorted((downloads or {}).items()):
            match = DOWNLOAD_CHART.fullmatch(name)
            if match is None:
                raise ValueError(f"invalid downloaded chart name: {name}")
            sid, ordinal = match[1], int(match[2])
            member = f"{DOWNLOAD_DIR}/{name}"
            offset = aff_offset(data)
            if offset is None:
                skipped.append(dict(member=member, reason="no plaintext AFF header"))
                continue
            key = f"{sid}:{ordinal}"
            digest = hashlib.sha256(data).hexdigest()
            if key in records:
                previous = records[key]["chart"]["sha256"]
                if previous == digest:
                    downloaded_exact.append(key)
                    continue
                downloaded_revisions.append(dict(key=key, installed_sha256=previous, downloaded_sha256=digest))
            payloads[key] = data
            chart = dict(member=member, source_kind="adb-download", bytes=len(data), sha256=digest)
            records[key] = chart_record(songs.get(sid, {}), sid, ordinal, offset, chart)
        missing = selections - payloads.keys()
        if missing:
            raise ValueError("no plaintext chart found for " + ", ".join(sorted(missing)))
        source = {**provenance, "archives": [meta for _, meta in apks], "songlist": asset(SONGLIST, raw_list)}
        if downloads is not None:
            source["downloaded_charts"] = dict(directory=DOWNLOAD_DIR, files_examined=len(downloads),
                                              identical_installed=downloaded_exact,
                                              revised_installed=downloaded_revisions)
        for key, rec in records.items():
            if not all_charts and key not in selections:
                continue
            dest = Path(rec["song_id"]) / f"{rec['rating_class']}.aff"
            publish(out / dest, payloads[key])
            rec["chart"]["exported_path"] = dest.as_posix()
            audio = rec["full_audio"]
            if key in selections:
                if audio:
                    audio = dict(audio)
                    audio_dest = dest.with_name(audio["member"].rsplit("/", 1)[1])
                    publish(out / audio_dest, read(audio["member"]))
                    audio["exported_path"] = audio_dest.as_posix()
                    rec["full_audio"] = audio
                publish(out / dest.with_suffix(".json"), json_bytes({"source": source, **rec}))
        catalog = dict(schema_version=1, source=source, songlist_count=len(songs), selected=sorted(selections),
                       charts=list(records.values()), skipped=skipped)
        publish(out/"catalog.json", json_bytes(catalog))
        return catalog


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--serial", help="ADB serial of the installed game")
    source.add_argument("--apk", action="append", type=Path, help="local base or split APK")
    parser.add_argument("--adb", type=Path, default=Path("runtime/sdk/platform-tools/adb.exe"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--select", action="append", default=[], metavar="SONG_ID:RATING_CLASS")
    parser.add_argument("--all-charts", action="store_true", help="copy every plaintext chart in the catalog")
    parser.add_argument("--include-downloads", action="store_true",
                        help="also verify and export downloaded charts from a debuggable AVD")
    args = parser.parse_args(argv)
    if args.include_downloads and not args.serial:
        parser.error("--include-downloads requires --serial")
    args.out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out) as tmp:
        if args.serial:
            apks, provenance = pull_installed(args.adb, args.serial, Path(tmp))
        else:
            apks = [(p, dict(origin=str(p.resolve()), sha256=file_sha(p), bytes=p.stat().st_size)) for p in args.apk]
            provenance = dict(kind="local-apk")
        downloads = pull_downloads(args.adb, args.serial) if args.include_downloads else None
        result = export(apks, provenance, args.out, args.select, args.all_charts, downloads=downloads)
    print(f"{len(result['charts'])} plaintext charts; {len(result['selected'])} selected; {args.out/'catalog.json'}")


if __name__ == "__main__":
    main()
