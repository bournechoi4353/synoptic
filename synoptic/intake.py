"""Discover finalized recordings without inferring identity from match order."""

import hashlib
import json
import re
import subprocess
from collections import defaultdict
from fractions import Fraction

from .contract import number, require


def signature(path):
    stat = path.stat()
    return [stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]


def inspect_video(path, previous):
    stamp = signature(path)
    if previous.get("stamp") == stamp:
        return previous
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "V:0", "-show_entries",
         "stream=width,height,avg_frame_rate:format=duration", "-of", "json", str(path)],
        capture_output=True, check=True, timeout=30,
    )
    data = json.loads(result.stdout)
    stream = data["streams"][0]
    fps = float(Fraction(stream["avg_frame_rate"]))
    duration = number(data["format"]["duration"])
    require(min(stream["width"], stream["height"], fps, duration) > 0, "invalid stream")
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    require(signature(path) == stamp, "recording changed during scan")
    return {"stamp": stamp, "sha256": digest.hexdigest(), "fps": fps,
            "duration_s": duration, "width": stream["width"], "height": stream["height"]}


def discover(folder, matches, cache):
    keys = [m["match_key"] for m in matches]
    patterns = {key: re.compile(r"(?<![a-z0-9])" + re.escape(key) + r"(?![a-z0-9])", re.I)
                for key in keys}
    inputs = []
    claims = defaultdict(set)
    if folder:
        for path in sorted(folder.iterdir()):
            if path.suffix.lower() not in {".mp4", ".mov", ".mkv", ".webm", ".m4v"}:
                continue
            item = {"path": str(path), "matches": [
                key for key, pattern in patterns.items() if pattern.search(path.stem)]}
            inputs.append(item)
            if not item["matches"]:
                item["status"] = "unmatched"
                continue
            try:
                require(not path.is_symlink() and path.is_file(), "not a regular file")
                item.update(inspect_video(path, cache.get(str(path), {})))
                claims[item["sha256"]].update(item["matches"])
            except (OSError, subprocess.SubprocessError, ValueError, ArithmeticError,
                    KeyError, IndexError, TypeError) as exc:
                item.update(status="invalid", error=str(exc))

    jobs = {}
    states = defaultdict(set)
    for item in inputs:
        if "sha256" in item:
            digest = item["sha256"]
            if len(claims[digest]) != 1:
                item["status"] = "ambiguous"
            else:
                item["status"] = "queued"
                jobs.setdefault(digest, (item["matches"][0], item["path"]))
        for key in item["matches"]:
            states[key].add(item["status"])
    for match in matches:
        match["footage"] = next((s for s in ("queued", "ambiguous", "invalid")
                                 if s in states[match["match_key"]]), "unavailable")
    return inputs, jobs
