"""Conservative center-line crossings and bounded silent evidence clips."""

from pathlib import Path
import shutil
import subprocess
import tempfile

from .models import sha256


def crossings(points, start, stop, middle):
    """Count passages between sides of a 1.5 m dead band, never across a gap."""
    side = previous = None
    events = []
    for t in range(start, stop):
        point = points.get(t)
        if point is None:
            side = previous = None
            continue
        x, y = point["x_m"], point["y_m"]
        if previous and ((x-previous[0])**2 + (y-previous[1])**2 > .9**2 or
                         previous[2] != point.get("alliance")):
            side = None
        previous = (x, y, point.get("alliance"))
        if abs(x-middle) < .75:
            continue
        current = x > middle
        if side is not None and current != side:
            events.append(dict(tick=t, start_tick=boundary, start_sources=points[boundary]["evidence"],
                               direction="increasing_x" if current else "decreasing_x",
                               sources=point["evidence"]))
        side = current
        boundary = t
    return events


def cached(target):
    try:
        checksum = target.with_suffix(".sha256").read_text(encoding="ascii")
        return target.stat().st_size > 0 and sha256(target) == checksum
    except (OSError, UnicodeError):
        return False


def clips(root, state, report, *, allow_encode=True):
    """One example per team and phase; failed encodes never block publication."""
    binary = shutil.which("ffmpeg") if allow_encode else None
    available = {v["sha256"]: v["path"] for v in state["inputs"] if v["status"] == "queued"}
    matches = {m["match_key"]: m for m in state["matches"]}
    for brief in report["briefings"]:
        match = matches[brief["match_key"]]
        if not brief["measured"]:
            continue
        for phases in brief["measured"].values():
            if phases is None:
                continue
            for phase in phases.values():
                if not phase["crossings"]:
                    continue
                first = phase["crossings"][0]
                starts = {s["view"]: s["frame"] for s in first["start_sources"]}
                for source in first["sources"]:
                    view, frame = source["view"], source["frame"]
                    start = starts.get(view)
                    if start is None or start >= frame:
                        continue
                    target = root / "clips" / f"{view}-{start}-{frame}.mp4"
                    try:
                        if not cached(target):
                            if not binary or view not in available:
                                continue
                            fps = match.get("published_views", match["analyses"])[view]["fps"]
                            encode(binary, Path(available[view]), view, start/fps, frame/fps, target)
                            if not cached(target):
                                continue
                        first["clip"] = target.relative_to(root).as_posix()
                        break
                    except (OSError, subprocess.SubprocessError, KeyError, ValueError, TypeError,
                            ArithmeticError):
                        continue


def encode(binary, video, digest, start, end, target):
    target.parent.mkdir(exist_ok=True)
    seek = max(0, start-2)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        path = Path(tmp) / "video.mp4"
        subprocess.run([binary, "-nostdin", "-loglevel", "error", "-xerror",
                        "-ss", str(seek), "-i", str(video.resolve()),
                        "-t", str(end+2-seek), "-map", "0:v:0", "-an", "-sn", "-map_metadata", "-1",
                        "-vf", "scale=min(960\\,iw):-2", "-c:v", "libx264", "-threads", "2",
                        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)],
                       check=True, timeout=30, stderr=subprocess.PIPE)
        duration = subprocess.check_output(
            ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
             "stream=duration", "-of", "csv=p=0", str(path)], timeout=10, stderr=subprocess.PIPE)
        if float(duration) > end-seek and sha256(video) == digest:
            checksum = Path(tmp) / "clip.sha256"
            checksum.write_text(sha256(path), encoding="ascii")
            path.replace(target)
            checksum.replace(target.with_suffix(".sha256"))
