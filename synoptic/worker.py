"""Lease and process local recordings. No inference dependencies in the scheduler."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import uuid

from . import cascade, gap_fill
from .contract import number, require
from .fusion import fuse, normalize
from .models import COMBINED, CRABBOTS, CRABBOTS_REV, PARALLAX, PARALLAX_REV, main_pins, sha256


def identifier(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def setup(db):
    db.execute("""CREATE TABLE IF NOT EXISTS published(
        match_key TEXT PRIMARY KEY, roster TEXT NOT NULL, views TEXT NOT NULL,
        paths_hash TEXT NOT NULL, replay_hash TEXT NOT NULL)""")
    db.execute("""CREATE TABLE IF NOT EXISTS analyses(
        id TEXT PRIMARY KEY, status TEXT NOT NULL, attempts INTEGER NOT NULL,
        token TEXT, expires REAL, details TEXT)""")


def requests(state, version):
    matches = {m["match_key"]: m for m in state["matches"]}
    for item in state["inputs"]:
        if item["status"] != "queued":
            continue
        match = matches[item["matches"][0]]
        key = identifier([match["match_key"], match["alliances"], item["sha256"], version])
        yield key, dict(path=item["path"], sha256=item["sha256"], fps=item["fps"], match=match)


def claim(db, key, now, timeout):
    token = uuid.uuid4().hex
    with db:
        db.execute("BEGIN IMMEDIATE")
        row = db.execute("SELECT status,attempts,expires FROM analyses WHERE id=?", (key,)).fetchone()
        if row:
            status, attempts, expires = row
            if status in ("complete", "failed") or expires > now:
                return None
            if attempts >= 3:
                db.execute("UPDATE analyses SET status='failed',token=NULL,details=? WHERE id=?",
                           (json.dumps({"error": "lease expired"}), key))
                return None
        else:
            attempts = 0
        db.execute("INSERT OR REPLACE INTO analyses VALUES (?,?,?,?,?,NULL)",
                   (key, "running", attempts + 1, token, now + timeout + 300))
    return token


def finish(db, key, token, details):
    with db:
        db.execute("""UPDATE analyses SET details=?,token=NULL,expires=?,
            status=CASE WHEN ? THEN 'complete' WHEN attempts>=3 THEN 'failed' ELSE 'retry' END
            WHERE id=? AND token=?""",
                   (json.dumps(details), time.time() + 30, "error" not in details, key, token))


def inspect_camera(request, out, parallax, log, deadline):
    """Compare the main camera with Parallax's. Whatever happens here, the run goes on."""
    try:
        subprocess.run([sys.executable, "-m", "synoptic.camera_check", str(request), str(out),
                        *(["--parallax", str(parallax)] if parallax else [])],
                       env=dict(os.environ, HF_HUB_OFFLINE="1"), stdout=log, stderr=subprocess.STDOUT,
                       timeout=max(1, min(600, (deadline - time.monotonic()) / 2)))
    except (OSError, subprocess.SubprocessError):
        pass  # the check writes a verdict before it starts Parallax
    try:
        result = json.loads((out / "camera_check.json").read_text())
        return {k: result[k] for k in ("verdict", "reason", "gap", "robots", "tag_search", "picture", "movement")}
    except (OSError, ValueError, KeyError) as exc:
        return dict(verdict="look at it", reason=f"the camera check did not run ({exc})")


def process(db, root, state, runtime, timeout, fast=False, cascade_root=None, v2_planning=False,
            corner_fill=False, gap_only=False, min_gap_s=.5, event_calibration=False,
            recovery=False, recovery_cache=None, s4_crossings=False, combined=False,
            check_camera=False, fill_gaps=False):
    profile = COMBINED if combined else None
    require(not combined or (fast and v2_planning and gap_only and min_gap_s == 2
                             and event_calibration), "wrong combined settings")
    require(not v2_planning or cascade_root, "--v2-planning requires --cascade")
    require(not corner_fill or cascade_root, "--corner-fill requires --cascade")
    require(not gap_only or cascade_root, "--gap-only requires --cascade")
    require(not (gap_only and corner_fill), "choose one corner mode")
    require(not recovery or gap_only, "--recovery requires --gap-only")
    require(not recovery_cache or recovery, "--recovery-cache requires --recovery")
    require(not s4_crossings or recovery, "--s4-crossings requires --recovery")
    min_gap_s = number(min_gap_s)
    require(min_gap_s >= .5, "minimum gap must be at least 0.5 s")
    require(gap_only or (min_gap_s == .5 and not event_calibration),
            "gap settings require --gap-only")
    code, data = runtime
    version = identifier([CRABBOTS_REV, main_pins(profile), fast, sha256(code / "config.yaml"),
                          sha256(Path(__file__).with_name("clock.py")),
                          sha256(Path(__file__).with_name("fusion.py")),
                          sha256(Path(__file__).with_name("crabbots.py"))])
    if cascade_root:
        version = identifier([version, cascade.profile(v2_planning), sha256(Path(cascade.__file__))])
    if corner_fill or gap_only:
        version = identifier([version, PARALLAX_REV, PARALLAX,
                              sha256(Path(__file__).with_name("parallax.py")),
                              sha256(Path(__file__).with_name("corners.py")),
                              sha256(Path(__file__).with_name("adapters.py"))])
    if gap_only:
        version = identifier([version, "gap_only", min_gap_s, event_calibration,
                              sha256(Path(__file__).with_name("gap_detector.py")),
                              sha256(Path(__file__).with_name("event_calibration.py"))])
    if recovery:
        cached = ([(path.relative_to(recovery_cache).as_posix(), sha256(path))
                   for path in sorted(recovery_cache.glob("*/*.json"))
                   if path.name in ("result.json", "match.json")] if recovery_cache else None)
        version = identifier([version, "recovery", cached,
                              sha256(Path(__file__).with_name("recovery.py")),
                              sha256(Path(__file__).with_name("recheck.py"))])
    if s4_crossings:
        version = identifier([version, "s4_crossings", sha256(Path(__file__).with_name("crossings.py"))])
    if check_camera:
        version = identifier([version, "camera_check", PARALLAX_REV if cascade_root else None,
                              sha256(Path(__file__).with_name("camera_check.py"))])
    if fill_gaps:
        version = identifier([version, "fill_gaps", sha256(Path(gap_fill.__file__)),
                              sha256(Path(__file__).with_name("corners.py"))])
    with db:
        db.execute("UPDATE workspace SET snapshot=json_set(snapshot,'$.pipeline',?) WHERE id=1",
                   (version,))
    state["pipeline"] = version
    for key, request in requests(state, version):
        token = claim(db, key, time.time(), timeout)
        if not token:
            continue
        relative = Path("runs") / key / token
        out = root / relative
        check = None
        try:
            out.mkdir(parents=True)
            if profile:
                request["profile"] = profile
            if cascade_root:
                request["cascade"] = cascade.profile(v2_planning)
            if fill_gaps:
                request["fill_gaps"] = True
            if corner_fill:
                request["corner_fill"] = True
            if gap_only:
                request["gap_only"] = True
                request["min_gap_s"] = min_gap_s
                request["event_calibration"] = event_calibration
            if recovery:
                request.update(recovery=True, recovery_cached=bool(recovery_cache))
                if s4_crossings:
                    request["s4_crossings"] = True
                if recovery_cache:
                    source = recovery_cache / request["match"]["match_key"]
                    require(source.resolve().parent == recovery_cache.resolve(), "invalid cache path")
                    (out / "parallax").mkdir()
                    for name in ("result.json", "match.json"):
                        shutil.copyfile(source / name, out / "parallax" / name)
            path = out / "request.json"
            path.write_text(json.dumps(request))
            with (out / "worker.log").open("wb") as log:
                deadline = time.monotonic() + timeout
                try:
                    subprocess.run([sys.executable, "-m", "synoptic.crabbots", str(code), str(data),
                                    *(["--cascade", str(cascade_root)] if cascade_root else []),
                                    *(["--v2-planning"] if v2_planning else []),
                                    *(["--export-clock"] if corner_fill or (recovery and not recovery_cache) else []),
                                    *(["--check-camera"] if check_camera else []),
                                    *(["--fast"] if fast else []), str(path), str(out)],
                                   stdout=log, stderr=subprocess.STDOUT,
                                   timeout=timeout, check=True)
                finally:
                    if (out / "camera.json").exists():
                        check = inspect_camera(path, out, cascade_root, log, deadline)
                        print(f"{request['match']['match_key']}: camera {check['verdict']}. "
                              f"{check['reason']}", flush=True)
                def stage(*command):
                    subprocess.run([sys.executable, "-m", *command],
                                   env=dict(os.environ, HF_HUB_OFFLINE="1"), stdout=log,
                                   stderr=subprocess.STDOUT, check=True,
                                   timeout=max(0, deadline - time.monotonic()))

                if corner_fill or (recovery and not recovery_cache):
                    stage("synoptic.parallax", str(cascade_root), str(path), str(out / "parallax"),
                          "--clock", str(out / "clock_samples.json"),
                          "--easyocr", str(data / ".cache" / "easyocr"))
                if gap_only:
                    command = ["synoptic.gap_detector", str(cascade_root), str(path), str(out)]
                    if event_calibration:
                        command.extend(["--calibration-cache", str(root / "event_calibrations")])
                    stage(*command)
                if recovery:
                    stage("synoptic.recheck", str(path), str(out), str(code), str(data),
                          str(cascade_root))
            details = normalize(request, out)
            require(sha256(Path(request["path"])) == request["sha256"], "source changed")
        except Exception as exc:
            details = {"error": str(exc)}
        if check:
            details["camera_check"] = check
        finish(db, key, token, dict(details, run=relative.as_posix()))
        break  # publish before taking another job; allow a fresh scan between jobs


ARTIFACT_ERRORS = (OSError, ValueError, TypeError, KeyError, IndexError, OverflowError,
                   AttributeError, RecursionError, StopIteration)


def observations(root, match, record):
    points = json.loads((root / record["run"] / "observations.json").read_bytes())
    require(isinstance(points, list) and points and len(points) == record["observations"],
            "incomplete observations")
    return check_points(points, match, record, ("observed",))


def estimates(root, match, record):
    if "gap_fill" not in record:
        return []
    points = json.loads((root / record["run"] / "filled.json").read_bytes())
    require(isinstance(points, list) and len(points) == record["gap_fill"]["positions"],
            "incomplete estimates")
    return check_points(points, match, record, gap_fill.ESTIMATES)


def check_points(points, match, record, sources):
    for p in points:
        require(p["source"] in sources and type(p["frame"]) is int and p["frame"] >= 0
                and isinstance(p["track"], str) and p["track"] and p["alliance"] in match["alliances"]
                and (p["team"] is None or type(p["team"]) is int
                     and p["team"] in match["alliances"][p["alliance"]]),
                "invalid observation")
        for field in ("t", "x_m", "y_m", "identity_confidence"):
            if field != "identity_confidence" or p[field] is not None:
                p[field] = number(p[field])
        require(0 <= p["t"] < record["clock"]["auto_s"] + record["clock"]["teleop_s"],
                "invalid observation time")
    return points


def report_files(root, ready):
    directory = root / "reports" / identifier([2, ready])
    return directory / "paths.json", directory / "index.html"


def publish_match(db, root, match):
    key = match["match_key"]
    roster = identifier(match["alliances"])
    row = db.execute("SELECT * FROM published WHERE match_key=? AND roster=?",
                     (key, roster)).fetchone()
    published = json.loads(row["views"]) if row else {}
    current = match["analyses"]
    offline = match.get("footage") == "unavailable" and not current
    if offline:
        current.update({k: {"status": "unavailable"} for k in published})
    previous = {k: v for k, v in published.items() if k in current}
    ready = dict(previous)
    ready.update({k: v for k, v in current.items() if v["status"] == "complete"})
    if not ready:
        with db:
            db.execute("DELETE FROM published WHERE match_key=?", (key,))
        return

    paths, replay_path = report_files(root, ready)
    valid = False
    if row and ready == published:
        try:
            valid = (sha256(paths) == row["paths_hash"] and
                     sha256(replay_path) == row["replay_hash"])
        except OSError:
            pass
    if not valid:
        views, filled = {}, {}
        for digest, record in list(ready.items()):
            try:
                points, filled[digest] = observations(root, match, record), estimates(root, match, record)
                views[digest] = points
            except ARTIFACT_ERRORS:
                current[digest] = dict(current[digest], status="corrupt",
                                       error="Missing or invalid observations")
                del ready[digest]
                if digest in previous and previous[digest] != record:
                    try:
                        points = observations(root, match, previous[digest])
                        filled[digest] = estimates(root, match, previous[digest])
                        views[digest] = points
                        ready[digest] = previous[digest]
                    except ARTIFACT_ERRORS:
                        pass
        if not ready:
            match["report_error"] = "No readable observations"
            return
        paths, replay_path = report_files(root, ready)
        paths.parent.mkdir(parents=True, exist_ok=True)
        frames = list(fuse(views))
        count = sum(len(f["robots"]) for f in frames)
        named = sum(r["team"] is not None for f in frames for r in f["robots"])
        data = dict(match_key=key, views=ready, frames=frames, positions=count, named=named)
        if any("gap_fill" in record for record in ready.values()):
            data["filled"] = gap_fill.replay(frames, {k: filled[k] for k in views})
        hashes = []
        for path, content in ((paths, json.dumps(data, allow_nan=False)), (replay_path, replay(data))):
            tmp = path.with_suffix(f".{uuid.uuid4().hex}.tmp")
            try:
                payload = content.encode()
                tmp.write_bytes(payload)
                tmp.replace(path)
                hashes.append(hashlib.sha256(payload).hexdigest())
            finally:
                tmp.unlink(missing_ok=True)
        with db:
            db.execute("INSERT OR REPLACE INTO published VALUES (?,?,?,?,?)",
                       (key, roster, json.dumps(ready), *hashes))
    match["report"] = replay_path.relative_to(root).as_posix()
    match["published_views"] = ready
    match["cached"] = any(current[k]["status"] != "complete" for k in ready)


def publish(db, root, state):
    version = state.get("pipeline")
    if not version:
        return
    by_match = {m["match_key"]: m for m in state["matches"]}
    for match in by_match.values():
        match["analyses"] = {}
        for field in ("report", "cached", "published_views", "report_error"):
            match.pop(field, None)
    for key, req in requests(state, version):
        row = db.execute("SELECT * FROM analyses WHERE id=?", (key,)).fetchone()
        record = {"status": "pending"}
        if row:
            try:
                details = json.loads(row["details"] or "{}")
                require(isinstance(details, dict), "invalid analysis metadata")
                if row["status"] == "complete":
                    require(number(details["fps"]) > 0 and len(details["field_m"]) == 2
                            and all(number(n) > 0 for n in details["field_m"])
                            and all(0 < number(details["clock"][k]) <= 3600
                                    for k in ("auto_s", "teleop_s")), "invalid replay metadata")
                record = dict(details, status=row["status"], attempts=row["attempts"])
            except ARTIFACT_ERRORS:
                record = {"status": "corrupt", "error": "Invalid analysis metadata"}
        by_match[req["match"]["match_key"]]["analyses"][req["sha256"]] = record
    for match in by_match.values():
        try:
            publish_match(db, root, match)
        except ARTIFACT_ERRORS:
            match["report_error"] = "Evidence unavailable"


RINGS = """
  for(const r of filled.get(tick)||[]){
    const x=960*r.x_m/w,y=470*(1-r.y_m/h);
    ctx.strokeStyle=ctx.fillStyle=r.alliance;ctx.lineWidth=3;
    ctx.beginPath();ctx.arc(x,y,20,0,7);ctx.stroke();
    ctx.textAlign='center';ctx.fillText(r.team??'?',x,y+4);
  }"""


def replay(data):
    html = """<!doctype html><meta charset=utf-8><title>Synoptic replay</title>
<h1 id="title"></h1><p id="stats"></p>
<canvas id="field" width="960" height="470" style="width:100%;background:#eee"></canvas>
<input id="slider" type="range" min="0" style="width:90%"><output id="clock"></output>
<p>Play time excludes the transition. ? = unknown. Blank intervals have no observations.
<a href="paths.json">Frame evidence</a></p><script>
const data=""" + json.dumps(data).replace("<", "\\u003c") + """;
const frames=new Map(data.frames.map(f=>[f.tick,f.robots]));
const [w,h]=Object.values(data.views)[0].field_m, ctx=field.getContext('2d');
document.querySelector('#title').textContent=data.match_key;
stats.textContent=`${data.named} of ${data.positions} fused positions named`;
slider.max=Math.max(...frames.keys()); slider.value=Number(location.hash.slice(1))||0;
slider.oninput=()=>{
  const tick=Number(slider.value); clock.value=(tick/10).toFixed(1)+'s';
  ctx.clearRect(0,0,960,470);
  for(const r of frames.get(tick)||[]){
    const x=960*r.x_m/w,y=470*(1-r.y_m/h);
    ctx.fillStyle=r.alliance;ctx.beginPath();ctx.arc(x,y,20,0,7);ctx.fill();
    ctx.fillStyle='white';ctx.textAlign='center';ctx.fillText(r.team??'?',x,y+4);
  }
};slider.oninput();</script>"""
    if "filled" in data:
        html = (html.replace("Blank intervals have no observations.",
                             "Rings are estimates between sightings, not observations. "
                             "Blank means the position is unknown.", 1)
                .replace("const [w,h]=", "const filled=new Map(data.filled.map(f=>[f.tick,f.robots]));\nconst [w,h]=", 1)
                .replace("ctx.clearRect(0,0,960,470);", "ctx.clearRect(0,0,960,470);" + RINGS, 1))
    return html
