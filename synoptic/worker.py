"""Lease and process local recordings. No inference dependencies in the scheduler."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid

from .contract import require
from .fusion import fuse, normalize
from .models import CRABBOTS, CRABBOTS_REV, sha256


def identifier(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def setup(db):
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


def process(db, root, state, runtime, timeout, fast=False):
    code, data = runtime
    version = identifier([CRABBOTS_REV, CRABBOTS, fast, sha256(code / "config.yaml"),
                          sha256(Path(__file__).with_name("clock.py")),
                          sha256(Path(__file__).with_name("fusion.py")),
                          sha256(Path(__file__).with_name("crabbots.py"))])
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
        try:
            out.mkdir(parents=True)
            path = out / "request.json"
            path.write_text(json.dumps(request))
            with (out / "worker.log").open("wb") as log:
                subprocess.run([sys.executable, "-m", "synoptic.crabbots", str(code), str(data),
                                *(["--fast"] if fast else []), str(path), str(out)],
                               stdout=log, stderr=subprocess.STDOUT,
                               timeout=timeout, check=True)
            details = normalize(request, out)
            require(sha256(Path(request["path"])) == request["sha256"], "source changed")
        except Exception as exc:
            details = {"error": str(exc)}
        finish(db, key, token, dict(details, run=relative.as_posix()))
        break  # publish before taking another job; allow a fresh scan between jobs


def publish(db, root, state):
    version = state.get("pipeline")
    if not version:
        return
    by_match = {m["match_key"]: m for m in state["matches"]}
    for match in by_match.values():
        match["analyses"] = {}
        match.pop("report", None)
    for key, req in requests(state, version):
        row = db.execute("SELECT * FROM analyses WHERE id=?", (key,)).fetchone()
        record = {"status": "pending"}
        if row:
            record = dict(json.loads(row["details"] or "{}"), status=row["status"],
                          attempts=row["attempts"])
        by_match[req["match"]["match_key"]]["analyses"][req["sha256"]] = record
    for match in by_match.values():
        ready = {k: v for k, v in match["analyses"].items() if v["status"] == "complete"}
        if not ready:
            continue
        name = f"reports/{identifier(ready)}"
        report = root / name
        report.mkdir(parents=True, exist_ok=True)
        if not (report / "index.html").exists():
            views = {k: json.loads((root / v["run"] / "observations.json").read_text())
                     for k, v in ready.items()}
            frames = list(fuse(views))
            count = sum(len(f["robots"]) for f in frames)
            named = sum(r["team"] is not None for f in frames for r in f["robots"])
            data = dict(match_key=match["match_key"], views=ready, frames=frames,
                        positions=count, named=named)
            (report / "paths.json").write_text(json.dumps(data))
            html = replay(data)
            tmp = report / f"{uuid.uuid4().hex}.tmp"
            tmp.write_text(html, encoding="utf8")
            os.replace(tmp, report / "index.html")
        match["report"] = name + "/index.html"


def replay(data):
    return """<!doctype html><meta charset=utf-8><title>Synoptic replay</title>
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
slider.max=Math.max(...frames.keys()); slider.value=0;
slider.oninput=()=>{
  const tick=Number(slider.value); clock.value=(tick/10).toFixed(1)+'s';
  ctx.clearRect(0,0,960,470);
  for(const r of frames.get(tick)||[]){
    const x=960*r.x_m/w,y=470*(1-r.y_m/h);
    ctx.fillStyle=r.alliance;ctx.beginPath();ctx.arc(x,y,20,0,7);ctx.fill();
    ctx.fillStyle='white';ctx.textAlign='center';ctx.fillText(r.team??'?',x,y+4);
  }
};slider.oninput();</script>"""
