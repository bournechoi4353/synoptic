"""One persistent autonomous event workspace per directory."""

import argparse
import json
import math
import re
import sqlite3
import sys
import time
import zlib
from datetime import datetime, timezone
from html import escape
from pathlib import Path

from .contract import require
from .intake import discover
from . import actions, evidence, recommendations, strategy, worker


COLORS = ("red", "blue")


def schedule(path):
    raw = json.loads(path.read_text(encoding="utf-8"))
    rows = raw if isinstance(raw, list) else raw.get("matches", [raw])
    require(isinstance(rows, list) and rows, "empty schedule")
    event = rows[0]["event_key"] if isinstance(raw, list) else raw["event_key"]
    require(re.fullmatch(r"[a-zA-Z0-9-]+", event), "invalid event key")
    matches = []
    seen = set()
    for row in rows:
        key = row.get("match_key", row.get("key"))
        require(row.get("event_key", event) == event and key.startswith(event + "_")
                and re.fullmatch(r"[\w-]+", key) and key.lower() not in seen,
                "invalid or duplicate match key")
        seen.add(key.lower())
        teams, scores = {}, {}
        for color in COLORS:
            side = row["alliances"][color]
            if isinstance(side, dict):
                roster = side["team_keys"]
                require(isinstance(roster, list) and all(re.fullmatch(r"frc[1-9]\d*", t)
                                                        for t in roster), "invalid TBA roster")
                side_teams = [int(t[3:]) for t in roster]
                score = side.get("score")
            else:
                side_teams = side
                score = row.get("scores", {}).get(color)
            require(isinstance(side_teams, list) and len(side_teams) == 3 and
                    all(t is None or type(t) is int and t > 0 for t in side_teams),
                    "invalid alliance")
            require(score is None or type(score) is int and score >= -1, "invalid score")
            teams[color] = side_teams
            scores[color] = None if score == -1 else score
        roster = [t for side in teams.values() for t in side if t is not None]
        require(len(set(roster)) == len(roster), "duplicate team")
        videos = row.get("videos", [])
        if videos == [] and row.get("video", {}).get("youtube_key"):
            videos = [{"type": "youtube", "key": row["video"]["youtube_key"]}]
        require(isinstance(videos, list) and all(
            isinstance(v.get(field), str) and v[field] for v in videos for field in ("type", "key")
        ), "invalid video reference")
        start = row.get("time")
        require(start is None or type(start) is int, "invalid match time")
        matches.append(dict(match_key=key, time=start, alliances=teams, scores=scores,
                            videos=[dict(type=v["type"], key=v["key"]) for v in videos]))
    if isinstance(raw, list) or all(m["time"] is not None for m in matches):
        matches.sort(key=lambda m: (m["time"] is None, m["time"]))
    return event, matches


def refresh(db, source, folder, old):
    warning = None
    try:
        event, matches = schedule(source)
        require(not old or old["event_key"] == event, "different event; use a new workspace")
        refreshed = datetime.now(timezone.utc).isoformat()
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        if not old:
            raise
        warning = f"Using cached schedule: {exc}"
        source = old["source"]
        event, matches, refreshed = old["event_key"], old["matches"], old["refreshed"]

    cache = {item["path"]: item for item in old.get("inputs", []) if "sha256" in item}
    try:
        inputs, jobs = discover(folder, matches, cache)
    except OSError as exc:
        warning = f"{warning or ''} Recording directory unavailable: {exc}".strip()
        inputs, jobs = discover(None, matches, {})
    teams = {}
    for match in matches:
        for side in match["alliances"].values():
            for team in side:
                if team is not None:
                    teams.setdefault(str(team), []).append(match["match_key"])
    state = dict(event_key=event, source=str(source), folder=str(folder) if folder else None,
                 pipeline=old.get("pipeline"),
                 matches=matches, teams=teams, inputs=inputs, refreshed=refreshed,
                 scanned=datetime.now(timezone.utc).isoformat(), warning=warning)
    with db:
        db.execute("UPDATE jobs SET status='unavailable'")
        db.executemany("""
            INSERT INTO jobs VALUES (?, ?, ?, 'queued')
            ON CONFLICT(sha256) DO UPDATE SET match_key=excluded.match_key,
                path=excluded.path, status='queued'
        """, [(digest, key, path) for digest, (key, path) in jobs.items()])
        db.execute("INSERT OR REPLACE INTO workspace VALUES (1, ?)", (json.dumps(state),))
    return state


def dashboard(state):
    def show(value):
        return "—" if value is None else escape(str(value))

    def row(match):
        cells = [show(match["match_key"])]
        for color in COLORS:
            cells.append(" / ".join(map(show, match["alliances"][color])))
            cells.append(show(match["scores"][color]))
        cells.extend([", ".join(show(v["type"] + ":" + v["key"]) for v in match["videos"]),
                      match["footage"]])
        analysis = ", ".join(v["status"] for v in match.get("analyses", {}).values())
        for view in match.get("analyses", {}).values():
            if check := view.get("camera_check"):
                analysis += f' · camera: {escape(check["verdict"])}. {escape(check["reason"])}'
                if check.get("picture"):
                    analysis += f' <a href="{escape(view["run"])}/{check["picture"]}">Picture</a>'
        if match.get("cached"):
            analysis += " · cached results"
        if match.get("report_error"):
            analysis += " · " + escape(match["report_error"])
        if match.get("report"):
            analysis += f' <a href="{escape(match["report"])}">Replay</a>'
        analysis += f' <a href="strategy.html#{escape(match["match_key"])}">Briefing</a>'
        analysis += f' <a href="recommendations.html#{escape(match["match_key"])}">Roles</a>'
        cells.append(analysis or "—")
        return "<tr>" + "".join(f"<td>{cell}</td>" for cell in cells) + "</tr>"

    rows = {m["match_key"]: row(m) for m in state["matches"]}
    header = ("<table><thead><tr><th>Match<th>Red<th>Score<th>Blue<th>Score"
              "<th>References<th>Intake<th>Analysis</tr></thead><tbody>")
    end = "</tbody></table>"
    teams = "".join(f"<details><summary>Team {team}</summary>{header}"
                    + "".join(rows[key] for key in state["teams"][team]) + end + "</details>"
                    for team in sorted(state["teams"], key=int))
    return f"""<!doctype html><meta charset=utf-8><title>Synoptic</title>
<style>body{{font:16px system-ui;margin:3%}}td,th{{padding:.5em;text-align:left}}
tr:nth-child(odd){{background:#edf4fc}}summary{{cursor:pointer;padding:.4em}}</style>
<h1>Synoptic · {show(state['event_key'])}</h1>
Schedule: {state['refreshed']} · Scan: {state['scanned']}
<p>{show(state['warning'] or '')}</p>
<p>— = unknown. Intake and analysis are separate. <a href="strategy.html">Partner pool</a> ·
<a href="recommendations.html">Partner options</a> · <a href="actions.json">Action evidence</a></p>
{header}{''.join(rows.values())}{end}<h2>Team schedules</h2>{teams}"""


def run(args):
    root = args.directory
    root.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(root / "event.sqlite")
    db.row_factory = sqlite3.Row
    db.executescript("""
        CREATE TABLE IF NOT EXISTS workspace(id INTEGER PRIMARY KEY, snapshot TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS jobs(sha256 TEXT PRIMARY KEY, match_key TEXT NOT NULL,
                                        path TEXT NOT NULL, status TEXT NOT NULL);
    """)
    worker.setup(db)
    row = db.execute("SELECT snapshot FROM workspace WHERE id=1").fetchone()
    state = json.loads(row[0]) if row else {}
    require(state or args.schedule, "first run requires --schedule")
    source = args.schedule.resolve() if args.schedule else Path(state["source"])
    folder = args.recordings.resolve() if args.recordings else (
        Path(state["folder"]) if state.get("folder") else None)
    scanning = bool(args.scan or args.watch or args.schedule or args.recordings or args.worker)
    while True:
        if scanning:
            try:
                state = refresh(db, source, folder, state)
            except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
                if not args.watch:
                    raise
                print(exc, file=sys.stderr)
                time.sleep(args.watch)
                continue
        if args.worker:
            worker.process(db, root, state, args.worker, args.timeout, args.fast,
                           getattr(args, "cascade", None), getattr(args, "v2_planning", False),
                           getattr(args, "corner_fill", False), getattr(args, "gap_only", False),
                           getattr(args, "min_gap_s", .5), getattr(args, "event_calibration", False),
                           getattr(args, "recovery", False), getattr(args, "recovery_cache", None),
                           getattr(args, "s4_crossings", False), getattr(args, "combined_20261229", False),
                           getattr(args, "check_camera", False), getattr(args, "fill_gaps", False))
        worker.publish(db, root, state)
        state["jobs"] = [dict(r) for r in db.execute("SELECT * FROM jobs ORDER BY sha256")]
        insights = strategy.build(root, state)
        evidence.clips(root, state, insights, allow_encode=scanning)
        if getattr(args, "parallax_run", None):
            from .launches import ingest
            for directory in args.parallax_run:
                try:
                    ingest(root, state, directory)
                except (*worker.ARTIFACT_ERRORS, EOFError, zlib.error) as exc:
                    print(f"Skipped Parallax evidence {directory}: {exc}", file=sys.stderr)
        games = actions.build(root, state)
        options = recommendations.build(state, games, insights)
        for name, content in [("actions.json", json.dumps(games, indent=2, allow_nan=False)),
                              ("recommendations.json", json.dumps(options, indent=2, allow_nan=False)),
                              ("recommendations.html", recommendations.page(options)),
                              ("strategy.json", json.dumps(insights, indent=2, allow_nan=False)),
                              ("strategy.html", strategy.page(insights)),
                              ("event.json", json.dumps(state, indent=2)),
                              ("index.html", dashboard(state))]:
            tmp = root / (name + ".tmp")
            tmp.write_text(content, encoding="utf-8")
            tmp.replace(root / name)
        if state["warning"]:
            print(state["warning"], file=sys.stderr)
        if not args.watch:
            db.close()
            return int(scanning and bool(state["warning"]))
        time.sleep(args.watch)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--schedule", type=Path)
    parser.add_argument("--recordings", type=Path)
    parser.add_argument("--scan", action="store_true")
    parser.add_argument("--watch", type=int, metavar="SECONDS")
    parser.add_argument("--worker", type=Path, nargs=2, metavar=("CRABBOTS", "DATA"))
    parser.add_argument("--cascade", type=Path, metavar="PARALLAX",
                        help="use S1 with v6 fallback and S4 appearance in the GPU worker")
    parser.add_argument("--v2-planning", action="store_true",
                        help="use Crabbots v2 for planning and S4 for identity with --cascade")
    corners = parser.add_mutually_exclusive_group()
    corners.add_argument("--corner-fill", action="store_true",
                         help="fill gaps with synchronized Parallax corner observations")
    corners.add_argument("--gap-only", action="store_true",
                         help="run Parallax corner detectors only during gaps in Synoptic tracks")
    parser.add_argument("--min-gap-s", type=float,
                        help="minimum time between bounding main observations with --gap-only (default 0.5)")
    parser.add_argument("--event-calibration", action="store_true",
                        help="validate and reuse corner geometry within this event workspace")
    parser.add_argument("--recovery", action="store_true",
                        help="use Parallax long-gap tracks and recheck bumpers at teammate crossings")
    parser.add_argument("--recovery-cache", type=Path,
                        help="reuse previous Parallax exports under DIRECTORY/MATCH_KEY/")
    parser.add_argument("--s4-crossings", action="store_true",
                        help="match S4 appearance over teammate crossing sequences with --recovery")
    parser.add_argument("--parallax-run", type=Path, action="append",
                        help="completed Parallax run with floor_fuel.json.gz; repeat per match")
    parser.add_argument("--check-camera", action="store_true",
                        help="refit the main camera to the AprilTags and compare it with Parallax's")
    parser.add_argument("--fill-gaps", action="store_true",
                        help="also publish estimates between sightings, marked as such")
    parser.add_argument("--timeout", type=int, default=1800)
    parser.add_argument("--fast", action="store_true", help="experimental 10 fps, no detector TTA")
    parser.add_argument("--combined-20261229", action="store_true",
                        help="pinned fast combined benchmark: v2 planning, S4, 2 s corners and event calibration")
    args = parser.parse_args()
    if args.combined_20261229:
        if not args.cascade or args.corner_fill or args.min_gap_s not in (None, 2):
            parser.error("--combined-20261229 requires --cascade and fixes the corner gap at 2 seconds")
        args.fast = args.v2_planning = args.gap_only = args.event_calibration = True
        args.min_gap_s = 2.
    elif args.min_gap_s is None:
        args.min_gap_s = .5
    if args.cascade and not args.worker:
        parser.error("--cascade requires --worker CRABBOTS DATA")
    if args.check_camera and not args.worker:
        parser.error("--check-camera requires --worker CRABBOTS DATA")
    if args.fill_gaps and not args.worker:
        parser.error("--fill-gaps requires --worker CRABBOTS DATA")
    if args.v2_planning and not args.cascade:
        parser.error("--v2-planning requires --cascade")
    if args.corner_fill and not args.cascade:
        parser.error("--corner-fill requires --cascade PARALLAX")
    if args.gap_only and not args.cascade:
        parser.error("--gap-only requires --cascade PARALLAX")
    if args.recovery and not args.gap_only:
        parser.error("--recovery requires --gap-only")
    if args.recovery_cache and not args.recovery:
        parser.error("--recovery-cache requires --recovery")
    if args.s4_crossings and not args.recovery:
        parser.error("--s4-crossings requires --recovery")
    if not math.isfinite(args.min_gap_s) or args.min_gap_s < .5:
        parser.error("--min-gap-s must be at least 0.5 seconds")
    if not args.gap_only and (args.min_gap_s != .5 or args.event_calibration):
        parser.error("--min-gap-s and --event-calibration require --gap-only")
    if args.timeout <= 0:
        parser.error("timeout must be positive")
    if args.watch is not None and args.watch < 1:
        parser.error("watch interval must be positive")
    try:
        return run(args)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, sqlite3.Error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    sys.exit(main())
