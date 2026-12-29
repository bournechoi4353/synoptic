"""Offline 2026 movement evidence. No individual credit from alliance scores."""

from collections import defaultdict
from html import escape
from itertools import combinations
import json
from math import hypot

from .evidence import crossings
from .worker import ARTIFACT_ERRORS


def movement(points, start, stop, middle=None):
    """Only count adjacent measured bins. Never bridge a blind interval."""
    ticks = sorted(t for t in points if start <= t < stop)
    distance = 0.
    edges = 0
    for a, b in zip(ticks, ticks[1:]):
        if b != a + 1:
            continue
        x, y = points[a], points[b]
        d = hypot(x["x_m"] - y["x_m"], x["y_m"] - y["y_m"])
        if d <= .9:
            edges += 1
            distance += d
    actions = crossings(points, start, stop, middle) if middle is not None and edges else None
    return dict(samples=len(ticks), expected=stop-start, adjacent_pairs=edges, crossings=actions,
                measured_m=round(distance, 2) if edges else None,
                first_tick=ticks[0] if ticks else None)


def measure(data):
    view = next(iter(data["views"].values()))
    clock = view["clock"]
    middle = view["field_m"][0] / 2
    auto = round(10 * clock["auto_s"])
    end = auto + round(10 * clock["teleop_s"])
    tracks = defaultdict(dict)
    for frame in data["frames"]:
        for robot in frame["robots"]:
            if robot["team"] is not None:
                tracks[robot["team"]][frame["tick"]] = robot
    return {team: dict(auto=movement(points, 0, auto, middle),
                       teleop=movement(points, auto, end-300, middle),
                       endgame=movement(points, end-300, end, middle),
                       route={t: p for t, p in points.items() if 0 <= t < auto})
            for team, points in tracks.items()}


def overlap(left, right):
    """First sustained proximity on two same-color historical routes."""
    common = left.keys() & right.keys()
    streak = 0
    previous = None
    for tick in sorted(common):
        a, b = left[tick], right[tick]
        if previous != tick-1:
            streak = 0
        previous = tick
        near = hypot(a["x_m"] - b["x_m"], a["y_m"] - b["y_m"]) <= 1.2
        streak = streak + 1 if near else 0
        if streak == 5:
            return tick-4
    return None


def build(root, state):
    history = defaultdict(list)
    briefings = []
    for match in state["matches"]:
        key = match["match_key"]
        cards, crossings = [], []
        for color, roster in match["alliances"].items():
            routes = {}
            for team in roster:
                prior = history[team]
                latest = prior[-1] if prior else None
                same_side = next((p for p in reversed(prior)
                                  if p["alliance"] == color and p["route"]), None)
                cards.append(dict(team=team, alliance=color, measured_matches=len(prior),
                                  latest=latest["match"] if latest else None,
                                  phases=latest["phases"] if latest else None,
                                  replay=latest["replay"] if latest else None))
                if same_side:
                    routes[team] = same_side
            for a, b in combinations(routes, 2):
                left, right = routes[a], routes[b]
                t = overlap(left["route"], right["route"])
                if t is not None:
                    crossings.append(dict(teams=[a, b], tick=t, alliance=color,
                                          evidence=[p["replay"] for p in (left, right)]))
        briefing = dict(match_key=key, teams=cards, potential_overlaps=crossings,
                        official_scores=match["scores"], measured={})
        if match.get("cached"):
            briefing["cached"] = True
        if match.get("report_error"):
            briefing["error"] = match["report_error"]
        briefings.append(briefing)
        if not match.get("report") or not key.startswith("2026"):
            continue
        paths = (root / match["report"]).with_name("paths.json")
        try:
            metrics = measure(json.loads(paths.read_bytes()))
        except ARTIFACT_ERRORS:
            briefing["error"] = match["report_error"] = "Unreadable replay evidence"
            continue
        for card in cards:
            team = card["team"]
            if team not in metrics:
                if team is not None:
                    briefing["measured"][str(team)] = None
                continue
            phases = metrics[team]
            route = phases.pop("route")
            briefing["measured"][str(team)] = phases
            history[team].append(dict(match=key, phases=phases, alliance=card["alliance"],
                                      route=route, replay=match["report"]))
    return dict(version=1, event=state["event_key"], briefings=briefings,
                method="Named observed 10 Hz bins; sum adjacent steps <=0.9 m only. "
                       "Measured distance is partial and includes tracking noise. "
                       "Endgame is the final 30 s. Identity threshold 0.8, not a probability.",
                candidates=[dict(team=int(t), appearances=len(matches),
                                 measured_matches=len(history[int(t)]))
                            for t, matches in sorted(state["teams"].items(), key=lambda x: int(x[0]))],
                ranking=None, ranking_reason="No held-out validation for individual scoring or roles.")


def page(report):
    html = ['<!doctype html><meta charset=utf-8><title>Match briefings</title>',
            '<style>body{font:16px system-ui;margin:3%}td,th{padding:.4em;text-align:left}'
            'tr:nth-child(even){background:#eef4fa}</style><a href="index.html">Schedule</a>',
            '<h1>Match briefings</h1>', escape(report["method"]),
            '<p>Latest earlier scheduled match with observations, not a prediction. '
            '— = unknown. Links open the supporting replay. '
            '<a href="strategy.json">Machine-readable evidence</a></p>']
    for brief in report["briefings"]:
        key = escape(brief["match_key"])
        if brief.get("cached"):
            html.append("<p>Using cached results.</p>")
        if brief.get("error"):
            html.append(f'<p>{escape(brief["error"])}</p>')
        html.append(f'<h2 id="{key}">{key}</h2><table><tr><th>Side<th>Team<th>Earlier match'
                    '<th>Auto<th>Teleop<th>Endgame</tr>')
        for card in brief["teams"]:
            html.append(f'<tr><td>{card["alliance"]}<td>{card["team"] or "—"}'
                        f'<td>{escape(card["latest"] or "—")}')
            for phase in ("auto", "teleop", "endgame"):
                m = (card["phases"] or {}).get(phase)
                if not m or not m["samples"]:
                    html.append("<td>—")
                    continue
                value = "—" if m["measured_m"] is None else f'{m["measured_m"]:.1f} m'
                html.append(f'<td><a href="{card["replay"]}#{m["first_tick"]}">{value} '
                            f'({m["samples"]}/{m["expected"]} bins)</a>')
            html.append('</tr>')
        html.append('</table>')
        for team, phases in brief["measured"].items():
            if phases is None:
                html.append(f'<div>{team}: no named observations in this match.</div>')
                continue
            for phase, values in phases.items():
                events = values["crossings"]
                if events:
                    path = events[0].get("clip")
                    link = f' · <a href="{path}">first clip</a>' if path else ""
                    html.append(f'<div>{team} · {phase}: {len(events)} observed '
                                f'center-line crossings{link}</div>')
        for cross in brief["potential_overlaps"]:
            links = " and ".join(f'<a href="{path}#{cross["tick"]}">{team}</a>'
                                 for team, path in zip(cross["teams"], cross["evidence"]))
            html.append(f'<p>Check {links}: prior same-side routes within 1.2 m for '
                        f'five bins starting at {cross["tick"]/10:.1f} s.</p>')
    html.extend(['<h2>Partner pool · unranked</h2>', report["ranking_reason"],
                 '<p>Matches with observations / scheduled appearances:</p>'])
    for c in report["candidates"]:
        html.append(f'<div>{c["team"]}: {c["measured_matches"]}/{c["appearances"]}</div>')
    return "".join(html)
