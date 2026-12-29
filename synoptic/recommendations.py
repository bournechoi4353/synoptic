"""Descriptive partner options, not estimates of future performance."""

from html import escape
from itertools import permutations


ROLES = {
    "pass": "Passer",
    "shot": "Shooter (attempts)",
    "shooting_candidate": "Possible shooting motion (unconfirmed)",
    "passing_candidate": "Possible passing motion (unconfirmed)",
    "cycle": "Center-line round trip",
    "auto_motion": "Autonomous movement",
    "endgame_motion": "Endgame movement",
}


def _profile(team, history, appearances):
    roles = {}
    for kind, label in ROLES.items():
        examples = [row["examples"][kind] for row in history if kind in row["examples"]]
        if examples:
            roles[kind] = dict(label=label, matches=len(examples), latest=examples[-1],
                               support="repeated" if len(examples) > 1 else "single match")
    return dict(team=team, appearances=appearances, measured_matches=len(history),
                role_fit=roles or None)


def _options(cards):
    """No negative inference from absent roles or absent route warnings."""
    for left, right in permutations(cards, 2):
        left_roles, right_roles = left["role_fit"] or {}, right["role_fit"] or {}
        passer = left_roles.get("pass") or left_roles.get("passing_candidate")
        shooter = right_roles.get("shot") or right_roles.get("shooting_candidate")
        if passer and shooter:
            yield dict(passer=left["team"], shooter=right["team"],
                       evidence=[passer["latest"], shooter["latest"]])


def _observation(match, team, data, measured, pieces):
    coverage = data["coverage"]
    if not coverage["samples"]:
        return None
    examples = {}
    for action in data["actions"]:
        kind = action["kind"]
        if kind not in ROLES or kind in examples:
            continue
        examples[kind] = dict(match_key=match["match_key"], kind=kind,
                              start_tick=action["start_tick"], tick=action["tick"],
                              pieces=pieces, piece=action.get("piece"), receiver=action.get("receiver"),
                              min_confidence=action.get("min_confidence"),
                              replay=match["report"], cached=bool(match.get("cached")))
    clips = [dict(phase=phase, tick=crossing["tick"], clip=crossing["clip"])
             for phase, values in (measured or {}).items()
             for crossing in values["crossings"] or [] if crossing.get("clip")]
    return dict(match_key=match["match_key"], team=team, coverage=coverage,
                examples=examples, crossing_clips=clips, cached=bool(match.get("cached")))


def build(state, actions, strategy):
    event = state["event_key"]
    if actions["event"] != event or strategy["event"] != event:
        raise ValueError("Recommendation inputs must belong to the same event")
    games = {m["match_key"]: m for m in actions["matches"]}
    briefs = {b["match_key"]: b for b in strategy["briefings"]}
    history = {team: [] for team in sorted(map(int, state["teams"]))}
    appearances = dict.fromkeys(history, 0)
    reports = []
    for match in state["matches"]:
        key = match["match_key"]
        brief = briefs[key]
        game = games.get(key, {})
        cards, options, observed = [], [], []
        for side, roster in match["alliances"].items():
            partners = []
            for team in roster:
                if team is None:
                    cards.append(dict(alliance=side, team=None, role_fit=None))
                    continue
                card = _profile(team, history[team], appearances[team])
                cards.append(dict(card, alliance=side))
                partners.append(card)
                appearances[team] += 1
                data = game.get("teams", {}).get(str(team))
                if (not data or game.get("error") or data["alliance"] != side or not match.get("report")
                        or game.get("replay") != match["report"]):
                    continue
                row = _observation(match, team, data, brief["measured"].get(str(team)),
                                   game.get("pieces"))
                if row:
                    observed.append(row)
            options.extend(dict(pair, alliance=side) for pair in _options(partners))
        # Freeze both sides' briefing before adding any current-match observations.
        reports.append(dict(match_key=key, teams=cards, recommendations=options or None,
                            potential_overlaps=brief["potential_overlaps"], observed=observed))
        for row in observed:
            history[row["team"]].append(row)
    pool = [_profile(t, rows, appearances[t]) for t, rows in history.items()]
    return dict(version=1, event=event, briefings=reports, candidates=pool,
                recommendations=list(_options(pool)) or None,
                method="One example per observed role per match. Repeated means at least two "
                       "distinct matches, not a probability. Consider pairing an observed passer "
                       "with a different team's shooting evidence. Possible motions are unconfirmed "
                       "launch detections, not ball counts. This does not establish a successful "
                       "handoff, scoring, or compatible routes. Missing evidence is unknown.",
                ranking=None, ranking_reason="No held-out validation for role or scoring rankings.",
                predictions=None, prediction_reason="No separately validated match simulation.")


def _link(path, label):
    return f'<a href="{escape(path)}">{escape(label)}</a>'


def _example(example):
    tick = example["start_tick"]
    label = f'{example["match_key"]} at {tick / 10:g}s'
    if example["kind"].endswith("_candidate"):
        label += " (unconfirmed launch)"
    if example["cached"]:
        label += " (cached)"
    if example["min_confidence"] is not None:
        label += f' · min detector confidence {example["min_confidence"]:.2f}'
    link = _link(f'{example["replay"]}#{tick}', label)
    if example["piece"] and example["pieces"]:
        link += " · " + _link(example["pieces"], f'piece {example["piece"]}')
    if example["receiver"]:
        link += f' (observed receiver: {example["receiver"]})'
    return link


def _table(cards):
    rows = ["<table><tr><th>Team<th>Measured / scheduled<th>Role evidence</tr>"]
    for card in cards:
        if card["team"] is None:
            rows.append("<tr><td>Unassigned<td>—<td>Unknown</tr>")
            continue
        roles = [f'{role["label"]} ({role["support"]}, {role["matches"]}): '
                 + _example(role["latest"]) for role in (card["role_fit"] or {}).values()]
        rows.append(f'<tr><td>{escape(card.get("alliance", ""))} {card["team"]}'
                    f'<td>{card["measured_matches"]}/{card["appearances"]}'
                    f'<td>{"<br>".join(roles) or "Unknown"}</tr>')
    return "".join(rows) + "</table>"


def _pairs(report):
    if not report["recommendations"]:
        return "<p>Passer / shooter fit unknown.</p>"
    return "".join(f'<p>{escape(pair.get("alliance", ""))} Consider {pair["passer"]} '
                   f'passing to {pair["shooter"]}: '
                   + " and ".join(map(_example, pair["evidence"])) + "</p>"
                   for pair in report["recommendations"])


def page(report):
    html = ['<!doctype html><meta charset=utf-8><title>Partner options</title>',
            '<style>body{font:16px system-ui;margin:3%}td,th{padding:.4em;text-align:left}'
            'tr:nth-child(even){background:#eef4fa}</style>',
            '<a href="index.html">Schedule</a> · <a href="strategy.html">Movement</a> · '
            '<a href="recommendations.json">JSON</a><h1>Partner options · unranked</h1>',
            escape(report["method"]), "<p>", escape(report["ranking_reason"]), " ",
            escape(report["prediction_reason"]), "</p>", _table(report["candidates"]),
            _pairs(report), "<h2>Match plans</h2><p>Earlier scheduled matches only. "
            "Confidence describes detections, not role certainty. "
            "No proximity warning does not establish safe routes.</p>"]
    for brief in report["briefings"]:
        key = escape(brief["match_key"])
        html.extend([f'<h3 id="{key}">{key}</h3>', _table(brief["teams"]), _pairs(brief)])
        for alert in brief["potential_overlaps"]:
            tick = alert["tick"]
            links = [_link(f"{path}#{tick}", str(team))
                     for team, path in zip(alert["teams"], alert["evidence"])]
            html.append(f'<p>Separate autonomous lanes: {" and ".join(links)} '
                        f'had nearby historical routes at {tick / 10:g}s.</p>')
        html.append("<h4>This match · named bins and piece samples</h4>")
        if not brief["observed"]:
            html.append("Unknown")
        for row in brief["observed"]:
            c = row["coverage"]
            html.append(f'<div>{row["team"]}{" (cached)" if row["cached"] else ""}: '
                        f'{c["samples"]}/{c["expected"]} bins · '
                        f'{c["piece_samples"] if c["piece_samples"] is not None else "unknown"} '
                        'piece samples')
            for clip in row["crossing_clips"]:
                html.append(" · " + _link(clip["clip"], clip["phase"] + " crossing clip"))
            for kind, example in row["examples"].items():
                html.append(f'<br>{ROLES[kind]}: {_example(example)}')
            html.append("</div>")
    return "".join(html)
