"""Resumable offline fusion search. Run python -m synoptic.overnight CONFIG."""

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path
from random import Random
from statistics import mean

from .contract import require
from .models import sha256
from .occlusion import load_case, metrics
from .refinement import refine


BASE = dict(mode="base", camera="any", radius=1.5, weight=.5, smooth=12,
            crowd=.6, cap=None, streak=1, bridge=0)
GRID = dict(mode=["base", "conflict", "anchor", "both"], camera=["any", "corner"],
            radius=[.75, 1, 1.5, 2, 2.5], weight=[.25, .5, .75, 1],
            smooth=[0, 3, 6, 12, 18], crowd=[0, .4, .6, .7, .8],
            cap=[None, 8, 15, 25, 35], streak=[1, 2, 3], bridge=[0, 3, 6, 10])


def rank(row):
    return row["utility"]


def propose(rows):
    """Compare rejection rules first, then change one factor at a time."""
    i = len(rows)
    if i < 4:
        return dict(BASE, mode=GRID["mode"][i])
    for start, changes in [
            (4, [dict(camera="corner", radius=r) for r in (1, 1.5, 2, 2.5)]),
            (8, [dict(cap=c) for c in GRID["cap"][1:]]),
            (12, [dict(streak=2), dict(streak=3), dict(bridge=3), dict(bridge=6)]),
            (16, [dict(weight=.25), dict(weight=.75), dict(smooth=3), dict(smooth=18)])]:
        if i < start + len(changes):
            parent = max(rows[:start], key=rank)
            return {**parent["policy"], **changes[i-start]}
    # Keep exploring beyond the current local optimum; never repeat a policy.
    rng = Random(i)
    leaders = sorted(rows, key=rank, reverse=True)[:5]
    seen = {tuple(r["policy"][k] for k in GRID) for r in rows}
    while True:
        candidate = rng.choice(leaders)["policy"].copy()
        for key in rng.sample(list(GRID), rng.randint(1, len(GRID))):
            candidate[key] = rng.choice(GRID[key])
        if candidate["weight"] == 1:
            candidate["smooth"] = 0
        if tuple(candidate[k] for k in GRID) not in seen:
            return candidate


def fallback_policy(index):
    """Paired follow-up to #53: compare coverage and crossing safety."""
    return dict(BASE, mode="fallback", camera="corner", bridge=10,
                weight=(.5, .75)[index % 2], radius=(1.5, 2)[index // 2 % 2],
                smooth=(6, 12, 18)[index // 4 % 3], streak=1 + index // 12)


def score(reference, bins, *, unknown_input=False):
    measured = {t: [p for p in points if p.source == "observed"]
                for t, points in bins.items()}
    unknown = any(bins.values()) and all(p.source == "unknown"
                                         for points in bins.values() for p in points)
    unavailable = unknown or (unknown_input and not any(measured.values()))
    return dict(all=metrics(reference, bins),
                measured=None if unavailable else metrics(reference, measured))


def trial(cases, baseline, policy):
    results, gains = [], defaultdict(list)
    for (key, a, b, truth, boundary), control in zip(cases, baseline, strict=True):
        bins, stats = refine(a, b, boundary, policy)
        result = score(truth, bins, unknown_input=control["primary"]["measured"] is None)
        results.append(dict(result, changes=dict(stats)))
        before, after = control["primary"]["all"], result["all"]
        gains[key].append(after["accuracy"] - before["accuracy"]
                          + .25*(after["accuracy_05"] - before["accuracy_05"])
                          - 3*(after["wrong_rate"] - before["wrong_rate"]))
    return dict(policy=policy, results=results,
                utility=mean(mean(group) for group in gains.values())
                + min(min(group) for group in gains.values()))


def summary(m):
    return f"{m['accuracy']:.2%}/{m['accuracy_05']:.2%}/{m['wrong_rate']:.2%}/{m['longest_swap_s']:.1f}"


def report(state):
    rows = state["rows"]
    best = max(range(len(rows)), key=lambda i: rank(rows[i])) if rows else None
    lines = ["# Hybrid tracking benchmark", "",
             "Offline development only. Repeated runs of one match are not independent validation.",
             "No production changes. Truth scores predictions; it never supplies positions or identities.",
             "Crabbots estimates can drift during occlusion. Parallax detections can compete with "
             "other robots. Test crossing rejection and temporal support before shortening gaps.",
             "", "Cells: correct ≤1 m / correct ≤0.5 m / wrong team / longest swap (seconds).",
             "Selection: match-balanced mean + worst paired gain in (1 m rate + 0.25 × close rate − 3 × wrong rate).",
             "Targets per run: ≥95% / ≥85% / <0.5%. A leader is not a release decision.",
             "Order: mode, cameras, radius (m), correction weight, smoothing ticks, crowd (m), "
             "cap ticks, streak, bridge ticks. One tick = 100 ms; None = uncapped.", ""]
    for i, c in enumerate(state["baseline"], 1):
        lines.append(f"- {i}: `{c['file']}` — {c['match']} ({c['primary']['all']['samples']} samples)")
    lines.extend(["", f"Distinct matches: {len({c['match'] for c in state['baseline']})}."])
    if best is not None and rank(rows[best]) > 0:
        lines.extend(["", f"Leading iteration: **{best+1}**."])
    elif rows:
        lines.extend(["", "No iteration beats the unchanged Crabbots baseline on utility."])
    lines += ["", "|Iteration|Policy|" + "".join(f"Run {i+1}|" for i in range(len(state["baseline"]))),
              "|---|---|" + "---|" * len(state["baseline"])]
    for name in ("primary", "secondary"):
        lines.append(f"|–|{'Crabbots' if name == 'primary' else 'Parallax'}|" +
                     "".join(summary(c[name]["all"])+"|" for c in state["baseline"]))
    for i, row in enumerate(rows, 1):
        if i != len(rows) and i - 1 != best:
            continue
        params = " ".join(str(row["policy"][k]) for k in GRID)
        lines.append(f"|{i}|{params}|" + "".join(summary(r["all"])+"|" for r in row["results"]))
    return "\n".join(lines) + "\n"


def publish(path, text):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def run(config):
    # OS locks are released automatically on process exit, including a crash.
    with (config.parent / "overnight.lock").open("a+b") as lock:
        if os.name == "nt":
            import msvcrt
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _run(config)


def _run(config):
    cfg = json.loads(config.read_bytes())
    root = config.parent
    limit = cfg["iterations"]
    require(type(limit) is int and 1 <= limit <= 10000, "invalid iteration limit")
    campaign = cfg.get("campaign") or "adaptive"
    require(campaign == "adaptive" or (campaign == "fallback" and limit <= 24),
            "expected adaptive or fallback (up to 24 iterations)")
    paths = [[root / f for f in group] for group in cfg["cases"]]
    require(paths and all(len(group) >= 2 for group in paths), "need comparisons and labels")
    inputs = [[sha256(f) for f in group] for group in paths]
    code = {p.name: sha256(p) for p in Path(__file__).parent.glob("*.py")}
    checkpoint = root / "overnight.state.json"
    journal = root / "benchmark.md"
    if checkpoint.exists():
        state = json.loads(checkpoint.read_bytes())
        require(state["inputs"] == inputs and state["code"] == code
                and state["campaign"] == campaign,
                "inputs, campaign or code changed; start in a new directory")
    else:
        require(not journal.exists(), "existing benchmark.md without checkpoint")
        state = dict(inputs=inputs, code=code, campaign=campaign, rows=[], baseline=[])
    cases = [load_case(group) for group in paths]
    if not state["baseline"]:
        for group, (key, a, b, truth, _) in zip(cfg["cases"], cases):
            state["baseline"].append(dict(match=key, file=group[0], primary=score(truth, a),
                                          secondary=score(truth, b)))
    rows = state["rows"]
    publish(checkpoint, json.dumps(state, allow_nan=False))
    publish(journal, report(state))
    while len(rows) < limit and not (root / "STOP").exists():
        policy = fallback_policy(len(rows)) if campaign == "fallback" else propose(rows)
        rows.append(trial(cases, state["baseline"], policy))
        publish(checkpoint, json.dumps(state, allow_nan=False))
        publish(journal, report(state))
        print(f"Iteration {len(rows)}: {rows[-1]['utility']:.6f}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    try:
        run(args.config)
    except (ValueError, TypeError, KeyError, OSError) as exc:
        parser.error(str(exc))
