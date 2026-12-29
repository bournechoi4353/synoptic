"""Independent countdown fits, without a fixed pause or annotated frames."""
from statistics import median

from .contract import require


def fit_start(samples, duration):
    # Each countdown transition votes once, irrespective of frozen HUD frames.
    changes = {}
    for (t, a), (u, b) in zip(samples, samples[1:]):
        if (a is not None and b is not None and a == b + 1
                and 0 < b < duration and 0 < u - t <= .25):
            changes.setdefault(duration - b, (t + u) / 2)
    require(len(changes) >= 5, "insufficient timer transitions")
    slope = median((v - u) / (j - i) for i, u in changes.items()
                   for j, v in changes.items() if j > i)
    require(.95 <= slope <= 1.05, "unstable timer rate")
    offsets = [t - i * slope for i, t in changes.items()]
    start = median(offsets)
    support = sum(abs(t - start) <= .2 for t in offsets)
    require(support >= max(5, .7 * len(offsets)), "inconsistent timer transitions")
    return dict(start_s=start, seconds_per_tick=slope, support=support)


def refine(samples, rough):
    auto = rough.auto_s
    split = (rough.auto_start_s + auto + rough.teleop_start_s) / 2
    first = fit_start([s for s in samples if s[0] < split], auto)
    second = fit_start([s for s in samples if s[0] >= split], rough.teleop_s)
    # A 10 Hz transition midpoint can precede frame zero by half a tick
    # when the recording begins exactly at the start of autonomous.
    if -0.050001 <= first["start_s"] < 0:
        first["unclipped_start_s"] = first["start_s"]
        first["start_s"] = 0.0
    require(0 <= first["start_s"] <= second["start_s"] - auto
            and abs(first["start_s"] - rough.auto_start_s) < 3
            and abs(second["start_s"] - rough.teleop_start_s) < 3,
            "inconsistent period boundaries")
    return {"auto": first, "teleop": second}
