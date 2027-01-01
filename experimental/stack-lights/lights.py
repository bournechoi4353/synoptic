"""Read the team lights at the driver stations from a broadcast video.

  python experimental/stack-lights/lights.py VIDEO SETUP.json OUT.json

SETUP.json is a file like those in matches/. It needs
  camera    in the form of `synoptic.camera_check.View`, in pixels of the video
  start_s   when the match starts in the video, to about four seconds
  hidden    lights behind the score bar or a side view, as a list like ["red1"]
  moved     lights to shift by hand, in metres right and down: {"red1": [0.2, 0]}
Needs NumPy and OpenCV.

Nothing is learned. Every light is compared with its own dark and lit level in the same
video: the moment when all lights go on together at the start, and the moment when they go
off together at the end, show where each light is and how bright it gets.

OUT.json has a letter for every half second of each light:
  #  on: linked and enabled        B  blinking, a second on and a second off: link lost
  .  off                           E  amber without a break: E-stop
  ?  not readable, `why` has the reason
`a_stop` is the time of fast amber blinking in the first 25 seconds.
"""
import argparse
import json
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
STATIONS = [("blue", "3"), ("blue", "2"), ("blue", "1"), ("red", "1"), ("red", "2"), ("red", "3")]
SIZE, SPAN_M = 56, .7           # the cut round a light: pixels, metres
MIDDLE = SIZE // 2
MATCH_S = 164.5                 # from lights on to lights off
STEP_S = .5
AMBER_BELOW = 8                 # the amber lamp hangs this many cut pixels lower
CHANGE = 30                     # smallest change in brightness that is a light
LIT = .72                       # a light is this bright against the middle of the others

y, x = np.mgrid[:SIZE, :SIZE]
NEAR = np.exp(-((y - MIDDLE)**2 + (x - MIDDLE)**2) / (2 * 13**2))      # the expected place counts most


# Cutting the lights out of the video

def places(view, positions, moved=None):
    """Pixel of each light and pixels per metre there. `moved` shifts lights by metres in the picture."""
    found = {}
    for alliance, station in STATIONS:
        name, (px, py, pz) = alliance + station, positions[alliance][station]
        low, high = view.project([[px, py, pz - .06], [px, py, pz + .06]])
        scale = float(np.linalg.norm(high - low) / .12)
        found[name] = (low + high) / 2 + np.array((moved or {}).get(name, (0, 0))) * scale, scale
    return found


def cut(video, spots, folder):
    """A small picture round each light for every frame, as a file that is read piece by piece."""
    capture = cv2.VideoCapture(str(video))
    fps = capture.get(cv2.CAP_PROP_FPS)
    width, height = capture.get(cv2.CAP_PROP_FRAME_WIDTH), capture.get(cv2.CAP_PROP_FRAME_HEIGHT)
    maps = {}
    for name, (at, scale) in spots.items():
        if np.isfinite(at).all() and 0 < at[0] < width and 0 < at[1] < height:
            zoom = SIZE / (SPAN_M * scale)
            maps[name] = np.float32([[zoom, 0, MIDDLE - zoom * at[0]], [0, zoom, MIDDLE - zoom * at[1]]])
    if not maps:
        raise SystemExit("no light is inside the picture")
    path, count = Path(folder) / "cuts.raw", 0
    with path.open("wb") as stream:
        while (read := capture.read())[0]:
            stream.write(np.stack([cv2.warpAffine(read[1], m, (SIZE, SIZE)) for m in maps.values()]))
            count += 1
    return np.memmap(path, np.uint8, "r", shape=(count, len(maps), SIZE, SIZE, 3)), list(maps), fps


# Reading them

def turns(mask, fps):
    """Edges of the stretches in which a mask keeps its value, and how long each lasts."""
    edges = np.r_[0, np.flatnonzero(np.diff(mask.astype(int))) + 1, len(mask)]
    return edges, np.diff(edges) / fps


def odd(frames, least):
    return max(least, frames | 1)


class Cuts:
    def __init__(self, pictures, names, fps):
        self.pictures, self.names, self.fps = pictures, names, fps
        self.seconds = len(pictures) / fps

    def frame(self, t):
        return int(np.clip(round(t * self.fps), 0, len(self.pictures) - 1))

    def smooth(self, i):
        """Brightness of every light's cut in one frame, blurred to the size of a lamp."""
        return np.stack([cv2.blur(p.max(-1).astype(np.float32), (7, 7)) for p in self.pictures[i]])

    def typical(self, start, end):
        frames = np.unique(np.linspace(self.frame(start), self.frame(end), 7).astype(int))
        return np.median([self.smooth(i) for i in frames], 0)

    def patch(self, light, px, py, frames=slice(None)):
        """The lamp-sized square round a pixel, in all the given frames."""
        return np.asarray(self.pictures[frames, light, max(0, py - 3):py + 4, max(0, px - 3):px + 4])

    def level(self, light, px, py):
        values = self.patch(light, px, py).max(-1)
        return values.reshape(len(values), -1).mean(1).astype(np.float32)


def common_change(cuts, times, sign):
    """The moment when most lights change together, and how much. A cut or fade does not count:
    a quarter second on each side must be calm."""
    seen, best = {}, (0, None)

    def at(t):
        i = cuts.frame(t)
        if i not in seen:
            seen[i] = cuts.smooth(i)
        return seen[i]

    half = max(2, (len(cuts.names) + 1) // 2)
    for t in times:
        if t < .6 or t > cuts.seconds - .7:
            continue
        a, b, c, d = (at(t + s) for s in (-.5, -.2, .2, .5))
        whole, long, before, after = (np.median(np.abs(q - p)) for p, q in ((b, c), (a, d), (a, b), (c, d)))
        if whole > 6 or long > 9 or before > 6 or after > 6:
            continue
        rise = np.minimum(c, d) - np.maximum(a, b) if sign > 0 else np.minimum(a, b) - np.maximum(c, d)
        value = np.sort((rise * NEAR).reshape(len(rise), -1).max(1))[::-1][:half].mean()
        if value > best[0]:
            best = float(value), float(t)
    return best


def find_match(cuts, start):
    """Seconds at which the lights go on and off, and which of the two moments was seen."""
    on, t_on = common_change(cuts, np.arange(start - 4, start + 5, .1), 1)
    off, t_off = common_change(cuts, np.arange(start + 155, start + 172, .1), -1)
    fits = t_on is not None and t_off is not None and 161 < t_off - t_on < 168
    use_on, use_off = (v > 25 and v >= .6 * max(on, off) for v in (on, off))
    if use_on and use_off and not fits:
        use_on, use_off = on >= off, off > on
    if not (use_on or use_off):
        return None
    first = t_on if use_on or on > 25 and fits else max(0., t_off - MATCH_S)
    last = t_off if use_off else min(t_on + MATCH_S, cuts.seconds - .5)
    return first, last, use_on, use_off


def find_lamps(cuts, first, last, use_on, use_off):
    """Where each light is in its cut: [x, y, found by its own change], or None, and how still the cut is."""
    inside = np.stack([cuts.smooth(i) for i in np.linspace(cuts.frame(first + 2), cuts.frame(last - 2), 40).astype(int)])
    bright = np.percentile(inside, 75, 0)
    still = inside.std(0)[:, 20:36, 20:36].mean((1, 2))
    changes = []        # for each seen moment: just there, and against the whole match
    if use_on:
        dark = cuts.typical(first - 1, first - .2)
        changes.append((cuts.typical(first + .4, first + 3) - dark, bright - dark))
    if use_off:
        dark = cuts.typical(last + .4, min(last + 3, cuts.seconds - .1))
        changes.append((cuts.typical(last - 3, last - .3) - dark, bright - dark))
    if len(changes) == 1:
        weak = changes[0][1]
        strong = np.minimum(*changes[0])
    else:
        (on, on_all), (off, off_all) = changes
        weak = np.maximum(np.minimum(on_all, off_all), np.minimum(on, off))
        strong = np.minimum(np.maximum(on, off), weak)

    def peak(change):
        change = change * NEAR
        py, px = np.unravel_index(change.argmax(), change.shape)
        return int(px), int(py), float(change.max())

    lights = range(len(cuts.names))
    sure, maybe = [peak(strong[j]) for j in lights], [peak(weak[j]) for j in lights]
    usual = [bright[j][p[1], p[0]] for j, p in enumerate(sure) if p[2] > CHANGE]
    usual = np.median(usual) if usual else 200
    good = lambda j, p: p[2] > CHANGE and bright[j][p[1], p[0]] > LIT * usual
    walls = {}
    for wall in ("blue", "red"):
        own = [sure[j][:2] for j in lights if good(j, sure[j]) and cuts.names[j].startswith(wall)]
        walls[wall] = np.median(own, 0) if own else None
    lamps = []
    for j, name in enumerate(cuts.names):
        wall = walls[name.rstrip("123")]
        if good(j, sure[j]):
            lamps.append((*sure[j][:2], True))
        elif wall is None:
            lamps.append(None)
        elif good(j, maybe[j]) and np.hypot(*(maybe[j][:2] - wall)) < 17:
            lamps.append((*maybe[j][:2], True))
        else:       # a light that never goes on sits where the others of its wall sit
            lamps.append((*(int(v) for v in np.round(wall)), False))
    return lamps, still


class Levels:
    """Dark and lit level of a place, from the seconds just outside and the whole of the match."""

    def __init__(self, cuts, first, last, use_on, use_off):
        self.lit = slice(cuts.frame(first + 1), cuts.frame(last - 1))
        self.dark = ([slice(cuts.frame(first - 1), cuts.frame(first - .2))] if use_on else []) + (
            [slice(cuts.frame(last + .4), cuts.frame(last + 3))] if use_off else [])

    def __call__(self, values):
        return float(min(np.median(values[s]) for s in self.dark)), float(np.percentile(values[self.lit], 80))


def on_and_blinking(values, off, on, found, gap, fps, match):
    """Letters per frame, and how many turns were part of blinking."""
    limit = off + max(.3 * gap, .5 * (on - off)) if found else off + .5 * gap
    blur = odd(int(round(.15 * fps)), 3)
    smooth = cv2.GaussianBlur(values.reshape(1, -1), (blur, 1), 0)
    window = np.ones((1, int(3 * fps) | 1), np.uint8)
    high, low = cv2.dilate(smooth, window).ravel(), cv2.erode(smooth, window).ravel()
    # People behind the clear wall change the level slowly. Where the light itself swings
    # within 3 s, the middle of that swing is the limit.
    swing = np.maximum((high + low) / 2, off + .25 * gap)
    lit = (values > np.where(high - low > .45 * gap, swing, limit)).astype(np.uint8)
    lit = cv2.medianBlur(lit, blur).ravel()[match]
    edges, lengths = turns(lit, fps)
    steady = (lengths > .6) & (lengths < 1.5)
    letters, count, i = np.where(lit, "#", "."), 0, 0
    while i < len(steady):
        j = i
        while j < len(steady) and steady[j]:
            j += 1
        if j - i >= 4:
            letters[edges[i]:edges[j]] = "B"
            count += j - i
        i = max(j, i + 1)
    return letters, count


def read_amber(cuts, light, px, py, letters, match):
    """Mark an E-stop in the letters, and return the time of an A-stop or None."""
    fps = cuts.fps
    lamp = cuts.patch(light, px, min(SIZE - 3, py + AMBER_BELOW), match).astype(np.float32)
    yellow = (np.minimum(lamp[..., 1], lamp[..., 2]) - lamp[..., 0]).reshape(len(lamp), -1)
    yellow = np.sort(yellow, 1)[:, -15:].mean(1)
    usual = np.median(yellow[letters != "."]) if (letters != ".").sum() > 5 * fps else -10.
    smooth = cv2.GaussianBlur(yellow.reshape(1, -1), (odd(int(.1 * fps), 3), 1), 0).ravel()
    steady = ((letters == ".") & (smooth > max(8, usual + 25))).astype(np.uint8)
    steady = cv2.medianBlur(steady, min(255, int(fps) | 1)).ravel()
    edges, lengths = turns(steady, fps)
    for start, end, length in zip(edges, edges[1:], lengths):
        if steady[start] and length >= 2:
            letters[start:end] = "E"
    edges, lengths = turns(smooth[:int(26 * fps)] > usual + 22, fps)
    best, run = (0, None), 0
    for i, length in enumerate(lengths):
        run = run + 1 if .1 < length < .45 else 0
        if run > best[0]:
            best = run, [round(float(edges[k]) / fps, 1) for k in (i + 1 - run, i + 1)]
    return best[1] if best[0] >= 6 else None


def read(cuts, start, hidden=()):
    """All lights of one match, or no lights when neither the start nor the end is seen."""
    found = find_match(cuts, start)
    if found is None:
        return dict(start=None, end=None, lights={})
    first, last, use_on, use_off = found
    lamps, still = find_lamps(cuts, *found)
    levels, fps = Levels(cuts, *found), cuts.fps
    match = slice(cuts.frame(first), cuts.frame(last))
    lights = {}
    for j, name in enumerate(cuts.names):
        px, py, own = lamps[j] or (MIDDLE, MIDDLE, False)
        why = "hidden" if still[j] < 2.5 or name in hidden else "" if lamps[j] else "no light of this wall found"
        values = cuts.level(j, px, py)
        lights[name] = dict(j=j, x=px, y=py, own=own and not why, why=why, values=values, levels=levels(values))
    gaps = [l["levels"][1] - l["levels"][0] for l in lights.values() if l["own"]]
    gap = np.median(gaps) if gaps else 60
    half_seconds = np.arange(.25, (match.stop - match.start) / fps, STEP_S)
    result = dict(start=round(first, 1), end=round(last, 1), lights={})
    for name, l in lights.items():
        letters, blinks = on_and_blinking(l["values"], *l["levels"], l["own"], gap, fps, match)
        a_stop = None
        if l["own"]:
            # Two lamps hang above each other. The upper one can show the blinking better.
            upper = cuts.level(l["j"], l["x"], max(3, l["y"] - 4))
            other, more = on_and_blinking(upper, *levels(upper), True, gap, fps, match)
            if more >= max(8, 2 * blinks):
                letters = other
            a_stop = read_amber(cuts, l["j"], l["x"], l["y"], letters, match)
        state = "".join(letters[min(len(letters) - 1, int(t * fps))] for t in half_seconds)
        result["lights"][name] = dict(found=l["own"], why=l["why"], a_stop=a_stop,
                                      state="?" * len(state) if l["why"] else state)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("video", type=Path)
    parser.add_argument("setup", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--positions", type=Path, default=HERE / "lights_2026.json")
    args = parser.parse_args()
    sys.path.insert(0, str(HERE.parents[1]))
    from synoptic.camera_check import View
    setup = json.loads(args.setup.read_text())
    spots = places(View(setup["camera"]), json.loads(args.positions.read_text()), setup.get("moved"))
    with tempfile.TemporaryDirectory() as folder:
        result = read(Cuts(*cut(args.video, spots, folder)), setup["start_s"], setup.get("hidden", ()))
    args.out.write_text(json.dumps(result, indent=1) + "\n")
    for name, light in result["lights"].items():
        print(f"{name}  {light['state'][::4]}  {light['why']}{'A-stop ' + str(light['a_stop']) if light['a_stop'] else ''}")


if __name__ == "__main__":
    main()
