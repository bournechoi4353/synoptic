"""Give a Vision Scout match the camera that Crabbots found, and work out the screen layout from it.

  python put_camera.py MATCH CAMERA.json

Run it with Vision Scout's Python and settings, after `batch prepare` and before
`batch run`. CAMERA.json is the file that Crabbots' `calibrate` and
`refine-calibration` leave, or the `camera.json` of Synoptic's camera step for a video of
1920 x 1080.

It writes `calibration.json`, the layout in `match.json` and a note of what it did
(`put_camera.json`) into the match's output folder. Exit code 3 means that no score
bar was found: then Vision Scout cannot read the match time by itself.
"""
import json
import sys

import cv2
import numpy as np
from scipy.optimize import minimize

from frc_vision_scout import batch, config, field, field_geometry, layout
from frc_vision_scout.overlay import bar_visible
from frc_vision_scout.video import open_video

LENGTH, WIDTH = field_geometry.FIELD_LENGTH, field_geometry.FIELD_WIDTH
SCREEN = 1920, 1080
KEEP_SHARE = .85        # of the floor in the picture: then Vision Scout's own layout stays
WINDOW = 540            # rows of its standard field picture
RAIL_M, MARGIN_PX = .8, 10      # top of the far wall and some room, as in its detector's rule
NO_BAR = 3


def lens(r, c):
    """Distance from the picture's middle over the focal length, for the tangent r of the angle."""
    return r * (1 + c["k1"] * r**2 + c["k2"] * r**4)


def load(path):
    """Crabbots' camera in pixels of a 1920 x 1080 picture."""
    c = json.loads(open(path).read())["camera"]
    if "K" in c:        # Synoptic's camera.json
        if c["kind"] != "pinhole" or any(c["D"][2:]):
            raise SystemExit("only a pinhole camera with two lens terms can be used")
        c = dict(f=c["K"][0][0], cx=c["K"][0][2], cy=c["K"][1][2], k1=c["D"][0], k2=c["D"][1],
                 rvec=c["rvec"], tvec=c["tvec"])
    else:               # Crabbots works on 1280 x 720
        c = {**c, **{k: 1.5 * c[k] for k in ("f", "cx", "cy")}}
    c = {"k1": 0., "k2": 0., **c}
    c["rvec"], c["tvec"] = np.array(c["rvec"], float), np.array(c["tvec"], float)
    # Beyond the first fold the lens formula describes nothing.
    r = np.linspace(0, 4, 4001)
    folds = np.flatnonzero(np.diff(lens(r, c)) <= 0)
    c["fold"] = r[folds[0]] if len(folds) else r[-1]
    return c


def project(points, c):
    """Field points to pixels, NaN behind the camera, past the fold or outside the picture."""
    p = np.asarray(points, float) @ cv2.Rodrigues(c["rvec"])[0].T + c["tvec"]
    r = np.hypot(p[:, 0], p[:, 1]) / np.maximum(p[:, 2], 1e-6)
    scale = c["f"] * lens(r, c) / np.maximum(r, 1e-9) / p[:, 2]
    px = p[:, :2] * scale[:, None] + [c["cx"], c["cy"]]
    px[(p[:, 2] < .2) | (r >= c["fold"]) | (px[:, 0] < 0) | (px[:, 0] >= SCREEN[0])] = np.nan
    return px


def field_rows(c):
    """First and last row that show the field, from the top of the far wall to the near edge."""
    x = np.linspace(0, LENGTH, 2001)
    position = -cv2.Rodrigues(c["rvec"])[0].T @ c["tvec"]
    far, near = (0., WIDTH) if position[1] >= WIDTH / 2 else (WIDTH, 0.)
    top = project(np.c_[x, np.full_like(x, far), np.full_like(x, RAIL_M)], c)[:, 1]
    bottom = project(np.c_[x, np.full_like(x, near), np.zeros_like(x)], c)[:, 1]
    low = np.nanmax(bottom) if np.isfinite(bottom).any() else SCREEN[1]
    return (int(max(0, np.floor(np.nanmin(top) - MARGIN_PX))),
            int(min(SCREEN[1], np.ceil(low + MARGIN_PX))))


def floor_share(spec, c):
    """Share of the floor in the picture that lies in the field window of a layout."""
    x, y = np.meshgrid(np.arange(.1, LENGTH, .2), np.arange(.1, WIDTH, .2))
    rows = project(np.c_[x.ravel(), y.ravel(), np.zeros(x.size)], c)[:, 1]
    rows = rows[(rows >= 0) & (rows < SCREEN[1])]
    first, last = spec.field_rows or spec.field_tall or (spec.field_y0, spec.field_y0 + WINDOW)
    return float(np.mean((rows >= first) & (rows < last)))


def layouts(rows):
    """One layout for each score bar that Vision Scout knows, with the field where the camera sees it."""
    for bar in layout.BAR_STYLES:
        if bar in layout.game.BARS:
            continue
        start, end = layout.BAR_ROWS[bar] or (962, SCREEN[1])
        first, last = (max(rows[0], end), rows[1]) if start < 200 else (rows[0], min(rows[1], start))
        for swapped in (False, True):
            if last - first > WINDOW:
                yield dict(field_tall=[first, last], bar=bar, bar_swap=swapped)
            elif last - first > 60:
                y0 = int(np.clip((first + last) // 2 - WINDOW // 2, 0, SCREEN[1] - WINDOW))
                yield dict(field_y0=y0, bar=bar, bar_swap=swapped, end_views=False, side_views=False,
                           field_rows=[first, last])


def pictures(match):
    video = open_video(config.video_path(match))
    count, found = int(video.get(cv2.CAP_PROP_FRAME_COUNT)), []
    for share in np.linspace(.2, .8, 10):
        video.set(cv2.CAP_PROP_POS_FRAMES, int(count * share))
        ok, image = video.read()
        if ok:
            found.append(image)
    video.release()
    return found


def choose_layout(match, c):
    """Vision Scout's own answer where it covers the floor, else the layout whose score bar is seen most."""
    info = batch.layout_check(match)
    if info["layout"] == "ok":
        own = layout.spec_from(info.get("broadcast"))
        if floor_share(own, c) >= KEEP_SHARE:
            return own, "Vision Scout"
    images, options = pictures(match), []
    for option in layouts(field_rows(c)):
        spec = layout.spec_from(option)
        seen = float(np.mean([bar_visible(layout.normalise(image, spec)) for image in images]))
        options.append((seen, option["bar"] == "large_full_top", spec))      # the bar at full size wins a tie
    seen, _, spec = max(options, key=lambda o: o[:2])
    if seen >= batch.BAR_SHARE_MIN:
        return spec, "camera"
    return next(s for _, _, s in options if s.bar == "small"), "camera, no bar"


def convert(c, spec):
    """The same camera in Vision Scout's form: its picture, and a lens that is a polynomial of the angle."""
    window = layout.FieldMap(spec)
    corner = max(np.hypot(x - c["cx"], y - c["cy"]) for x in (0, SCREEN[0]) for y in (0, SCREEN[1]))
    angle = np.linspace(1e-3, .02 + np.arctan(corner / c["f"]), 400)
    bent = lens(np.tan(angle), c)
    rising = np.r_[True, np.diff(bent) > 0].cumprod().astype(bool)
    angle, bend = angle[rising], (bent - angle)[rising]
    terms = np.c_[angle**3, angle**5, angle**7]
    x, y = window.to_canonical(c["cx"], c["cy"])

    def camera(k):
        f = c["f"] * window.scale
        return field.Camera(c["rvec"], c["tvec"], f, f, float(x), float(y), k)

    k = np.linalg.lstsq(terms, bend, rcond=None)[0]
    problems, numbers = field.check_camera(camera(k))
    repaired = any("turns back" in p for p in problems)
    if repaired:
        # Vision Scout wants a lens that still rises a little beyond the field corner.
        widest = np.radians(numbers["max_field_angle_deg"])
        inside = angle <= widest
        t = np.linspace(0, widest + field.LENS_MARGIN_RAD, 400)
        slope = np.c_[3 * t**2, 5 * t**4, 7 * t**6]
        k = minimize(lambda q: 1e4 * np.sum((terms[inside] @ q - bend[inside])**2), k, method="SLSQP",
                     constraints=dict(type="ineq", fun=lambda q: .98 + slope @ q), options=dict(maxiter=500)).x
        problems, numbers = field.check_camera(camera(k))
    return camera(k), problems, numbers, repaired


def main(match, path):
    c, out = load(path), config.out_dir(match)
    spec, source = choose_layout(match, c)
    camera, problems, numbers, repaired = convert(c, spec)
    if numbers["hard"]:
        raise SystemExit(f"Vision Scout cannot use this camera: {numbers['hard']}")
    info = json.loads((out / "match.json").read_text())
    info.pop("broadcast", None)
    if not spec.standard:
        info["broadcast"] = spec.as_dict()
    (out / "match.json").write_text(json.dumps(info, indent=1))
    # What is left are limits for Vision Scout's own fits. Listed here they would make it fit
    # a new camera, so they go into the note only.
    (out / "calibration.json").write_text(json.dumps(dict(
        match_id=match, image_size=[SCREEN[0], WINDOW], pixel_frame="canonical", camera=camera.to_dict(),
        source="Crabbots Scout, calibrate and refine-calibration", camera_check=dict(problems=[], **numbers)),
        indent=1, default=float))
    note = dict(match=match, layout_from=source, layout=spec.as_dict(), lens_repaired=repaired, problems=problems)
    (out / "put_camera.json").write_text(json.dumps(note, indent=1))
    print(json.dumps(note))
    return NO_BAR if source == "camera, no bar" else 0


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    sys.exit(main(*sys.argv[1:]))
