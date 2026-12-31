"""Check the main camera with a second tool. A verdict informs people, it never stops a run.

Crabbots finds the camera. Its AprilTag search then refits it, and Parallax sets up
the same view on its own. Both cameras must put the same picture points on the same
places of the field floor. Field sizes, tags and lines come from the season's files.
"""

import argparse
import json
import os
from pathlib import Path
import random
import sys

import numpy as np

from .contract import require
from .models import KEYPOINT_MODEL, PARALLAX, verify

RIGHT_M = .5            # a camera further off than this puts a robot half its width away
MIDDLE_M = .3           # middle distance: leaves room for an error of the second camera
FAR_SHARE = .10         # of the floor may be over RIGHT_M apart
SEEN_SHARE = .50        # of the field must be in both pictures
OUTSIDE_SHARE = .20     # more than one robot in six
WIDTH_M = (.6, 1.5)     # narrowest side to longest diagonal, with bumpers and loose boxes
MIN_ROBOTS = 30
SAME_FIELD_M = .1
EVERY_S, HOLD, LOST_S = 5, 3, 30        # moments, how many in a row, longest unreadable stretch
MIN_MATCHES, MATCH_SHARE, SPREAD = 60, .25, .2      # Parallax's limits for comparing two views
CONFIRMED, LOOK = "confirmed", "look at it"


class View:
    """A saved camera: field points to picture points and back to the floor."""

    def __init__(self, data):
        self.data = data
        self.fisheye = data["kind"] == "fisheye"
        self.K, self.t = np.array(data["K"], float), np.array(data["tvec"], float).ravel()
        r = np.array(data["rvec"], float).ravel()
        angle = np.linalg.norm(r)
        x, y, z = r / max(angle, 1e-12)
        skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
        self.R = np.eye(3) + np.sin(angle) * skew + (1 - np.cos(angle)) * skew @ skew
        self.origin = np.array(data.get("origin", (0, 0)), float)
        self.box = np.array(data["box"], float)
        d = np.r_[np.array(data["D"], float).ravel(), np.zeros(8)][:8]
        require(self.fisheye or not d[2:4].any(), "tangential lens terms are not supported")
        a = np.linspace(0, 1.55 if self.fisheye else 4, 8001)
        if self.fisheye:
            bent = a * (1 + d[0] * a**2 + d[1] * a**4 + d[2] * a**6 + d[3] * a**8)
        else:
            bent = (a * (1 + d[0] * a**2 + d[1] * a**4 + d[4] * a**6)
                    / (1 + d[5] * a**2 + d[6] * a**4 + d[7] * a**6))
        # Beyond the first fold the lens formula describes nothing.
        folds = np.flatnonzero(np.diff(bent) <= 0)
        end = folds[0] + 1 if len(folds) else len(a)
        self.a, self.bent = a[:end], bent[:end]

    def project(self, points):
        p = np.asarray(points, float).reshape(-1, 3) @ self.R.T + self.t
        radius = np.maximum(np.hypot(p[:, 0], p[:, 1]), 1e-9)
        front = p[:, 2] > .2
        a = np.arctan2(radius, p[:, 2]) if self.fisheye else radius / np.where(front, p[:, 2], 1)
        scale = np.interp(a, self.a, self.bent, right=np.nan) / radius
        px = (p[:, :2] * scale[:, None] * [self.K[0, 0], self.K[1, 1]]
              + self.K[:2, 2] + self.origin)
        px[~front] = np.nan
        return px

    def floor(self, pixels):
        n = ((np.asarray(pixels, float).reshape(-1, 2) - self.origin - self.K[:2, 2])
             / [self.K[0, 0], self.K[1, 1]])
        radius = np.maximum(np.hypot(*n.T), 1e-12)
        a = np.interp(radius, self.bent, self.a, right=np.nan)
        side, ahead = (np.sin(a), np.cos(a)) if self.fisheye else (a, np.ones(len(a)))
        rays = np.c_[n / radius[:, None] * side[:, None], ahead] @ self.R
        position = -self.R.T @ self.t
        with np.errstate(divide="ignore", invalid="ignore"):
            distance = -position[2] / rays[:, 2]
        distance[~(distance > 0)] = np.nan       # at or above the horizon
        return position[:2] + rays[:, :2] * distance[:, None]


def compare(first, second, field):
    """Distance on the floor over the field in both pictures, the worse of both directions."""
    length, width = field["size"]
    x, y = np.meshgrid(np.arange(.125, length, .25), np.arange(.125, width, .25))
    grid = np.c_[x.ravel(), y.ravel()]
    low = np.maximum(first.box[:2], second.box[:2])
    high = np.minimum(first.box[2:], second.box[2:])
    rows = []
    for one, other in ((first, second), (second, first)):
        px = one.project(np.c_[grid, np.zeros(len(grid))])
        seen = np.all((px >= low) & (px <= high), axis=1)
        if not seen.any():
            return dict(middle_m=None, far_share=1., seen_share=0.)
        apart = np.hypot(*(other.floor(px[seen]) - grid[seen]).T)
        apart[~np.isfinite(apart)] = np.inf
        rows.append((np.median(apart), np.mean(apart > RIGHT_M), seen.mean()))
    middle = max(r[0] for r in rows)
    return dict(middle_m=float(middle) if np.isfinite(middle) else None,
                far_share=float(max(r[1] for r in rows)), seen_share=float(min(r[2] for r in rows)))


def warp(points, matrix):
    p = np.c_[points, np.ones(len(points))] @ np.asarray(matrix, float).T
    return p[:, :2] / p[:, 2:]


def drift(view, field, picture, real, used):
    """Floor error of one moment. `real` and `used` map its picture onto the reference picture."""
    length, width = field["size"]
    x, y = np.meshgrid(np.arange(.125, length, .25), np.arange(.125, width, .25))
    grid = np.c_[x.ravel(), y.ravel()]
    px = view.project(np.c_[grid, np.zeros(len(grid))])
    ok = np.isfinite(px).all(1)
    now = np.full_like(px, np.nan)
    now[ok] = warp(px[ok], np.linalg.inv(real))
    seen = np.all((now >= picture[:2]) & (now <= picture[2:]), axis=1)
    if not seen.any():
        return dict(middle_m=None, far_share=1.)
    apart = np.hypot(*(view.floor(warp(now[seen], used)) - grid[seen]).T)
    apart[~np.isfinite(apart)] = np.inf
    middle = np.median(apart)
    return dict(middle_m=float(middle) if np.isfinite(middle) else None,
                far_share=float(np.mean(apart > RIGHT_M)))


def register(reference, image):
    """Where `image` lies on the `reference`, or None for another picture (cut, replay, end)."""
    import cv2
    scale = min(1., 960 / reference.shape[1])
    sift = cv2.SIFT_create(4000)
    (a, da), (b, db) = (sift.detectAndCompute(cv2.cvtColor(cv2.resize(
        i, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY), None)
        for i in (image, reference))
    if min(len(a), len(b)) < MIN_MATCHES:
        return None
    pairs = [p for p in cv2.BFMatcher().knnMatch(da, db, k=2) if len(p) == 2]
    good = [m for m, n in pairs if m.distance < .75 * n.distance]
    if len(good) < MIN_MATCHES:
        return None
    src = np.float32([a[m.queryIdx].pt for m in good]) / scale
    dst = np.float32([b[m.trainIdx].pt for m in good]) / scale
    matrix, mask = cv2.findHomography(src, dst, cv2.RANSAC, 3 / scale)
    if matrix is None or not np.isfinite(matrix).all():
        return None
    held = src[mask.ravel() > 0]
    if len(held) < max(MIN_MATCHES, MATCH_SHARE * len(good)):
        return None
    share = np.prod(np.ptp(held, axis=0)) / np.prod(reference.shape[:2])
    return matrix if share >= SPREAD else None


def match_times(out):
    """Start and end of the match in the video, as the tracker used them."""
    try:
        clock = json.loads((out / "result.json").read_text())["clock"]
        return float(clock["auto_start_s"]), float(clock["teleop_start_s"]) + float(clock["teleop_s"])
    except (OSError, KeyError, TypeError, ValueError):
        return 0., float("inf")


def follow(video, out, main, picture):
    """Compare the main picture at a few moments with the one the camera was set on."""
    import cv2
    view, field = View(main["camera"]), main["field"]
    x0, y0, x1, y1 = (max(0, round(v)) for v in picture)
    reference = cv2.imread(str(out / "camera.jpg"))[y0:y1, x0:x1]
    shift = np.array([[1, 0, x0], [0, 1, y0], [0, 0, 1.]])
    try:
        rows = json.loads((out / "homography.json").read_text())["registrations"]
    except (OSError, KeyError, ValueError):
        rows = []
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    start, end = match_times(out)
    moments = []
    for t in np.arange(start, min(end, cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps - .5), EVERY_S):
        cap.set(cv2.CAP_PROP_POS_FRAMES, round(t * fps))
        ok, image = cap.read()
        real = register(reference, image[y0:y1, x0:x1]) if ok else None
        row = dict(t=round(float(t), 1), readable=real is not None)
        if real is not None:
            real = shift @ real @ np.linalg.inv(shift)
            before = [r["M"] for r in rows if r["frame"] <= round(t * fps)]
            used = np.array(before[-1]) if before else np.eye(3)
            row.update(fixed=drift(view, field, np.array(picture), real, np.eye(3)),
                       used=drift(view, field, np.array(picture), real, used),
                       real=real.tolist(), matrix=used.tolist())
        moments.append(row)
    cap.release()
    return moments


def movement(moments):
    """From when the camera no longer fits. Unreadable moments neither count nor break a run."""
    def first(kind):
        run = []
        for m in moments:
            if m["readable"]:
                run = [] if close(m[kind]) else [*run, m]
                if len(run) == HOLD:
                    return run[0]
        return None

    lost, longest = [], []
    for m in moments:
        lost = [] if m["readable"] else [*lost, m]
        longest = max(longest, lost, key=len)
    return dict(moved=first("fixed"), wrong=first("used"),
                lost=longest[0] if len(longest) * EVERY_S >= LOST_S else None)


def clock_text(t):
    return f"{int(t) // 60}:{int(t) % 60:02d}"


def close(gap):
    return (gap["middle_m"] is not None and gap["middle_m"] <= MIDDLE_M
            and gap["far_share"] <= FAR_SHARE)


def robots(view, boxes, field, picture):
    """Where the found robots stand and how wide they are; boxes are (left, right, bottom).

    Side views show the same robots again, so only the main `picture` counts.
    """
    b = np.asarray(boxes, float).reshape(-1, 3)
    spot = np.c_[b[:, :2].mean(1), b[:, 2]]
    b = b[np.all((spot >= picture[:2]) & (spot <= picture[2:]), axis=1)]
    if len(b) < MIN_ROBOTS:
        return dict(found=len(b), outside_share=None, width_m=None)
    at = view.floor(np.c_[b[:, :2].mean(1), b[:, 2]])
    inside = np.all((at >= -RIGHT_M) & (at <= np.array(field["size"]) + RIGHT_M), axis=1)
    wide = np.hypot(*(view.floor(b[:, [0, 2]]) - view.floor(b[:, [1, 2]])).T)
    wide = wide[np.isfinite(wide)]
    return dict(found=len(b), outside_share=float(1 - inside.mean()),
                width_m=float(np.median(wide)) if len(wide) else None)


def same_field(one, two):
    tags = set(one["tags"]) & set(two["tags"])
    return (np.abs(np.subtract(one["size"], two["size"])).max() <= SAME_FIELD_M and bool(tags)
            and all(np.linalg.norm(np.subtract(one["tags"][t], two["tags"][t])) <= SAME_FIELD_M
                    for t in tags))


def judge(main, second, moments=()):
    """Verdict with its reasons. Pixel errors are left out on purpose: they mislead."""
    field, why, notes = main["field"], [], []
    view = View(main["camera"]) if main["camera"] else None
    result = dict(gap=None, robots=None)
    if view is None:
        why.append(f"Crabbots has no camera ({main['note']})")
    if not second.get("camera"):
        why.append(f"Parallax has no camera ({second['note']})")
    elif not same_field(field, second["field"]):
        why.append("the two tools use different field files")
    elif view:
        gap = result["gap"] = compare(view, View(second["camera"]), field)
        if gap["seen_share"] < SEEN_SHARE:
            why.append(f"only {gap['seen_share']:.0%} of the field is in both pictures")
        if not close(gap):
            apart = "over 100" if (gap["middle_m"] or 999) > 100 else f"{gap['middle_m']:.2f}"
            why.append(f"the two cameras put the floor {apart} m apart in the middle, and "
                       f"{gap['far_share']:.0%} of it more than {RIGHT_M} m")
        if second["note"]:
            notes.append(second["note"])
    if view and not second.get("picture"):
        notes.append("without Parallax's main picture the robots are not checked")
    elif view:
        seen = result["robots"] = robots(view, main["robots"], field, second["picture"])
        if seen["found"] < MIN_ROBOTS:
            notes.append("too few robots found to check where they stand")
        else:
            # Where Parallax has no camera, its main picture often includes side views.
            if second.get("camera") and seen["outside_share"] > OUTSIDE_SHARE:
                why.append(f"{seen['outside_share']:.0%} of the robots stand outside the field")
            if seen["width_m"] is None or not WIDTH_M[0] <= seen["width_m"] <= WIDTH_M[1]:
                wide = "no width" if seen["width_m"] is None else f"{seen['width_m']:.1f} m wide"
                why.append(f"the robots are {wide}")
    late = result["movement"] = movement(moments) if moments else None
    if late:
        if late["wrong"]:
            bad = late["wrong"]["used"]
            apart = "far off" if bad["middle_m"] is None else f"{bad['middle_m']:.2f} m off in the middle"
            why.append(f"from {clock_text(late['wrong']['t'])} of the video the camera no longer fits, "
                       f"it is {apart}")
        elif late["moved"]:
            notes.append(f"the camera moved at about {clock_text(late['moved']['t'])} and the tracker followed it")
        if late["lost"]:
            why.append(f"from {clock_text(late['lost']['t'])} the main picture is not recognised "
                       f"for {LOST_S} s or more")
    if not why:
        notes.insert(0, f"both tools agree, {result['gap']['middle_m']:.2f} m apart in the middle")
    return dict(result, verdict=LOOK if why else CONFIRMED, reason="; ".join(why + notes))


def crabbots_view(camera, region):
    box = np.asarray(region, float)
    return dict(kind="pinhole", K=camera.K.tolist(), D=camera.dist.tolist(),
                rvec=np.ravel(camera.rvec).tolist(), tvec=np.ravel(camera.tvec).tolist(),
                box=[*box.min(0).tolist(), *box.max(0).tolist()])


def field_data(field):
    """What the check needs from a Crabbots season file."""
    turned = [np.array([field.length, field.width]) - p for p in field.blue_floor]
    return dict(size=[field.length, field.width],
                shapes=[np.asarray(p).tolist() for p in
                        (*field.obstacles.values(), *field.blue_floor, *turned)],
                tags={str(i): list(p[:3]) for i, p in field.apriltags.items()})


def tag_search(found, reader, field, min_inliers):
    """Crabbots' own refit to the AprilTags. Returns the camera to use and what happened."""
    from frctrack.calibration.camera import fit_camera_robust
    from frctrack.calibration.keypoints import main_camera
    from frctrack.calibration.register import Registrar
    from frctrack.calibration.tag_search import median_view, refine
    (camera, _, region, _), image, at = found
    frames = [reader.frame_at(t).image for t in np.linspace(.12, .88, 40) * reader.duration_s]
    refit = refine(median_view(frames, image, Registrar(image, min_inliers=min_inliers)),
                   camera, field.apriltags, field.points3d, region)
    if refit is None:
        return found, "first camera kept: too few tags found"
    new, rms, tags = refit
    if not main_camera(new, field):
        return found, "first camera kept: the tags put it where no main camera stands"
    box, data = np.asarray(region, float), field_data(field)
    view = View(crabbots_view(new, region))
    for name in tags:
        rest = {k: v for k, v in tags.items() if k != name}
        try:
            other = fit_camera_robust(rest, field.points3d, {}, tuple((box.min(0) + box.max(0)) / 2),
                                      width_px=float(np.ptp(box[:, 0])), max_iter=6, fit_centre=True)[0]
        except ValueError:
            return found, f"first camera kept: no camera without {name}"
        if not close(compare(view, View(crabbots_view(other, region)), data)):
            return found, f"first camera kept: the new one depends on {name} alone"
    used = {k: np.asarray(v, float) for k, v in tags.items()}
    return ((new, rms, region, used), image, at), f"refitted to {len(tags)} tags"


class Boxes:
    """Wrap Crabbots' first detection filter to see robots before those off the field are dropped."""

    def __init__(self, original, min_conf):
        self.original, self.min_conf, self.rows = original, min_conf, []

    def __call__(self, d, calib, *args):
        if (d.conf >= self.min_conf and d.alliance and calib is not None and calib.valid
                and calib.usable(d.ground_px[None])[0]):
            x1, _, x2, _ = d.xyxy
            corners = np.array([[x, d.ground_px[1], 1] for x in (x1, x2)]) @ calib.floor.M.T
            corners = corners[:, :2] / corners[:, 2:]
            self.rows.append([*corners[:, 0].tolist(), float(corners[:, 1].mean())])
        return self.original(d, calib, *args)

    def sample(self, n=2000):
        return random.Random(0).sample(self.rows, min(n, len(self.rows)))


def save(out, image, main):
    import cv2
    cv2.imwrite(str(out / "camera.jpg"), image)
    (out / "camera.json").write_text(json.dumps(main, allow_nan=False))


def parallax_camera(root, request, out):
    """Parallax's own setup of the main view, with every file it writes kept in this run."""
    require(root is not None, "no Parallax folder was given, use --cascade PARALLAX")
    require((root / "web/field/auto_calibrate.py").is_file(), f"no Parallax in {root}")
    os.chdir(root)
    sys.path.insert(0, str(root))
    from web.field import auto_calibrate as solver, composite_layout, store
    from web.field.field_model import FieldModel
    from web.field.season import season_for_event
    if (root / KEYPOINT_MODEL).exists():        # a season's model, Parallax also works from tags alone
        verify(root, {KEYPOINT_MODEL: PARALLAX[KEYPOINT_MODEL]})
    key = request["match"]["match_key"]
    event = key.split("_")[0]
    season = season_for_event(event)
    require(season.has_tags, f"it has no field file for {season.year}")
    field = FieldModel.load(season.tag_layout)
    store.UPLOAD_DIR = out / "camera_check"
    store.UPLOAD_DIR.mkdir(exist_ok=True)
    video = Path(request["path"])
    layout = solver.ensure_event_layout(event, video)
    require(layout["status"] in composite_layout.USABLE_STATUSES, "it did not find the main picture")
    view = composite_layout.load_layout(event_key=event)["main"]
    x, y, w, h = view.crop
    best, record = None, None
    # Parallax's default leaves out tags it only guessed. A second opinion must not rest on them.
    for window in ((18., 1e9), (35., 82.)):
        found = solver.run_camera(video, key, "main", view.crop, field, [], masks=view.masks,
                                  cfg=solver.AutoCalibConfig(window=window))
        record = record or found.record
        if found.calibration is not None and (best is None or found.record["status"] == "ready"):
            best, record = found.calibration, found.record
        if best is not None and record["status"] == "ready":
            break
    print("Parallax:", record["status"], record["reason"], flush=True)
    note = "its setup found none, see worker.log"
    if best is not None:
        why = record["reason"].split(";")[0]
        note = "" if record["status"] == "ready" else f"Parallax refused its own camera: {why}"
    data = dict(note=note[:300], camera=None, picture=[x, y, x + w, y + h],
                field=dict(size=[field.length_m, field.width_m],
                           tags={str(i): t["t"].tolist() for i, t in field.tags.items()}))
    if best is not None:
        data["camera"] = dict(kind="pinhole" if best.mode == "pinhole" else "fisheye",
                              K=best.K.tolist(), D=np.ravel(best.D).tolist(),
                              rvec=np.ravel(best.rvec).tolist(), tvec=np.ravel(best.tvec).tolist(),
                              origin=[x, y], box=data["picture"])
    return data


def draw(image, cameras, field, title, matrix=None):
    """Field border, centre line and season shapes as every camera sees them."""
    import cv2
    image = image.copy()
    length, width = field["size"]
    shapes = [[(0, 0), (length, 0), (length, width), (0, width)],
              [(length / 2, 0), (length / 2, width)], *field["shapes"]]
    thick = max(1, round(image.shape[1] / 640))
    for data, color, _ in cameras:
        view = View(data)
        low, high = view.box[:2], view.box[2:]
        for shape in shapes:
            for a, b in zip(shape, [*shape[1:], shape[0]]):
                line = np.linspace(a, b, 60)
                px = view.project(np.c_[line, np.zeros(60)])
                if matrix is not None:
                    px = warp(px, np.linalg.inv(matrix))
                ok = np.all((px >= low) & (px <= high), axis=1)
                for i in np.flatnonzero(ok[:-1] & ok[1:]):
                    cv2.line(image, *(tuple(map(int, p)) for p in px[i:i + 2]), color, thick,
                             cv2.LINE_AA)
    size = image.shape[1] / 1600
    words, rows = title.split(), [""]
    for word in words:
        if len(rows[-1]) + len(word) > 95:
            rows.append("")
        rows[-1] += word + " "
    rows = [(r, (255, 255, 255)) for r in rows[:4]]
    rows += [(name, color) for _, color, name in cameras]
    bar = np.full((round((len(rows) * 30 + 14) * size), image.shape[1], 3), 30, np.uint8)
    for i, (text, color) in enumerate(rows):
        cv2.putText(bar, text.encode("ascii", "replace").decode(), (round(12 * size), round((i + 1) * 30 * size)),
                    cv2.FONT_HERSHEY_SIMPLEX, .8 * size, color, max(1, round(2 * size)), cv2.LINE_AA)
    return np.vstack([bar, image])


ORANGE, BLUE = (0, 140, 255), (255, 200, 0)


def report(out, main, second, moments=(), video=None):
    """Write the verdict, and for "look at it" one picture with both cameras."""
    result = dict(judge(main, second, moments), tag_search=main["note"], cameras=dict(
        crabbots=main["camera"], parallax=second.get("camera")), picture=None)
    picture = out / "camera_check.jpg"
    picture.unlink(missing_ok=True)
    if result["verdict"] == LOOK:
        try:
            import cv2
            cameras = [c for c in ((main["camera"], ORANGE, "orange: Crabbots, the camera in use"),
                                   (second.get("camera"), BLUE, "blue: Parallax")) if c[0]]
            image, matrix = cv2.imread(str(out / "camera.jpg")), None
            late = result["movement"] and result["movement"]["wrong"]
            if late:        # show the moment, with the lines where the tracker has them then
                cap = cv2.VideoCapture(str(video))
                cap.set(cv2.CAP_PROP_POS_FRAMES, round(late["t"] * cap.get(cv2.CAP_PROP_FPS)))
                image, matrix, cameras = cap.read()[1], late["matrix"], cameras[:1]
            require(image is not None and cv2.imwrite(str(picture), draw(
                image, cameras, main["field"], result["reason"], matrix)), "no picture")
            result["picture"] = picture.name
        except Exception as exc:
            result["reason"] += f"; no picture could be drawn ({exc})"
    tmp = out / "camera_check.tmp"
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False))
    tmp.replace(out / "camera_check.json")
    return result


def run(root, request, out):
    main = json.loads((out / "camera.json").read_text())
    # Written first, so that a crash or a time limit in Parallax still leaves a verdict.
    report(out, main, dict(camera=None, note="it did not finish"))
    try:
        second = parallax_camera(root, request, out)
    except Exception as exc:
        second = dict(camera=None, note=f"{type(exc).__name__}: {exc}"[:300])
    moments = []
    if main["camera"] and second.get("picture"):
        try:
            moments = follow(request["path"], out, main, second["picture"])
        except Exception as exc:
            print(f"Camera movement not checked: {exc}", flush=True)
    (out / "camera_moments.json").write_text(json.dumps(moments, allow_nan=False))
    result = report(out, main, second, moments, request["path"])
    print(f"Camera check: {result['verdict']}. {result['reason']}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--parallax", type=Path, help="Parallax checkout")
    args = parser.parse_args()
    recording = json.loads(args.request.read_text())
    recording["path"] = str(Path(recording["path"]).resolve())
    run(args.parallax and args.parallax.resolve(), recording, args.out.resolve())
