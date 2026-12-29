# Synoptic V21 handoff

Use `main`. For the **V21 baseline** follow this document in standard mode.
For combined-worker development, start with the
[Crabbots and Parallax findings and next steps](benchmarks/2026-12-29/).
Those trials use a separate fast profile and leave the default unchanged.
[Benchmark results](benchmark.md) are from existing exports scored again.
They are not fresh-run results or a release sign-off.

## Start from another machine

Clone the repository from GitHub or run `git pull --ff-only origin main` in a
clean checkout. From the repository root with Python 3.10+ (`python` on Windows):

```sh
python3 -m unittest discover -s tests -q
python3 -m synoptic.video_benchmark --help
```

Some tests skip without PyArrow, FFmpeg/ffprobe or the vendor checkouts. For a
CPU-only task with no private data, start with `tests/test_video_benchmark.py`
and `synoptic/video_benchmark.py`. The [event workspace](README.md#autonomous-event-workspace-phases-23)
also runs without a GPU. Never feed annotations into the event worker.

## Existing worker — check before starting another job

Snapshot **2026-12-29, 12:26 Eastern**: the RTX 5080 was processing Curie QM8.
CASND QM14 and Hopper QM45 were queued. The queue runs separately from Git;
pulling cannot attach to it. Ask the owner for a current status or an authorized
export. Do not start a competing run on that machine. From the Windows worker's
Synoptic directory, an authorized operator can check in PowerShell:

```powershell
Get-Content v21-launch.log -Tail 12
Get-Content v21/2026cur_qm8.log -Tail 5
Get-ChildItem v21/*/v21-score.json
```

Check the per-match log, inference exit code **and** score file. A successful
inference does not guarantee scoring succeeded. The launcher and private
inputs are machine-local. For review without video, ask for aggregate counts
from `results.V21` only. Keep credentials, local paths, recordings, labels,
weights and raw runs out of Git. See [asset permissions](README.md#asset-inventory-and-permissions).

## Reproduce Curie QM8 independently

With permission, put the approved video at `local/qm8.mp4` and the five
offline annotation files in `local/truth/` (team numbers below). To rescore
without a GPU, obtain `result.json` and `tracks.csv` from the **same standard
run** under `local/qm8-run/`. For fresh inference leave that directory absent.
Save the following as `local/prepare.py` and run `python3 local/prepare.py`
from the repository root. It generates two local files, not a new manifest.
Reuse them for repeat scoring. If you change inputs, archive both files
and the old run first; the script refuses to overwrite existing files.

```python
import hashlib
import json
from pathlib import Path

base = Path("local")
video = (base / "qm8.mp4").resolve()
match = json.loads(Path("matches/2026cur_qm8.json").read_bytes())
if any((base / name).exists() for name in ("request.json", "config.json")):
    raise SystemExit("Existing request or config; reuse or archive both first")
digest = hashlib.sha256()
with video.open("rb") as stream:
    prefix = hashlib.sha1(stream.read(4 * 1024 * 1024)).hexdigest()[:16]
    fingerprint = f"{video.stat().st_size}:{prefix}"
    if fingerprint not in {v["fingerprint"] for v in [match["video"], *match["aligned_encodes"]]}:
        raise SystemExit("Not an approved QM8 video; check the source before inference")
    stream.seek(0)
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(block)
labels = [str(base / "truth" / f"{n}.json") for n in (2637, 2724, 3128, 6497, 6773)]
request = dict(match=match, path=str(video), sha256=digest.hexdigest())
config = dict(match=match, video=str(video), crab="local/qm8-run", labels=labels)
for name, data in (("request", request), ("config", config)):
    with (base / f"{name}.json").open("x") as output:
        json.dump(data, output)
```

**Fresh inference only:** use the [CUDA worker setup and pinned checkout](README.md#experimental-gpu-worker).
Replace `CRABBOTS` and `DATA` with their directory paths. No Parallax required.

```sh
python -m synoptic.crabbots CRABBOTS DATA local/request.json local/qm8-run
```

**Score either export** with a new output filename on every run:

```sh
python3 -m synoptic.video_benchmark local/config.json local/scores.json --crabbots
```

## Next task

Compare `results.V21.all`, `close` and `observed` against the first table in
`benchmark.md`. Expect 1,600 ticks and 7,458 visible samples, not the older
7,483-sample Phase 1 grid. Record fresh counts, revision, run time and any
differences separately from cached results. Curie missed the 95% within 1 m
and <0.5% wrong-team targets. Investigate measured versus coasting positions
before changing the baseline. CASND and Hopper need independently verified
video alignment before validation; don't bypass fingerprint checks.
