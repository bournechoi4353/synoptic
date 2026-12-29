"""Compare two exports against hand-labeled robot positions."""

import argparse
import csv
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

from . import adapters
from .contract import require, validate, verify_video
from .evaluate import compare


def load(points):
    result = sorted((p for p in points if p), key=lambda p: (p.frame, p.track))
    require(len({(p.frame, p.track) for p in result}) == len(result), "duplicate track/frame")
    return result


def fingerprint(path):
    # Same file identifier used by the ground-truth annotation tool.
    with path.open("rb") as stream:
        prefix = hashlib.sha1(stream.read(4 * 1024 * 1024)).hexdigest()[:16]
    return f"{path.stat().st_size}:{prefix}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("match", type=Path)
    parser.add_argument("--truth", type=Path, required=True, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--crabbots", type=Path, required=True)
    parser.add_argument("--crabbots-video", type=Path, required=True, help="original input video")
    parser.add_argument("--parallax", type=Path, required=True)
    args = parser.parse_args()
    try:
        match = json.loads(args.match.read_bytes())
        validate(match)
        video_id = fingerprint(args.crabbots_video)
        verify_video(match, {"fingerprint": video_id})
        metadata = args.crabbots.with_name("run_meta.json")
        inputs = [args.match, args.crabbots, args.parallax, *args.truth]
        if metadata.exists():
            meta = json.loads(metadata.read_bytes())
            require(meta["match_key"] == match["match_key"] and meta["space"] == "field"
                    and meta["schedule"] == match["alliances"]
                    and Path(meta["video"].replace("\\", "/")).name == args.crabbots_video.name,
                    "Crabbots run metadata mismatch")
            inputs.append(metadata)
        export = json.loads(args.parallax.read_bytes())
        runs = {"crabbots": load(adapters.crabbots(match, args.crabbots)),
                "parallax": load(adapters.parallax(match, export))}
        truth = load(p for path in args.truth for p in adapters.truth(match, path))
        report = compare(truth, runs)
        result = dict(schema_version=1, match=match, scores=report,
                      crabbots_video=video_id, parallax_format=export["schema"],
                      inputs=[dict(file=p.name, sha256=hashlib.sha256(p.read_bytes()).hexdigest())
                              for p in inputs], truth_teams=sorted({p.team for p in truth}),
                      runs={k: [asdict(p) for p in v] for k, v in runs.items()})
        encoded = json.dumps(result, allow_nan=False)
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(encoded)
        print(json.dumps(report, indent=2))
    except (ValueError, OSError, KeyError, TypeError, IndexError, AttributeError, csv.Error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
