"""Pinned weights for the two reference pipelines. Never import model code here."""

import argparse
import hashlib
import subprocess
import urllib.request
from pathlib import Path
from tempfile import NamedTemporaryFile

from .contract import require


PARALLAX_REV = "b61fe30a02f2fde8a9a978e82875128d78450127"
CRABBOTS_REV = "903736e358d844af94cfd503fc7ede677021e43b"
KEYPOINT_MODEL = "data/teacher/models/field_keypoints_2026.pt"
PARALLAX = {
    KEYPOINT_MODEL: "1d50923c8f2352f280e8655d637caa706ff65efa44bb65493995431374b8b8f0",
    "runs/train/det_v5_yolo26l_1280/weights/best.pt": "be5f2624a0b4ab5c28df8b74dbd1d4fe0b01e6c0c18ed12fc2af069166a69c2d",
    "runs/train/det_v5_rtdetrl_1024/weights/best.pt": "c8813cef6e1123b37b21952ef69ff7cd2ccffe1e9ff2383953c16cbfa3489137",
    "runs/train/frc_bumpers_2026cur_v3/weights/best.pt": "b5b5d03c3006800322bc25e77ee3c48c4cf7837f448198353f0b5a3c53ca70c5",
    "data/teacher/models/s1_digits.pt": "4e31dce0ac203a8fa682b55fe120a65d6df595a7e796cd738b8927d493cd5fc0",
    "data/teacher/models/s4_embedder.pt": "c84cb574ab087c8d90647e342ef9753a5bb1a17b35f0c77a1039ec315ceed0fc",
}
CRABBOTS = {
    "detector/vH2/best.pt": "33cc59773f268bedf599256508ceeabe50a50ac2822eb8228a717cbf112e80bd",
    "detector/vA0/best.pt": "24d2600478109a7d790a70bfbcf0ae4ded7f6c361489700f7ce03907f56b2df0",
    "keypoints/v3b/best.pt": "917f5b8cac87f81c333650dca81e2177ac4dfaa604b7243ddacd41467c4334f6",
    "appearance/v2/best.pt": "8dd7c76dd2df037bd5087bd40dd41560ec2309ec64ca9dfe543cf39512221cc5",
    "ocr/v6/model.safetensors": "c80cf034fd724601a5738db8cb892db6c5af9b47466a9373e933c5a97fb70583",
    "person/best.pt": "d57f131d8cec1f7af42de04cf6e2807ee46a1cbff5d56cc07a52c4478bb24e05",
}


COMBINED = "combined-20261229"
# Public checkpoint revision 340fade. Never silently mix these with V21 pins.
COMBINED_MODELS = {
    **CRABBOTS,
    "detector/vH2/best.pt": "64adab877b8d30b321a78dff91ac9ef99ab786211053437f73e8d4cd6ffb51aa",
    "detector/vA0/best.pt": "c4601eb4bcb0fb5b8cb90039390bc9ad967996daec7d95495fda8b1a064e4933",
    "keypoints/v3b/best.pt": "151cf1cfcd86cbe471d6923b62a5ee5cd97902bc86e58f6806505741464cb6e3",
}

def main_pins(profile):
    require(profile in (None, COMBINED), "unknown checkpoint profile")
    return COMBINED_MODELS if profile else CRABBOTS

def verify_checkout(root, expected):
    git = ["git", "-C", str(root)]
    head = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    require(head == expected, f"wrong checkout revision: {root}")
    changes = subprocess.check_output([*git, "diff", "--name-only", "HEAD", "--",
                                       "*.py", "*.yaml", "*.yml"])
    require(not changes, f"modified pipeline source or configuration: {root}")

def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify(root, pins, fetch=False):
    for name, expected in pins.items():
        path = root / name
        pointer = (fetch and path.is_file() and path.stat().st_size < 256 and
                   path.read_bytes().splitlines()[:2] == [
                       b"version https://git-lfs.github.com/spec/v1",
                       f"oid sha256:{expected}".encode()])
        if fetch and (not path.exists() or pointer):
            require(PARALLAX.get(name) == expected, "not a pinned Parallax checkpoint")
            url = f"https://media.githubusercontent.com/media/Paradox2102/frc-vision-scorer/{PARALLAX_REV}/{name}"
            path.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
                pending = Path(tmp.name)
            try:
                with urllib.request.urlopen(url, timeout=60) as source, pending.open("wb") as out:
                    for block in iter(lambda: source.read(1024 * 1024), b""):
                        out.write(block)
                require(sha256(pending) == expected, f"download hash mismatch: {name}")
                pending.replace(path)
            finally:
                pending.unlink(missing_ok=True)
        require(sha256(path) == expected, f"checkpoint hash mismatch: {name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("crabbots_models", type=Path)
    parser.add_argument("parallax_root", type=Path)
    parser.add_argument("--fetch-parallax", action="store_true")
    parser.add_argument("--combined-20261229", action="store_const", const=COMBINED, dest="profile")
    args = parser.parse_args()
    verify(args.crabbots_models, main_pins(args.profile))
    verify(args.parallax_root, PARALLAX, args.fetch_parallax)
    print("Verified both checkpoint sets")
