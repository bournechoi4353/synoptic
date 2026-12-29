"""S1-first bumper OCR and S4 appearance for the isolated Crabbots worker."""

from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from math import exp, isfinite, log
import sys
import time
from unittest.mock import patch

from .contract import require
from .models import PARALLAX, PARALLAX_REV, verify

S1 = "data/teacher/models/s1_digits.pt"
S4 = "data/teacher/models/s4_embedder.pt"
CHECKPOINTS = {name: PARALLAX[name] for name in (S1, S4)}
MIN_SEQUENCE = 0.50
MIN_POSTERIOR = 0.98


def profile(v2_planning=False):
    result = dict(revision=PARALLAX_REV, models=CHECKPOINTS, min_sequence=MIN_SEQUENCE,
                  min_posterior=MIN_POSTERIOR, fallback="v6", appearance="S4")
    if v2_planning:
        result["planning"] = "v2"
    return result


def confident_read(teams, scores):
    """Return Crabbots evidence or defer. A clear winner among poor reads is unsafe."""
    require(len(teams) == len(scores) == 3, "expected three alliance candidates")
    values = [float(x) for x in scores]
    if not all(isfinite(x) and x <= 0 for x in values):
        return None
    best = max(values)
    if best < log(MIN_SEQUENCE):
        return None
    weights = [exp(x - best) for x in values]
    total = sum(weights)
    if 1 / total < MIN_POSTERIOR:
        return None
    # Match v6's per-token quality, including the end-of-number token.
    quality = exp(best / (len(teams[values.index(best)]) + 1))
    return [w / total for w in weights], quality


@dataclass
class Metrics:
    crops: int = 0
    accepted: int = 0
    fallback: int = 0
    batches: int = 0
    fallback_batches: int = 0
    s1_seconds: float = 0.
    v6_seconds: float = 0.
    s4_seconds: float = 0.
    embeddings: int = 0
    v2_seconds: float = 0.
    v2_embeddings: int = 0


class CascadeReader:
    def __init__(self, s1, v6, metrics):
        self.s1, self.v6, self.metrics = s1, v6, metrics

    def score_batch(self, crops, candidates, alliances=None):
        require(len(crops) == len(candidates) and
                (alliances is None or len(crops) == len(alliances)), "inconsistent crop batch")
        if not crops:
            return []
        started = time.perf_counter()
        rosters = [list(map(str, group)) for group in candidates]
        order, scores, _ = self.s1.scores(crops, rosters)
        require(order == rosters and len(scores) == len(crops), "S1 roster or batch mismatch")
        results = [confident_read(group, row) for group, row in zip(rosters, scores)]
        pending = [i for i, result in enumerate(results) if result is None]
        self.metrics.s1_seconds += time.perf_counter() - started
        if pending:
            started = time.perf_counter()
            fallback = self.v6.score_batch(
                [crops[i] for i in pending], [candidates[i] for i in pending],
                None if alliances is None else [alliances[i] for i in pending])
            require(len(fallback) == len(pending), "v6 batch mismatch")
            for i, result in zip(pending, fallback):
                results[i] = result
            self.metrics.v6_seconds += time.perf_counter() - started
            self.metrics.fallback_batches += 1
        self.metrics.batches += 1
        self.metrics.crops += len(crops)
        self.metrics.accepted += len(crops) - len(pending)
        self.metrics.fallback += len(pending)
        return results


def _v2_planner(pipeline, stats):
    """Save Crabbots' native crop and model before installing the S4 factories."""
    first_pass = pipeline._first_pass
    picture = pipeline.robot_picture
    native = pipeline.Embedder

    def plan(cfg, field, feed, embedder, expected):
        # Only planning observations get v2 vectors. The second pass constructs
        # its own identity features from the original video using S4.
        model = native(cfg.data / "models/appearance/v2/best.pt")

        def embed(pictures):
            started = time.perf_counter()
            vectors = model(pictures)
            stats.v2_seconds += time.perf_counter() - started
            stats.v2_embeddings += len(pictures)
            return vectors

        with patch.object(pipeline, "robot_picture", picture):
            return first_pass(cfg, field, feed, embed, expected)

    return patch.object(pipeline, "_first_pass", plan)


@contextmanager
def install(pipeline, root, v2_planning=False):
    """Override the worker's local factories only for this one match."""
    verify(root, CHECKPOINTS)
    sys.path.insert(0, str(root))
    try:
        from web.students import s4_embedder as s4
        from web.students.digit_reader import DigitReader
        import numpy as np

        stats = Metrics()
        original_reader = pipeline.load_reader

        def load_reader(directory):
            require(directory.name == "v6", "cascade requires the v6 fallback reader")
            v6 = original_reader(directory)
            require(v6 is not None, "missing v6 reader")
            return CascadeReader(DigitReader(root / S1, device="cuda"), v6, stats)

        def robot_picture(image, box):
            # S4 letterboxes internally. Give it its native padded BGR crop.
            x, y, u, v = s4.pad_box(box, s4.ROBOT_PAD, image.shape[1], image.shape[0])
            return image[y:v, x:u] if u > x and v > y else None

        def embedder(_weights):
            with patch.object(s4, "BACKBONE", s4.BACKBONE.removeprefix("timm/")):
                model = s4.S4Embedder(root / S4, device="cuda")

            def embed(pictures):
                started = time.perf_counter()
                vectors = model.embed_crops(pictures)
                norms = np.linalg.norm(vectors, axis=1, keepdims=True)
                require(len(vectors) == len(pictures) and np.isfinite(norms).all()
                        and (norms > 0).all(), "invalid S4 features")
                stats.s4_seconds += time.perf_counter() - started
                stats.embeddings += len(pictures)
                return vectors / norms

            return embed

        planner = _v2_planner(pipeline, stats) if v2_planning else nullcontext()
        with planner, patch.object(pipeline, "load_reader", load_reader), \
                patch.object(pipeline, "Embedder", embedder), \
                patch.object(pipeline, "robot_picture", robot_picture):
            yield stats
    finally:
        sys.path.remove(str(root))
