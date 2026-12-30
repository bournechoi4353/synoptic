# Phase 1 · RTX 5080 baseline audit

The fresh two-second corner run scored **22,515 / 23,462 (95.96%)**
correct within 1 m, including estimates. The [historical `2 s` rows](../labeled-matches.csv)
scored **22,859 / 23,654 (96.64%)**. The difference is −0.68 percentage
points, **not a matched regression test**. All three recording hashes differ
and the new reference set has 192 fewer samples. See [setup notes](README.md).

## Scores

Each row pools counts, not match percentages. The four 1 m outcomes sum to
N. The last two columns count correct IDs on the same N after independently
matching at 0.5 m with estimates or at 1 m with only observed positions.

| Run | N | Correct 1 m | Wrong | Unnamed | Missed | Correct 0.5 m | Observed 1 m |
|---|---:|---:|---:|---:|---:|---:|---:|
| Historical main | 23,654 | 22,769 | 60 | 34 | 791 | 17,487 | 20,901 |
| Historical combined | 23,654 | 22,859 | 62 | 34 | 699 | 17,595 | 21,165 |
| Fresh main | 23,462 | 22,442 | 108 | 69 | 843 | 16,992 | 20,523 |
| Fresh combined | 23,462 | 22,515 | 113 | 69 | 765 | 16,959 | 20,801 |

Combined wrong-team samples rose from 0.26% to 0.48%. Correct within
0.5 m fell from 74.38% to 72.28%; observed-only correct within 1 m fell
from 89.48% to 88.66%. Historical counts for these last two metrics are
the CSV fractions multiplied by each match's N and rounded before pooling.

| Combined | Historical correct / N (1 m) | Fresh correct / N (1 m) | ΔN | Wrong old → fresh | Fresh unnamed / missed | Fresh 0.5 m | Fresh observed 1 m |
|---|---:|---:|---:|---:|---:|---:|---:|
| Curie QM8 | 6,929 / 7,483 | 6,822 / 7,458 | −25 | 51 → 70 | 42 / 524 | 5,260 | 5,923 |
| San Diego QM14 | 7,929 / 7,993 | 7,829 / 7,928 | −65 | 1 → 1 | 6 / 92 | 4,981 | 7,586 |
| Hopper QM45 | 8,001 / 8,178 | 7,864 / 8,076 | −102 | 10 → 42 | 21 / 149 | 6,718 | 7,292 |

**Within the fresh run**, main and combined share references. Corners
added 73 correct at 1 m (+82 Curie, 0 San Diego, −9 Hopper), added five
wrong IDs (all Curie), and reduced misses by 78. Observed correct rose by
278 but correct at 0.5 m fell by 33, including a loss of 35 on Hopper.
Hopper already had 42 wrong IDs on main alone. Historically corners added
90 correct and two wrong at 1 m. These are net counts, not individual
track corrections.

## What was measured

Source: worker `b29/<match>/nearest-analysis.json`, scored by
`local/b29nearest.py` using `combined-20261229`, Torch `2.11.0+cu128`,
RTX 5080, configuration SHA-256
`09187530e46aaca49ec47955c3b5e6986abc4f6cf8cef0257effced16526bcdc`.
The [historical manifest](../models.json) records RTX 5090 and Torch
`2.14.1+cu130`. Times and peak allocated MiB below are from `control`,
not end-to-end publication times or process-wide memory peaks.

| Match | Fresh video SHA-256 | Seconds | Peak MiB |
|---|---|---:|---:|
| 2026cur_qm8 | `9bdce21173bec73c53bd4207e09842da002ef70a0fc72ffc2555dca92b16aa08` | 1516.22 | 3437 |
| 2026casnd_qm14 | `62533be41dd3c1d288167532ba8b775ca6b54a868f0f45bcde25df01e0524ab2` | 842.72 | 3426 |
| 2026hop_qm45 | `a934ca7e4ff1e9e2b5fc6e9c9daaa87c5d59293cec5daef39e57fd8e0c9dc66d` | 882.09 | 3428 |

- The scorer checked each local video against its request and cached
  10 Hz grid configuration. Only Curie passed an explicit aligned-encode
  and phase-grid check. For the other two it used video metadata from the
  first label file and checked frame count and FPS against inference.
  `approved_encode=false` means alignment was not independently established,
  not that a timing error was measured.
- N counts visible, located team references, not six robots per tick or
  just successful detections. The [reference lookup](../../../synoptic/video_benchmark.py)
  takes the nearest annotation within two source frames before checking
  visibility. Curie has five labeled teams, the others six. The scorer takes
  one nearest prediction frame within ±3 frames, earlier on ties, then
  filters for observed-only scoring. Adjacent ticks can reuse a frame.
  [Spatial assignment](../../../synoptic/evaluate.py) is one-to-one before
  checking names; unmatched references remain misses.
- The historical CSV does not identify individual reference frames.
  The N differences are not detector misses, and their exact cause cannot
  be inferred from totals. For a paired comparison, verify alignment and
  rescore both runs on identical team/frame references and prediction
  windows. These are development matches used to select the corner rule,
  not blind release evidence or a test of QM7 recovery.
