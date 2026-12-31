# The camera check on these matches

Made by AI agents, not checked by a person. The limits were written down before
the first test and not changed.

`--check-camera` compares the main camera of Crabbots with the one of Parallax
(`b61fe30a`) and follows it through the match. "Off" is the middle distance at
the marked robots, in metres.

| Match | First camera off | In use off | Parallax off | Verdict |
|---|---:|---:|---:|---|
| 2026ausc_qm30 | 0.03 | 0.03 | 0.12 | confirmed |
| 2026brsp_qm29 | 0.05 | 0.02 | 0.14 | confirmed |
| 2026cnsh_qm27 | 0.04 | 0.03 | 0.06 | confirmed |
| 2026cosp_qm28 | 0.08 | 0.06 | 0.03 | confirmed |
| 2026ctwat_qm54 | 0.04 | 0.03 | 0.03 | confirmed |
| 2026gagai_qm5 | 0.03 | 0.02 | 0.04 | confirmed |
| 2026inmis_qm61 | 0.03 | 0.02 | 0.20 | look at it |
| 2026isde2_qm44 | 0.20 | 0.20 | 0.24 | confirmed |
| 2026mibro_qm58 | 0.07 | 0.04 | 0.18 | look at it |
| 2026ncpem_qm17 | 0.04 | 0.04 | 0.11 | confirmed |
| 2026njski_qm1 | 0.09 | 0.06 | 0.99 | look at it |
| 2026orwil_qm18 | 0.10 | 0.09 | 0.18 | confirmed |
| 2026qcmo_qm5 | 0.05 | 0.04 | 0.08 | confirmed |
| 2026schop_qm27 | 0.04 | 0.04 | 0.06 | confirmed |
| 2026tuis5_qm11 | 0.13 | 0.02 | 0.02 | confirmed |
| 2026vache_qm20 | 0.03 | 0.04 | none | look at it |

- **The camera in use was right in all 16.** The AprilTag search repaired Turkey,
  where 19 % of the robots were over 0.5 m off before it.
- **Of the 4 to look at,** Parallax was wrong once and found no camera once. In
  Indiana and Michigan it bends away at the field ends.
- **Cameras made wrong on purpose:** all 170 were noticed when the other camera
  was sound. When both had exactly the same error, 176 of 179 were confirmed.
- **Four more matches:** two confirmed, two to look at. One of these, from 2025,
  really was 0.5 m off. It was noticed because Parallax found no camera there.

## A camera that moves

The main picture was moved 70 seconds into three matches, by shifting and
zooming the picture. A camera that is really pushed was not tested.

| Match | Move | Robots off after it | Verdict |
|---|---|---:|---|
| 2026cnsh_qm27, side views below | small / medium / large | 0.11 / 0.84 / 2.95 | confirmed / from 1:32 / from 1:32 |
| 2026gagai_qm5, side views above | small / medium / large | 0.02 / 1.09 / 3.73 | look at it / from 1:20 / from 1:20 |
| 2026ncpem_qm17, one picture | small / medium / large | 0.18 / 0.06 / 0.06 | confirmed / look at it / look at it |

- **With side views on the screen the tracker did not follow the move.** Its
  correction compares the whole screen, and the side views stand still.
- **No false alarm** about a moved camera on the 16 unchanged matches.
- The three "look at it" without a time come from the comparison with Parallax.
  The robots were right there.
