# Phase 2 · Curie QM7 identity audit

**Keep recovery + S4 crossings experimental.** The RTX 5080 replay withheld
three suspect corner measurements and added no measurements or corrected
names. Leave the three samples missing rather than crediting either team.
QM7 has no full trajectory labels; this is a coverage comparison, not an
accuracy result.

## What changed

Compared `analysis.json`, `{control-,}observations.json` and the corresponding
`*-paths.json` in `b29/2026cur_qm7` (video SHA-256 prefix `391d36ab47f7`,
combined-20261229 config prefix `09187530e46a`). Both share the same 60 fps
clock, cascade metrics and two-second gap-fill settings, calibration and
counts. Only elapsed time differs in the corner-fill summaries.

| Run | Observations | Named robots in paths | Unnamed | Reported seconds |
|---|---:|---:|---:|---:|
| Control | 7,248 | 7,180 | 68 | 1,149.16 |
| Recovery + S4 | 7,245 | 7,177 | 68 | 3,730.92 |

Removing just these `corner_left` rows for blue **11318**, track `4`, from
control reproduces the experimental observation list exactly, including order.
Removing the corresponding robots also reproduces all 1,600 path ticks,
including evidence. Each removed control vote had identity confidence 1.0
and published as 11318.

| Frame | Tick | Play time (s) | Field (x, y) m | Detection confidence |
|---:|---:|---:|---:|---:|
| 2170 | 254 | 25.417 | 3.617, 5.693 | 0.874 |
| 2176 | 255 | 25.517 | 3.524, 5.815 | 0.830 |
| 2182 | 256 | 25.617 | 3.460, 5.901 | 0.896 |

## Why the rows disappear

The experiment reports 27 crossing windows and 824 decisions: 807
`keep_main`, 3 `keep_corner`, 11 `unconfirmed` loss candidates and 3
`withhold_corner`. No swaps, reassignments or recoveries. In
[`crossings.resolve`](../../../synoptic/crossings.py), withholding restores
the underlying estimate if present or removes the corner row.
[`fusion.normalize`](../../../synoptic/fusion.py) exports only observed
points. Thus all three losses precede publication; none is a rejected
workspace vote.

The geometry supports caution. The first sample is 2.238 m from the previous
11318 corner sighting at frame 2158, beyond the S4 lane link limit of 1.45 m
for 0.2 s. The last is 2.174 m from the next 11318 main sighting at 2200,
but only 0.052 m from the 9023 left-corner sighting at 2206. Frames 2176 and
2182 meet the same-camera handoff gate with 2206 (within 1 m and 0.5 s);
2170 is **0.6 s** earlier, outside that gate but inside sequence context.
The control has no measured 9023 at the three ticks, so there is no observed
pair to swap. An absent observation does not establish an eligible estimate
for reassignment.

`recovery.json` identifies frame 2170 as a crossing and the other two as
handoffs. All three had no accepted bumper vote and a contrary S4 claim
for 9023. `crossings.json` confirms a seven-frame left-corner lane ending
at 2224 (three 11318, four 9023); similarity on the disputed segment was
0.774 for 9023 versus 0.296 for 11318. Replaying gap integration before
recovery found **no 9023 slot**, measured or estimated, at any of the
three frames. Neither swap nor reassignment was possible. Withholding is
therefore expected, not evidence that 9023 was the true identity.

## Historical handoff and remaining gaps

The [historical six lost votes](../curie-handoff.csv) are **not reproduced**.
Both runs publish 9023 at 4318. Its last corner sighting is 4324 before
returning on main at 4384; 11318 disappears after 4330 until 4432. At
4342, 4348, 4354, 4360, 4366 and 4372 (ticks 616–621), **7028 on main is
the only blue observation** in both exports. There is no unnamed blue
position or competing view to adjudicate. The two `analysis.json` audit
lists are identical. This run cannot validate publication of a corrected
identity; replay the original encounter with its source evidence before
claiming a fix.

Team 11304's last named observation in both runs is frame 5194 (75.817 s
of 160 s play). Recovery leaves that tail unresolved. Of the extra 2,581.77 s
reported for recovery, 2,413.25 s were uncached Parallax processing, not S4
alone. Keep the control as default pending demonstrated identity or coverage
gains on matched inputs.
