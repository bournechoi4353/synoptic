# What stopped automatic setup on two district broadcasts

Vision Scout (`1825f53`) could not start on either video. It refused both
because it did not know the screen layout. After that was described by hand,
its automatic camera was wrong for Texas and missing for Michigan. The help
came from the same AI agent that made the marks, doing what a person would do.

These are facts from one tool and two videos. Synoptic itself was not tested.

## Screen layout

| | What the tool knew | Texas 2025 | Michigan 2026 |
|---|---|---|---|
| Field picture | rows 0–539 of the frame, a sharp edge at row 540 | rows 256–715 | whole frame, field in about rows 640–960 |
| Below the field | two close-ups of the hubs | two side views and a panel | captions and the event name |
| Score bar | small, over the close-ups | large, rows 0–255 | large, rows 0–255 |
| Blue alliance in the bar | right | **left** | **left** |
| Drawn over the field | nothing | panel with slides, columns 635–1285 from row 645 | live captions, about columns 500–1440 from row 920 |
| Drawn above the field | nothing | nothing | second video, columns 668–1252, rows 256–585 |

The tool also had a list of other known layouts. It held this same large bar,
once for a full-frame camera but with red on the left, and once with blue on
the left but with a field picture 20 rows taller and a colored strip below.
**Each part was known. The combination was not.**

**Given by hand:** the first row of the field picture, the rows it fills, the
type of bar, blue on the left, and that there are no usable side views. With
these five values, team numbers and match clock were read correctly on both.

Things drawn over the field cost robots, not only setup. In Texas the panel hid
robot 231 in the last four marked moments. In Michigan the captions and the
people in front of them cover part of the near side of the field.

## Camera

| | Texas 2025 | Michigan 2026 |
|---|---|---|
| Automatic result | accepted, **clearly wrong** | none, too few points |
| Tags read by the tool | 1 of the 6 that can be seen | not enough for a camera |
| Automatic camera | 14.7 m outside the field, 7.6 m high | – |
| Camera that fits the field | 2.1 m outside the field, 3.7 m high, wide lens | 14.8 m outside the field, 8.2 m high |
| Given by hand | third try: 6 tag centers, 8 reef base corners, 4 points on the far floor edge, 2 on the middle line | 8 tag centers, first try |

**A small pixel error did not mean a good camera.** The wrong Texas camera had
an error of 1.1 pixels and passed every automatic check. It used 16 points: the
four corners of one tag and 12 points on lines. Drawn on the picture, its floor
grid ran diagonally across the field. Six tag centers added by hand gave a
second wrong camera, 10.5 m outside the field, with an error of 1.4 pixels.
Points on the floor, spread over the field, fixed it.

**The true Texas camera is unusual for the tool.** It is 6.1 m from the middle
of the field. The tool refuses cameras nearer than 6.0 m, and its notes give
12.8 to 22 m for the cameras it was built on.

**Crabbots' camera key points (v3b) helped on one of the two:**

- **Michigan** — the tag points alone gave a camera that Vision Scout accepted,
  as good at the walls as the one from hand marks (0.11 m at most).
- **Texas** — two of the tags it named were in the score bar, not on the field.
  Without them, only two usable tags were left and the camera was refused.

## What could make this work without a person

These are ideas that follow from the two cases. None was tested.

1. **Find the parts separately**: score bar, its colors from left to right,
   field picture, and what is drawn over it. Do not match whole known layouts.
2. **Mask graphics before looking for tags, robots or key points.** Drop every
   point that falls in the bar.
3. **Refuse a camera whose points are few or close together**, however small
   its pixel error is. Ask for points in all four quarters of the field.
4. **Test the camera on something it was not fitted to**: the far floor edge,
   the middle line, or the near guardrail. In Texas the near guardrail was not
   used for the final fit and fell in the right place.
5. **Use known floor shapes, not only tags**, when the camera is close and low.
6. **Stop and say why** when these checks fail. A wrong camera costs more than
   a missing one, because everything after it looks normal.

The final cameras are in [cameras.json](cameras.json), so another automatic
setup can be compared with them.
