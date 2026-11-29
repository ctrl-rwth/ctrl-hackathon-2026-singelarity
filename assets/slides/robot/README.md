# Robot results slide for the approach deck

One still slide, meant to follow the loop slide (`loop`): the pull + press loop as it ran on the real G1 on 29 Nov,
four side-camera frames and the camera's before/after numbers. Images are embedded in `robot.html`, so it is
self-contained. The separate JPEGs here are the same crops, for reuse.

| file | goes to |
|---|---|
| `robot.html` | new slide file `project/slides/robot.html` (slide id `robot`, speaker notes included) |
| `deck-css-addition.css` | append to the end of `project/deck.css` |

Then add `"robot"` to `order` in `project/deck.json`, right after `"loop"`.

Or paste into the deck's **Ask Claude** box:

> Add a new slide from https://github.com/dweprinz/ctrl-hackathon-singelarity/tree/slides/robot-results/assets/slides/robot :
> `robot.html` becomes `project/slides/robot.html` (place it after `loop` in `order`), and append
> `deck-css-addition.css` to `project/deck.css`. Keep both files exactly as they are.

Numbers (GM461 side camera, harness episode `20261129-121851_robot`). Pulls (start → after 3 pulls): offset
10.7 → 0.7 cm, turn 13° → 0°. Press (after the pulls → after one press): near edge, highest point above the rim
+4.5 → +0.6 cm (flush, −0.4 to +0.6), cavity at seated height 14 → 50 %; the highest point overall is still 5.5 cm
proud after the press. Note: the loop slide's
labels (9 → 2.5 cm, "seated, +0.3 cm") are not these robot numbers.
