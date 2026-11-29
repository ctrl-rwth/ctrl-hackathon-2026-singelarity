# Loop slide for the approach deck

An animated slide for the "Slab Grasp Deck" (Claude Slides): the real world (G1, tray, slab) is seen by
every sensor at its real rate, the streams are fused into one world model, and the harness (Claude + tools)
asks the world model through perception tools and acts on the world through primitive tools. Three
turns play in a 12 s loop: 9 cm too far, pull, press, seated.

![preview](loop-preview.gif)

## Add it to the deck

| file | goes to |
|---|---|
| `loop.html` | new slide file `project/slides/loop.html` (slide id `loop`, speaker notes included) |
| `deck-css-addition.css` | append to the end of `project/deck.css` |

Then add `"loop"` to `order` in `project/deck.json`, right after `"localize"`.

Easiest: open the deck, use its **Ask Claude** box and paste this:

> Add a new slide from https://github.com/dweprinz/ctrl-hackathon-singelarity/tree/slides/loop-animation/assets/slides/loop :
> `loop.html` becomes `project/slides/loop.html` (place it after `localize` in `order`), and append
> `deck-css-addition.css` to `project/deck.css`. Keep both files exactly as they are.

The motion plays in the web presenter; PDF and PowerPoint exports show a still frame.
