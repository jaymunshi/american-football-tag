# Ground Control Labs

![A college touchdown with TV-style graphics: routes, scrimmage and goal lines, a glow on the receiver, the pass arc and a score bar](sample/graphics.gif)

*A fan video from the stands with [broadcast-style graphics](#broadcast-style-graphics-prototype) added. AI tracks the players on a GPU; a person marks the field and the pass, repairs some rings and types in the score. [Full quality](https://langfin.ai/#videotagging).*

Experiments from [Ground Control](https://github.com/jaymunshi/ground-control). They run on their own and aren't part of the plugin.

**First up, video tagging for American football:** rings under the players, colored by team. It runs on one laptop CPU thread, with no GPU and no LLM.

![Rings under the players at a kickoff, white for one team and orange for the other](sample/demo.gif)

These are experiments, not finished products. This repo was called `american-football-tag` before, and old links still work.

## Video tagging

| | What it does | Status |
|---|---|---|
| American football | Rings under the players, colored by team | **In this repo** |
| Football graphics | Arrows, first-down line, score bar and more on a recorded play | **In this repo**, prototype, needs setup by hand |
| Soccer | Follows the ball | Prototype, not in this repo yet |
| Film | Names the characters, learned from captioned stills | Prototype, not in this repo yet |
| Shop floor | Points staff to a hand movement worth checking | Research only: no better than chance on real thefts |

Everything below is about football.

## Try the football tagger

Tested on Windows 11 with Python 3.12.

    pip install -r requirements.txt
    python record.py sample/kickoff.mp4 tagged.mp4 --small

That makes the clip above, in about a minute. The player model (YOLO26 pose, nano, 7.5 MB) downloads on first use.

With your own video:

    python record.py play.mp4 tagged.mp4
    python live.py play.mp4

- `record.py` saves a tagged video. Add `--small` when players are small in the picture, like in the sample. Leave it off for closer shots, where it finds fewer players.
- With a GPU, `record.py` picks a bigger model (YOLO26x) that finds more far players. The scores below are for the small one. To get the small one on any PC, add `--model yolo26n-pose.pt --device cpu`.
- `live.py` tags the play while it plays at full speed, shown 0.6 seconds late. It has no `--small`, so it needs a closer shot than the sample.

Use one play at a time, with no cuts, and with one light and one dark team. Only use footage you have the rights to.

## Broadcast-style graphics (prototype)

For recorded plays: rings that lie on the grass, an arrow for where each player runs next, scrimmage and first-down lines, a score bar, a spotlight on the receiver, and a pass arc. [Watch two finished plays](https://langfin.ai/#videotagging).

**It is not one click.** Each play needed the field lines marked on one picture, the throw and catch typed in, and wrong rings removed by hand.

    python graphics.py play.mp4 rings.mp4 --points play.json --tracks play.pkl
    python fixup.py play.mp4 --tracks play.pkl
    python full.py play.mp4 final.mp4 --points play.json --tracks play.pkl --fixes play_fixes.json --scrimmage 36 --first 46

| File | What it does |
|---|---|
| `graphics.py` | Finds and follows the players, draws rings and trails, and saves the tracks for the other scripts |
| `madden.py` | Freezes the play, draws each route, then plays it with arrows |
| `firstdown.py` | Follows the field from a few marked points and paints the lines. The top of the file explains `play.json` |
| `fieldlines.py` | Tries to find the field lines with nothing marked. Early draft, see below |
| `fixup.py` | A page on your own PC to hide a referee, swap a team or add a missed player |
| `full.py` | Everything in one video. `--effects` adds the score bar, spotlight and pass arc from a plan file, explained in `effects.py` |
| `topdown.py` | A coach's board: the film beside the field seen from above. Early draft |

Good to know:

- Plan on a GPU. `full.py` and `firstdown.py` use the first one unless you add `--device cpu`, which is slow.
- With no hand fixes, on two college plays and five pictures each, a rough count by eye found rings on about 44 of 56 players in one and 52 of 105 in the other. Those plays were later used for tuning.
- `--points auto` in `graphics.py` tries to find the field lines by itself. It worked on two wide shots that were also used to build it, within about 2 yards. On the four clips it had never seen, it found nothing. When it isn't sure it says so and goes by the grass instead. It doesn't know which yard line is which, so mark the points by hand for a first-down line.
- Referees are left out when their stripes are easy to see. In bright sun or far away they can still get a ring.
- The arrows are the real tracked paths, so they only work on a recorded play. The pass arc is worked out from the flight time, not measured.
- If the teams come out mixed, try `--shirts color` in `graphics.py`. It helped on two plays and hurt on two.
- The plan file can also zoom in on the play like a TV camera and keep the lines behind things such as a camera box. Zooming makes the picture softer, because it enlarges part of the video.
- `effects.py` uses a font that comes with Windows.
- Only open track files (`.pkl`) that you made yourself. Python can run code hidden in them.

## How well the tagger works

Scored against hand marks on **one** broadcast play: 275 player positions in 23 pictures. That play was also used while building it, so expect lower scores on other video.

| | Players found | Right team, of those found |
|---|---|---|
| Recorded | 84% | 91% |
| Live, 0.6 s delay | 82-83% | 89-90% |
| Live, no delay | 69-74% | 84-88% |

The sample is from a different game. It has no hand marks, but in six pictures checked by eye roughly 85 to 90% of players had a ring, all in the right team color. `--small` was added because of this clip.

A 10-second play takes about 45 seconds to tag on a laptop, or about 2 minutes with `--small`. Live, the detector manages about 7 pictures a second, and the rest is filled in.

## Known problems

- Pile-ups: hidden players are missed, and rings can land on the wrong player.
- Some rings get the wrong team color, mostly where players overlap.
- Referees, and sometimes people on the sideline, get a ring too.
- It doesn't track the ball or read shirt numbers.
- Two teams in similar colors won't work.

## How it works

1. A small pose model finds people. Anyone not standing on the field's own color is dropped.
2. Camera movement is measured on every picture, so rings stay put when the camera pans.
3. People are linked from picture to picture by position and speed.
4. Shirt colors are split into two groups, which gives the teams.

Built with Claude.

## License

The code is AGPL-3.0, because it uses [Ultralytics](https://github.com/ultralytics/ultralytics), which is AGPL-3.0.

The animation at the top is made from [Southern Methodist University vs. Louisville 2025 touchdown pass](https://commons.wikimedia.org/wiki/File:Southern_Methodist_University_vs._Louisville_2025_touchdown_pass.webm) by OutlawRun, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). We cut and zoomed it and added graphics; `sample/graphics.gif` is shared under the same license. Neither school endorses it.

The sample is cut from [All Hands Update: Army vs Navy](https://commons.wikimedia.org/wiki/File:All_Hands_Update-_Army_vs_Navy.webm) (2016) by Daniel Zaborowski, US Navy, public domain. The appearance of U.S. Department of Defense (DoD) visual information does not imply or constitute DoD endorsement.
