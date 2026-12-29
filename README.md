# Ground Control Labs

Experiments from [Ground Control](https://github.com/jaymunshi/ground-control). They run on their own and aren't part of the plugin.

**First up, video tagging for American football:** rings under the players, colored by team. It runs on one laptop CPU thread, with no GPU and no LLM.

![Rings under the players at a kickoff, white for one team and orange for the other](sample/demo.gif)

These are experiments, not finished products. This repo was called `american-football-tag` before, and old links still work.

## Video tagging

| | What it does | Status |
|---|---|---|
| American football | Rings under the players, colored by team | **In this repo** |
| Soccer | Follows the ball | Prototype, not in this repo yet |
| Film | Names the characters, learned from captioned stills | Prototype, not in this repo yet |
| Shop floor | Points staff to a hand movement worth checking | Research only: no better than chance on real thefts |

Everything below is about the football tagger.

## Try the football tagger

Tested on Windows 11 with Python 3.12.

    pip install -r requirements.txt
    python record.py sample/kickoff.mp4 tagged.mp4 --small

That makes the clip above, in about a minute. The player model (YOLO26 pose, nano, 7.5 MB) downloads on first use.

With your own video:

    python record.py play.mp4 tagged.mp4
    python live.py play.mp4

- `record.py` saves a tagged video. Add `--small` when players are small in the picture, like in the sample. Leave it off for closer shots, where it finds fewer players.
- `live.py` tags the play while it plays at full speed, shown 0.6 seconds late. It has no `--small`, so it needs a closer shot than the sample.

Use one play at a time, with no cuts, and with one light and one dark team. Only use footage you have the rights to.

## How well it works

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

The sample is cut from [All Hands Update: Army vs Navy](https://commons.wikimedia.org/wiki/File:All_Hands_Update-_Army_vs_Navy.webm) (2016) by Daniel Zaborowski, US Navy, public domain. The appearance of U.S. Department of Defense (DoD) visual information does not imply or constitute DoD endorsement.
