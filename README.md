# KengGo

[**Play KengGo**](https://kenggo.bjlkeng.io/) · [Player guide](web/README.md) · [How the model was trained](reports/e2_rank_gap_scratch_2026-12-13.md) · [MIT license](LICENSE)

KengGo is a 19×19 Go opponent that runs entirely in your browser. It learned
to predict the moves people play from 18,213 games on the KGS Go Server.
Choose a level, try a different playing style, or pick up a game where you
left off. You can play without an account and take the game offline.

[![A game against KengGo at 6k after 64 moves, with the board, game controls and move history](docs/kenggo-play.png)](https://kenggo.bjlkeng.io/)

## Play a game

1. Open [kenggo.bjlkeng.io](https://kenggo.bjlkeng.io/) in a browser with
   hardware acceleration and WebGL 2. The first visit loads about 30 MB
   including both models.
2. Choose Black, White or Random. Try **12k** for an easier game and move
   toward **1k** for a harder one. **Calibrated search** adjusts to the
   level you choose.
3. Press **Start game**. As Black, you can also place your first stone
   directly on the board.

Open **Playing style** to try a different style or a fixed search rate.
Closing the options keeps your choice for that game. Open **Help** for
the rules, controls and scoring. On a phone, open **Menu** first.

Games are untimed and use Japanese rules with 6.5 komi. Select a move to
review it, undo a turn, or export an SGF game record to open in another Go
viewer. After two passes, check the suggested dead stones and territory if
the game asks for a manual count.

**History** saves games in this browser and estimates which KengGo level
you could beat about half the time. Scores and resignations count by default.
Each entry shows the level and playing style you used. Choose **Remove
from rank** to exclude a result without deleting the game. You can add
it back at any time. KengGo levels and estimates are approximate and
haven’t been verified against human ranks.

### Offline play and privacy

Your device chooses the moves and stores the games. Clearing site data
erases that history. Export any games you want to keep.

Open **About** and wait for **Ready offline** before disconnecting. You can
reopen the site offline or choose **Save offline copy** to download a
self-contained HTML file. The file has its own history. Play requires a
graphics processor that supports WebGL 2 in a worker, even offline.

## How KengGo chooses a move

KengGo looks at the board, the selected level and up to 16 recent moves.
Its move model assigns a probability to each legal choice, including pass.
The rules keep the full game history.

| Playing style | How the computer responds |
| --- | --- |
| **Varied** | Draws from the model’s probabilities on 40% of turns and plays the most likely move otherwise. |
| **Top move** | Always plays the most likely legal move. |
| **Search** | On selected turns, compares the positions after five or eight likely moves and picks the best estimated lead. A second model from KataGo evaluates those positions. |

The default **Calibrated search** setting changes how often KengGo searches,
plays the top move or samples from its predictions. For example, at 4k it
searches on 53% of turns, plays the top move on 41% and samples on 6%.
The [complete settings](reports/e4_step_tune_recipes_v1.csv) give the
mix for all 12 levels. A saved game keeps the settings it started with.

## Research status

The project asks how well a small model can predict human moves and how
to turn those predictions into an opponent with adjustable difficulty.
The browser uses one fixed model trained from scratch for 93,756 updates.
It does not train on your games.

- **Move prediction.** On 577 games held out of training, the model’s top
  choice matched the recorded move about 51% of the time. The
  [validation study](reports/e2_rank_gap_scratch_2026-12-13.md) gave each
  rank from 12k through 1d equal weight. We measure playing strength
  separately by playing games.
- **Difficulty.** We compared neighboring levels with each other and used
  KataGo Human SL as a rough benchmark. The [joint study](reports/e4_wide_search_2026-12-18.md)
  found more matchups near the targets, with uncertainty about the overall
  improvement. The game uses those proposed settings with a
  [follow-up adjustment at 4k](reports/e4_step_tune_2026-12-21.md).
  The step from 7k to 6k is still relatively large.
- **Future work.** The [research plan](plan/go_project_plan_v0.5.md)
  describes a second agent that would learn from scratch by playing against
  fixed versions of KengGo. That agent and testing against human players
  remain future work.

## Working with the code

| Directory | What’s inside |
| --- | --- |
| [web/](web/) | React and TypeScript interface, SVG board, WebGL inference and offline packaging |
| [src/kenggo/](src/kenggo/) | Python rules, data preparation, PyTorch models and match evaluation |
| [tests/](tests/) and [web/tests/](web/tests/) | Python, TypeScript and browser checks |
| [tools/](tools/) | Data audits, training and evaluation commands |
| [plan/](plan/), [reports/](reports/) and [manifests/](manifests/) | Study designs, results, input versions and file checksums |

### Check the browser code

From the repository root, use Node.js 24 and npm. These checks work without
the trained models.

```sh
cd web
npm ci --ignore-scripts
./node_modules/.bin/tsc --noEmit
node --test tests/count.test.ts tests/game.test.ts tests/rank.test.ts tests/rules.test.ts tests/sgf.test.ts
```

For the complete app, use the [published game](https://kenggo.bjlkeng.io/)
or download a copy from **About**. The [build guide](web/README.md#build-a-standalone-copy)
lists the local model and compiler inputs needed to rebuild it. The
`gh-pages` branch contains the packaged game with both browser networks.
The source tree omits the training records and checkpoints.

### Check the research code

From the repository root on Linux x86-64, use Python 3.12.13 and uv 0.11.16.
The smoke test and board encoding tests run on the CPU without a dataset.

```sh
uv sync --locked
uv run --locked python -m kenggo.smoke
uv run --locked python -m unittest discover -s tests -p 'test_encoding.py'
```

See the [Python setup](docs/workspace.md#clean-setup), [GPU setup](docs/gpu_workspace.md),
[rules checks](docs/rules_engine.md#reproduce-validation), [training guide](docs/learner.md)
and [match runner](docs/matches.md) for the research workflow.
The [experiment guide](docs/experiments.md) explains how to record a run.
See [AGENTS.md](AGENTS.md) for the project’s issue tracking and review process.

## License and credits

KengGo’s code is available under the [MIT license](LICENSE). The browser
uses KataGo’s position encoder and a trained KataGo network for search.
See the [network license](web/licenses/katago-network.txt) and
[software and model notices](https://kenggo.bjlkeng.io/licenses.txt).
The training moves came from public games in the
[KGS Go Server archives](https://www.gokgs.com/archives.jsp).
