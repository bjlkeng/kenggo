# Play KengGo

Open the HTTPS address printed by Tailscale Serve on a device in your tailnet.
Use a browser with hardware acceleration, WebGL 2, 32-bit float textures and WebGL
in workers. The first visit downloads a 9.7 MB policy. The first reply can take
longer while the GPU prepares its shaders. The app has no CPU inference fallback.

Choose Black, White or Random, a model level and a style. Press **Start game**.
As Black you can also click an intersection to start. Use **Settings** to confirm
placements before playing, show move numbers or mute the stones. **Undo** takes
back your last move and the reply. Select a move to review the board.

**Search** compares the estimated lead after each of KengGo's most likely
legal moves. Pick a policy under **Playing style**. The percentage is the
chance of searching on each computer turn.

- **By level** follows the [retained settings](../reports/e4_fine_search_2026-12-15.md).
  At 6k it checks five candidates on 23.3% of turns and eight on 11.7%.
  The [12k setting](../reports/e4_12k_confirmation_2026-12-17.md) skips search.
  Selecting Search at 12k starts with five candidates.
- **5 candidates** searches on 50% of turns. **8 candidates** searches on
  85%. Both take the top move on other turns.

The first search downloads an extra 11.9 MB for KataGo's lead model. Both
networks run on your browser GPU. **Searching…** appears when KengGo compares
moves. Some turns can take longer, especially on the first use.

**History** opens games saved in this browser's IndexedDB. Reload to reconnect.
Each save checks the previous revision so a stale tab cannot replace a newer game.
Export an SGF to keep a separate copy. **Clear history** asks for confirmation
before deleting all games in this browser and resetting the estimate. Your
preferences stay the same. If another tab changes the list or a game while you
decide, the app cancels the deletion and shows the updated list.

Moves, search candidates and settings go to the rules service over HTTPS. It holds up to 32
sessions in memory. Reopening a game rebuilds its full history from the browser.
There is no server game library. Devices that can access the service can
download both models.

## Your KengGo rank estimate

**History** estimates which model level you could beat about half the time.
Resignations and certified scores count automatically. After two passes with
no certified winner, check the manual count and choose **Use count for rank**.
Editing the count or choosing **Remove from rank** withdraws that result.
Manual results stay in this browser and leave the official result and SGF
unchanged. Deleting a game also removes its contribution.

The estimate starts with equal weight on each level from 12k to 1k. Each win
or loss updates those weights using the [project's target win curve](../tools/kyu_joint_statistics.py).
For player level `k` and opponent level `j`, the assumed win probability is
`1 / (1 + ((12 + k) / (12 + j))^7)`. The app shows the median and the 5th to
95th percentiles. Fewer than 10 results earn a **Provisional** label.

During that provisional period, close scores keep the estimate near the
opponent's level. The app treats each 10 points as one level, up to three
levels in either direction. This is a heuristic for KengGo. For example,
wins by 1.5 points at 9k and 2.5 points at 8k give 8k with a 90% range
of 11k to 4k.

For each scored game, the app blends a bell curve centered on that adjusted
level (standard deviation 2.5 levels) with the win or loss probability.
It combines their log weights so each game counts once. The score weight
is `max(0, 1 - n / 10)^2` for `n` included results. At 10 games the score
weight is zero. Resignations and results without a reliable score always
use the win curve alone.

New results save the point margin locally. For older counts the app uses
the saved marks and board. Each side's captures equal the opponent's stone
placements minus the opponent's surviving stones. Passes place no stones.
The app uses the recovered score only if it agrees with the confirmed winner.

The range assumes independent games, stable playing strength and equally strong
styles and colors at a given level. It measures uncertainty from game results
only. True strength can fall outside the scale. The model levels have yet to
be calibrated to human ranks.

## Model and rules

The [pinned inputs](../manifests/e4_scratch_light_calibration_inputs_v1.json)
identify the [scratch model](../reports/e2_rank_gap_scratch_2026-12-13.md) trained
on 18,213 games for 93,756 updates. The export verifies the checkpoint and
normalizer and writes just the move policy in WebGL tensor order. The browser
checks its SHA-256 and runs the network in a worker. The service prepares the
mover's rank, missing clocks, unknown opponent and 16 visible actions with
Python's standard library. The integration test compares every field to the
[training encoder](../src/kenggo/encoding.py). The untrained value head is omitted.

12k to 1k are experimental model inputs. Human ranks and distinct strength at
every level remain unverified. The [screened styles](../plan/e4_scratch_light_calibration_v1.md)
include **Top move**, which takes the highest legal score. **Varied** samples
the legal policy at temperature one on 40% of turns and takes the top move
otherwise. **By level** mixes these actions with search according to the
[recipe table](src/recipes.json). Each row gives counts per thousand for
sampling, top move, five candidates and eight candidates, in that order.

Search looks one move ahead. The service checks each candidate against the
full history and builds KataGo V7 features. The browser scores each resulting
position once with the pinned KataGo b10c128 network and chooses the best
lead for the mover. A tie goes to the higher policy score, then the lower
action index. Pass is eligible. A second pass uses the exact score if
certified and the pre-pass estimate otherwise. A move that hits a game
limit uses its resulting position for the estimate. These estimates only
guide move choice.

The `scratch-93756-v1` record includes the actual moves, color, input, style and seed.
The browser uses Mulberry32 indexed by move number for the style and sample
draws. Its random stream differs from the research runner's. GPU rounding can
affect close choices. Replay uses saved actions. This is a play interface for
the current model. E5 qualification remains separate.

The [rules engine](../docs/rules_engine.md) checks every turn, capture, ko and
pass in untimed 19×19 Japanese games with 6.5 komi. Two passes freeze the board.
The exact certifier covers a narrow set of positions. For unresolved endings,
**Manual count** estimates territory, prisoners and komi. It can suggest a lone
stone is dead when its last one or two liberties are guarded and it cannot
reach a friendly stone through empty points. Check the faded stones, especially
in unsettled positions. The estimate stays local and leaves the SGF unchanged.

- Tap a stone to mark its connected group dead or restore it. A dead stone
  counts as a prisoner and its intersection can also count as territory.
- Tap any empty point to assign the connected region to **Black**, **White**
  or **Neutral**. Choose **Automatic** to undo that assignment. Changing a
  stone group clears assignments in regions that merge or split.
- **Reset** replaces all your marks with a fresh estimate. Use it to apply
  the new count to a game with previously saved marks.

## Scoring and third-party licenses

Open **Settings → About the browser model → Software and model licenses**.
The app serves the notices at `/licenses.txt` and includes the network terms
in `/lead.json`, which the browser downloads with the weights.

- **Game results** use KengGo's [exact scoring](../src/kenggo/adjudication.py)
  and [manual counter](src/count.ts). The server uses [sgfmill](https://pypi.org/project/sgfmill/1.1.1/)
  for board operations and SGF files under its [MIT license](licenses/sgfmill.txt).
- **Move search** uses our [WebGL implementation](src/lead.ts) of KataGo's
  lead network. It reuses trained weights from
  [kata1-b10c128-s1141046784-d204142634](https://katagotraining.org/networks/).
  The [publisher's network license](https://katagotraining.org/network_license/)
  allows modification and redistribution with the copyright and permission
  notices. We include a [local copy](licenses/katago-network.txt).
- **Position features** use the [pinned KataGo source](https://github.com/lightvector/KataGo/blob/fd0723fdbc0e9d82cf269c9630af8c27c57c07c4/LICENSE)
  under MIT terms. The build also includes the notices for the SHA-2 code
  (BSD-3-Clause), [JSON for Modern C++ with Grisu2 and the UTF-8 decoder](https://github.com/nlohmann/json/blob/v3.8.0/README.md#license)
  (MIT) and Hedley (CC0).

[The release check](notices.py) covers both web lockfiles, including build
and test dependencies, and checks the installed service packages. A lockfile
change stops installation until the package terms and bundled components
have been reviewed. Check the main bundle, worker and native libraries,
update the notices, then update the reviewed hashes. The UI uses system
fonts. The Linux service omits NumPy because its wheel bundled libquadmath
under the LGPL.

The installer checks the Python extension binaries against the reviewed
CPython 3.12 build on x86-64 Linux. The [service notices](licenses/service.txt)
include embedded code from Click and Uvicorn, Unicode data in idna and Rust
dependencies in pydantic-core. To review a new wheel, verify the matching
[source archive](https://pypi.org/project/pydantic-core/2.50.5/#files)
against the web lockfile. Run `cargo tree --locked --target x86_64-unknown-linux-gnu -e normal,build`
in that source tree. Check each crate against its Cargo.lock checksum and
read its license files and embedded notices. Include the Rust standard
library for the compiler version recorded in the binary. Update the
notices and the binary hash together.

This check covers the play app. The separate research and model export
environments still use NumPy and PyTorch. They stay on the build host.
System tools, GPU drivers and the rights to the training data are separate
from the app package review.

## Install on the host

From the repository root, use the [Linux workspace](../docs/workspace.md), Node
24 with npm, g++ with C++17, systemd user services and an authenticated
Tailscale node. The export needs the original local training artifacts under `runs/` from the
pinned inputs, the compressed b10c128 model under `.cache/katago-referee/`
and the [verified source archive](../docs/rules_engine.md#reproduce-validation)
at `.cache/katago-reference/source.tar.gz`. Git does not contain the weights.

```bash
bash web/install.sh
systemctl --user status kenggo-play.service
tailscale serve status
```

The installer builds into ignored `dist/play`, prepares a private release under
`~/.local/share/kenggo-play`, and starts the service on `127.0.0.1:8031`.
Run a single worker since it owns live sessions. User lingering keeps the
service available across logouts. Check that port 8443 is free on first setup,
then add the tailnet route.

```bash
tailscale serve --bg --https=8443 http://127.0.0.1:8031
tailscale serve status
```

Rerun the installer to update the app. Existing players can reload to resume.
To stop just this app and remove its route, run the following.

```bash
tailscale serve --https=8443 off
systemctl --user disable --now kenggo-play.service
```

## Verify a build

Run these after installation. The rules tests use the generated policy manifest.
The browser checks need the [CUDA environment](../docs/gpu_workspace.md),
Chromium and GPU-backed WebGL. Set `CHROME` to an installed Chromium executable
or install the matching browser with `(cd web && npx playwright install chromium)`.
Set `URL` to the tailnet address to test HTTPS. The default is the local service.

```bash
uv sync --project web --locked
PYTHONPATH=src web/.venv/bin/python -m unittest discover -s web/tests -v
npm --prefix web test
mkdir -p .cache/play
CUDA_VISIBLE_DEVICES=0 NVIDIA_TF32_OVERRIDE=0 PYTHONPATH=.:tools \
  .cache/venvs/cuda/bin/python web/tests/oracle.py > .cache/play/oracle.json
npm --prefix web run test:browser
```

The browser checks the license link and compares every legal move score with the original CUDA model on
six positions and checks the legal mask and shortlist. It compares five- and
eight-move batches and passes with KataGo's one-visit CUDA lead estimates.
Both maximum absolute differences must be below 0.001. The same check plays
both colors, verifies a search that changes the top choice, reopens games, tests
conflicting tabs, manual counts, rank updates and history deletion, downloads
SGF, and checks that disabling WebGL stops play.
