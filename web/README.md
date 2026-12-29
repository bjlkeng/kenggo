# Play KengGo

[Play on the web](https://kenggo.bjlkeng.io/) or open a downloaded
`KengGo.html` directly in a browser. This single file (about 30 MB) includes
the board, both models, rules, search, scoring, SGF export and licenses.

On the web, open **About** and wait for **Ready offline** before
disconnecting. The browser can then reopen the same address offline.
Choose **Save offline copy** to keep a file you can open even if the
browser evicts its cache. The file, the public site and any private
Tailscale address have separate game histories. File access and storage
can vary across browsers, especially on phones.

Use a browser with IndexedDB, hardware acceleration, WebGL 2, 32-bit float
textures and WebGL in workers. The first reply may take longer while the GPU
prepares its shaders. The app has no CPU inference fallback.

Choose Black, White or Random. Use the arrows to step through levels
or select the level to see all twelve. Press **Start game**.
As Black you can also click an intersection to start. Use **Settings** to
confirm placements, show coordinates or move numbers, or mute the stones.
**Undo** takes back your last move and the reply. Select a move to review
the board. Open **Help** for the rules, controls, scoring and rank.
On narrow screens, **Menu** contains Help, About, Sound and Settings.

## Playing style

New games use **Calibrated search**. Open **Playing style** to change it.
Closing the options keeps your choice for this game. To return to the default,
choose **Search** and select **Calibrated**.

- **Calibrated** changes the mix of moves with the level. The
  [follow-up study](../reports/e4_step_tune_2026-12-21.md) changed only 4k.
  It now samples on 6% of turns, plays the top move on 41%, checks five
  candidates on 18% and checks eight on 35%. At 6k the mix stays at
  5% sampling, 52% top move, 31.3% five candidates and 11.7% eight.
- For a fixed search rate, **5 candidates** compares five likely moves on
  50% of turns. **8 candidates** compares eight on 85%. Both take the top
  move on other turns.
- **Varied** samples from the model on 40% of turns and plays the most
  likely move otherwise. **Top move** always plays the most likely move.
  Neither uses search.

The 9.7 MB move policy and 11.9 MB lead model run on your browser GPU.
**Searching…** appears when KengGo compares moves. Some turns can take longer,
especially on the first use.

## Saved games

**History** shows each game’s color, level, style and search or sampling
rate. Select a game to resume it with those settings. Games are stored
in this browser’s IndexedDB.
Each save checks the previous revision so a stale tab cannot replace a newer game.
Export an SGF to keep a separate copy. **Clear history** asks for confirmation
before deleting all games in this browser and resetting the estimate. Your
preferences stay the same. If another tab changes the list or a game while you
decide, the app cancels the deletion and shows the updated list.

All gameplay stays on the device. Opening a saved game replays every move
locally. The hosted version requests static files to load, cache and update
the app. Anyone with the HTML file has both sets of model weights.

## Your KengGo rank estimate

**History** estimates which model level you could beat about half the time.
Each saved game shows **Included in rank** or **Not included in rank**.
Scores and resignations count automatically. Resigning counts as a loss
without a point margin. After two passes with no certified winner, the
estimate uses the displayed manual count. Check the suggested dead stones
and territory. Correcting or resetting the count updates the same result.

Earlier games keep their ranking status. Change it directly in **History**
or inside a finished game. **Remove from rank** keeps the game and leaves it
out of your estimate even after edits. Choose **Use count for rank** to
restore the current manual score or **Use game for rank** to restore a
resignation or certified score. These choices stay in this browser and
leave the official result and SGF unchanged.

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
for 93,756 updates on moves from 18,213 public games in the
[KGS Go Server archives](https://www.gokgs.com/archives.jsp).
The export verifies the checkpoint and normalizer. It writes just the move
policy in WebGL tensor order. The browser
checks its SHA-256 and runs the network in a worker. The [input encoder](src/inputs.ts)
prepares the mover's rank, missing clocks, unknown opponent and 16 visible
actions. The integration test compares every field to the
[training encoder](../src/kenggo/encoding.py). The untrained value head is omitted.

12k to 1k are experimental model inputs. Human ranks and distinct strength at
every level remain unverified. The [screened styles](../plan/e4_scratch_light_calibration_v1.md)
include **Top move**, which takes the highest legal score. **Varied** samples
the legal policy at temperature one on 40% of turns and takes the top move
otherwise. **Calibrated search** mixes these actions with search according to the
[recommended settings](../reports/e4_step_tune_recipes_v1.csv) in
`recommended_recipe_per_1000`. The [game](src/game.ts) uses the owner's
[choice from the joint study](../reports/e4_wide_search_2026-12-18.md)
with one adjustment to even out the steps on either side of 4k. Human SL
serves as a rough benchmark. The weights give counts per thousand for
sampling, top move, five candidates and eight candidates.

Search looks one move ahead. The worker checks each candidate against the
full history and [builds KataGo V7 features](src/features.ts) in WebAssembly.
The browser scores each resulting
position once with the pinned KataGo b10c128 network and chooses the best
lead for the mover. A tie goes to the higher policy score, then the lower
action index. Pass is eligible. A second pass uses the exact score if
certified and the pre-pass estimate otherwise. A move that hits a game
limit uses its resulting position for the estimate. These estimates only
guide move choice.

The `scratch-93756-v1` record includes the actual moves, color, input, style and seed.
New calibrated games save `tuned` and export `e4-step-tune-v1` in the SGF.
Games saved as `wide` show **Previous by level** and keep the
[joint study settings](src/wide.json) and `e4-wide-locked-v1` export.
Games saved as `search` show **Original by level** and keep the
[original settings](src/recipes.json). Resuming a game or undoing moves
always uses the saved style.
The browser uses Mulberry32 indexed by move number for the style and sample
draws. Its random stream differs from the research runner's. GPU rounding can
affect close choices. Replay uses saved actions. This is a play interface for
the current model. E5 qualification remains separate.

The [browser rules](src/rules.ts) follow the [research rules](../docs/rules_engine.md)
for turns, captures, simple ko, repetition and move limits in untimed 19×19
Japanese games with 6.5 komi. Two passes freeze the board.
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

Open **About → Software and model licenses**.
The standalone file includes the full notices. The hosted version also
publishes them at `/licenses.txt`.

- **Game results** use KengGo's [exact scoring](src/rules.ts) and [manual
  counter](src/count.ts). The [SGF writer](src/sgf.ts) records only official
  results. Its files can be replayed by the Python research tools.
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

The [release check](notices.py) covers the npm lockfile, including build
and test packages, and the model grant. A change to those files stops the
build until the licenses and bundled components have been reviewed.
The [WebAssembly build](wasm.py) checks the compiler archive and writes
the linker's input list to `.cache/play/serverless/linked.tsv`. The release
includes Emscripten, musl and LLVM runtime notices. Review the main bundle,
worker and compiled components before changing a pin.

The Python research tools, training data and compiler stay on the build
machine. The game needs no Python installation or native executable.

## Frozen browser build of 22 December 2026

[Browser play v1](../manifests/e5_browser_play_v1.sha256) pins the app at
`1c03add885d7325f67ee12c6abf7a6482732b398`, the 93,756-step checkpoint,
both browser networks and the [12 level settings](../reports/e4_step_tune_recipes_v1.csv).
It uses the `recommended_recipe_per_1000` column, saved style `tuned` and
SGF recipe `e4-step-tune-v1`. Keep these identifiers tied to this calibration
when adding future versions.

The build machine holds a read-only copy outside the working tree. From the
repository root, verify the 19 files against the versioned checksums with

```bash
lock="$PWD/manifests/e5_browser_play_v1.sha256"
(cd "$HOME/.local/share/kenggo/frozen/play-v1" && sha256sum --strict --check "$lock")
```

Only the four files in the copy's `dist/standalone/` belong on a static
host. They total 60,196,951 bytes. The two HTML files are identical and
each contains both networks. Keep the checkpoint and other build inputs
private.

## GitHub Pages

[The public site](https://kenggo.bjlkeng.io/) uses the frozen model and
level settings with the updated setup, History, Help and About dialogs.
The [site checksums](../manifests/e5_browser_site_v2.sha256)
cover the four files for this release. The original v1 checksums above
still apply to the archived copy.

1. In [Pages settings](https://github.com/bjlkeng/kenggo/settings/pages),
   select **Deploy from a branch**, `gh-pages`, `/ (root)`. Save
   `kenggo.bjlkeng.io` as the custom domain.
2. In DNS for `bjlkeng.io`, point the `kenggo` CNAME to `bjlkeng.github.io`.
   Enable **Enforce HTTPS** when GitHub issues the certificate.
3. To republish this release, run
   `sha256sum --strict --check manifests/e5_browser_site_v2.sha256` from
   the repository root after building. Copy only `index.html`, `KengGo.html`,
   `licenses.txt` and `sw.js` from `dist/standalone/` to the root of
   `gh-pages`. Keep the empty `.nojekyll` file and the `CNAME` file containing
   `kenggo.bjlkeng.io`. Push to `gh-pages` and
   compare the four served files with the site checksums.

## Build a standalone copy

Use the [Linux workspace](../docs/workspace.md) on x86-64, Node 24 with npm
and curl. The export needs the original local training artifacts under
`runs/` from the pinned inputs, the compressed b10c128 model under
`.cache/katago-referee/` and the [verified source archive](../docs/rules_engine.md#reproduce-validation)
at `.cache/katago-reference/source.tar.gz`. The first build fetches the
pinned Emscripten 4.0.23 archive into `.cache/play/serverless/`.
The training checkpoint stays outside Git. From the repository root, run

```bash
bash web/install.sh --build-only
```

Open `dist/standalone/KengGo.html`. Only that file needs to move to another
device. The rest of `dist/standalone/` supports optional static HTTPS hosting.
The files in `dist/play/` are build inputs.

## Optional private hosting

Running `bash web/install.sh` also publishes the four static files under
`~/.local/share/kenggo-play/site`. The installer switches the site to a new
directory after the checks pass. Existing games use the same IndexedDB
store when opened at the same address. Reload after the updated offline
copy finishes installing to switch versions.

For direct Tailscale file delivery, serve the site directory at the private
HTTPS port. On Linux this requires root. Use an unused port or the existing
KengGo route. Keep the same port to retain browser history.

```bash
sudo tailscale serve --bg --https=8443 "$HOME/.local/share/kenggo-play/site"
tailscale serve status
```

If the Tailscale operator lacks permission to serve directories, the following
alternative uses a loopback-only static file host from the Python standard
library. It replaces the old game service on port 8031. The existing
8443-to-8031 Tailscale route can stay in place. Only set up the route
on the first installation.

```bash
bash web/install.sh --file-host
tailscale serve --bg --https=8443 http://127.0.0.1:8031
tailscale serve status
```

To remove just this route use `tailscale serve --https=8443 off` with the
same privileges used to create it. If using the local file host, also run
`systemctl --user disable --now kenggo-static.service`. Cached and downloaded
copies can still play.

## Verify a build

The installer checks TypeScript, runs the Node and package tests and replays
browser-generated SGFs with the Python match reader. The feature tests
compare raw WebAssembly output to digests from the pinned native helper.
The browser checks need the [CUDA environment](../docs/gpu_workspace.md),
Chromium and GPU-backed WebGL. Set `CHROME` to the Chromium executable or
install it with `(cd web && npx playwright install chromium)`.

```bash
CUDA_VISIBLE_DEVICES=0 NVIDIA_TF32_OVERRIDE=0 PYTHONPATH=.:tools \
  .cache/venvs/cuda/bin/python web/tests/oracle.py > .cache/play/oracle.json
npm --prefix web run test:browser
URL='https://your-host.your-tailnet.ts.net:8443/' npm --prefix web run test:browser
```

The first browser run opens the file with networking disabled. The HTTPS
run waits for offline storage, disconnects, reloads and verifies the
download against the built file. Both runs compare the inputs, legal moves,
scores and shortlists on six positions with the CUDA models. The maximum
absolute difference must be below 0.001 for policy logits and lead estimates.
The tests also play both colors, search, undo and resume, exercise scoring,
history, rank, conflicting tabs and SGF downloads at desktop and phone widths,
and check that disabling WebGL stops play.
