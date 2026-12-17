# Play KengGo

Open the HTTPS address printed by Tailscale Serve on a device in your tailnet.
Use a browser with hardware acceleration, WebGL 2, 32-bit float textures and WebGL
in workers. The first visit downloads a 9.7 MB policy. The first reply can take
longer while the GPU prepares its shaders. The app has no CPU inference fallback.

Choose Black, White or Random, a model level and a style. Press **Start game**.
As Black you can also click an intersection to start. Use **Settings** to confirm
placements before playing, show move numbers or mute the stones. **Undo** takes
back your last move and the reply. Select a move to review the board.

**History** opens games saved in this browser's IndexedDB. Reload to reconnect.
Each save checks the previous revision so a stale tab cannot replace a newer game.
Export an SGF to keep a separate copy. **Clear history** asks for confirmation
before deleting all games in this browser and resetting the estimate. Your
preferences stay the same. If another tab changes the list or a game while you
decide, the app cancels the deletion and shows the updated list.

Moves and game settings go to the rules service over HTTPS. It holds up to 32
sessions in memory. Reopening a game rebuilds its full history from the browser.
There is no server game library. Devices that can access the service can
download the policy.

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

The range assumes independent games, stable playing strength and equally strong
styles and colors at a given level. It measures uncertainty from game results
only. True strength can fall outside the scale. The model levels have yet to
be calibrated to human ranks.

## Model and rules

The [pinned inputs](../manifests/e4_scratch_light_calibration_inputs_v1.json)
identify the [scratch model](../reports/e2_rank_gap_scratch_2026-12-13.md) trained
on 18,213 games for 93,756 updates. The export verifies the checkpoint and
normalizer and writes just the move policy in WebGL tensor order. The browser
checks its SHA-256 and runs the network in a worker. The service uses the shared
encoder with the mover's rank, missing clocks, unknown opponent and 16 visible
actions. The untrained value head is omitted.

12k to 1k are experimental model inputs. Human ranks and distinct strength at
every level remain unverified. Both [screened styles](../plan/e4_scratch_light_calibration_v1.md)
work without the separate KataGo search network. **Top move** takes the highest
legal score. **Varied** samples the legal policy at temperature one on 40% of
turns and takes the top move otherwise. Pass participates in both. The
`scratch-93756-v1` record includes the actual moves, color, input, style and seed.
The two draws per turn use Mulberry32 indexed by move number. GPU rounding can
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

## Install on the host

From the repository root, use the [Linux workspace](../docs/workspace.md), Node
24 with npm, systemd user services and an authenticated Tailscale node. The
export needs the original local training artifacts under `runs/` from the
pinned inputs. Git does not contain the weights.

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

The browser compares every legal move score with the original CUDA model on
four positions, checks the mask and top choice, and requires a maximum absolute
difference below 0.001. The same check plays both colors, reopens games, tests
conflicting tabs, manual counts, rank updates and history deletion, downloads
SGF, and checks that disabling WebGL stops play.
