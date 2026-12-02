# Rank changes move choice and win rate against one fixed opponent

Bead `kenggo-ydo.21` tested the same model at three settings. Against **one
KataGo Human SL 12k opponent**, our 12k, 6k and 1k settings won **4, 18
and 13 of 40 games**, respectively. The paired comparison distinguishes
6k from 12k on this opponent. It leaves 1k versus 6k open.

The rank input works for move prediction. Switching from 12k to 1k
changed the top move on 35.8% of the sampled human positions. The score
audit also found costly moves well before passing in several losses.
Training rewards the probability of the recorded human move. Winning
depends on the sequence of sampled moves from both players.

The [offline review](../runs/e2-rank-diagnostics-2026-12-02/publication/review-v2.html)
includes all 120 scheduled results, same-board comparisons, 24 game
trajectories and boards for both players' largest drops in the selected
windows. The [compact chart](../runs/e2-rank-diagnostics-2026-12-02/publication/summary-v2.html)
and [reproducibility manifest](../manifests/e2_rank_diagnostics_v1.json)
use the same evidence.

## Three learned settings against Human SL 12k

| Learned setting | Scheduled | Wins | Losses | Draws | Unresolved | All-game win bounds | 95% interval |
|---|---:|---:|---:|---:|---:|---:|---:|
| 12k | 40 | 4 | 35 | 0 | 1 | 10.0–12.5% | 2.5–25.0% |
| 6k | 40 | 18 | 19 | 0 | 3 | 45.0–52.5% | 32.5–67.5% |
| 1k | 40 | 13 | 27 | 0 | 0 | 32.5% | 17.5–50.0% |

Each setting played the **same 20 blocks**, both colors per block,
with the same random seeds for both players. All 120 original records and
SGFs passed native replay. The referee resolved 116 games by stable
empirical cleanup. The 12k unresolved game reached the cleanup move limit.
The three 6k unresolved games reached the referee CPU limit. No records
were missing. Wins as Black/White were 4/0 at 12k, 10/8 at 6k and 5/8
at 1k. Each color played 20 games per setting.

| First setting minus second | Observed difference bounds | Paired 95% interval |
|---|---:|---:|
| 6k minus 12k | +32.5 to +42.5 pp | +12.5 to +60.0 pp |
| 1k minus 6k | −20.0 to −12.5 pp | −45.0 to +12.5 pp |
| 1k minus 12k | +20.0 to +22.5 pp | 0.0 to +40.0 pp |

Differences are in percentage points. Each win bound uses all 40 games.
Its endpoints assign unresolved games first to losses, then to wins.
Difference bounds pair the lower score of one setting with the upper
score of the other. Each of 10,000 bootstrap draws resampled 20 whole
color-pair blocks across all three settings together. The 95% intervals
are per comparison, conditional on this checkpoint, opponent and setup.

Learned 6k's observed range straddles 50% against Human SL 12k. Its
interval extends outside the project's descriptive 40–60% band. The 1k
setting's observed score was below 6k's, and their paired interval includes
both orders. Establishing descriptive parity requires a narrower interval
inside the 40–60% band. Human-rank calibration requires human opponents.

The [earlier same-rank panel](e2_own_rank_2026-12-02.md) changed the Human SL
opponent and its embedded opponent context at each rank. At 6k the earlier
result was 6 wins and 24 unresolved in 200 against Human SL 6k. At 1k it
was zero wins and 102 unresolved in 200 against Human SL 1k. Those opponents
and seeds differ from this panel. A single comparison at each nominal rank
mixes changes in both players with changes in ending coverage.

The 12k matchup used the same learned checkpoint and Human SL settings in both panels. The earlier
200 games had 44 wins and nine unresolved (95% interval 16.5–33.0%).
This panel had four wins and one unresolved in 40 (2.5–25.0%). The two
independent samples give different point estimates with overlapping
intervals. Within the new panel, the three settings share the same blocks,
so the paired intervals above measure their differences. In all three
settings, Human SL receives KGS, date 2020-03-01,
20 minutes plus five 30-second periods, and a 12k opponent rank. Our model
receives its selected rank and missing clocks. Both play raw legal moves
at temperature 1 without search, resignation or pass correction.

## Changing only the target rank on a human position

| Rank swap | Top move changed | 95% whole-game interval | Mean total variation |
|---|---:|---:|---:|
| 12k to 6k | 20.5% | 17.6–23.3% | 0.164 |
| 6k to 1k | 20.1% | 17.4–22.8% | 0.175 |
| 12k to 1k | 35.8% | 31.8–39.7% | 0.296 |

Total variation measures the fraction of legal move probability mass
that must move to change one distribution into the other. For 12k to 1k
the interval was 0.284–0.309. The recorded mover rank gave the lowest
average negative log probability of the human move in every rank/cohort
cell. Its advantage over the mean of the two alternatives was **0.218
nats** (95% interval 0.173–0.261). On moves 181 and later, the mean pass
probabilities at 12k and 1k were 1.85% and 3.76%. Their difference was
+1.91 percentage points (0.53–3.52).

The two reused 6.5-komi development cohorts supplied 576 legal moves from
65 distinct games, with 96 moves in each of six rank/cohort cells. Each
game has equal weight within its cell and each cell has equal weight
overall. All three predictions stayed together in the game bootstrap.
History, legal actions and clocks were identical on each board. The
review gives estimates by cohort, mover rank and phase. A separate
388 positions came from the sampled engine games. Regular 20-ply checks
always have Black to play. The extra pre-pass checks select the learned
mover. The review keeps those agents and samples separate.

## Where the original same-rank games turned

| Earlier sample | Games | Sustained drop | By move 100 | Behind before first learned pass | Median lead before pass | Median change on pass |
|---|---:|---:|---:|---:|---:|---:|
| 12k wins | 8 | 6 | 3 | 0/8 | +15.2 pts | −0.2 pts (8) |
| 12k losses | 8 | 8 | 6 | 7/8 | −29.9 pts | +0.1 pts (8) |
| 1k unresolved | 8 | 8 | 8 | 8/8 | −75.2 pts | −0.9 pts (7) |

The sample contained four games of each learned color per row. Ordinary
KataGo estimated scores for **826 original move prefixes** at 32 visits
each. It used a separate score query. Human SL sampled its human-policy
network. The referee and Human SL share the KataGo binary and ordinary
main model. Positive leads favor our model.
A sustained drop lost at least five estimated points over 20 moves and
still showed that deficit 20 moves later. Each ply in the first qualifying
window was scored for both players. The last two regular checkpoints lack
enough follow-up to start this test. One 1k game ended on its first learned
pass and lacks an after-pass estimate.

In the eight 12k losses, the median largest one-move loss inside the first
qualifying window was 17.1 points for our agent and 8.3 for Human SL.
Choosing windows for a drop in our agent's score favors that comparison.
A frequency estimate for either side would require windows sampled
independently of the score change.

Two examples connect an estimate to what happened on the board. In
12k loss `s00000193`, our White played D18 on move 82. The estimate
fell 25.6 points, and Black's E16 captured two white stones already down
to one liberty. In 12k loss `s00000069`, White played F2 on move 126.
The estimate fell 23.2 points, and Black's L4 captured four white stones
that had been in atari. Both positions and replies are in the review.
Evaluating a possible saving move would require scoring its continuation
from the same position.

All eight sampled unresolved 1k games were an estimated 67–103 points
behind before the first learned pass. Seven original judgments hit the
referee CPU limit and one reached the cleanup move limit. Every one keeps
its original unresolved result. This small, deliberately outcome-balanced
sample describes cases within each outcome. Measuring how often the same
pattern occurs across a rank requires sampling across all outcomes in
their original proportions.

## What to try next

1. For tactical losses, freeze a fresh sample across phases and colors
   before looking at score changes. Score both agents' played moves and
   plausible alternatives at a fixed deeper search budget, including
   replies that save threatened groups. This would test how often one
   costly sampled move changes an otherwise competitive game.
2. For unresolved endings, apply a separate blinded referee review to
   preselected endings with a fixed cleanup allowance. Report coverage,
   two-pass behavior and disagreements alongside the original outcomes.
3. For adjustable difficulty, choose a minimum useful difference and size
   a new 6k versus 1k paired comparison for it. Add an independent opponent
   family before generalizing strength. Human-rank labels require games
   with the corresponding human cohort.

## Checkpoint, costs and reproduction

This study trained **zero updates**. The source model learned human moves
with a single target rank and 16 prior individual moves. Its parent had
previously trained with both ranks. The selected checkpoint had **93,756
new updates** in that training study (250,008 lifetime). Stopping
validation selected interval 12 of 17. At interval 12 the training-monitor
loss was 1.6530 and stopping-validation loss was 1.7979. Move agreement
on the reused unseen-account, 6.5-komi development sample was 50.82%.
The offline review shows the saved learning, training-monitor and
stopping-validation curves as source-checkpoint history. Earlier E2 and
E3 runs retain their original evaluation samples. Protected confirmation
and final data stayed closed. E2 readiness `kenggo-ydo.6` remains open.

The [frozen inputs](../manifests/e2_rank_diagnostic_inputs_v1.json)
pin the 24 records and SGFs, query positions, 576 human row keys,
checkpoint and paired seeds. Their SHA-256 is
`7baaed9af6df2436b80908be002397a94cf57fdeb2ad91b09d0e2a524e3b9516`.
Production used clean source `cea82bd24ff6fd6f09973bcdc532d88db137d2cf`.
The match seed was 2026120411 and the bootstrap seed was 2026120412.
See the [protocol](../plan/e2_rank_diagnostics_v1.md) for the sample rules.

The separate allowance opened at 15:00 UTC on December 2 with a deadline
of 15:00 UTC on December 3 and caps of 48 CPU-hours and 8 GiB. The settled charge
through the paired analysis was 26,395.98001384599 CPU seconds. This
included 3,600 seconds for setup, routine inspection, independent review
and delivery, 401.77 for score auditing, 72.78 for rank swaps, and
6,541.51 / 7,468.49 / 8,225.31 for the 12k / 6k / 1k match workers.
Each rank charge includes its supervisor and any conservative supplement
from its inner match accounting. Subsequent publication and substantive
checks were charged separately.

After publication and verification the ledger charged **7.5439 CPU-hours** (27158.178978119990609136 CPU seconds) and **0 GPU-hours**. It has 32 entries, no reservations and no budget breach. Verification and publication added 762.198964 CPU seconds after the paired analysis. The run directory held 72,083,385 bytes of regular files at this snapshot.

The first isolated chart export could not resolve the plotting library
from the offline package index. A local plotting environment already
contained the specified Matplotlib and NumPy versions. Both attempts are
in the ledger. The chart reads only the exported review data.

The lock, environment sync, smoke check, native-enabled full suite (921 tests, 0 skipped), package build and whitespace checks passed. A failing regression exposed a schedule validator that accepted a changed Human SL opponent context. The fixed-panel validator now checks the pinned context, including clocks and opponent rank. All 39 focused tests passed on this change. Every archived scheduled profile used the intended context. The first export opened in Chromium but exposed an incompatible HTML data tag when read as a historical run. The replacement export uses the shared reader format. All 15 focused historical and rank-diagnostic tests passed. The offline review passed 518 Chromium checks at two viewport sizes. The compact figure passed both sizes. The inline preview timed out, and the same chart rendered in the thread. The full independent code-review verdict is recorded in `kenggo-ydo.21`.

To regenerate the interactive page from saved evidence, use an unused
output filename. The exporter checks the frozen sample, the source
checkpoint and the paired results without running the players.

```bash
.venv/bin/python tools/review_rank_diagnostics.py \
  runs/e2-rank-diagnostics-2026-12-02 \
  runs/e2-rank-diagnostics-2026-12-02/publication/review-copy.html \
  --inputs-sha256 7baaed9af6df2436b80908be002397a94cf57fdeb2ad91b09d0e2a524e3b9516
```


The compact chart uses Python 3.12, Matplotlib 3.11.1 and NumPy 2.5.1.
Run the plotter in that environment with the published page hash.

```bash
python tools/plot_rank_diagnostics.py \
  runs/e2-rank-diagnostics-2026-12-02/publication/review-v2.html \
  runs/e2-rank-diagnostics-2026-12-02/publication/summary-copy.html \
  --page-sha256 364c0ebb8409418d90175750c5b37c6d343d1fda8f8bb6eba88dd9d3bcd4169a
```

## Owner review

1. For `kenggo-ydo.21`, read the common-opponent contrast table before
   interpreting the three individual win rates. It shows which
   differences survive shared seeds, colors and unresolved outcomes.
2. In the same-board section, select a cohort, phase and human-move loss
   to inspect what the rank input changed.
3. In the score section, select either loss above and step from the
   position before the move to the opponent's reply. The original SGF and
   the 32-visit score estimate are both available there.
