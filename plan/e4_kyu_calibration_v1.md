# Calibrating policy search from 12k to 1k

Bead `kenggo-0nb.5` compares the frozen target-rank policy with raw KataGo Human SL at each matching kyu rank. The desired game score is 50%. Agreement with human moves guides close choices. These are engine settings. Calibration against humans and the formal E4 outcome-value gate remain separate.

## Settings

Use the [frozen configurations](../configs/e4_kyu_calibration_v1.json). Both simulated colors use our network at the selected mover rank with missing clocks. The actual opponent samples its pinned KGS Human SL policy at that same rank with its usual metadata. Pass is available, resignation is disabled, and each hypothetical line retains the entire legality history. Ordinary KataGo estimates the leaf lead with one visit. Real games retain the established exact-first and empirical endgame judge. Its timeouts stay unresolved.

| Setting | Simulations | Top candidates | Plies including our move | Exploration bonus coefficient (points) | Margin (points) |
|---|---:|---:|---:|---:|---:|
| Raw policy sampling | 0 | All legal | 0 | — | — |
| Highest policy probability | 0 | 1 | 0 | — | — |
| Narrow | 2 | 2 | 1 | 12 | 0 |
| Three | 3 | 3 | 3 | 12 | 0 |
| Six | 6 | 3 | 3 | 12 | 0 |
| Twelve | 12 | 3 | 3 | 12 | 0 |
| Wider | 6 | 5 | 3 | 12 | 0 |
| Deeper | 6 | 3 | 5 | 12 | 0 |
| More exploration | 6 | 3 | 3 | 24 | 0 |
| Two-point margin | 6 | 3 | 3 | 12 | 2 |
| Five-point margin | 6 | 3 | 3 | 12 | 5 |

Search visits every shortlisted root candidate. Additional visits favor estimated lead for the mover and high-probability, less-visited branches. Play the highest mean lead. The margin settings keep the original top policy move unless a different move's mean improves on it by at least the specified number of points. Each new real move starts a fresh tree. No training occurs.

## Evidence and selection

Freeze the model, sources, all 132 rank/configuration bindings, development positions, seed pools and both player seeds for every possible color pair before evaluating the models. One screening wave schedules a fresh black/white pair for each of the 132 cells. For a given rank and wave every configuration receives the same player seeds. Shuffle job order deterministically across ranks and configurations. Every admitted wave enters the denominator, including failures, unfinished games and unverified records as unresolved. Unopened optional waves contribute no observations.

For each rank use up to 12 source games from each of the two previously exposed 6.5-komi development cohorts, and up to four positions per game. Rank means the recorded mover's rank. The human next move is checked against the original line and legal mask. Use the same rows and clock masks for all settings. Average agreement within game, then within cohort, then across available cohorts with their coverage displayed. Resample whole games within cohort. Some ranks have far fewer eligible source games. Different movers from one game can contribute to separate rank summaries. Protected confirmation and final human data stay closed.

Score every scheduled game as one point for a win and half for a draw. Report the range produced by giving unresolved games zero or one point and a 95% interval resampling whole color pairs. Within-rank contrasts resample common pairs. These are individual exploratory intervals across many comparisons. Separately show original outcomes, game verification, colors, timings and human agreement.

At each rank screen for the smallest worst-case distance of the observed score range from 50%. Require complete verified coverage, no runtime faults and at most 10% unresolved. Among settings within five percentage points of the smallest distance prefer higher recorded-move agreement, then the frozen low-cost order in the config. If any shortlisted setting lacks agreement, use the frozen order for that shortlist. If no setting is eligible, evaluate the top policy move as an explicitly labeled diagnostic fallback. Freeze the selections before running any fresh confirmation seed.

Each confirmation wave plays a fresh pair at each rank for its preselected setting. Use only these independent games to assess the selection. At least 20 fresh verified pairs and an entire 95% interval within 40–60% support engine-relative parity at that rank. Intervals extending outside the band leave calibration uncertain or indicate a directional mismatch. Report the closest screened alternative with its uncertainty when appropriate. Avoid interpreting separate same-rank matchups as a direct strength ordering across ranks.

## Resources

The owner's window begins conservatively at 01:13 UTC on 3 December 2026 and ends at 01:13 UTC on 6 December. CPU affinity permits hardware threads 0, 1, 2, 6, 7 and 8, the two SMT threads of each of three of the six physical cores. Six concurrent jobs share those cores. The pinned Human SL and ordinary scorer use their validated CPU backend. Keep that backend across the grid. The RTX 3090 is available if needed by a separately verified implementation. The fixed checkpoint and scorer here use zero GPU hours.

Use the first 43 hours for preparation, human comparison and screening, and finish games by hour 69. Reserve the last three hours for verification and delivery. Run up to 12 screening waves and 64 confirmation waves. After the first wave of a stage, admit the next complete wave only if the time left covers 1.2 times the slowest of the last three wave durations plus five minutes. Use timings alone for that decision. A round's jobs also obey its stage deadline. Report actual admitted waves and any partial game coverage. Keep all failed attempts. Leave at least 3 GiB free and guard the new output tree at 64 GiB.

The service uses a clean, pinned source checkout and owns the raw run directory. Its cgroup CPU counter includes descendants. Job metadata and per-wave ledgers preserve each attempt. Keep the original SGFs, native receipts and earlier studies intact. Record auxiliary costs separately from production.
