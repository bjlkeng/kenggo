# Calibrate light move selection on the expanded scratch model

The December 13 scratch comparison held the move policy fixed to isolate the checkpoint change. This [E4](e4_kyu_calibration_v1.md) study keeps that scratch checkpoint fixed and changes how KengGo picks a legal move. The [scratch study](e2_rank_gap_scratch_v1.md) supplies the interval-12 weights trained on 18,213 games. Both opponents use the same rank-specific KengGo rule wherever that rank appears. Report all 12 same-rank results against raw KataGo Human SL and all 11 adjacent KengGo results. The labels describe settings of the engines.

## Rules and targets

| Choice at a rank | Selection on each KengGo turn |
| --- | --- |
| Inherited | The exact rank-specific light-direct mixture used in the scratch comparison |
| Soft | 40% sample the raw policy, 60% take its top legal move |
| Top | Always take the top legal move |
| Five | 50% take the top legal move, 50% use the existing five-candidate direct search |
| Eight | 15% take the top legal move, 85% use the existing eight-candidate direct search |

The design records the component weights for every rank, including each inherited mixture. All recipes retain the original endgame checks, legal history, pass behavior, game limits, and search budgets. The candidate count is a search budget. It does not mean sampling uniformly from that many moves. The Human SL target is a KengGo score of 50%. Each adjacent pair uses its own stronger-setting score from the project's frozen EGF rating formula, about 57% to 63% across the eleven pairs. A lower 8k/9k target and a higher 1k/2k target are scored separately. These targets measure a different property from accuracy on human moves.

## Screening and one selection

Play 16 reversed-color pairs at each of 60 same-rank cells and 275 adjacent cells. The adjacent grid includes every combination of the five rules for both ranks. All 10,720 games use prespecified assignments. Alternatives share the opening and player seeds for each comparison. Same-rank games start on an empty board. Adjacent games start after the same eight legal development moves. The existing local data supplies both opening cohorts. Screen once and keep all faults, missing games and unresolved scoring in the denominator.

For a cell with W wins, D draws, U unresolved games and N scheduled, the possible score runs from (W + D/2)/N to (W + D/2 + U)/N. Use the larger absolute difference between an endpoint and that cell's exact target. Exclude a cell if over 20% of slots are unresolved, over 5% are unverified, or at most half are resolved. Average the cell distances equally within each panel. Among the feasible rank ladders, minimize the worse of the two panel means. Break ties by the equally weighted mean of the two panel losses, then fewer changes from the inherited ladder, then the frozen choice order. This accounts for both edges when an interior rank changes. Seal the selection before opening confirmation. An incomplete screen or an empty feasible set cannot select a replacement.

## Fresh confirmation

Each of the 23 matchups gets 100 fresh opening/seed pairs per ladder, with colors reversed. Each ladder plays 4,600 games. The locked and inherited ladders share their opening, colors and player seeds, for 9,200 games in total (200 per matchup per ladder). Each cohort supplies 50 pairs per matchup per ladder. If both ladders use the same recipes for a matchup, report this overlap and keep the matched observations together. Confirmation excludes the openings and seeds used to compare the scratch checkpoint in December. The screen and confirmation share neither actual opening identities nor seed pairs. For empty-board Human SL games the independent unit is the matched player-seed pair.

Use 20,000 common whole-pair resamples within the two cohorts. Report both arms' wins, losses, draws, unresolved reasons, color splits, score bounds, paired differences and target errors for every matchup. Lower uncertainty bounds must support a positive improvement in joint calibration with neither panel worsening by more than five percentage points. Use three one-sided bounds at 0.05/3, carry both possible scores of unresolved games and require complete attempts and acceptable evidence. Otherwise retain the inherited ladder and distinguish adverse evidence from low precision. A result applies to the tested recipes, opponents, game contract and one trained checkpoint.

## Production and evidence

The reference training interval, normalizer, GPU engines, recipes, split and schedules are pinned before dispatch. One RTX 3090 runs FP32 neural inference for KengGo, the Human SL opponent and scoring. Four game workers share a single-position policy broker on four physical CPU cores (logical 0–3 and 6–9). The evaluation performs no training and uses only existing local inputs. The previous scratch evaluation finished 2,300 games in 19,160 seconds of GPU reservation. At that rate the 19,920 games take about 46 hours. Different recipes can change that estimate. Count from December 13 at 12:33 UTC, end new games by December 16 at 06:33 UTC, and reserve through 12:33 UTC for verification and delivery. A fixed time limit preserves all partial evidence.

Each dispatched block retains its assignments, original unique attempts, signed receipts, game records, native evidence and first replay. The independent final CPU replay reconstructs the full schedule, selection and confirmed results. A placement or verification error, or more than 10% unverified in a block, stops admission. No attempted slot is played twice. Record actual cgroup CPU, GPU reservation, auxiliary verification costs and omissions. Show the per-rank mixtures, two matchup panels and earlier train/validation curves in local review files. A separate completion review covers the original checkpoint, game records, analysis and reports.
