# How the model reads a Go position

Open the [input diagram](model_inputs.html). It describes the owner-selected
16-move model. The follow-up trained this model and selected interval 11 (85,943 new updates)
before its development assessment and 1,000 same-rank Human SL games. The earlier
E3 study tested 0, 8, 32 and 64 moves; this owner-selected follow-up does not show
that 16 is optimal. See the [results](../reports/e3_history16_2026-12-01.md).

Think of the board input as several sheets of tracing paper. One sheet marks
your stones, one marks the opponent's stones, one marks the immediate ko point,
and one marks legal locations. Every sheet uses the same 19 × 19 coordinates.
The rules engine computes legality from the full game history, even though the
neural network sees only a short recent-move window.

History is an ordered event log. Each of the last 16 **individual moves** gets
its own sheet, with one mark at the played location: +1 for the current mover's
earlier move and −1 for the opponent's. Both colors count, and a pass occupies
a slot. Separate signed pass flags identify passes; validity flags distinguish
real moves from empty slots at the start of a game. A marker can remain after
its stone was captured. These sheets record actions, not earlier board states.
The target move and future moves are never included.

Ranks and game information arrive alongside the sheets. Each known rank is
converted to a learned list of 16 numbers. The two player ranks, their presence
flags, 16 game scalars and 16 scalar-presence flags form a 66-number input.
Game scalars include mover color, signed komi, captures, pass streak, move number,
administrative status and available clock fields. Missing clock/rank values are
explicitly masked. Selected scalars use statistics fitted on training data only.

Learned filters convert the board, history and metadata into 128 feature maps
and add them. Eight residual blocks refine these maps. A residual block learns
an adjustment while retaining its input, which helps information survive the
stack. This network processes the position in one forward pass; raw play does
not search a tree of future games.

The policy assigns scores to 361 board locations plus pass. Illegal actions
are masked out before probabilities are computed. The game sample uses
temperature-1 sampling from those legal probabilities. Top-1 human move
agreement, used in the earlier study, instead asks whether the most likely
move matches the recorded move. Those are different measurements.

A separate value head estimates a recorded game outcome from the mover's
perspective. It does not choose moves in these games. History training gives
the value loss zero weight and freezes the value-head weights; the shared
features can still change its output.

The implementation reads a common 64-slot history record, then exposes only
the final 16 slots to this model's history layers. This preserves the existing
saved-data format. Older slots cannot affect its predictions. Sixteen moves
add 22,528 parameters to the inherited model. The added weights start at zero,
so the initial predictions exactly match the parent checkpoint before training.

Sources: [encoding](../src/kenggo/encoding.py),
[network](../src/kenggo/learner.py),
[raw inference](../src/kenggo/learned_agent.py), and
[history training protocol](../plan/e3_history_v1.md).
