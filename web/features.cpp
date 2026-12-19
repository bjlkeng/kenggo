#include "neuralnet/nninputs.h"

static constexpr int spatial = 361 * NNInputs::NUM_FEATURES_SPATIAL_V7;
static int actions[800 + 8];
static float rows[8][spatial + NNInputs::NUM_FEATURES_GLOBAL_V7];

static Loc point(int action) {
  return action == 361 ? Board::PASS_LOC : Location::getLoc(action % 19, action / 19, 19);
}

extern "C" int* moves() {
  Board::initHash();
  return actions;
}

extern "C" float* encode(int count, int candidates) {
  if (count < 0 || count > 800 || candidates < 1 || candidates > 8) return nullptr;
  Board board(19, 19);
  Rules rules(Rules::KO_SIMPLE, Rules::SCORING_TERRITORY, Rules::TAX_SEKI,
              false, false, Rules::WHB_ZERO, false, 6.5f);
  Player turn = P_BLACK;
  BoardHistory history(board, turn, rules, 0, BoardHistoryModes());
  for (int i = 0; i < count; i++) {
    int action = actions[i];
    if (action < 0 || action > 361 ||
        !history.makeBoardMoveTolerant(board, point(action), turn, false)) return nullptr;
    turn = getOpp(turn);
  }
  for (int i = 0; i < candidates; i++) {
    Board leaf(board);
    BoardHistory branch(history);
    Player next = turn;
    int action = actions[count + i];
    if (action != -1) {
      if (action < 0 || action > 361 ||
          !branch.makeBoardMoveTolerant(leaf, point(action), turn, false)) return nullptr;
      next = getOpp(turn);
    }
    NNInputs::fillRowV7(leaf, branch, next, MiscNNInputParams(), 19, 19, true, rows[i], rows[i] + spatial);
  }
  return rows[0];
}
