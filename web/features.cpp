#include "neuralnet/nninputs.h"
#include <iostream>

static Loc point(int action) {
  return action == 361 ? Board::PASS_LOC : Location::getLoc(action % 19, action / 19, 19);
}

int main() {
  Board::initHash();
  Board board(19, 19);
  Rules rules(Rules::KO_SIMPLE, Rules::SCORING_TERRITORY, Rules::TAX_SEKI,
              false, false, Rules::WHB_ZERO, false, 6.5f);
  Player turn = P_BLACK;
  BoardHistory history(board, turn, rules, 0, BoardHistoryModes());
  int count, action;
  if (!(std::cin >> count) || count < 0 || count > 800) return 1;
  for (int i = 0; i < count; i++) {
    if (!(std::cin >> action) || action < 0 || action > 361 ||
        !history.makeBoardMoveTolerant(board, point(action), turn, false)) return 1;
    turn = getOpp(turn);
  }
  while (std::cin >> action) {
    Board leaf(board);
    BoardHistory branch(history);
    Player next = turn;
    if (action != -1) {
      if (action < 0 || action > 361 ||
          !branch.makeBoardMoveTolerant(leaf, point(action), turn, false)) return 1;
      next = getOpp(turn);
    }
    float spatial[361 * NNInputs::NUM_FEATURES_SPATIAL_V7], global[NNInputs::NUM_FEATURES_GLOBAL_V7];
    NNInputs::fillRowV7(leaf, branch, next, MiscNNInputParams(), 19, 19, true, spatial, global);
    std::cout.write(reinterpret_cast<const char*>(spatial), sizeof(spatial));
    std::cout.write(reinterpret_cast<const char*>(global), sizeof(global));
  }
  return std::cout && std::cin.eof() ? 0 : 1;
}
