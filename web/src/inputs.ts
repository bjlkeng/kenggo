import {PASS, other, type Game, type Input} from './game.ts'
import type {LocalState} from './rules.ts'

export function policyInput(game: Game, state: LocalState, normalizer: {mean: number[], scale: number[]}): Input {
  const {turn, captures} = state.frame
  const black = turn === 'B'
  const scalars = [Number(black), black ? -6.5 : 6.5, captures[turn], captures[other(turn)],
    Number(game.moves.at(-1) === PASS), state.ply, Number(state.cap !== null), ...Array(9).fill(0)]
  for (const i of [2, 3, 5]) scalars[i] = Math.fround((scalars[i] - normalizer.mean[i]) / normalizer.scale[i])
  const actions = Array(16).fill(-1).concat(game.moves.slice(-16)).slice(-16)
  return {
    rank: 16 - Number(game.rank.slice(0, -1)), ko: state.ko, legal: state.legal, scalars,
    valid: [...Array(9).fill(1), ...Array(7).fill(0)], actions,
    colors: actions.map((a: number, i: number) => a < 0 ? 0 : i % 2 ? -1 : 1),
  }
}
