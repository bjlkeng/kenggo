import type {Saved} from './client.ts'
import {count} from './count.ts'
import {other, PASS, type Game, type Position} from './game.ts'

export const provisionalGames = 10

export function officialRankResult({status, outcome}: Position, include = true): Saved['rankResult'] {
  if (!include || status !== 'resolved' || !outcome?.winner) return null
  const points = outcome.white_minus_black_halfpoints
  return {winner: outcome.winner, source: 'official', margin: points == null ? undefined : Math.abs(points) / 2}
}

function previousCount({game, board, marks, rankResult}: Saved) {
  if (!marks || board.length !== PASS || !rankResult) return
  // Every stone played from the empty board is still present or was captured.
  const captures = {B: 0, W: 0}
  game.moves.forEach((move, i) => {
    if (move !== PASS) captures[i % 2 ? 'B' : 'W']++
  })
  for (const stone of board) {
    if (stone === 'B' || stone === 'W') captures[other(stone)]--
  }
  if (captures.B < 0 || captures.W < 0) return
  const {score} = count({board, captures, turn: game.moves.length % 2 ? 'W' : 'B'}, marks)
  const lead = score[rankResult.winner] - score[other(rankResult.winner)]
  if (lead > 0) return lead
}

export function canRank(game: Game) {
  return !game.persona && (game.resigned || (game.moves.at(-1) === PASS && game.moves.at(-2) === PASS))
}

export function ratedResult(saved: Saved) {
  const {game, rankResult, summary} = saved
  if (rankResult === null || !canRank(game)) return
  if (game.resigned) return {winner: other(game.human), margin: undefined}
  if (rankResult?.source === 'manual') {
    return {winner: rankResult.winner, margin: rankResult.margin ?? previousCount(saved)}
  }
  const score = /^(Black|White) wins by (\d+\.5)$/.exec(summary)
  const side = score && (score[1] === 'Black' ? 'B' : 'W')
  const winner = rankResult?.winner ?? side
  if (winner) return {winner, margin: rankResult?.margin ?? (score && side === winner ? Number(score[2]) : undefined)}
}

export function estimate(games: Saved[]) {
  const results = games.flatMap(saved => {
    const result = ratedResult(saved)
    return result ? [{won: result.winner === saved.game.human, margin: result.margin,
      opponent: Number(saved.game.rank.slice(0, -1))}] : []
  })
  if (!results.length) return null
  const fade = Math.max(0, 1 - results.length / provisionalGames) ** 2
  const logWeights = Array<number>(12).fill(0)
  let wins = 0, losses = 0
  for (const {won, opponent, margin} of results) {
    if (won) wins++
    else losses++
    const scored = margin !== undefined && Number.isFinite(margin) && margin > 0
    const weight = scored ? fade : 0
    const level = opponent + (won ? -1 : 1) * (scored ? Math.min(margin / 10, 3) : 0)
    for (let k = 1; k <= 12; k++) {
      const p = 1 / (1 + ((12 + k) / (12 + opponent)) ** 7)
      const outcome = won ? Math.log(p) : Math.log1p(-p)
      const score = -.5 * ((k - level) / 2.5) ** 2
      logWeights[k - 1] += (1 - weight) * outcome + weight * score
    }
  }

  const peak = Math.max(...logWeights)
  const weights = logWeights.map(x => Math.exp(x - peak))
  const total = weights.reduce((a, b) => a + b)
  function quantile(fraction: number) {
    let sum = 0
    for (const [i, weight] of weights.entries()) {
      sum += weight
      if (sum >= fraction * total) return i + 1
    }
    return 12
  }
  return {wins, losses, median: quantile(.5), weak: quantile(.95), strong: quantile(.05)}
}
