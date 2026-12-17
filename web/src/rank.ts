import type {Saved} from './client.ts'
import {other, PASS} from './game.ts'

function winner({game, rankResult, summary}: Saved) {
  if (rankResult !== undefined) return rankResult?.winner
  // Older saves only recorded the resignation flag and the displayed score.
  if (game.resigned) return other(game.human)
  if (game.moves.at(-1) !== PASS || game.moves.at(-2) !== PASS) return
  const side = /^(Black|White) wins by \d+\.5$/.exec(summary)?.[1]
  if (side) return side === 'Black' ? 'B' : 'W'
}

export function estimate(games: Saved[]) {
  const logWeights = Array<number>(12).fill(0)
  let wins = 0, losses = 0
  for (const saved of games) {
    const side = winner(saved)
    if (!side) continue
    const won = side === saved.game.human
    const opponent = Number(saved.game.rank.slice(0, -1))
    if (won) wins++
    else losses++
    for (let k = 1; k <= 12; k++) {
      const p = 1 / (1 + ((12 + k) / (12 + opponent)) ** 7)
      logWeights[k - 1] += won ? Math.log(p) : Math.log1p(-p)
    }
  }
  if (!wins && !losses) return null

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
