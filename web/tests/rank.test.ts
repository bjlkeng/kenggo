import test from 'node:test'
import assert from 'node:assert/strict'
import {empty, PASS, type Color} from '../src/game.ts'
import type {Saved} from '../src/client.ts'
import {estimate} from '../src/rank.ts'

function game(winner: Color, rank = '6k', human: Color = 'B'): Saved {
  return {
    id: 'test', rev: 1, updated: 1, board: empty.board,
    game: {version: 'scratch-93756-v1', seed: 1, moves: [PASS, PASS], human, rank, style: 'top', resigned: false},
    summary: 'Two passes', rankResult: {winner, source: 'manual'},
  }
}

test('unconfirmed counts, unfinished games and play limits leave the player unrated', () => {
  const saved = game('W')
  assert.equal(estimate([]), null)
  assert.equal(estimate([
    {...saved, rankResult: null},
    {...saved, rankResult: undefined},
    ...['In progress', 'Repeated position', 'Move limit'].map(summary =>
      ({...saved, game: {...saved.game, moves: [PASS]}, summary, rankResult: undefined})),
  ]), null)
})

test('past resignations and certified scores count alongside new results from either side', () => {
  const past = {...game('B', '6k', 'W'), rankResult: undefined}
  const games: Saved[] = [
    {...past, game: {...past.game, resigned: true, moves: [180]}, summary: 'Black wins by resignation'},
    {...past, summary: 'White wins by 0.5'},
    {...game('W'), rankResult: {winner: 'W', source: 'official'}},
    game('B'), game('W', '6k', 'W'), game('B', '6k', 'W'),
  ]
  const rank = estimate(games)!
  assert.equal(rank.wins, 3)
  assert.equal(rank.losses, 3)
  assert.equal(rank.median, 6)
})

test('a single result leaves a wide range that narrows with more games', () => {
  const one = estimate([game('B')])!
  const many = estimate(Array.from({length: 100}, (_, i) => game(i % 2 ? 'W' : 'B')))!
  assert.ok(one.weak - one.strong >= 7)
  assert.ok(one.median < 6 && one.strong <= one.median && one.median <= one.weak)
  assert.equal(many.median, 6)
  assert.ok(many.weak - many.strong <= 2)
})

test('matching a stronger opponent gives a stronger estimate, with stable limits for long streaks', () => {
  const balanced = (rank: string) => estimate([game('B', rank), game('W', rank)])!
  assert.ok(balanced('2k').median < balanced('10k').median)
  for (const [winner, limit] of [['W', 12], ['B', 1]] as const) {
    const rank = estimate(Array(5000).fill(game(winner)))!
    assert.deepEqual([rank.weak, rank.median, rank.strong], [limit, limit, limit])
  }
})
