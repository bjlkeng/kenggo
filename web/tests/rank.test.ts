import test from 'node:test'
import assert from 'node:assert/strict'
import {empty, PASS, type Color} from '../src/game.ts'
import type {Saved} from '../src/client.ts'
import {estimate, officialRankResult, ratedResult} from '../src/rank.ts'
import {replay} from '../src/rules.ts'

function game(winner: Color, rank = '6k', human: Color = 'B'): Saved {
  return {
    id: 'test', rev: 1, updated: 1, board: empty.board,
    game: {version: 'scratch-93756-v1', seed: 1, moves: [PASS, PASS], human, rank, style: 'top', resigned: false},
    summary: 'Two passes', rankResult: {winner, source: 'manual'},
  }
}

function scored(rank: string, margin: number, human: Color = 'B'): Saved {
  const winner = margin > 0 ? human : human === 'B' ? 'W' : 'B'
  return {...game(winner, rank, human), rankResult: {winner, source: 'manual', margin: Math.abs(margin)}}
}

test('two close wins at 9k and 8k stay near those levels with a broad range', () => {
  const close = [scored('9k', 1.5), scored('8k', 2.5, 'W')]
  const rank = estimate(close)!
  assert.deepEqual([rank.median, rank.weak, rank.strong], [8, 11, 4])
  assert.equal(rank.wins, 2)
  assert.deepEqual(rank, estimate([...close].reverse()))
  const big = estimate([scored('9k', 30.5), scored('8k', 30.5)])!
  assert.ok(big.median < rank.median)
  assert.deepEqual(big, estimate([scored('9k', 300.5), scored('8k', 500.5)]))
  const losses = estimate([scored('9k', -1.5), scored('8k', -2.5, 'W')])!
  assert.ok(losses.median > rank.median)
  assert.ok(estimate([scored('9k', -30.5), scored('8k', -30.5)])!.median > losses.median)
})

test('the score adjustment fades as results accumulate and ends at ten counted games', () => {
  const repeated = (n: number, margin: number) => estimate(Array(n).fill(scored('8k', margin)))!
  const gap = (n: number) => repeated(n, .5).median - repeated(n, 30.5).median
  assert.ok(gap(2) > gap(7))
  for (const n of [10, 11, 50]) {
    assert.deepEqual(repeated(n, .5), repeated(n, 30.5))
    assert.deepEqual(repeated(n, .5), estimate(Array(n).fill(game('B', '8k'))))
  }
  const pair = [scored('9k', 1.5), scored('8k', 2.5)]
  const excluded = {...game('W'), rankResult: null}
  assert.deepEqual(estimate([...pair, ...Array(30).fill(excluded)]), estimate(pair))
})

test('older confirmed marks recover prisoners, passes and komi without rewriting the saved game', () => {
  const old = game('W', '8k', 'W')
  old.game.moves = [1, 0, 19, PASS, PASS]
  old.board = '.B' + '.'.repeat(17) + 'B' + '.'.repeat(341)
  old.marks = {dead: [], neutral: [2]}
  const copy = structuredClone(old)
  // One captured white stone and its empty point give Black 2. White has 6.5 komi.
  assert.deepEqual(ratedResult(old), {winner: 'W', margin: 4.5})
  assert.deepEqual(old, copy)
  assert.deepEqual(ratedResult({...old, marks: {dead: [], owners: {2: 'neutral'}}}), ratedResult(old))
  assert.equal(ratedResult({...old, rankResult: null}), undefined)
  assert.equal(ratedResult({...old, marks: undefined})?.margin, undefined)
  assert.equal(ratedResult({...old, rankResult: {winner: 'B', source: 'manual'}})?.margin, undefined)
  const black = game('B')
  black.game.moves = [0, 1, PASS, 19, PASS, PASS]
  black.board = old.board.replaceAll('B', 'W')
  black.rankResult = {winner: 'W', source: 'manual'}
  black.marks = {dead: [], owners: {2: 'neutral'}}
  assert.deepEqual(ratedResult(black), {winner: 'W', margin: 8.5})
})

test('certified scores use points, and resignations never acquire a margin', () => {
  const old = {...game('B'), rankResult: undefined, summary: 'Black wins by 2.5'}
  assert.deepEqual(ratedResult(old), {winner: 'B', margin: 2.5})
  assert.deepEqual(ratedResult({...old, rankResult: {winner: 'B', source: 'official'}}), ratedResult(old))
  const score = {...old, rankResult: {winner: 'B', source: 'official', margin: 2.5} as const}
  assert.deepEqual(estimate([score]), estimate([scored('6k', 2.5)]))
  const resignation = {...score, game: {...score.game, moves: [180], resigned: true}}
  assert.deepEqual(ratedResult(resignation), {winner: 'W', margin: undefined})
  assert.deepEqual(estimate([resignation]), estimate([game('W')]))
})

test('resignations count by default and can be removed and restored for either color', () => {
  for (const human of ['B', 'W'] as const) {
    const winner = human === 'B' ? 'W' : 'B'
    const saved = game(winner, '7k', human)
    saved.game = {...saved.game, moves: human === 'B' ? [] : [180], resigned: true}
    const state = replay(saved.game)
    const included = {...saved, rankResult: officialRankResult(state)}
    assert.deepEqual(included.rankResult, {winner, source: 'official', margin: undefined})
    const older = {...saved, rankResult: undefined}
    assert.equal(estimate([included])?.losses, 1)
    assert.deepEqual(estimate([older]), estimate([included]))
    assert.equal(estimate([{...saved, rankResult: officialRankResult(state, false)}]), null)
    assert.deepEqual(officialRankResult(state, true), included.rankResult)
    assert.deepEqual(ratedResult(included), {winner, margin: undefined})
  }
})

test('official rank choices preserve certified points and cannot rate an unfinished or unresolved game', () => {
  const saved = game('B')
  for (const moves of [[], [PASS], [PASS, PASS]]) {
    const state = replay({...saved.game, moves})
    assert.equal(officialRankResult(state), null)
    assert.equal(officialRankResult(state, true), null)
  }
  const moves = Array.from({length: PASS}, (_, p) => p).flatMap(p => p < 14 && p % 2 === 0 ? [] : [p, PASS])
  saved.game.moves = [...moves, PASS]
  const state = replay(saved.game)
  saved.summary = 'Black wins by 0.5'
  assert.deepEqual(officialRankResult(state), {winner: 'B', source: 'official', margin: .5})
  assert.equal(ratedResult({...saved, rankResult: officialRankResult(state, false)}), undefined)
  assert.deepEqual(ratedResult({...saved, rankResult: officialRankResult(state, true)}), {winner: 'B', margin: .5})
})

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
