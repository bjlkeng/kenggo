import test from 'node:test'
import assert from 'node:assert/strict'
import {bestLead, choose, component, notation, PASS, empty, result, type Game} from '../src/game.ts'
import {mark, count, unmarked} from '../src/count.ts'

test('coordinates skip I and pass keeps a separate index', () => {
  assert.deepEqual([0, 8, 180, 360, PASS].map(notation), ['A19', 'J19', 'K10', 'T1', 'Pass'])
})

test('top breaks ties by index, varied is reproducible and can sample pass', () => {
  const game: Game = {human: 'W', style: 'top', version: 'scratch-93756-v1', seed: 1,
    rank: '1k', moves: [], resigned: false}
  const logits = Array(362).fill(-Infinity)
  logits[PASS] = logits[201] = 4
  assert.equal(choose(logits, game), 201)
  game.style = 'soft'
  const choices = () => Array.from({length: 32}, (_, seed) => choose(logits, {...game, seed}))
  assert.deepEqual(choices(), choices())
  assert.deepEqual(new Set(choices()), new Set([201, PASS]))
  logits[201] = -Infinity
  assert.equal(choose(logits, game), PASS)
  logits[PASS] = NaN
  assert.throws(() => choose(logits, game))
})

test('search follows the seeded level mix and keeps its draw across undo and resume', () => {
  const game: Game = {human: 'W', style: 'search', version: 'scratch-93756-v1', seed: 1,
    rank: '6k', moves: [], resigned: false}
  const modes = (rank: string) => new Set(Array.from({length: 512}, (_, seed) => component({...game, seed, rank})))
  assert.deepEqual(modes('12k'), new Set(['raw', 'top']))
  assert.deepEqual(modes('11k'), new Set(['raw', 'top', 5]))
  assert.deepEqual(modes('6k'), new Set(['top', 5, 8]))
  assert.deepEqual(modes('1k'), new Set(['top', 8]))
  assert.equal(component(game), 'top')
  game.moves.push(72, 288)
  assert.equal(component(structuredClone(game)), 8)
  game.moves.length = 0
  assert.equal(component(game), 'top')
})

test('the wide level mix keeps earlier games on their own seeded choices', () => {
  const game: Game = {human: 'W', style: 'wide', version: 'scratch-93756-v1', seed: 1,
    rank: '6k', moves: [], resigned: false}
  assert.equal(component(game), 5)
  assert.equal(component({...game, style: 'search'}), 'top')
  const modes = (rank: string) => new Set(Array.from({length: 512}, (_, seed) => component({...game, seed, rank})))
  assert.deepEqual(modes('12k'), new Set(['raw', 'top', 5]))
  assert.deepEqual(modes('6k'), new Set(['raw', 'top', 5, 8]))
  assert.deepEqual(modes('1k'), new Set(['raw', 'top', 8]))
})

test('the 4k adjustment changes sampling and search only in new games', () => {
  const previous: Game = {human: 'W', style: 'wide', version: 'scratch-93756-v1', seed: 14,
    rank: '4k', moves: [], resigned: false}
  assert.equal(component(previous), 5)
  assert.equal(component({...previous, style: 'tuned'}), 'top')
  assert.equal(component({...previous, seed: 19}), 'top')
  assert.equal(component({...previous, seed: 19, style: 'tuned'}), 'raw')
})

test('search shortlists legal moves including pass, then maximizes the mover’s lead', () => {
  const game: Game = {human: 'W', style: 'five', version: 'scratch-93756-v1', seed: 1,
    rank: '12k', moves: [], resigned: false}
  const logits = Array(362).fill(-Infinity)
  for (const action of [4, 6, 8, 9, 11, 24, 51, 58]) logits[action] = 1
  logits[PASS] = 4
  logits[9] = 2
  assert.deepEqual(choose(logits, game), [PASS, 9, 4, 6, 8])
  assert.deepEqual(choose(logits, {...game, style: 'eight'}), [PASS, 9, 4, 6, 8, 11, 24, 51])
  assert.equal(bestLead('W', [PASS, 9, 4], [1, 2, 2]), 9)
  assert.equal(bestLead('B', [PASS, 9, 4], [1, 2, 2]), PASS)
  assert.throws(() => bestLead('B', [1, 2], [3]))
  assert.throws(() => bestLead('W', [PASS], [NaN]))
  logits.fill(-Infinity, 0, PASS)
  assert.deepEqual(choose(logits, game), [PASS])
})

test('manual count removes entire chains, includes prisoners and lets the player neutralize seki', () => {
  const cells = Array.from(empty.board)
  for (const p of [0, 1, 360]) cells[p] = 'B'
  for (const p of [2, 19, 20]) cells[p] = 'W'
  const frame = {...empty, board: cells.join(''), captures: {W: 4, B: 1}}
  const dead = mark(frame.board, unmarked, 1)
  assert.deepEqual(count(frame, dead).score, {B: 1, W: 14.5})
  assert.deepEqual(mark(frame.board, dead, 0), unmarked)
  cells[0] = cells[1] = '.'
  const board = cells.join('')
  const neutral = mark(board, unmarked, 1)
  assert.deepEqual(count({...frame, board}, neutral).score, {B: 1, W: 10.5})
  assert.deepEqual(mark(board, neutral, 0), unmarked)
})

test('truncated games never acquire a point result', () => {
  assert.equal(result({frame: empty, status: 'truncated', ply: 800, cap: 'action_limit', outcome: null}), 'Move limit')
})
