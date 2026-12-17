import test from 'node:test'
import assert from 'node:assert/strict'
import {choose, notation, PASS, empty, result, type Game} from '../src/game.ts'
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
