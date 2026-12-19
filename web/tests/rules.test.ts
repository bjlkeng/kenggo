import assert from 'node:assert/strict'
import test from 'node:test'
import {empty, PASS, type Color, type Game} from '../src/game.ts'
import {replay} from '../src/rules.ts'

const game: Game = {version: 'scratch-93756-v1', human: 'B', rank: '6k', style: 'search',
  seed: 123, moves: [], resigned: false}
const play = (moves: number[], human: Color = 'B') => replay({...game, moves, human})
const points = Array.from({length: PASS}, (_, p) => p)
const closed = Array(PASS + 1).fill(false)

test('replay rejects malformed records and moves before they can change a game', () => {
  for (const patch of [{rank: '1d'}, {rank: '13k'}, {rank: ['6k']}, {human: 'b'}, {style: 'toString'},
    {style: ['soft']}, {version: 'old'}, {seed: -1}, {seed: 2 ** 32}, {seed: 1.5}, {resigned: 0},
    {moves: '0'}, {moves: [false]}, {moves: [null]}, {moves: [-1]}, {moves: [1.5]}, {moves: [362]},
    {moves: Array(802).fill(0)}, {moves: [1, 1]}, {extra: 0}]) {
    assert.throws(() => replay({...game, ...patch} as Game))
  }
  assert.deepEqual(replay({...game, seed: 2 ** 32 - 1}).legal, Array(PASS + 1).fill(true))
})

test('replay retains every position and rejects single and multiple stone suicide', () => {
  const moves = [1, 0, 19]
  const state = play(moves)
  assert.deepEqual(state.previous[0], empty)
  assert.equal(state.previous.length, state.ply)
  assert.equal(state.previous[2].board[0], 'W')
  assert.equal(state.frame.board[0], '.')
  assert.deepEqual(state.frame.captures, {B: 1, W: 0})
  assert.equal(state.legal[0], false)
  assert.throws(() => play([...moves, 0]))
  const suicide = [0, 19, 300, 2, 301, 20]
  assert.equal(play(suicide).legal[1], false)
  assert.throws(() => play([...suicide, 1]))
  assert.deepEqual(play(moves), state)
})

test('a surrounded placement can capture four groups before checking its own liberties', () => {
  const moves = [142, 161, 160, 199, 162, 179, 218, 181, 198, 301, 200, 302, 178, 303, 182, 304]
  assert.equal(play(moves).legal[180], true)
  const state = play([...moves, 180])
  assert.equal(state.frame.board[180], 'B')
  assert.deepEqual(state.frame.captures, {B: 4, W: 0})
  assert.equal(state.ko, null)
  const denied = [142, 160, 161, 162, 178, 179, 180, 181, 182, 198, 199, 200, 218, 301, 302, 303, 304]
  assert.deepEqual(state.legal, [...points, PASS].map(p => !denied.includes(p)))
})

test('simple ko clears on pass or exchange and recapture reverses the ban', () => {
  const moves = [41, 60, 79, 42, 59, 80, 300, 62, 61]
  assert.equal(play(moves).ko, 60)
  assert.equal(play(moves).legal[60], false)
  assert.throws(() => play([...moves, 60]))
  assert.equal(play([...moves, PASS]).ko, null)
  for (const threat of [PASS, 320]) {
    const next = play([...moves, threat, 18, 60])
    assert.equal(next.ko, 61)
    assert.deepEqual(next.frame.captures, {B: 1, W: 1})
  }
})

test('triple ko is legal and truncates at the next human turn only within one pass segment', () => {
  const setup = [41, 42, 49, 48, 59, 60, 67, 62, 69, 66, 79, 80, 87, 86, 174, 175, 192, 193, 212, 195, 360, 213]
  const cycle = [...setup, 61, 68, 194, 60, 67, 193]
  assert.equal(play(cycle.slice(0, -1)).legal[193], true)
  const end = play(cycle)
  assert.equal(end.frame.board, end.previous[setup.length].board)
  assert.deepEqual(end.frame.captures, {B: 3, W: 3})
  assert.equal(end.cap, 'recurrence')
  assert.equal(end.status, 'truncated')
  assert.deepEqual(end.legal, closed)
  assert.throws(() => play([...cycle, PASS]))
  const pending = play(cycle, 'W')
  assert.equal(pending.status, 'playing')
  assert.equal(pending.cap, 'recurrence')
  assert.equal(play([...cycle, PASS], 'W').status, 'truncated')
  const resumed = play([...setup, 61, PASS, 194, 68, PASS, 60, 67, 193])
  assert.deepEqual(resumed.frame, end.frame)
  assert.equal(resumed.cap, null)
})

test('the 800-move limit waits for the human turn and gives two passes priority', () => {
  // tests/go_fixtures.py cap_actions() with the ko played from an empty board.
  const black = points.filter(p => p % 19 < 9 && !(p >= 19 && p < 114 && p % 19 >= 1 && p % 19 <= 6))
  const white = points.filter(p => p % 19 >= 9)
  const moves = [41, 60, 79, 42, 59, 80, PASS, 62, ...black.flatMap((b, i) => [61, PASS, b, 60, PASS, white[i]])]
  const limit = moves.slice(0, 800)
  const end = play(limit)
  assert.equal(end.status, 'truncated')
  assert.equal(end.cap, 'action_limit')
  assert.equal(end.outcome, null)
  assert.deepEqual(end.frame.captures, {B: 132, W: 132})
  assert.throws(() => play([...limit, 61]))
  const pending = play(limit, 'W')
  assert.equal(pending.status, 'playing')
  assert.equal(pending.cap, 'action_limit')
  const row = 'BBBBBBBBBWWWWWWWWWW'
  const board = [row, 'B......BBWWWWWWWWWW', 'B..BW..BBWWWWWWWWWW', 'B.BW.W.BBWWWWWWWWWW',
    'B..BW..BBWWWWWWWWWW', 'B......BBWWWWWWWWWW', row.repeat(7), 'BBBBBBBBBWW........',
    'BBBBBBBBB..........'.repeat(4), '.'.repeat(19)].join('')
  assert.deepEqual(pending.frame, {board, turn: 'B', captures: {B: 132, W: 132}})
  assert.deepEqual(pending.legal, [...board].map(cell => cell === '.').concat(true))
  const reply = play([...limit, 61], 'W')
  assert.equal(reply.status, 'truncated')
  assert.equal(reply.frame.turn, 'W')
  assert.equal(reply.ko, 60)
  assert.equal(play([...limit.slice(0, 798), PASS, PASS]).status, 'unresolved')
  assert.equal(play([...limit.slice(0, 798), 341, PASS, PASS], 'W').status, 'unresolved')
})

test('only the human to play can resign and a resignation adds no move', () => {
  assert.throws(() => replay({...game, human: 'W', resigned: true}))
  const end = replay({...game, human: 'W', moves: [180], resigned: true})
  assert.deepEqual(end.outcome, {kind: 'resignation', winner: 'B', white_minus_black_halfpoints: null})
  assert.equal(end.status, 'resolved')
  assert.equal(end.ply, 1)
  assert.deepEqual(end.legal, closed)
  assert.equal(end.payload, null)
})

test('two passes freeze unsupported positions without awarding territory', () => {
  assert.equal(play([PASS]).status, 'playing')
  for (const moves of [[PASS, PASS], [60, 300, 72, 288, 79, 269, 90, 283, 58, 286, 41, 307, 59, 268, 177, 302, PASS, PASS]]) {
    const end = play(moves)
    assert.equal(end.status, 'unresolved')
    assert.deepEqual(end.outcome, {kind: 'unresolved', winner: null, white_minus_black_halfpoints: null})
    assert.deepEqual(end.legal, closed)
    assert.equal(end.payload, null)
    assert.throws(() => play([...moves, 1]))
    assert.throws(() => replay({...game, moves, resigned: true}))
  }
})

test('singleton eyes score territory, captured stones and komi in signed half-points', () => {
  const black = points.slice(0, 181).filter(p => ![0, 2, 4].includes(p))
  const white = points.slice(181).filter(p => ![358, 360].includes(p))
  const moves = black.flatMap((b, i) => [b, white.at(-1 - i)!])
  const end = play([...moves, PASS, PASS])
  assert.equal(end.status, 'resolved')
  assert.deepEqual(end.outcome, {kind: 'score', winner: 'W', white_minus_black_halfpoints: 11})
  assert.equal(end.payload, JSON.stringify({alive: [black, white], dead: [], neutral: [], seki: [],
    territory_black: [0, 2, 4], territory_white: [358, 360]}))
  assert.deepEqual(end.legal, closed)
  const oneChain = (eyes: number[]) => play([...points.filter(p => !eyes.includes(p))
    .flatMap(p => [p, p === 1 ? 0 : PASS]), PASS])
  const blackWin = oneChain([0, 2, 4, 6, 8, 10])
  assert.equal(blackWin.frame.captures.B, 1)
  assert.deepEqual(blackWin.outcome, {kind: 'score', winner: 'B', white_minus_black_halfpoints: -1})
  assert.equal(oneChain([0]).status, 'unresolved')
  assert.equal(oneChain([0, 2, 4, 5]).status, 'unresolved')
})
